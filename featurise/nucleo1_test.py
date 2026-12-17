"""Real CPU feature checks for the nucleo1 dialect (Nucleo, nucleo_post_casp); no weights/GPU."""
import json
from pathlib import Path
import struct
import subprocess
import tempfile
import unittest

from folding_input_test import BINARY

HAIRPIN = "GGCGUACUGCCGUGGAAACACGGCAGUACGCC"
PROTEIN = "MKKVLLVAGSTGIGKAAAKL"
# (a lowercase insertion in hom3: a deletion count; hom7 repeats hom1 and is deduplicated)
RNA_A3M = "".join(f">{name}\n{row}\n" for name, row in [
    ("query", HAIRPIN), ("hom1", HAIRPIN), ("hom2", "GGCGUUCUGCCGUGGAAACACGGCAGAACGCC"),
    ("hom3", "GGCGCACUGCCGUGGAAACACGGCAgGUACGCC"), ("hom4", "GGCGUACUGCCGCGGAAAGCCGGCAGUACGCC"),
    ("hom5", "GGCGUACUGCCGUGGUGACACGGCAGUACGCC"), ("hom6", "AGCGUACUGCCGUGGAAACACGGCAGUACGCU"), ("hom7", HAIRPIN)])


def a3m(*rows):
    return "".join(f">{'query' if k == 0 else f'row{k}'}\n{row}\n" for k, row in enumerate(rows))


class Nucleo1Test(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.serial = 0

    def export(self, sequences=None, flags=(), family="nucleo1", error=None):
        self.serial += 1
        out = self.root / f"features{self.serial}"
        command = [str(BINARY), "af3-featurise", str(out), "--no-weights", f"--family={family}", "--seed=7", *flags]
        if sequences is not None:
            job = self.root / f"job{self.serial}.json"
            job.write_text(json.dumps(dict(name="job", modelSeeds=[7], sequences=sequences, dialect="alphafold3", version=2)))
            command.append(f"--job={job}")
        result = subprocess.run(command, capture_output=True, text=True)
        if error:
            self.assertNotEqual(result.returncode, 0)
            self.assertIn(error, result.stderr)
            return
        self.assertEqual(result.returncode, 0, result.stderr)
        blob = (out / "model.bin").read_bytes()
        entries = {}
        for line in (out / "model.idx").read_text().splitlines():
            kind, key, *values = line.split()
            if kind == "m":
                entries[key] = float(values[0])
            else:
                offset, count = map(int, values)
                entries[key] = struct.unpack_from("<" + ("f" if kind == "t" else "i") * count, blob, 4 * offset)
        return entries

    @staticmethod
    def rows(entries):
        tokens, count = int(entries["batch.tokens"]), int(entries["batch.sequences"])
        packed = entries["batch.msaPacked"]
        return [[(cell & 0xff, cell >> 8 & 0xff) for cell in packed[r * tokens:(r + 1) * tokens]] for r in range(count)]

    def test_every_chain_is_its_own_entity(self):
        chains = [dict(rna=dict(id=i, sequence="GGCACUUCGGUGCC", unpairedMsa="")) for i in "AB"]
        nucleo = self.export(chains)
        protenix = self.export(chains, family="protenix2")
        half = len(nucleo["batch.entityId"]) // 2
        self.assertEqual(len(set(protenix["batch.entityId"])), 1)
        self.assertEqual(len(set(nucleo["batch.entityId"])), 2)
        self.assertNotEqual(nucleo["batch.entityId"][0], nucleo["batch.entityId"][half])
        self.assertEqual(nucleo["batch.symId"], protenix["batch.symId"][:half] + protenix["batch.symId"][:half])
        self.assertEqual(nucleo["batch.asymId"], protenix["batch.asymId"])

    def test_an_rna_alignment_alone_is_read(self):
        chain = [dict(rna=dict(id="A", sequence=HAIRPIN, unpairedMsa=RNA_A3M))]
        nucleo = self.export(chain)
        rows = self.rows(nucleo)
        self.assertEqual(len(rows), 7)                              # the query's row, and six distinct rows
        self.assertEqual([code for code, _ in rows[0]], list(nucleo["batch.aatype"]))
        deletions = [(r, t, d) for r, row in enumerate(rows) for t, (_, d) in enumerate(row) if d]
        self.assertEqual(deletions, [(3, 25, 1)])                   # hom3's insertion, counted on the next column
        self.assertTrue(any(0 < p < 1 for p in nucleo["batch.profile"]))   # (covariation: not the query's one-hot)
        # (Protenix-2's own rows are built only when a protein chain has an alignment: here it keeps the generic ones)
        self.assertNotEqual(int(self.export(chain, family="protenix2")["batch.sequences"]), 7)

    def test_a_lone_proteins_paired_rows_follow_its_unpaired_ones(self):
        unpaired, paired = a3m(PROTEIN, "MKKVLIVAGSTGIGKAAARL"), a3m(PROTEIN, "MKRILLVAGSTGVGKAAAKL")
        job = lambda p: [dict(protein=dict(id="A", sequence=PROTEIN, unpairedMsa=unpaired, pairedMsa=p, templates=[])),
                         dict(rna=dict(id="B", sequence="GGCGUGGAAACACGCC", unpairedMsa=""))]
        row = lambda entries, r: [code for code, _ in self.rows(entries)[r]][:len(PROTEIN)]
        nucleo, protenix = self.export(job(paired)), self.export(job(paired), family="protenix2")
        self.assertEqual(int(nucleo["batch.sequences"]), 4)          # the query's two rows, a homolog of each block
        self.assertEqual(int(protenix["batch.sequences"]), 4)
        self.assertEqual(row(nucleo, 2), row(protenix, 3))          # the unpaired homolog: first here, last in Protenix
        self.assertEqual(row(nucleo, 3), row(protenix, 2))
        self.assertNotEqual(row(nucleo, 2), row(nucleo, 3))
        # a paired block that does not fit the query is refused (Nucleo drops it: paired_msa_misfit)
        self.export(job(a3m(PROTEIN, "MKRILLVAGSTGVGKAAAK")), error="aligned length 19")

    def test_an_unknown_nucleotide_is_represented_by_c1(self):
        chain = [dict(rna=dict(id="A", sequence="GGNCC", unpairedMsa=""))]
        nucleo, protenix = self.export(chain), self.export(chain, family="protenix2")
        dense = int(nucleo["batch.dense"])
        slot = nucleo["batch.tokenAtomsToPseudoBeta.indices"][2]
        self.assertEqual(nucleo["batch.tokenAtomsToPseudoBeta.mask"][2], 1.0)
        self.assertEqual(slot // dense, 2)
        name = "".join(chr(c + 32) for c in nucleo["batch.refAtomNameChars"][4 * slot:4 * slot + 4]).strip()
        self.assertEqual(name, "C1'")
        for token in (0, 1, 3, 4):                                  # the known bases: as Protenix's
            self.assertEqual(nucleo["batch.tokenAtomsToPseudoBeta.indices"][token],
                             protenix["batch.tokenAtomsToPseudoBeta.indices"][token])

    def test_no_protein_template_and_nothing_unasked(self):
        plain = self.export([dict(rna=dict(id="A", sequence=HAIRPIN, unpairedMsa=""))])
        self.assertEqual(plain["template.passes"], 0.0)             # (the AF3 template stack never runs)
        for key in ("batch.contactMap", "batch.contactMapMask", "batch.rnaTemplates"):
            self.assertNotIn(key, plain)                            # unconditioned: the trunk skips both modules
        self.export(flags=[f"--sequence={PROTEIN}", "--search-templates"], error="nucleo1 takes RNA templates alone")
        chain = dict(id="A", sequence=PROTEIN, unpairedMsa="", pairedMsa="",
                     templates=[dict(mmcif="data_T\n_atom_site.id 1", queryIndices=[], templateIndices=[])])
        self.export([dict(protein=chain)], error="nucleo1 takes RNA templates alone")


if __name__ == "__main__":
    unittest.main()
