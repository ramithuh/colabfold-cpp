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
        # DNA + RNA chains with 5'-terminal, internal, and 3'-terminal unknown N tokens
        mix = [dict(dna=dict(id="A", sequence="NACGNTACGTN")),
               dict(rna=dict(id="B", sequence="NACGNUACGUN", unpairedMsa=""))]
        nuc_mix = self.export(mix)
        af3_mix = self.export(mix, family="alphafold3")
        px_mix = self.export(mix, family="protenix2")
        d = int(nuc_mix["batch.dense"])
        for tok, expected_offset in [(0, 11), (4, 11), (10, 11), (11, 12), (15, 12), (21, 12)]:
            s = nuc_mix["batch.tokenAtomsToPseudoBeta.indices"][tok]
            self.assertEqual(s - tok * d, expected_offset)
            atom_name = "".join(chr(c + 32) for c in nuc_mix["batch.refAtomNameChars"][4 * s:4 * s + 4]).strip()
            self.assertEqual(atom_name, "C1'")
            for other in (af3_mix, px_mix):
                od = int(other["batch.dense"])
                oslot = other["batch.tokenAtomsToPseudoBeta.indices"][tok]
                self.assertEqual(oslot - tok * od, 0 if tok in (0, 11) else 1)

    def test_no_template_slot_and_a_template_is_refused(self):
        self.assertEqual(self.export([dict(rna=dict(id="A", sequence=HAIRPIN, unpairedMsa=""))])["template.passes"], 0.0)
        self.export(flags=[f"--sequence={PROTEIN}", "--template=missing.pdb:A"], error="nucleo1 takes no template")
        self.export(flags=[f"--sequence={PROTEIN}", "--search-templates"], error="nucleo1 takes no template")

    def export_raw_job(self, payload, family="nucleo1", subdir=None, cwd=None, error=None):
        self.serial += 1
        out = self.root / f"features{self.serial}"
        job_dir = self.root if subdir is None else self.root / subdir
        job_dir.mkdir(parents=True, exist_ok=True)
        job = job_dir / f"job{self.serial}.json"
        job.write_text(json.dumps(payload))
        command = [str(BINARY), "af3-featurise", str(out), "--no-weights", f"--family={family}", "--seed=7", f"--job={job}"]
        result = subprocess.run(command, capture_output=True, text=True, cwd=cwd)
        if error:
            self.assertNotEqual(result.returncode, 0)
            self.assertIn(error, result.stderr)
            return None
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

    def test_cli_a3m_carries_rna_monomer_and_dimer(self):
        rna_file = self.root / "rna.a3m"
        rna_file.write_text(RNA_A3M)
        job_mono = self.export([dict(rna=dict(id="A", sequence=HAIRPIN, unpairedMsa=RNA_A3M))])
        cli_mono = self.export(flags=[f"--sequence={HAIRPIN}", "--kinds=rna", f"--a3m={rna_file}"])
        self.assertEqual(self.rows(cli_mono), self.rows(job_mono))
        self.assertEqual(cli_mono["batch.profile"], job_mono["batch.profile"])
        self.assertEqual(cli_mono["batch.deletionMean"], job_mono["batch.deletionMean"])

        job_dimer = self.export([
            dict(rna=dict(id="A", sequence=HAIRPIN, unpairedMsa=RNA_A3M)),
            dict(rna=dict(id="B", sequence=HAIRPIN, unpairedMsa=RNA_A3M)),
        ])
        cli_dimer = self.export(flags=[f"--sequence={HAIRPIN}:{HAIRPIN}", "--kinds=rna,rna", f"--a3m={rna_file},{rna_file}"])
        self.assertEqual(self.rows(cli_dimer), self.rows(job_dimer))
        self.assertEqual(cli_dimer["batch.profile"], job_dimer["batch.profile"])

        # Mixed protein+RNA with per-chain --a3m preserves RNA U and matches --job.
        prot_a3m = a3m(PROTEIN, "MKKVLIVAGSTGIGKAAARL")
        prot_file = self.root / "prot.a3m"
        prot_file.write_text(prot_a3m)
        job_mix = self.export([
            dict(protein=dict(id="A", sequence=PROTEIN, unpairedMsa=prot_a3m, templates=[])),
            dict(rna=dict(id="B", sequence=HAIRPIN, unpairedMsa=RNA_A3M)),
        ])
        cli_mix = self.export(flags=[f"--sequence={PROTEIN}:{HAIRPIN}", "--kinds=protein,rna", f"--a3m={prot_file},{rna_file}"])
        self.assertEqual(self.rows(cli_mix), self.rows(job_mix))

    def test_alphafold3_job_msa_paths_and_refusals(self):
        # Strictly job-relative (and absolute) *Path resolution; no CWD fallback or ancestor walk.
        job_dir = self.root / "tutorial" / "ex1"
        (job_dir / "msas").mkdir(parents=True, exist_ok=True)
        (job_dir / "msas" / "msa_A.a3m").write_text(RNA_A3M)
        prot_a3m = a3m(PROTEIN, "MKKVLIVAGSTGIGKAAARL")
        (job_dir / "prot.a3m").write_text(prot_a3m)
        (self.root / "tutorial" / "parent_only.a3m").write_text(RNA_A3M)
        cwd_dir = self.root / "other_cwd"
        cwd_dir.mkdir(parents=True, exist_ok=True)
        (cwd_dir / "cwd_only.a3m").write_text(RNA_A3M)

        ref = self.export([
            dict(protein=dict(id="A", sequence=PROTEIN, unpairedMsa=prot_a3m, templates=[])),
            dict(rna=dict(id="B", sequence=HAIRPIN, unpairedMsa=RNA_A3M)),
        ])
        rel = self.export_raw_job(dict(
            name="rel_paths", dialect="alphafold3", version=2, modelSeeds=[7],
            sequences=[
                dict(protein=dict(id="A", sequence=PROTEIN, unpairedMsaPath="./prot.a3m", templates=[])),
                dict(rna=dict(id="B", sequence=HAIRPIN, unpairedMsaPath="msas/msa_A.a3m")),
            ],
        ), subdir="tutorial/ex1", cwd=cwd_dir)
        self.assertEqual(self.rows(rel), self.rows(ref))
        self.assertEqual(rel["batch.profile"], ref["batch.profile"])

        abs_job = self.export_raw_job(dict(
            name="abs_paths", dialect="alphafold3", version=2, modelSeeds=[7],
            sequences=[
                dict(protein=dict(id="A", sequence=PROTEIN, unpairedMsaPath=str(job_dir / "prot.a3m"), templates=[])),
                dict(rna=dict(id="B", sequence=HAIRPIN, unpairedMsaPath=str(job_dir / "msas" / "msa_A.a3m"))),
            ],
        ), subdir="tutorial/ex1", cwd=cwd_dir)
        self.assertEqual(self.rows(abs_job), self.rows(ref))

        # Both inline and path on the same chain is refused.
        self.export_raw_job(dict(
            name="both", dialect="alphafold3", version=2, modelSeeds=[7],
            sequences=[dict(rna=dict(id="A", sequence=HAIRPIN, unpairedMsa=RNA_A3M, unpairedMsaPath="msas/msa_A.a3m"))],
        ), subdir="tutorial/ex1", error="not both")

        # File existing only in CWD (when cwd != job_dir) is refused.
        self.export_raw_job(dict(
            name="cwd_only", dialect="alphafold3", version=2, modelSeeds=[7],
            sequences=[dict(rna=dict(id="A", sequence=HAIRPIN, unpairedMsaPath="cwd_only.a3m"))],
        ), subdir="tutorial/ex1", cwd=cwd_dir, error="not found beside")

        # File existing only in a parent directory of job_dir is refused (no ancestor walk).
        self.export_raw_job(dict(
            name="parent_only", dialect="alphafold3", version=2, modelSeeds=[7],
            sequences=[dict(rna=dict(id="A", sequence=HAIRPIN, unpairedMsaPath="parent_only.a3m"))],
        ), subdir="tutorial/ex1", cwd=cwd_dir, error="not found beside")

    def test_schema_refuses_alphafoldserver_msa_and_rna_paired_msa(self):
        for family in ("alphafold3", "nucleo1"):
            for field in ("unpairedMsa", "unpairedMsaPath", "pairedMsa", "pairedMsaPath"):
                self.export_raw_job([dict(
                    name="srv_prot",
                    sequences=[dict(proteinChain={"sequence": PROTEIN, "count": 1, field: ""})],
                )], family=family, error="is not a field of this entry")
                self.export_raw_job([dict(
                    name="srv_rna",
                    sequences=[dict(rnaSequence={"sequence": HAIRPIN, "count": 1, field: ""})],
                )], family=family, error="is not a field of this entry")
            for field in ("pairedMsa", "pairedMsaPath"):
                self.export([dict(rna={"id": "A", "sequence": HAIRPIN, field: ""})],
                            family=family, error="is not a field of this entry")

    def test_stockholm_dot_in_a3m_is_accepted(self):
        dot_a3m = f">query\n{HAIRPIN}\n>hom_dot\nGGCG.UACUGCCGUGGAAACACGGCAGUACGCC\n"
        entries = self.export([dict(rna=dict(id="A", sequence=HAIRPIN, unpairedMsa=dot_a3m))])
        rows = self.rows(entries)
        self.assertEqual(len(rows), 3)      # duplicated query row + query + hom_dot
        self.assertEqual(rows[2][4][1], 1)  # '.' counted as insertion before col 4 (matches upstream Nucleo)
        dot_file = self.root / "dot.a3m"
        dot_file.write_text(dot_a3m)
        cli = self.export(flags=[f"--sequence={HAIRPIN}", "--kinds=rna", f"--a3m={dot_file}"])
        self.assertEqual(self.rows(cli), rows)

        # Non-Nucleo (alphafold3) accepts '.' without throwing or incrementing deletion counts (unlike lowercase 'a').
        prot_dot = f">query\n{PROTEIN}\n>h_dot\nMKKV.LLVAGSTGIGKAAAKL\n>h_ins\nMKKVa.LLVAGSTGIGKAAAKL\n"
        af3 = self.export([dict(protein=dict(id="A", sequence=PROTEIN, unpairedMsa=prot_dot, templates=[]))],
                          family="alphafold3")
        af3_rows = self.rows(af3)
        self.assertEqual(len(af3_rows), 4)  # query + unpaired(query, h_dot, h_ins)
        self.assertEqual([d for _, d in af3_rows[2]], [0] * len(PROTEIN))
        self.assertEqual(af3_rows[3][4][1], 1)
        self.assertEqual(sum(d for _, d in af3_rows[3]), 1)

    def test_misfit_paired_block_dropped_for_nucleo_only(self):
        other = "ACDEFGHIKLMNPQRSTVWY"
        unpaired = a3m(PROTEIN, "MKKVLIVAGSTGIGKAAARL")
        misfit = f">q\n{other}\n>x\nACDEFGHIKLMNPQRSTVWA\n"
        chains = lambda p: [
            dict(protein=dict(id="A", sequence=PROTEIN, unpairedMsa=unpaired, pairedMsa=p, templates=[])),
            dict(rna=dict(id="B", sequence=HAIRPIN, unpairedMsa=RNA_A3M)),
        ]
        nucleo_misfit = self.export(chains(misfit))
        nucleo_clean = self.export(chains(""))
        self.assertEqual(self.rows(nucleo_misfit), self.rows(nucleo_clean))
        self.assertEqual(int(nucleo_misfit["batch.sequences"]), 7)
        # Misfit paired-only (empty unpaired) drops the misfit block; single protein keeps Nucleo's 2 query rows.
        misfit_only = self.export([
            dict(protein=dict(id="A", sequence=PROTEIN, unpairedMsa="", pairedMsa=misfit, templates=[])),
        ])
        self.assertEqual(int(misfit_only["batch.sequences"]), 2)
        self.assertEqual(self.rows(misfit_only)[0], self.rows(misfit_only)[1])
        # Protenix2 still refuses a misfit paired query.
        self.export(chains(misfit), family="protenix2", error="MSA query is not its sequence")
        # Helico still refuses an empty RNA --paired-a3m (alignment.present stays true for non-Nucleo models).
        empty_file = self.root / "empty.a3m"
        empty_file.write_text("")
        self.export(flags=[f"--sequence={HAIRPIN}", "--kinds=rna", f"--paired-a3m={empty_file}"],
                    family="helico", error="reads no alignment")

    def test_help_omits_msa_draw_prefix(self):
        standalone = Path(__file__).with_name("standalone.cpp").read_text()
        self.assertIn("--msa-draw=slot|pass ", standalone)
        self.assertNotIn("--msa-draw=slot|pass|prefix", standalone)

    def test_species_paired_dedup_and_unequal_depth_intersection(self):
        prot_b = "ACDEFGHIKLMNPQRSTVWY"
        up_a = f">q\n{PROTEIN}\n>u1\nMKKVLIVAGSTGIGKAAARL\n"
        up_b = f">q\n{prot_b}\n>b1\nACDEFGHIKLMNPQRSTVWA\n"
        up_r = f">q\n{HAIRPIN}\n>r1\nAGCGUACUGCCGUGGAAACACGGCAGUACGCU\n"
        # F7b: duplicate HUMAN row in paired MSA deduplicated before pairing -> 4 rows total.
        dup_a = (f">q\n{PROTEIN}\n>sp|P12345|A_HUMAN\nAKKVLLVAGSTGIGKAAAKL\n"
                 f">sp|P12346|A_HUMAN\nAKKVLLVAGSTGIGKAAAKL\n>sp|P12347|A_MOUSE\nWKKVLLVAGSTGIGKAAAKL\n")
        dup_b = (f">q\n{prot_b}\n>sp|Q12345|B_HUMAN\nACDEFGHIKLMNPQRSTVWF\n"
                 f">sp|Q12346|B_HUMAN\nACDEFGHIKLMNPQRSTVWF\n>sp|Q12347|B_MOUSE\nACDEFGHIKLMNPQRSTVWG\n")
        res_dup = self.export([
            dict(protein=dict(id="A", sequence=PROTEIN, unpairedMsa=up_a, pairedMsa=dup_a, templates=[])),
            dict(protein=dict(id="B", sequence=prot_b, unpairedMsa=up_b, pairedMsa=dup_b, templates=[])),
            dict(rna=dict(id="C", sequence=HAIRPIN, unpairedMsa=up_r)),
        ])
        self.assertEqual(int(res_dup["batch.sequences"]), 4)

        # F7a: unequal depths (4 vs 3) with MOUSE only on A, HUMAN/ECOLI swapped -> 4 rows (query, HUMAN, ECOLI, unpaired).
        uneq_a = (f">q\n{PROTEIN}\n>sp|P12345|A_HUMAN\nAKKVLLVAGSTGIGKAAAKL\n"
                  f">sp|P12346|A_MOUSE\nWKKVLLVAGSTGIGKAAAKL\n>sp|P12347|A_ECOLI\nFKKVLLVAGSTGIGKAAAKL\n")
        uneq_b = (f">q\n{prot_b}\n>sp|Q12345|B_ECOLI\nACDEFGHIKLMNPQRSTVWF\n"
                  f">sp|Q12346|B_HUMAN\nACDEFGHIKLMNPQRSTVWG\n")
        res_uneq = self.export([
            dict(protein=dict(id="A", sequence=PROTEIN, unpairedMsa=up_a, pairedMsa=uneq_a, templates=[])),
            dict(protein=dict(id="B", sequence=prot_b, unpairedMsa=up_b, pairedMsa=uneq_b, templates=[])),
            dict(rna=dict(id="C", sequence=HAIRPIN, unpairedMsa=up_r)),
        ])
        rows = self.rows(res_uneq)
        self.assertEqual(len(rows), 4)
        # Row 1 = HUMAN (A starts with A=0, B ends with G=7); Row 2 = ECOLI (A starts with F=13, B ends with F=13).
        self.assertEqual((rows[1][0][0], rows[1][39][0]), (0, 7))
        self.assertEqual((rows[2][0][0], rows[2][39][0]), (13, 13))
        # Protenix2 still refuses unequal paired depths.
        self.export([
            dict(protein=dict(id="A", sequence=PROTEIN, unpairedMsa=up_a, pairedMsa=uneq_a, templates=[])),
            dict(protein=dict(id="B", sequence=prot_b, unpairedMsa=up_b, pairedMsa=uneq_b, templates=[])),
            dict(rna=dict(id="C", sequence=HAIRPIN, unpairedMsa=up_r)),
        ], family="protenix2", error="4 and 3 rows deep")

    def test_single_sequence_and_query_only_msa_rows(self):
        # Genuine Nucleo runs FeatureAssemblyLine whenever use_msa=True:
        # <= 1 distinct protein chain -> 2 identical query rows (row 0 from paired, row 1 from unpaired);
        # >= 2 distinct protein chains -> need_pairing deduplicates unpaired query against paired query -> 1 row.
        prot_b = "ACDEFGHIKLMNPQRSTVWY"
        dna = "ACGTTGCATGCATGCA"
        query_only_rna = f">query\n{HAIRPIN}\n"
        q_file = self.root / "query_only.a3m"
        q_file.write_text(query_only_rna)

        # 1. Single RNA: no MSA field, empty unpairedMsa, CLI without --a3m, and query-only .a3m (JSON + CLI).
        rna_no_field = self.export([dict(rna=dict(id="A", sequence=HAIRPIN))])
        rna_empty = self.export([dict(rna=dict(id="A", sequence=HAIRPIN, unpairedMsa=""))])
        rna_cli_no_msa = self.export(flags=[f"--sequence={HAIRPIN}", "--kinds=rna"])
        rna_q_json = self.export([dict(rna=dict(id="A", sequence=HAIRPIN, unpairedMsa=query_only_rna))])
        rna_q_cli = self.export(flags=[f"--sequence={HAIRPIN}", "--kinds=rna", f"--a3m={q_file}"])
        for entries in (rna_no_field, rna_empty, rna_cli_no_msa, rna_q_json, rna_q_cli):
            rows = self.rows(entries)
            self.assertEqual(len(rows), 2)
            self.assertEqual(rows[0], rows[1])
            self.assertEqual([c for c, _ in rows[0]], list(entries["batch.aatype"]))
            self.assertEqual([d for _, d in rows[0]], [0] * len(HAIRPIN))
            self.assertEqual(list(entries["batch.deletionMean"]), [0.0] * len(HAIRPIN))
            self.assertEqual(entries["batch.profile"], rna_no_field["batch.profile"])

        # 1b. Query-only .a3m with lowercase insertions: row 0 del=0, row 1 del>0, deletionMean preserves raw count.
        ins_rna = self.export([dict(rna=dict(id="A", sequence=HAIRPIN, unpairedMsa=f">q\nggg{HAIRPIN[:3]}aa{HAIRPIN[3:]}\n"))])
        ins_rows = self.rows(ins_rna)
        self.assertEqual(len(ins_rows), 2)
        self.assertEqual([d for _, d in ins_rows[0]], [0] * len(HAIRPIN))
        self.assertEqual(ins_rows[1][0][1], 3)
        self.assertEqual(ins_rows[1][3][1], 2)
        self.assertAlmostEqual(ins_rna["batch.deletionMean"][0], 3.0, places=5)
        self.assertAlmostEqual(ins_rna["batch.deletionMean"][3], 2.0, places=5)

        # 2. Single DNA and single protein (including trailing colon) with no MSA -> 2 identical query rows.
        for entries in (
            self.export([dict(dna=dict(id="A", sequence=dna))]),
            self.export([dict(protein=dict(id="A", sequence=PROTEIN, templates=[]))]),
            self.export(flags=[f"--sequence={PROTEIN}"]),
            self.export(flags=[f"--sequence={PROTEIN}:"]),
        ):
            rows = self.rows(entries)
            self.assertEqual(len(rows), 2)
            self.assertEqual(rows[0], rows[1])

        # 3. RNA + ligands and Protein + RNA + ligand with no MSA -> 2 rows, ligand columns = 20 (UNK) on BOTH rows.
        rna_lig = self.export([
            dict(rna=dict(id="A", sequence=HAIRPIN)),
            dict(ligand=dict(id="B", ccdCodes=["ATP"])),
            dict(ligand=dict(id="C", ccdCodes=["MG"])),
        ])
        rows_rl = self.rows(rna_lig)
        self.assertEqual(len(rows_rl), 2)
        self.assertEqual(rows_rl[0], rows_rl[1])
        self.assertTrue(all(code == 20 for code, _ in rows_rl[0][len(HAIRPIN):]))
        self.assertTrue(all(code == 20 for code, _ in rows_rl[1][len(HAIRPIN):]))

        prot_rna_lig = self.export([
            dict(protein=dict(id="A", sequence=PROTEIN, templates=[])),
            dict(rna=dict(id="B", sequence=HAIRPIN)),
            dict(ligand=dict(id="C", ccdCodes=["MG"])),
        ])
        rows_prl = self.rows(prot_rna_lig)
        self.assertEqual(len(rows_prl), 2)
        self.assertEqual(rows_prl[0], rows_prl[1])
        self.assertEqual(rows_prl[0][-1][0], 20)
        self.assertEqual(rows_prl[1][-1][0], 20)

        # 4. Homomers (2 identical RNA or 2 identical proteins, no MSA) -> need_pairing=False -> 2 rows.
        for hom in (
            [dict(rna=dict(id="A", sequence=HAIRPIN)), dict(rna=dict(id="B", sequence=HAIRPIN))],
            [dict(protein=dict(id="A", sequence=PROTEIN, templates=[])),
             dict(protein=dict(id="B", sequence=PROTEIN, templates=[]))],
        ):
            rows_h = self.rows(self.export(hom))
            self.assertEqual(len(rows_h), 2)
            self.assertEqual(rows_h[0], rows_h[1])

        # 5. Heteromer with >= 2 distinct proteins (with or without RNA), no MSA or query-only -> need_pairing=True -> 1 row!
        for het in (
            [dict(protein=dict(id="A", sequence=PROTEIN, templates=[])),
             dict(protein=dict(id="B", sequence=prot_b, templates=[]))],
            [dict(protein=dict(id="A", sequence=PROTEIN, templates=[])),
             dict(protein=dict(id="B", sequence=prot_b, templates=[])),
             dict(rna=dict(id="C", sequence=HAIRPIN))],
            [dict(protein=dict(id="A", sequence=PROTEIN, unpairedMsa=f">q\n{PROTEIN}\n", templates=[])),
             dict(protein=dict(id="B", sequence=prot_b, unpairedMsa=f">q\n{prot_b}\n", templates=[])),
             dict(rna=dict(id="C", sequence=HAIRPIN, unpairedMsa=query_only_rna))],
        ):
            het_res = self.export(het)
            self.assertEqual(int(het_res["batch.sequences"]), 1)
            self.assertEqual([c for c, _ in self.rows(het_res)[0]], list(het_res["batch.aatype"]))

        # 6. Mixed chains: real MSA on chain A + no-MSA RNA on chain B -> RNA backfilled with query on rows >= 2.
        prot_msa = a3m(PROTEIN, "MKKVLIVAGSTGIGKAAARL", "MKRILLVAGSTGVGKAAAKL")
        mix_pr = self.export([
            dict(protein=dict(id="A", sequence=PROTEIN, unpairedMsa=prot_msa, templates=[])),
            dict(rna=dict(id="B", sequence=HAIRPIN)),
        ])
        rows_mpr = self.rows(mix_pr)
        self.assertEqual(len(rows_mpr), 4)  # paired query + 3 unpaired rows
        rna_q = [c for c, _ in rows_mpr[0][len(PROTEIN):]]
        for r in range(4):
            self.assertEqual([c for c, _ in rows_mpr[r][len(PROTEIN):]], rna_q)

        # 7. Short RNA (len <= 4) with 2-seq .a3m skips alignment -> 2 identical query rows.
        short_res = self.export([dict(rna=dict(id="A", sequence="GGCC", unpairedMsa=">q\nGGCC\n>h1\nAACC\n"))])
        short_rows = self.rows(short_res)
        self.assertEqual(len(short_rows), 2)
        self.assertEqual(short_rows[0], short_rows[1])

        # 7b. Ligand-only (--annotated-topology, C == 0) does not crash and keeps 1 row.
        lig_only = self.export([dict(ligand=dict(id="L", smiles="OCC(O)CO"))], flags=["--annotated-topology"])
        self.assertEqual(int(lig_only["batch.sequences"]), 1)

        # 8. Non-Nucleo families keep exact existing single-seq row counts (zero regression).
        for fam in ("protenix2", "mol1", "opendde"):
            px_no_msa = self.export([dict(rna=dict(id="A", sequence=HAIRPIN))], family=fam)
            px_q_only = self.export([dict(rna=dict(id="A", sequence=HAIRPIN, unpairedMsa=query_only_rna))], family=fam)
            self.assertEqual(int(px_no_msa["batch.sequences"]), 1, fam)
            self.assertEqual(int(px_q_only["batch.sequences"]), 1, fam)
        af3_no_msa = self.export([dict(rna=dict(id="A", sequence=HAIRPIN))], family="alphafold3")
        self.assertEqual(int(af3_no_msa["batch.sequences"]), 2)


if __name__ == "__main__":
    unittest.main()
