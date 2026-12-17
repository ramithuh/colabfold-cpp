"""Real CPU feature checks for the nucleo1 dialect (Nucleo, nucleo_post_casp); no weights/GPU."""
import http.server
import json
from pathlib import Path
import struct
import subprocess
import tempfile
import threading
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

    def test_no_protein_template_and_nothing_unasked(self):
        plain = self.export([dict(rna=dict(id="A", sequence=HAIRPIN, unpairedMsa=""))])
        self.assertEqual(plain["template.passes"], 0.0)             # (the AF3 template stack never runs)
        for key in ("batch.contactMap", "batch.contactMapMask", "batch.rnaTemplates"):
            self.assertNotIn(key, plain)                            # unconditioned: the trunk skips both modules
        self.export(flags=[f"--sequence={PROTEIN}", "--template-search-chains=0"], error="nucleo1 takes RNA templates alone")

        hits = []

        class StubHandler(http.server.BaseHTTPRequestHandler):
            def _reject(self):
                hits.append((self.command, self.path))
                self.send_response(400)
                self.end_headers()
                self.wfile.write(b"stub-400")

            do_GET = _reject
            do_POST = _reject

            def log_message(self, *args):
                pass

        server = http.server.HTTPServer(("127.0.0.1", 0), StubHandler)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        self.addCleanup(lambda: (server.shutdown(), server.server_close(), thread.join(timeout=5)))
        msa_server = f"--msa-server=http://127.0.0.1:{server.server_address[1]}"

        # Every protein/searched template route AND invalid --template must refuse BEFORE curl touches --msa-server (0 HTTP hits).
        self.export(flags=[f"--sequence={PROTEIN}", "--search-templates", msa_server],
                    error="nucleo1 takes RNA templates alone")
        self.export(flags=[f"--sequence={PROTEIN}", "--search", "--template-search-chains=0", msa_server],
                    error="nucleo1 takes RNA templates alone")
        self.export(flags=[f"--sequence={PROTEIN}", "--search", "--template=missing.pdb:A", msa_server],
                    error="cannot read missing.pdb")
        prot_only_pdb = self.root / "prot_only.pdb"
        prot_only_pdb.write_text("ATOM      1  CA  ALA A   1       0.000   0.000   0.000  1.00  0.00           C\nEND\n")
        self.export(flags=[f"--sequence={PROTEIN}:{HAIRPIN}", "--kinds=protein,rna", "--search",
                           f"--template={prot_only_pdb}", msa_server],
                    error="no RNA chains with C1' atoms found in template")
        rna_pdb = self.root / "rna_ok.pdb"
        rna_pdb.write_text("ATOM      1  C1'   G A   1       0.000   0.000   0.000  1.00  0.00           C\nEND\n")
        self.export(flags=[f"--sequence={PROTEIN}", "--search", f"--template={rna_pdb}", msa_server],
                    error="query has no RNA chains")
        self.export([dict(protein=dict(id="A", sequence=PROTEIN,
                                       templates=[dict(mmcif="data_t\n#", queryIndices=[], templateIndices=[])]))],
                    flags=["--search", msa_server], error="nucleo1 takes RNA templates alone")
        self.export_raw_job([dict(name="srv_tpl", sequences=[
            dict(proteinChain=dict(sequence=PROTEIN, count=1, useStructureTemplate=True)),
        ])], flags=["--search", msa_server], error="nucleo1 takes RNA templates alone")
        self.assertEqual(hits, [], f"template refusal must happen before MMseqs2 search, saw {hits}")

        # AlphaFold Server job with useStructureTemplate: false (no search) succeeds.
        srv_ok = self.export_raw_job([dict(name="srv_no_tpl", sequences=[
            dict(proteinChain=dict(sequence=PROTEIN, count=1, useStructureTemplate=False)),
        ])])
        self.assertEqual(srv_ok["template.passes"], 0.0)

        # --searched alone carries MSA only (allowed); combined with --search-templates refuses before reading disk.
        searched_dir = self.root / "searched_dir"
        searched_dir.mkdir()
        (searched_dir / "search.a3m").write_text(a3m(PROTEIN, "MKKVLIVAGSTGIGKAAARL"))
        searched_ok = self.export(flags=[f"--sequence={PROTEIN}", f"--searched={searched_dir}"])
        self.assertEqual(searched_ok["template.passes"], 0.0)
        self.assertEqual(int(searched_ok["batch.sequences"]), 3)
        self.export(flags=[f"--sequence={PROTEIN}", f"--searched={searched_dir}", "--search-templates"],
                    error="nucleo1 takes RNA templates alone")
        self.assertEqual(hits, [])

        # Non-vacuous check: plain --search (no templates) DOES reach the local stub server.
        self.export(flags=[f"--sequence={PROTEIN}", "--search", msa_server], error="HTTP 400")
        self.assertGreaterEqual(len(hits), 1)

    def export_raw_job(self, payload, family="nucleo1", subdir=None, cwd=None, flags=(), error=None):
        self.serial += 1
        out = self.root / f"features{self.serial}"
        job_dir = self.root if subdir is None else self.root / subdir
        job_dir.mkdir(parents=True, exist_ok=True)
        job = job_dir / f"job{self.serial}.json"
        job.write_text(json.dumps(payload))
        command = [str(BINARY), "af3-featurise", str(out), "--no-weights", f"--family={family}", "--seed=7", f"--job={job}", *flags]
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
        for fam in ("protenix2", "mol1"):
            px_no_msa = self.export([dict(rna=dict(id="A", sequence=HAIRPIN))], family=fam)
            px_q_only = self.export([dict(rna=dict(id="A", sequence=HAIRPIN, unpairedMsa=query_only_rna))], family=fam)
            self.assertEqual(int(px_no_msa["batch.sequences"]), 2, fam)
            self.assertEqual(int(px_q_only["batch.sequences"]), 2, fam)
        for fam in ("opendde", "opendde_v2"):
            od_no_msa = self.export([dict(rna=dict(id="A", sequence=HAIRPIN))], family=fam)
            od_q_only = self.export([dict(rna=dict(id="A", sequence=HAIRPIN, unpairedMsa=query_only_rna))], family=fam)
            self.assertEqual(int(od_no_msa["batch.sequences"]), 1, fam)
            self.assertEqual(int(od_q_only["batch.sequences"]), 1, fam)
        af3_no_msa = self.export([dict(rna=dict(id="A", sequence=HAIRPIN))], family="alphafold3")
        self.assertEqual(int(af3_no_msa["batch.sequences"]), 2)

    def test_empty_a3m_on_mixed_complex_and_helico_refusal(self):
        # NB-01: empty --a3m / --paired-a3m on mixed protein+RNA must not crash in coversAllChains,
        # must succeed on alphafold3/protenix2/nucleo1, and must preserve helico's msaFree refusal.
        empty = self.root / "empty.a3m"
        empty.write_text("")
        ws = self.root / "ws.a3m"
        ws.write_text("  \n\t\n")
        for f in (empty, ws):
            for flag in ("--a3m", "--paired-a3m"):
                base = [f"--sequence={PROTEIN}:{HAIRPIN}", "--kinds=protein,rna", f"{flag}={f}"]
                for fam in ("alphafold3", "protenix2"):
                    res = self.export(flags=base, family=fam)
                    self.assertGreaterEqual(int(res["batch.sequences"]), 1)
                self.export(flags=base, family="helico", error="reads no alignment")
                nuc = self.export(flags=base, family="nucleo1")
                self.assertEqual(int(nuc["batch.sequences"]), 2)
                self.assertEqual(self.rows(nuc)[0], self.rows(nuc)[1])
        # Multi-file CLI alignments on helico also preserve the msaFree refusal.
        f_u1 = self.root / "h_u1.a3m"; f_u1.write_text(a3m(PROTEIN, "MKKVLIVAGSTGIGKAAARL"))
        f_rna = self.root / "h_rna.a3m"; f_rna.write_text(RNA_A3M)
        f_p1 = self.root / "h_p1.a3m"; f_p1.write_text(a3m(PROTEIN, "MKRILLVAGSTGVGKAAAKL"))
        for flags in (
            [f"--sequence={PROTEIN}:{HAIRPIN}", "--kinds=protein,rna", f"--a3m={f_u1},{f_rna}"],
            [f"--sequence={HAIRPIN}:{HAIRPIN}", "--kinds=rna,rna", f"--a3m={f_rna},{f_rna}"],
            [f"--sequence={HAIRPIN}:{PROTEIN}", "--kinds=rna,protein", f"--a3m={f_rna},{f_u1}", f"--paired-a3m={empty},{f_p1}"],
        ):
            self.export(flags=flags, family="helico", error="reads no alignment")

    def test_cli_paired_misfit_drop_and_empty_rna_paired(self):
        # NB-02: CLI --paired-a3m misfit drop matches --job across single-file, merged multi-chain,
        # all-protein multi-chain (!coversAllChains), and empty RNA paired file.
        prot_b = "ACDEFGHIKLMNPQRSTVWY"
        u1 = a3m(PROTEIN, "MKKVLIVAGSTGIGKAAARL")
        u2 = a3m(prot_b, "ACDEFGHIKLMNPQRSTVWA")
        p1 = a3m(PROTEIN, "MKRILLVAGSTGVGKAAAKL")
        p2 = a3m(prot_b, "ACDEFGHIKLMNPQRSTVWG")
        misfit_short = ">q\nACDEFG\n>h\nACDEFH\n"
        misfit_same = f">q\n{prot_b}\n>h\nACDEFGHIKLMNPQRSTVWA\n"
        f_u1 = self.root / "u1.a3m"; f_u1.write_text(u1)
        f_u2 = self.root / "u2.a3m"; f_u2.write_text(u2)
        f_rna = self.root / "rna.a3m"; f_rna.write_text(RNA_A3M)
        f_p1 = self.root / "p1.a3m"; f_p1.write_text(p1)
        f_p2 = self.root / "p2.a3m"; f_p2.write_text(p2)
        f_misfit_short = self.root / "misfit_short.a3m"; f_misfit_short.write_text(misfit_short)
        f_misfit_same = self.root / "misfit_same.a3m"; f_misfit_same.write_text(misfit_same)
        f_empty = self.root / "empty.a3m"; f_empty.write_text("")

        # 1. Single-file single-chain misfit (with --a3m and paired-only)
        job_s1 = self.export([dict(protein=dict(id="A", sequence=PROTEIN, unpairedMsa=u1, pairedMsa="", templates=[]))])
        cli_s1 = self.export(flags=[f"--sequence={PROTEIN}", f"--a3m={f_u1}", f"--paired-a3m={f_misfit_short}"])
        self.assertEqual(self.rows(cli_s1), self.rows(job_s1))
        cli_s1_only = self.export(flags=[f"--sequence={PROTEIN}", f"--paired-a3m={f_misfit_same}"])
        self.assertEqual(int(cli_s1_only["batch.sequences"]), 2)
        self.assertEqual(self.rows(cli_s1_only)[0], self.rows(cli_s1_only)[1])

        # 2. Single-file merged multi-chain: valid kept, misfit dropped!
        merged_pp = f">query\n{PROTEIN}{prot_b}\n>1:h1 2:h1\nMKRILLVAGSTGVGKAAAKLACDEFGHIKLMNPQRSTVWG\n"
        f_merged_pp = self.root / "merged_pp.a3m"; f_merged_pp.write_text(merged_pp)
        job_pp_valid = self.export([
            dict(protein=dict(id="A", sequence=PROTEIN, unpairedMsa=u1, pairedMsa=p1, templates=[])),
            dict(protein=dict(id="B", sequence=prot_b, unpairedMsa=u2, pairedMsa=p2, templates=[])),
        ])
        cli_pp_valid = self.export(flags=[f"--sequence={PROTEIN}:{prot_b}", f"--a3m={f_u1},{f_u2}", f"--paired-a3m={f_merged_pp}"])
        self.assertEqual(self.rows(cli_pp_valid), self.rows(job_pp_valid))
        self.assertEqual(int(cli_pp_valid["batch.sequences"]), 3)  # query + 1 paired + 1 unpaired

        job_pp_clean = self.export([
            dict(protein=dict(id="A", sequence=PROTEIN, unpairedMsa=u1, pairedMsa="", templates=[])),
            dict(protein=dict(id="B", sequence=prot_b, unpairedMsa=u2, pairedMsa="", templates=[])),
        ])
        cli_pp_misfit = self.export(flags=[f"--sequence={PROTEIN}:{prot_b}", f"--a3m={f_u1},{f_u2}", f"--paired-a3m={f_misfit_short}"])
        self.assertEqual(self.rows(cli_pp_misfit), self.rows(job_pp_clean))
        self.assertEqual(int(cli_pp_misfit["batch.sequences"]), 2)

        # Saved <out>.a3m with >query_unpaired on multi-protein complex keeps valid paired block.
        saved_search = f"{merged_pp}>query_unpaired\n{PROTEIN}{prot_b}\n>u1\nMKKVLIVAGSTGIGKAAARL{'-' * len(prot_b)}\n>u2\n{'-' * len(PROTEIN)}ACDEFGHIKLMNPQRSTVWA\n"
        f_saved = self.root / "saved.a3m"; f_saved.write_text(saved_search)
        cli_saved = self.export(flags=[f"--sequence={PROTEIN}:{prot_b}", f"--a3m={f_saved}"])
        self.assertEqual(self.rows(cli_saved), self.rows(job_pp_valid))

        # Valid single-file merged PROT:RNA paired A3M kept; misfit dropped.
        merged_pr = f">query\n{PROTEIN}{HAIRPIN}\n>1:h1 2:-\nMKRILLVAGSTGVGKAAAKL{'-' * len(HAIRPIN)}\n"
        f_merged_pr = self.root / "merged_pr.a3m"; f_merged_pr.write_text(merged_pr)
        job_pr_valid = self.export([
            dict(protein=dict(id="A", sequence=PROTEIN, unpairedMsa=u1, pairedMsa=p1, templates=[])),
            dict(rna=dict(id="B", sequence=HAIRPIN, unpairedMsa=RNA_A3M)),
        ])
        cli_pr_valid = self.export(flags=[f"--sequence={PROTEIN}:{HAIRPIN}", "--kinds=protein,rna",
                                          f"--a3m={f_u1},{f_rna}", f"--paired-a3m={f_merged_pr}"])
        self.assertEqual(self.rows(cli_pr_valid), self.rows(job_pr_valid))
        # boltz2 / intellifold2 / rosettafold3 also keep merged all-chain --paired-a3m when --a3m is per-chain.
        for fam in ("boltz2", "intellifold2", "rosettafold3", "protenix2"):
            job_fam = self.export([
                dict(protein=dict(id="A", sequence=PROTEIN, unpairedMsa=u1, pairedMsa=p1, templates=[])),
                dict(rna=dict(id="B", sequence=HAIRPIN, unpairedMsa=RNA_A3M)),
            ], family=fam)
            cli_fam = self.export(flags=[f"--sequence={PROTEIN}:{HAIRPIN}", "--kinds=protein,rna",
                                         f"--a3m={f_u1},{f_rna}", f"--paired-a3m={f_merged_pr}"], family=fam)
            self.assertEqual(self.rows(cli_fam), self.rows(job_fam), fam)
        # Valid single-file protein-merged paired A3M on P:P:RNA with per-chain --a3m is kept on nucleo1.
        job_ppr_valid = self.export([
            dict(protein=dict(id="A", sequence=PROTEIN, unpairedMsa=u1, pairedMsa=p1, templates=[])),
            dict(protein=dict(id="B", sequence=prot_b, unpairedMsa=u2, pairedMsa=p2, templates=[])),
            dict(rna=dict(id="C", sequence=HAIRPIN, unpairedMsa=RNA_A3M)),
        ])
        cli_ppr_valid = self.export(flags=[f"--sequence={PROTEIN}:{prot_b}:{HAIRPIN}", "--kinds=protein,protein,rna",
                                           f"--a3m={f_u1},{f_u2},{f_rna}", f"--paired-a3m={f_merged_pp}"])
        self.assertEqual(self.rows(cli_ppr_valid), self.rows(job_ppr_valid))
        job_pr_clean = self.export([
            dict(protein=dict(id="A", sequence=PROTEIN, unpairedMsa=u1, pairedMsa="", templates=[])),
            dict(rna=dict(id="B", sequence=HAIRPIN, unpairedMsa=RNA_A3M)),
        ])
        cli_pr_misfit = self.export(flags=[f"--sequence={PROTEIN}:{HAIRPIN}", "--kinds=protein,rna",
                                           f"--a3m={f_u1},{f_rna}", f"--paired-a3m={f_misfit_short}"])
        self.assertEqual(self.rows(cli_pr_misfit), self.rows(job_pr_clean))

        # 3. All-protein multi-chain (!coversAllChains): misfit on chain 1 dropped, chain 2 kept.
        job_allp_misfit = self.export([
            dict(protein=dict(id="A", sequence=PROTEIN, unpairedMsa=u1, pairedMsa=misfit_same, templates=[])),
            dict(protein=dict(id="B", sequence=prot_b, unpairedMsa=u2, pairedMsa=p2, templates=[])),
        ])
        cli_allp_misfit = self.export(flags=[f"--sequence={PROTEIN}:{prot_b}", f"--a3m={f_u1},{f_u2}",
                                             f"--paired-a3m={f_misfit_same},{f_p2}"])
        self.assertEqual(self.rows(cli_allp_misfit), self.rows(job_allp_misfit))
        # Non-Nucleo still refuses misfit on all-protein multi-chain CLI.
        self.export(flags=[f"--sequence={PROTEIN}:{prot_b}", f"--a3m={f_u1},{f_u2}",
                           f"--paired-a3m={f_misfit_same},{f_p2}"],
                    family="protenix2", error="MSA query is not its sequence")

        # 4. Empty RNA paired file in per-chain --paired-a3m=p1,empty does not throw.
        cli_empty_rna = self.export(flags=[f"--sequence={PROTEIN}:{HAIRPIN}", "--kinds=protein,rna",
                                           f"--a3m={f_u1},{f_rna}", f"--paired-a3m={f_p1},{f_empty}"])
        self.assertEqual(self.rows(cli_empty_rna), self.rows(job_pr_valid))

    def test_cli_chain_paired_uniprot_header_and_paired_only(self):
        # NB-03: all-protein CLI preserves raw per-chain paired headers (even with " 2:" in description),
        # refuses unequal non-species depths like --job, and paired-only CLI does not clobber chainPaired.
        prot_b = "ACDEFGHIKLMNPQRSTVWY"
        u1 = a3m(PROTEIN, "MKKVLIVAGSTGIGKAAARL")
        u2 = a3m(prot_b, "ACDEFGHIKLMNPQRSTVWA")
        p1_tricky = (f">q\n{PROTEIN}\n"
                     f">sp|P12345|A_HUMAN Protein A 2:something desc\nAKKVLLVAGSTGIGKAAAKL\n"
                     f">sp|P12347|A_ECOLI Protein A 2:other desc\nFKKVLLVAGSTGIGKAAAKL\n")
        p2_sp = (f">q\n{prot_b}\n"
                 f">sp|Q12345|B_ECOLI Protein B\nACDEFGHIKLMNPQRSTVWF\n"
                 f">sp|Q12346|B_HUMAN Protein B\nACDEFGHIKLMNPQRSTVWG\n")
        f_u1 = self.root / "u1.a3m"; f_u1.write_text(u1)
        f_u2 = self.root / "u2.a3m"; f_u2.write_text(u2)
        f_p1 = self.root / "p1_tricky.a3m"; f_p1.write_text(p1_tricky)
        f_p2 = self.root / "p2_sp.a3m"; f_p2.write_text(p2_sp)
        f_empty = self.root / "empty.a3m"; f_empty.write_text("")

        # 1. All-protein CLI with " 2:" in UniProt header matches --job (4 rows, not 3).
        job_sp = self.export([
            dict(protein=dict(id="A", sequence=PROTEIN, unpairedMsa=u1, pairedMsa=p1_tricky, templates=[])),
            dict(protein=dict(id="B", sequence=prot_b, unpairedMsa=u2, pairedMsa=p2_sp, templates=[])),
        ])
        cli_sp = self.export(flags=[f"--sequence={PROTEIN}:{prot_b}", f"--a3m={f_u1},{f_u2}", f"--paired-a3m={f_p1},{f_p2}"])
        self.assertEqual(int(job_sp["batch.sequences"]), 4)
        self.assertEqual(self.rows(cli_sp), self.rows(job_sp))
        self.assertEqual(cli_sp["batch.profile"], job_sp["batch.profile"])

        # 2. Unequal-depth non-species paired files refused on CLI just like --job.
        uneq1 = a3m(PROTEIN, "AKKVLLVAGSTGIGKAAAKL", "FKKVLLVAGSTGIGKAAAKL")
        uneq2 = a3m(prot_b, "ACDEFGHIKLMNPQRSTVWG")
        f_uneq1 = self.root / "uneq1.a3m"; f_uneq1.write_text(uneq1)
        f_uneq2 = self.root / "uneq2.a3m"; f_uneq2.write_text(uneq2)
        self.export(flags=[f"--sequence={PROTEIN}:{prot_b}", f"--a3m={f_u1},{f_u2}", f"--paired-a3m={f_uneq1},{f_uneq2}"],
                    error="3 and 2 rows deep")

        # 3. Paired-only CLI (no --a3m) on both all-protein and mixed PROT:PROT:RNA matches --job (P not clobbered).
        job_ponly = self.export([
            dict(protein=dict(id="A", sequence=PROTEIN, unpairedMsa="", pairedMsa=p1_tricky, templates=[])),
            dict(protein=dict(id="B", sequence=prot_b, unpairedMsa="", pairedMsa=p2_sp, templates=[])),
        ])
        cli_ponly = self.export(flags=[f"--sequence={PROTEIN}:{prot_b}", f"--paired-a3m={f_p1},{f_p2}"])
        self.assertEqual(int(job_ponly["batch.sequences"]), 3)  # query + HUMAN + ECOLI
        self.assertEqual(self.rows(cli_ponly), self.rows(job_ponly))

        job_ponly_rna = self.export([
            dict(protein=dict(id="A", sequence=PROTEIN, unpairedMsa="", pairedMsa=p1_tricky, templates=[])),
            dict(protein=dict(id="B", sequence=prot_b, unpairedMsa="", pairedMsa=p2_sp, templates=[])),
            dict(rna=dict(id="C", sequence=HAIRPIN, unpairedMsa="")),
        ])
        cli_ponly_rna = self.export(flags=[f"--sequence={PROTEIN}:{prot_b}:{HAIRPIN}", "--kinds=protein,protein,rna",
                                           f"--paired-a3m={f_p1},{f_p2},{f_empty}"])
        self.assertEqual(int(job_ponly_rna["batch.sequences"]), 3)
        self.assertEqual(self.rows(cli_ponly_rna), self.rows(job_ponly_rna))

    def test_cli_protein_only_a3m_with_all_chain_paired_a3m(self):
        # NB-06: protein-only --a3m paired with all-chain --paired-a3m expands unpaired cleanly without fake RNA rows.
        prot_b = "ACDEFGHIKLMNPQRSTVWY"
        u1 = a3m(PROTEIN, "MKKVLIVAGSTGIGKAAARL")
        u2 = a3m(prot_b, "ACDEFGHIKLMNPQRSTVWA")
        p1 = a3m(PROTEIN, "MKRILLVAGSTGVGKAAAKL")
        p2 = a3m(prot_b, "ACDEFGHIKLMNPQRSTVWG")
        f_u1 = self.root / "u1.a3m"; f_u1.write_text(u1)
        f_u2 = self.root / "u2.a3m"; f_u2.write_text(u2)
        f_p1 = self.root / "p1.a3m"; f_p1.write_text(p1)
        f_p2 = self.root / "p2.a3m"; f_p2.write_text(p2)
        f_empty = self.root / "empty.a3m"; f_empty.write_text("")
        f_p3 = self.root / "p3_rna.a3m"; f_p3.write_text(f">query\n{HAIRPIN}\n")

        job_ref = self.export([
            dict(protein=dict(id="A", sequence=PROTEIN, unpairedMsa=u1, pairedMsa=p1, templates=[])),
            dict(protein=dict(id="B", sequence=prot_b, unpairedMsa=u2, pairedMsa=p2, templates=[])),
            dict(rna=dict(id="C", sequence=HAIRPIN, unpairedMsa="")),
        ])
        for p3 in (f_empty, f_p3):
            cli = self.export(flags=[f"--sequence={PROTEIN}:{prot_b}:{HAIRPIN}", "--kinds=protein,protein,rna",
                                     f"--a3m={f_u1},{f_u2}", f"--paired-a3m={f_p1},{f_p2},{p3}"])
            self.assertEqual(self.rows(cli), self.rows(job_ref))
            self.assertEqual(cli["batch.profile"], job_ref["batch.profile"])

        # Also 1-protein + RNA: --a3m=u1 --paired-a3m=p1,empty
        job_1pr = self.export([
            dict(protein=dict(id="A", sequence=PROTEIN, unpairedMsa=u1, pairedMsa=p1, templates=[])),
            dict(rna=dict(id="B", sequence=HAIRPIN, unpairedMsa="")),
        ])
        cli_1pr = self.export(flags=[f"--sequence={PROTEIN}:{HAIRPIN}", "--kinds=protein,rna",
                                     f"--a3m={f_u1}", f"--paired-a3m={f_p1},{f_empty}"])
        self.assertEqual(self.rows(cli_1pr), self.rows(job_1pr))
        self.assertEqual(cli_1pr["batch.profile"], job_1pr["batch.profile"])

    def test_dna_unknown_msa_slot_31_and_helico_entity_isolation(self):
        # protenixDnClass stays inherited true from protenix2: DNA unknown DN -> MSA slot 31, RNA unknown N -> 30,
        # while the 31-class profile keeps both at class 30 (targetDnClass is false for 447-wide weights).
        mix = [dict(dna=dict(id="A", sequence="NACGTN")), dict(rna=dict(id="B", sequence="NACGUN", unpairedMsa=""))]
        nuc = self.export(mix)
        rows = self.rows(nuc)
        self.assertEqual(len(rows), 2)
        for r in range(2):
            self.assertEqual(rows[r][0][0], 31)   # DNA 5' DN -> MSA slot 31
            self.assertEqual(rows[r][5][0], 31)   # DNA 3' DN -> MSA slot 31
            self.assertEqual(rows[r][6][0], 30)   # RNA 5' N  -> MSA slot 30
            self.assertEqual(rows[r][11][0], 30)  # RNA 3' N  -> MSA slot 30
        self.assertEqual(nuc["batch.aatype"][0], 30)
        self.assertEqual(nuc["batch.aatype"][6], 30)
        self.assertEqual(len(nuc["batch.profile"]), 12 * 31)
        for tok in (0, 5, 6, 11):
            prof = nuc["batch.profile"][tok * 31:(tok + 1) * 31]
            self.assertEqual(prof[30], 1.0)
            self.assertEqual(sum(prof), 1.0)
        # helico overrides protenixDnClass=false -> DNA unknown stays at 30.
        hel = self.export(mix, family="helico")
        self.assertEqual(self.rows(hel)[0][0][0], 30)

        # entityKey 3 (helico) vs 4 (nucleo1) stay strictly distinct:
        # helico merges identical proteins AND near-identical proteins; nucleo1 separates every polymer chain.
        near_prot = "A" + PROTEIN[1:]
        for pair in (
            [dict(protein=dict(id="A", sequence=PROTEIN)), dict(protein=dict(id="B", sequence=PROTEIN))],
            [dict(protein=dict(id="A", sequence=PROTEIN)), dict(protein=dict(id="B", sequence=near_prot))],
        ):
            hel_p = self.export(pair, family="helico")
            nuc_p = self.export(pair, family="nucleo1")
            self.assertEqual(len(set(hel_p["batch.entityId"])), 1)
            self.assertEqual(set(hel_p["batch.symId"]), {1, 2})
            self.assertEqual(len(set(nuc_p["batch.entityId"])), 2)
            self.assertEqual(set(nuc_p["batch.symId"]), {1})


if __name__ == "__main__":
    unittest.main()
