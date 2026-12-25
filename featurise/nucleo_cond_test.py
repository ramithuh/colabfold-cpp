"""Real CPU feature checks for Nucleo's conditioning (nucleo_cond.h): the signed contact map of a secondary structure
and of contacts, and the RNA template slots' C1' geometry; no weights/GPU."""
import json
import math
from pathlib import Path
import struct
import subprocess
import tempfile
import unittest

from folding_input_test import BINARY

HAIRPIN = "GGCGUACUGCCGUGGAAACACGGCAGUACGCC"
HAIRPIN_SS = "((((((((((((((....))))))))))))))"
KNOT, KNOT_SS = "GGCCGAAGCGCACGGCCAAUAAGCGCAA", "(((((..[[[[.))))).....]]]]..     "
DUPLEX = "GGCACUUC"


def f32(x):
    return struct.unpack("<f", struct.pack("<f", x))[0]


def c1(k):
    """Residue k's C1' (0-based), a helix: to three decimals, as a file holds it."""
    return tuple(round(v, 3) for v in (9.5 * math.cos(0.6 * k), 9.5 * math.sin(0.6 * k), 2.8 * k))


def pdb(residues, chain="A", atom="C1'", first=1):
    lines = []
    for k, xyz in enumerate(residues):
        lines.append("ATOM  %5d  P     G %s%4d    %8.3f%8.3f%8.3f  1.00  0.00           P" % (2 * k + 1, chain, first + k, 0, 0, 0))
        lines.append("ATOM  %5d  %-3s   G %s%4d    %8.3f%8.3f%8.3f  1.00  0.00           C" % (2 * k + 2, atom, chain, first + k, *xyz))
    return "\n".join(lines) + "\nEND\n"


def cif(residues, chain="A", first=1):
    head = ["data_T", "loop_"] + ["_atom_site." + c for c in (
        "group_PDB", "id", "type_symbol", "label_atom_id", "label_alt_id", "label_comp_id", "label_asym_id", "label_entity_id",
        "label_seq_id", "pdbx_PDB_ins_code", "Cartn_x", "Cartn_y", "Cartn_z", "occupancy", "B_iso_or_equiv", "auth_seq_id",
        "auth_asym_id", "pdbx_PDB_model_num")]
    rows = ["ATOM %d C \"C1'\" . G %s 1 %d ? %.3f %.3f %.3f 1.00 0.00 %d %s 1" % (k + 1, chain, k + 1, *xyz, first + k, chain)
            for k, xyz in enumerate(residues)]
    return "\n".join(head + rows) + "\n#\n"


def geometry(coords):
    """packRnaTemplateSlot, in float32: a pair's distance and its bin + 1 (None where a token has no atom)."""
    n = len(coords)
    distance, bins = [0.0] * (n * n), [0.0] * (n * n)
    for i in range(n):
        for j in range(n):
            if i == j or coords[i] is None or coords[j] is None:
                continue
            d = f32(math.sqrt(f32(sum(f32(f32(a) - f32(b)) ** 2 for a, b in zip(coords[i], coords[j])))))
            distance[i * n + j] = d
            for k in range(39):
                lower = f32(3.25 + 1.25 * k)
                if lower < d < f32(lower + 1.25):
                    bins[i * n + j] = float(k + 1)
                    break
    return distance, bins


class NucleoConditioningTest(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.serial = 0

    def export_raw(self, chains=None, flags=(), nucleo=None, family="nucleo1", error=None):
        self.serial += 1
        out = self.root / f"features{self.serial}"
        command = [str(BINARY), "af3-featurise", str(out), "--no-weights", f"--family={family}", "--seed=7", *flags]
        if chains is not None:
            job = self.root / f"job{self.serial}.json"
            body = dict(name="job", modelSeeds=[7], sequences=chains, dialect="alphafold3", version=2)
            if nucleo is not None:
                body["nucleo"] = nucleo
            job.write_text(json.dumps(body))
            command.append(f"--job={job}")
        result = subprocess.run(command, capture_output=True, text=True)
        if error:
            self.assertNotEqual(result.returncode, 0, result.stdout)
            self.assertIn(error, result.stderr)
            return
        self.assertEqual(result.returncode, 0, result.stderr)
        blob = (out / "model.bin").read_bytes()
        entries = {"said": result.stdout + result.stderr}
        for line in (out / "model.idx").read_text().splitlines():
            kind, key, *values = line.split()
            if kind == "m":
                entries[key] = float(values[0])
            else:
                offset, count = map(int, values)
                entries[key] = struct.unpack_from("<" + ("f" if kind == "t" else "i") * count, blob, 4 * offset)
        return entries

    def export(self, sequences, flags=(), nucleo=None, family="nucleo1", error=None):
        chains = [dict(rna=dict(id="ABCDEFGH"[k], sequence=s, unpairedMsa="")) for k, s in enumerate(sequences)]
        return self.export_raw(chains=chains, flags=flags, nucleo=nucleo, family=family, error=error)

    def pairs(self, entries):
        """The known pairs of the upper triangle, {(i, j): value}, the map held symmetric and off the diagonal."""
        n = int(entries["batch.tokens"])
        value, mask = entries["batch.contactMap"], entries["batch.contactMapMask"]
        for i in range(n):
            self.assertEqual(mask[i * n + i], 0.0)
            for j in range(n):
                self.assertEqual((value[i * n + j], mask[i * n + j]), (value[j * n + i], mask[j * n + i]))
                self.assertIn(mask[i * n + j], (0.0, 1.0))
        return {(i, j): value[i * n + j] for i in range(n) for j in range(i + 1, n) if mask[i * n + j]}

    def file(self, name, text):
        path = self.root / name
        path.write_text(text)
        return str(path)

    # ------------------------------------------------------------ the secondary structure
    def test_a_hairpin_pairs_its_stem(self):
        want = {(k, 31 - k): 1.0 for k in range(14)}
        by_flag = self.export([HAIRPIN], [f"--ss={HAIRPIN_SS}"])
        self.assertEqual(self.pairs(by_flag), want)
        self.assertIn("contact map: 14 pairs in contact, 0 apart, 0 neither", by_flag["said"])
        by_job = self.export([HAIRPIN], nucleo=dict(secondaryStructure=HAIRPIN_SS))
        for key in ("batch.contactMap", "batch.contactMapMask"):
            self.assertEqual(by_flag[key], by_job[key])
        # every other feature is the unconditioned job's
        plain = self.export([HAIRPIN])
        self.assertEqual({k for k in by_flag if k not in plain}, {"batch.contactMap", "batch.contactMapMask"})
        self.assertEqual([k for k in plain if k != "said" and plain[k] != by_flag[k]], [])

    def test_a_pseudoknot_and_every_bracket(self):
        stem1, stem2 = {(k, 16 - k): 1.0 for k in range(5)}, {(7 + k, 25 - k): 1.0 for k in range(4)}
        self.assertEqual(self.pairs(self.export([KNOT], [f"--ss={KNOT_SS}"])), {**stem1, **stem2})    # (whitespace is dropped)
        crossed = self.pairs(self.export(["G" * 12], ["--ss=([{<AB)]}>ab"]))
        self.assertEqual(crossed, {(k, k + 6): 1.0 for k in range(6)})
        self.assertEqual(self.pairs(self.export(["G" * 6], ["--ss=(-,_.)"])), {(0, 5): 1.0})

    def test_an_empty_structure_is_none(self):
        for flags, block in (((), dict(secondaryStructure="  ")), (("--ss=........",), None), ((), dict(secondaryStructure=[None, ""])),
                             (("--ss=",), None), ((), dict(secondaryStructure="." * 8, contacts=[]))):
            self.assertNotIn("batch.contactMap", self.export([DUPLEX], flags, block))

    def test_chains_are_separated_by_a_colon_or_an_ampersand(self):
        duplex = {(k, 15 - k): 1.0 for k in range(8)}
        for ss in ("((((((((:))))))))", "((((((((&))))))))", "(((((((())))))))"):
            self.assertEqual(self.pairs(self.export([DUPLEX, DUPLEX], [f"--ss={ss}"])), duplex)
        for block in (["((((((((", "))))))))"], {"A": "((((((((", "B": "))))))))"}, {"0": "((((((((", "chain_1": "))))))))"}):
            self.assertEqual(self.pairs(self.export([DUPLEX, DUPLEX], nucleo=dict(secondaryStructure=block))), duplex)
        self.assertEqual(self.pairs(self.export([DUPLEX, DUPLEX], nucleo=dict(secondaryStructure={"B": "((....))"}))),
                         {(8, 15): 1.0, (9, 14): 1.0})
        refuse = lambda ss, error: self.export([DUPLEX, DUPLEX], [f"--ss={ss}"], error=error)
        refuse("((((((((:))))))))&", "secondaryStructure has 3 chain segment(s) for 2 polymer chains")
        refuse("(((((((:)))))))))", "secondaryStructure chain 0: 7 characters for 8 residues")
        refuse("(((((((()))))))", "secondaryStructure has 15 characters for 16 residues across 2 chains")
        self.export([DUPLEX, DUPLEX], nucleo=dict(secondaryStructure={"C": "........"}), error='chain "C" out of range for 2 polymer chains')
        self.export([DUPLEX, DUPLEX], nucleo=dict(secondaryStructure={"a": "........"}), error='secondaryStructure: invalid chain key "a"')
        self.export([DUPLEX], nucleo=dict(secondaryStructure=["........", "........"]), error="secondaryStructure has 2 entries for 1 polymer chains")

    def test_a_malformed_structure_is_refused(self):
        refuse = lambda ss, error: self.export([DUPLEX], [f"--ss={ss}"], error=error)
        refuse("((....)", "secondaryStructure chain 0: 7 characters for 8 residues")
        refuse("((....))) ", "secondaryStructure chain 0: 9 characters for 8 residues")
        refuse("(.....))", 'secondaryStructure chain 0: unbalanced ")" at position 8')
        refuse("((.....)", 'secondaryStructure chain 0: unclosed "(" at position 1')
        refuse("(.[..).}", 'secondaryStructure chain 0: unbalanced "}" at position 8')
        refuse("A......b", 'secondaryStructure chain 0: unbalanced "b" at position 8')
        refuse("((.x..))", 'secondaryStructure chain 0: unbalanced "x" at position 4')        # (a letter closes its capital)
        refuse("((.|..))", 'secondaryStructure chain 0: unknown character "|" at position 4')
        refuse("((.1..))", 'secondaryStructure chain 0: unknown character "1" at position 4')
        self.export([DUPLEX], ["--ss=(......)"], nucleo=dict(secondaryStructure="(......)"), error="both name the secondary structure")
        self.export([DUPLEX], nucleo=dict(secondaryStructure=7), error="must be a dot-bracket string, array of strings, or chain map")

    # ------------------------------------------------------------ signed contacts
    def test_contacts_are_signed_and_a_base_pair_wins(self):
        block = dict(secondaryStructure="(......)", contacts=[
            dict(residue1=["A", 1], residue2=["A", 8], weight=-1), dict(residue1=["A", 2], residue2=["A", 6], weight=-1),
            dict(residue1=["A", 7], residue2=["A", 3], weight=0), dict(residue1=[0, 4], residue2=["A", 5, "C1'"], weight=0.25),
            dict(residue1=["A", 2], residue2=["A", 5])])
        got = self.export([DUPLEX], nucleo=block)
        self.assertEqual(self.pairs(got), {(0, 7): 1.0, (1, 5): -1.0, (2, 6): 0.0, (3, 4): 0.25, (1, 4): 1.0})
        self.assertIn("contact map: 3 pairs in contact, 1 apart, 1 neither", got["said"])
        listed = self.file("contacts.txt", "# a pair a line\n1 8 -1\nA:2 A:6 -1   # apart\n7 3 0\n4 5 0.25\n\n2 5\n")
        by_file = self.export([DUPLEX], [f"--contacts={listed}", "--ss=(......)"])
        self.assertEqual(by_file["batch.contactMap"], got["batch.contactMap"])
        self.assertEqual(by_file["batch.contactMapMask"], got["batch.contactMapMask"])
        across = self.file("across.txt", "A:1 B:8\nB:1 A:8 -2.5\n")
        self.assertEqual(self.pairs(self.export([DUPLEX, DUPLEX], [f"--contacts={across}"])), {(0, 15): 1.0, (7, 8): -2.5})

    def test_bad_contacts_are_refused(self):
        end = lambda a, b, **more: dict(contacts=[dict(residue1=["A", a], residue2=["A", b], **more)])
        refuse = lambda block, error: self.export([DUPLEX], nucleo=block, error=error)
        refuse(end(3, 3), "contacts[0]: self-contact on token 2 is not allowed")
        refuse(end(1, 9), "contacts[0] residue2")
        refuse(end(0, 4), "is not a position")
        refuse(end(1, 4, weight="1"), "contacts[0]: weight must be a finite number")
        refuse(end(1, 4, maxDistance=8), "contacts[0]: unsupported field maxDistance")
        refuse(dict(contacts=[dict(residue1=["Z", 1], residue2=["A", 4])]), 'no chain "Z" in this job')
        refuse(dict(contacts=[dict(residue1=["A", 1, "N9"], residue2=["A", 4, "QQ"])]), "contacts[0] residue2")
        refuse(dict(force=[]), "nucleo: unsupported field force")
        for text, error in (("1 1\n", "self-contact on token 0"), ("1 x\n", "not a residue number"), ("1 4 nan\n", "a weight is a finite number"),
                            ("1 4 inf\n", "a weight is a finite number"), ("1\n", "want `i j [weight]`"), ("a:1 4\n", "a chain is one letter"),
                            ("1 4 1 present\n", "want `i j [weight]`")):
            self.export([DUPLEX], [f"--contacts={self.file('bad.txt', text)}"], error=error)
        self.export([DUPLEX], ["--contacts=" + self.file("ok.txt", "1 4\n"), "--contacts-top=3"], error="--contacts-top cuts Helico's contact map")

    def test_a_contact_matrix_is_symmetric_and_off_the_diagonal(self):
        n = len(DUPLEX)
        def matrix(cells, mask=None):
            value, known = [0.0] * (n * n), [0] * (n * n)
            for (i, j), v in cells.items():
                value[i * n + j], known[i * n + j] = v, 1
            for (i, j), m in (mask or {}).items():
                known[i * n + j] = m
            return dict(contactMatrix=dict(contactMap=value, contactMapMask=known))
        both = self.export([DUPLEX], nucleo=matrix({(0, 7): 1, (7, 0): 1, (1, 5): -1, (5, 1): -1, (2, 4): 0, (4, 2): 0}))
        self.assertEqual(self.pairs(both), {(0, 7): 1.0, (1, 5): -1.0, (2, 4): 0.0})
        self.assertEqual(self.pairs(self.export([DUPLEX], nucleo=matrix({(7, 0): 1, (1, 5): -1, (4, 2): 0}))), self.pairs(both))   # one triangle
        over = matrix({(0, 7): -1, (7, 0): -1})
        over["secondaryStructure"] = "(......)"
        self.assertEqual(self.pairs(self.export([DUPLEX], nucleo=over)), {(0, 7): 1.0})
        refuse = lambda block, error: self.export([DUPLEX], nucleo=block, error=error)
        refuse(matrix({(0, 7): 1, (7, 0): -1}), "contactMatrix: contactMap is asymmetric at (0, 7)")
        refuse(matrix({(3, 3): 1}), "contactMatrix: diagonal contact at (3, 3) is not allowed")
        refuse(dict(contactMatrix=dict(contactMap=[0.0] * 9, contactMapMask=[0] * 9)), "contactMatrix expects length 64 arrays")
        refuse(matrix({(0, 7): "x"}), "contactMatrix: contactMap contains non-finite value at (0, 7)")
        refuse(matrix({}, {(0, 7): None}), "contactMatrix: contactMapMask contains non-finite value at (0, 7)")
        refuse(dict(contactMatrix=dict(contactMap=[0.0] * 64)), "contactMapMask must be a list")

    def test_other_models_read_none_of_it(self):
        self.export([DUPLEX], ["--ss=(......)"], family="protenix2", error="--ss is Nucleo's secondary structure (--model=nucleo1)")
        self.export([DUPLEX], nucleo=dict(secondaryStructure="(......)"), family="protenix2", error="is only read by nucleo1, not protenix2")
        self.export([DUPLEX], nucleo=dict(templates=[]), family="af3", error="is only read by nucleo1, not af3")

    # ------------------------------------------------------------ RNA templates
    def slot(self, entries, k, coords):
        distance, bins = geometry(coords)
        self.assertEqual(list(entries[f"batch.rnaTemplate.{k}.distance"]), distance)
        self.assertEqual(list(entries[f"batch.rnaTemplate.{k}.bin"]), bins)
        self.assertEqual(list(entries[f"batch.rnaTemplate.{k}.coords"]), [f32(x) for p in coords for x in (p or (0., 0., 0.))])
        self.assertEqual(list(entries[f"batch.rnaTemplate.{k}.mask"]), [float(p is not None) for p in coords])

    def test_a_full_template_from_pdb_and_mmcif(self):
        helix = [c1(k) for k in range(8)]
        for name, text in (("t.pdb", pdb(helix)), ("t.cif", cif(helix)), ("star.pdb", pdb(helix, atom="C1*"))):
            got = self.export([DUPLEX], [f"--template={self.file(name, text)}:A"])
            self.assertEqual(got["batch.rnaTemplates"], 1.0)
            self.assertEqual(got["template.passes"], 0.0)
            self.slot(got, 0, helix)
            self.assertIn("8/8 residues", got["said"])
        self.assertEqual(sum(1 for b in got["batch.rnaTemplate.0.bin"] if b), 56)            # every pair off the diagonal, binned
        by_job = self.export([DUPLEX], nucleo=dict(templates=[dict(text=pdb(helix), chain="A")]))
        self.slot(by_job, 0, helix)
        plain = self.export([DUPLEX])
        self.assertEqual({k for k in got if k not in plain}, {"batch.rnaTemplates", "batch.rnaTemplate.0.distance",
                         "batch.rnaTemplate.0.bin", "batch.rnaTemplate.0.coords", "batch.rnaTemplate.0.mask"})
        self.assertEqual([k for k in plain if k != "said" and plain[k] != got[k]], [])

    def test_c1_prime_wins_and_the_bins_are_open(self):
        # a residue with both atoms reads its C1'; 4.5 A is the edge of bins 0 and 1 and falls in neither; 60 A is past the last
        both = ("ATOM      1  C1*   G A   1       5.000   5.000   5.000  1.00  0.00           C\n"
                + pdb([(0.0, 0.0, 0.0), (4.5, 0.0, 0.0), (60.0, 0.0, 0.0), (3.0, 0.0, 0.0)]))
        got = self.export(["GGGG"], [f"--template={self.file('both.pdb', both)}"])
        self.slot(got, 0, [(0.0, 0.0, 0.0), (4.5, 0.0, 0.0), (60.0, 0.0, 0.0), (3.0, 0.0, 0.0)])
        self.assertEqual(got["batch.rnaTemplate.0.distance"][1], 4.5)
        self.assertEqual(list(got["batch.rnaTemplate.0.bin"][:4]), [0.0, 0.0, 0.0, 0.0])     # 4.5: an edge; 60: past; 3: before
        self.assertEqual(got["batch.rnaTemplate.0.bin"][1 * 4 + 2], 0.0)                     # 55.5 A
        self.assertEqual(got["batch.rnaTemplate.0.bin"][1 * 4 + 3], 0.0)                     # 1.5 A
        self.assertEqual(got["batch.rnaTemplate.0.bin"][2 * 4 + 3], 0.0)                     # 57 A

    def test_partial_and_several_slots(self):
        helix = [c1(k) for k in range(8)]
        path = self.file("t.pdb", pdb(helix))
        got = self.export([DUPLEX], [f"--template={path}:A#1-4,{path}:A#5-8,{path}#2-3+6-7"])
        self.assertEqual(got["batch.rnaTemplates"], 3.0)
        self.slot(got, 0, helix[:4] + [None] * 4)
        self.slot(got, 1, [None] * 4 + helix[4:])
        self.slot(got, 2, [None, helix[1], helix[2], None, None, helix[5], helix[6], None])
        self.assertIn("4/8 residues", got["said"])
        # a file that holds part of the chain: the rest has no atom
        self.slot(self.export([DUPLEX], [f"--template={self.file('part.pdb', pdb(helix[2:6], first=3))}"]), 0, [None] * 2 + helix[2:6] + [None] * 2)
        by_job = self.export([DUPLEX], nucleo=dict(templates=[dict(path=path, ranges=[[1, 4]]), dict(path=path, ranges={"A": [[5, 8]]})]))
        self.slot(by_job, 0, helix[:4] + [None] * 4)
        self.slot(by_job, 1, [None] * 4 + helix[4:])
        five = ",".join([path] * 5)
        self.export([DUPLEX], [f"--template={five}"], error="Nucleo supports at most 4 RNA template slots (got 5)")
        self.assertEqual(self.export([DUPLEX], [f"--template={','.join([path] * 4)}"])["batch.rnaTemplates"], 4.0)

    def test_a_template_is_mapped_by_chain_offset_and_residue(self):
        helix = [c1(k) for k in range(8)]
        shifted = self.file("x.pdb", pdb(helix, chain="X", first=101))
        slot = lambda **options: self.export([DUPLEX], nucleo=dict(templates=[dict(path=shifted, **options)]))
        self.slot(slot(chain="X", residueOffset=-100), 0, helix)
        self.slot(slot(chainMap={"A": "X"}, residueOffset={"A": -100}), 0, helix)
        self.slot(slot(chain="X", residueMap={str(k + 1): 108 - k for k in range(8)}), 0, helix[::-1])
        self.slot(slot(chain="X", residueMap={"A": {"1": 101, "8": 102}}), 0, [helix[0]] + [None] * 6 + [helix[1]])
        self.slot(slot(queryChain=0, residueOffset=-100), 0, helix)             # (no chain named: the file's first)
        # two chains, each from its own chain of one file; then one query chain alone
        two = self.file("two.pdb", pdb(helix, chain="A") + pdb(helix[::-1], chain="B"))
        self.slot(self.export([DUPLEX, DUPLEX], [f"--template={two}"]), 0, helix + helix[::-1])
        second = self.export([DUPLEX, DUPLEX], [f"--template={two}:A@1"])
        self.slot(second, 0, [None] * 8 + helix)
        self.assertIn("8/8 residues", second["said"])
        refuse = lambda error, **options: self.export([DUPLEX], nucleo=dict(templates=[dict(path=shifted, **options)]), error=error)
        refuse("RNA template structure mapped 0 tokens; check chain/chainMap, residueOffset, or C1' atoms", chain="X")
        refuse("RNA template structure mapped 0 tokens", chain="Q", residueOffset=-100)
        refuse("RNA template residueMap matched 0 tokens; check chain keys and residue numbering", chain="X", residueMap={"40": 101})
        refuse('rnaTemplateSlotFromStructure: invalid chain key "a?"', chainMap={"a?": "X"})
        refuse("RNA template: unsupported field offset", chain="X", offset=-100)
        refuse("RNA template residueOffset must be an integer", chain="X", residueOffset=0.5)
        self.export([DUPLEX], nucleo=dict(templates=[dict(chain="X")]), error='names its structure by "path" or carries it as "text"')
        self.export([DUPLEX], [f"--template={shifted}:X#4-2"], error="a range is <first>-<last>")
        self.export([DUPLEX], [f"--template={self.file('none.pdb', pdb(helix, atom='P'))}"], error="RNA template structure mapped 0 tokens")

    def test_an_altloc_and_a_bad_record_are_skipped(self):
        helix = [c1(k) for k in range(4)]
        lines = pdb(helix).splitlines()
        alt = lambda line, loc, occupancy, x: line[:16] + loc + line[17:30] + "%8.3f" % x + line[38:54] + "%6.2f" % occupancy + line[60:]
        second = lines[3]                                                     # residue 2's C1': two locations, B the likelier
        lines[3:4] = [alt(second, "A", 0.30, 50.0), alt(second, "B", 0.70, helix[1][0])]
        lines.append("ATOM     99  C1'   G A   9         nan   0.000   0.000  1.00  0.00           C")
        self.slot(self.export(["GGGG"], [f"--template={self.file('alt.pdb', chr(10).join(lines))}"]), 0, helix)

    def test_protein_rna_complex_with_rna_only_template(self):
        # NB-17 case 1: Protein(A):RNA(B) + RNA-only template (Chain A) -> Protein unconditioned, RNA B -> Chain A.
        prot = "ACDEFGHIKL"
        helix = [c1(k) for k in range(len(DUPLEX))]
        want = [None] * len(prot) + helix
        chains = [dict(protein=dict(id="A", sequence=prot, unpairedMsa="", pairedMsa="", templates=[])),
                  dict(rna=dict(id="B", sequence=DUPLEX, unpairedMsa=""))]
        for name, text in (("rna_only.pdb", pdb(helix, chain="A")), ("rna_only.cif", cif(helix, chain="A"))):
            path = self.file(name, text)
            got = self.export_raw(chains=chains, flags=[f"--template={path}"])
            self.slot(got, 0, want)
            self.assertIn("8/8 residues", got["said"])
        # Same via CLI --sequence + --kinds
        cli = self.export_raw(flags=[f"--sequence={prot}:{DUPLEX}", "--kinds=protein,rna",
                                     f"--template={self.file('rna_cli.pdb', pdb(helix, chain='A'))}"])
        self.slot(cli, 0, want)

    def test_rna_query_with_rnp_template_skips_protein_hetatm_and_dna(self):
        # NB-17 + NB-18 case 2: RNA(A) + RNP template (Chain A=Protein+ATP HETATM, Chain B=DNA, Chain C=RNA).
        helix = [c1(k) for k in range(len(DUPLEX))]
        prot_pdb = "\n".join(
            "ATOM  %5d  CA  ALA A%4d    %8.3f%8.3f%8.3f  1.00  0.00           C" % (k + 1, k + 1, 1.0 * k, 0.0, 0.0)
            for k in range(len(DUPLEX))
        )
        atp_het = "HETATM  201  C1' ATP A   1      99.000  99.000  99.000  1.00  0.00           C"
        dna_pdb = "\n".join(
            "ATOM  %5d  C1'  D%s B%4d    %8.3f%8.3f%8.3f  1.00  0.00           C"
            % (300 + k, "ACGT"[k % 4], k + 1, 50.0 + k, 0.0, 0.0)
            for k in range(len(DUPLEX))
        )
        # Include a modified RNA nucleotide (PSU) on ATOM to verify modified RNA residues stay accepted.
        rna_lines = []
        for k, xyz in enumerate(helix):
            res = "PSU" if k == 2 else "  G"
            rna_lines.append("ATOM  %5d  C1' %3s C%4d    %8.3f%8.3f%8.3f  1.00  0.00           C" % (400 + k, res, k + 1, *xyz))
        rnp_pdb = "\n".join([prot_pdb, atp_het, dna_pdb] + rna_lines) + "\nEND\n"
        got_pdb = self.export([DUPLEX], [f"--template={self.file('rnp.pdb', rnp_pdb)}"])
        self.slot(got_pdb, 0, helix)

        # Same RNP scenario in mmCIF (Chain A=Protein+HETATM ATP, Chain B=RNA)
        head = ["data_RNP", "loop_"] + ["_atom_site." + c for c in (
            "group_PDB", "id", "type_symbol", "label_atom_id", "label_alt_id", "label_comp_id", "label_asym_id",
            "label_entity_id", "label_seq_id", "pdbx_PDB_ins_code", "Cartn_x", "Cartn_y", "Cartn_z", "occupancy",
            "B_iso_or_equiv", "auth_seq_id", "auth_asym_id", "pdbx_PDB_model_num")]
        rows = [
            "ATOM 1 C CA . ALA A 1 1 ? 1.000 0.000 0.000 1.00 0.00 1 A 1",
            "HETATM 2 C \"C1'\" . ATP A 2 1 ? 99.000 99.000 99.000 1.00 0.00 1 A 1",
            "ATOM 3 C \"C1'\" . DA B 3 1 ? 50.000 0.000 0.000 1.00 0.00 1 B 1",
        ] + [
            "ATOM %d C \"C1'\" . %s C 4 %d ? %.3f %.3f %.3f 1.00 0.00 %d C 1"
            % (10 + k, "PSU" if k == 2 else "G", k + 1, *xyz, k + 1)
            for k, xyz in enumerate(helix)
        ]
        rnp_cif = "\n".join(head + rows) + "\n#\n"
        got_cif = self.export([DUPLEX], [f"--template={self.file('rnp.cif', rnp_cif)}"])
        self.slot(got_cif, 0, helix)

        # Explicitly asking for protein+ATP chain A on RNP PDB must NOT leak the HETATM ATP C1'.
        self.export([DUPLEX], nucleo=dict(templates=[dict(text=rnp_pdb, chainMap={"A": "A"})]),
                    error="RNA template structure mapped 0 tokens")

    def test_protein_hetatm_atp_and_dna_only_template_fails_loudly(self):
        # NB-18 case 3: Protein + ATP(HETATM with C1') + DNA(DA/DC/DG/DT/DN/DI/DU with C1') + UNK/MSE/SEC/PYL -> no RNA chains!
        dna_res = ["DA", "DC", "DG", "DT", "DN", "DI", "DU"]
        prot_res = ["ALA", "UNK", "MSE", "SEC", "PYL"]
        pdb_lines = []
        atom_id = 1
        for k, res in enumerate(prot_res):
            pdb_lines.append("ATOM  %5d  CA  %3s A%4d    %8.3f%8.3f%8.3f  1.00  0.00           C" % (atom_id, res, k + 1, k, 0, 0))
            atom_id += 1
            pdb_lines.append("ATOM  %5d  C1' %3s A%4d    %8.3f%8.3f%8.3f  1.00  0.00           C" % (atom_id, res, k + 1, k, 1, 0))
            atom_id += 1
        for k, lig in enumerate(["ATP", "GTP", "NAD", "FAD"]):
            pdb_lines.append("HETATM%5d  C1' %3s A%4d    %8.3f%8.3f%8.3f  1.00  0.00           C" % (atom_id, lig, k + 1, k, 2, 0))
            atom_id += 1
        for k, res in enumerate(dna_res):
            pdb_lines.append("ATOM  %5d  C1' %3s B%4d    %8.3f%8.3f%8.3f  1.00  0.00           C" % (atom_id, res, k + 1, k, 3, 0))
            atom_id += 1
        non_rna_pdb = "\n".join(pdb_lines) + "\nEND\n"
        self.export([DUPLEX], [f"--template={self.file('non_rna.pdb', non_rna_pdb)}"],
                    error="no RNA chains with C1' atoms found in template")

        head = ["data_NONRNA", "loop_"] + ["_atom_site." + c for c in (
            "group_PDB", "id", "type_symbol", "label_atom_id", "label_alt_id", "label_comp_id", "label_asym_id",
            "label_entity_id", "label_seq_id", "pdbx_PDB_ins_code", "Cartn_x", "Cartn_y", "Cartn_z", "occupancy",
            "B_iso_or_equiv", "auth_seq_id", "auth_asym_id", "pdbx_PDB_model_num")]
        cif_rows = [
            "ATOM 1 C CA . ALA A 1 1 ? 0.0 0.0 0.0 1.0 0.0 1 A 1",
            "HETATM 2 C \"C1'\" . ATP A 2 1 ? 1.0 2.0 3.0 1.0 0.0 1 A 1",
            "ATOM 3 C \"C1'\" . DA B 3 1 ? 4.0 5.0 6.0 1.0 0.0 1 B 1",
            "ATOM 4 C \"C1'\" . DT B 3 2 ? 7.0 8.0 9.0 1.0 0.0 2 B 1",
            "ATOM 5 C \"C1'\" . MSE C 4 1 ? 1.0 1.0 1.0 1.0 0.0 1 C 1",
        ]
        non_rna_cif = "\n".join(head + cif_rows) + "\n#\n"
        self.export([DUPLEX], [f"--template={self.file('non_rna.cif', non_rna_cif)}"],
                    error="no RNA chains with C1' atoms found in template")

    def test_multimodel_nmr_pdb_and_mmcif_use_only_model_1(self):
        # NB-19 case 4: Multi-model NMR PDB and mmCIF must use ONLY Model 1 (ignoring Model 2 coords & extra residues/chains).
        m1 = [c1(k) for k in range(4)]
        m2 = [(x + 40.0, y + 40.0, z + 40.0) for x, y, z in [c1(k) for k in range(8)]]
        nmr_pdb = (
            "MODEL        1\n" + pdb(m1, chain="A") + "ENDMDL\n"
            + "MODEL        2\n" + pdb(m2, chain="A") + pdb(m2, chain="B") + "ENDMDL\n"
        )
        # CRLF line endings must work identically
        for name, text in (("nmr.pdb", nmr_pdb), ("nmr_crlf.pdb", nmr_pdb.replace("\n", "\r\n"))):
            got = self.export([DUPLEX], [f"--template={self.file(name, text)}"])
            self.slot(got, 0, m1 + [None] * 4)
            self.assertIn("4/8 residues", got["said"])
        # Multi-RNA query: extra chain B in Model 2 must NOT condition RNA B!
        got_two = self.export([DUPLEX, DUPLEX], [f"--template={self.file('nmr2.pdb', nmr_pdb)}"])
        self.slot(got_two, 0, m1 + [None] * 12)
        # Model 1 with no RNA followed by Model 2 with RNA -> Model 1 empty, fails loudly!
        m1_prot_only = (
            "MODEL        1\n"
            "ATOM      1  CA  ALA A   1       0.000   0.000   0.000  1.00  0.00           C\n"
            "ENDMDL\n"
            "MODEL        2\n" + pdb(m1, chain="A") + "ENDMDL\n"
        )
        self.export([DUPLEX], [f"--template={self.file('m1_prot.pdb', m1_prot_only)}"],
                    error="no RNA chains with C1' atoms found in template")

        # Multi-model mmCIF: contiguous Model 1 then Model 2 (with distinct coords + extra residues 5..8 + extra chain B)
        head = ["data_NMR", "loop_"] + ["_atom_site." + c for c in (
            "group_PDB", "id", "type_symbol", "label_atom_id", "label_alt_id", "label_comp_id", "label_asym_id",
            "label_entity_id", "label_seq_id", "pdbx_PDB_ins_code", "Cartn_x", "Cartn_y", "Cartn_z", "occupancy",
            "B_iso_or_equiv", "auth_seq_id", "auth_asym_id", "pdbx_PDB_model_num")]
        m1_rows = [
            "ATOM %d C \"C1'\" . G A 1 %d ? %.3f %.3f %.3f 1.00 0.00 %d A 1" % (k + 1, k + 1, *xyz, k + 1)
            for k, xyz in enumerate(m1)
        ]
        m2_rows = [
            "ATOM %d C \"C1'\" . G A 1 %d ? %.3f %.3f %.3f 1.00 0.00 %d A 2" % (100 + k, k + 1, *xyz, k + 1)
            for k, xyz in enumerate(m2)
        ] + [
            "ATOM %d C \"C1'\" . G B 2 %d ? %.3f %.3f %.3f 1.00 0.00 %d B 2" % (200 + k, k + 1, *xyz, k + 1)
            for k, xyz in enumerate(m2)
        ]
        nmr_cif = "\n".join(head + m1_rows + m2_rows) + "\n#\n"
        self.slot(self.export([DUPLEX], [f"--template={self.file('nmr.cif', nmr_cif)}"]), 0, m1 + [None] * 4)
        self.slot(self.export([DUPLEX, DUPLEX], [f"--template={self.file('nmr2.cif', nmr_cif)}"]), 0, m1 + [None] * 12)
        # Interleaved Model 1 / Model 2 rows AND unquoted C1' atom name: Model 1 rows all kept, Model 2 all skipped!
        interleaved = head + [m1_rows[0], m2_rows[0], m1_rows[1].replace("\"C1'\"", "C1'"), m2_rows[1], m1_rows[2], m2_rows[2], m1_rows[3], m2_rows[4]]
        self.slot(self.export([DUPLEX], [f"--template={self.file('nmr_inter.cif', chr(10).join(interleaved) + chr(10) + '#' + chr(10))}"]),
                  0, m1 + [None] * 4)

    def test_explicit_non_rna_chain_mapping_is_refused(self):
        # NB-17 case 5: Explicit chainMap / queryChain targeting a protein, DNA, or ligand chain is refused cleanly.
        helix = [c1(k) for k in range(len(DUPLEX))]
        rna_path = self.file("t_rna.pdb", pdb(helix, chain="A"))
        prot_rna = [dict(protein=dict(id="A", sequence="ACDEFGHIKL", unpairedMsa="", pairedMsa="", templates=[])),
                    dict(rna=dict(id="B", sequence=DUPLEX, unpairedMsa=""))]
        self.export_raw(chains=prot_rna, nucleo=dict(templates=[dict(path=rna_path, chainMap={"A": "A"})]),
                        error="targets non-RNA chain 0 (protein)")
        self.export_raw(chains=prot_rna, nucleo=dict(templates=[dict(path=rna_path, chainMap={"0": "A"})]),
                        error="targets non-RNA chain 0 (protein)")
        self.export_raw(chains=prot_rna, nucleo=dict(templates=[dict(path=rna_path, queryChain=0, chain="A")]),
                        error="targets non-RNA chain 0 (protein)")
        self.export_raw(chains=prot_rna, nucleo=dict(templates=[dict(path=rna_path, queryChain=0)]),
                        error="targets non-RNA chain 0 (protein)")
        self.export_raw(chains=prot_rna, flags=[f"--template={rna_path}:A@0"],
                        error="targets non-RNA chain 0 (protein)")
        # DNA chain target refused
        dna_rna = [dict(dna=dict(id="A", sequence="ACGTACGT")),
                   dict(rna=dict(id="B", sequence=DUPLEX, unpairedMsa=""))]
        self.export_raw(chains=dna_rna, nucleo=dict(templates=[dict(path=rna_path, chainMap={"A": "A"})]),
                        error="targets non-RNA chain 0 (dna)")
        # Ligand chain target refused
        rna_lig = [dict(rna=dict(id="A", sequence=DUPLEX, unpairedMsa="")),
                   dict(ligand=dict(id="B", ccdCodes=["MG"]))]
        self.export_raw(chains=rna_lig, nucleo=dict(templates=[dict(path=rna_path, chainMap={"B": "A"})]),
                        error="targets non-RNA chain 1")
        # Protein-only query with auto-map refused cleanly
        prot_only = [dict(protein=dict(id="A", sequence="ACDEFGHIKL", unpairedMsa="", pairedMsa="", templates=[]))]
        self.export_raw(chains=prot_only, flags=[f"--template={rna_path}"], error="query has no RNA chains")

    def test_multi_rna_id_match_and_positional_fallback(self):
        # NB-17 case 6: [RNA A, RNA B, RNA C] + PDB with only Chain C -> ONLY RNA C conditioned (A & B unconditioned!).
        helix = [c1(k) for k in range(len(DUPLEX))]
        only_c = self.file("only_c.pdb", pdb(helix, chain="C"))
        got = self.export([DUPLEX, DUPLEX, DUPLEX], [f"--template={only_c}"])
        self.slot(got, 0, [None] * 16 + helix)
        self.assertIn("8/24 residues", got["said"])
        # Custom job chain IDs: [Protein(P), RNA(X), RNA(Y)] + PDB with only Chain Y -> ONLY RNA Y conditioned.
        prot = "ACDEFG"
        custom_chains = [
            dict(protein=dict(id="P", sequence=prot, unpairedMsa="", pairedMsa="", templates=[])),
            dict(rna=dict(id="X", sequence=DUPLEX, unpairedMsa="")),
            dict(rna=dict(id="Y", sequence=DUPLEX, unpairedMsa="")),
        ]
        only_y = self.file("only_y.pdb", pdb(helix, chain="Y"))
        got_custom = self.export_raw(chains=custom_chains, flags=[f"--template={only_y}"])
        self.slot(got_custom, 0, [None] * (len(prot) + len(DUPLEX)) + helix)
        # 0 ID matches on [Protein(A), RNA(B), RNA(C)] + RNA PDB [Chain X, Chain Y] -> positional RNA-to-RNA fallback.
        two_xy = self.file("xy.pdb", pdb(helix, chain="X") + pdb(helix[::-1], chain="Y"))
        prr = [
            dict(protein=dict(id="A", sequence=prot, unpairedMsa="", pairedMsa="", templates=[])),
            dict(rna=dict(id="B", sequence=DUPLEX, unpairedMsa="")),
            dict(rna=dict(id="C", sequence=DUPLEX, unpairedMsa="")),
        ]
        got_pos = self.export_raw(chains=prr, flags=[f"--template={two_xy}"])
        self.slot(got_pos, 0, [None] * len(prot) + helix + helix[::-1])

    def test_custom_and_permuted_job_chain_ids_and_hardening(self):
        # P1-2: Multi-letter chain ID "AB" in chainMap, ranges, residueOffset, residueMap, and secondaryStructure.
        helix = [c1(k) for k in range(len(DUPLEX))]
        shifted = self.file("x_ab.pdb", pdb(helix, chain="X", first=101))
        ab_chains = [dict(rna=dict(id="AB", sequence=DUPLEX, unpairedMsa=""))]
        got_ab = self.export_raw(
            chains=ab_chains,
            nucleo=dict(
                secondaryStructure={"AB": "(......)"},
                templates=[dict(path=shifted, chainMap={"AB": "X"}, ranges={"AB": [[1, 3]]}, residueOffset={"AB": -100})],
            ),
        )
        self.assertEqual(self.pairs(got_ab), {(0, 7): 1.0})
        self.slot(got_ab, 0, helix[:3] + [None] * 5)
        got_ab_map = self.export_raw(
            chains=ab_chains,
            nucleo=dict(templates=[dict(path=shifted, chainMap={"AB": "X"}, residueMap={"AB": {"1": 101, "8": 108}})]),
        )
        self.slot(got_ab_map, 0, [helix[0]] + [None] * 6 + [helix[7]])

        # P1-2: Permuted single-letter IDs ["B", "A"] — "A" must target job chain A (tokens 8..15), matching contacts!
        ba_chains = [
            dict(rna=dict(id="B", sequence=DUPLEX, unpairedMsa="")),
            dict(rna=dict(id="A", sequence=DUPLEX, unpairedMsa="")),
        ]
        got_ba = self.export_raw(
            chains=ba_chains,
            nucleo=dict(
                secondaryStructure={"A": "(......)"},
                contacts=[dict(residue1=["A", 2], residue2=["A", 7], weight=-1.0)],
                templates=[dict(path=shifted, chainMap={"A": "X"}, ranges={"A": [[1, 4]]}, residueOffset={"A": -100})],
            ),
        )
        self.assertEqual(self.pairs(got_ba), {(8, 15): 1.0, (9, 14): -1.0})
        self.slot(got_ba, 0, [None] * 8 + helix[:4] + [None] * 4)

        # P2-1/2/3/4: Integer overflow and strict queryChain type rejections.
        t_pdb = self.file("t_ovf.pdb", pdb(helix, chain="A"))
        self.export([DUPLEX], nucleo=dict(templates=[dict(path=t_pdb, queryChain=4294967296)]), error="must be an integer")
        self.export([DUPLEX], nucleo=dict(templates=[dict(path=t_pdb, queryChain="0")]), error="must be an integer")
        self.export([DUPLEX], nucleo=dict(templates=[dict(path=t_pdb, residueOffset=-9223372036854775808)]), error="must be an integer")
        self.export([DUPLEX], nucleo=dict(secondaryStructure={"4294967296": "(......)"}), error="out of range")
        self.export([DUPLEX], [f"--contacts={self.file('ovf_c.txt', '4294967297 8\n')}"], error="not a residue number")

        # P2-6: Whitespace-only secondaryStructure array entry is skipped.
        got_ws = self.export([DUPLEX, DUPLEX], nucleo=dict(secondaryStructure=["(......)", "   "]))
        self.assertEqual(self.pairs(got_ws), {(0, 7): 1.0})

        # P2-7: Relative nucleo.templates[].path resolves relative to the job JSON's directory regardless of CWD.
        sub = self.root / "rel_job_dir"
        sub.mkdir()
        (sub / "local_tpl.pdb").write_text(pdb(helix, chain="A"))
        job = sub / "job.json"
        job.write_text(json.dumps(dict(
            name="rel", modelSeeds=[7], dialect="alphafold3", version=2,
            sequences=[dict(rna=dict(id="A", sequence=DUPLEX, unpairedMsa=""))],
            nucleo=dict(templates=[dict(path="local_tpl.pdb")]),
        )))
        other_cwd = self.root / "other_cwd"
        other_cwd.mkdir()
        out = self.root / "rel_out"
        res = subprocess.run(
            [str(BINARY), "af3-featurise", str(out), "--no-weights", "--family=nucleo1", "--seed=7", f"--job={job}"],
            capture_output=True, text=True, cwd=other_cwd,
        )
        self.assertEqual(res.returncode, 0, res.stderr)

        # P2-8: Directory containing '@' and '#' in --template path does not break parsing.
        tricky_dir = self.root / "run@2#test"
        tricky_dir.mkdir()
        tricky_pdb = tricky_dir / "t.pdb"
        tricky_pdb.write_text(pdb(helix, chain="A"))
        self.slot(self.export([DUPLEX], [f"--template={tricky_pdb}:A#1-4"]), 0, helix[:4] + [None] * 4)

        # P2-9 & P2-11: Truncated PDB line without coordinates skipped; mmCIF group_PDB='?' treated as non-ATOM.
        trunc_pdb = pdb(helix[:4], chain="A") + "ATOM     99  C1'   G A   5\nEND\n"
        self.slot(self.export([DUPLEX], [f"--template={self.file('trunc.pdb', trunc_pdb)}"]), 0, helix[:4] + [None] * 4)
        q_cif = cif(helix[:4], chain="A").replace("ATOM 1 ", "? 1 ", 1)
        self.slot(self.export([DUPLEX], [f"--template={self.file('q_group.cif', q_cif)}"]), 0, [None] + helix[1:4] + [None] * 4)


if __name__ == "__main__":
    unittest.main()
