// AF3's batch, as shared/af3/featurise/featurise.js featuriseProtein builds it and batch.js af3BatchFromA3m
// wraps it: polymers (protein, DNA, RNA), modified residues and bases, ligands (one component or a chain of
// them), declared bonds, the alignment and its profile - every per-family convention the JavaScript has, in its
// order. Float32 values are rounded at the points the JavaScript rounds them (its Float32Array writes), so the
// result is byte-identical; tools/check-native-featuriser.py holds it to that.
#pragma once
#include <algorithm>
#include <array>
#include <cmath>
#include <functional>
#include <map>
#include <set>
#include <stdexcept>
#include <string>
#include <tuple>
#include <vector>

#include "helico_entities.h"
#include "jsmath.h"
#include "job.h"
#include "ccd.h"
#include "rf3_link_chemistry.h"
#include "msa.h"
#include "tables.h"

namespace lf {

constexpr int DENSE = 24, QUERIES = 32, KEYS = 128, RESTYPES = 31, UNK_AATYPE = 20, MSA_GAP = 21;

// atomworks' sequence encoding of a residue name (rosettafold3's ligandResidueRestype), in the restypes a polymer
// residue of that name takes; anything else unknown (featurise.js residueNameRestype)
inline int residueNameRestype(const std::string& code) {
  if (char letter = parentLetter(code, "protein")) return aatypeFor(letter);
  for (const char* kind : {"rna", "dna"})
    if (char letter = parentLetter(code, kind)) return nucleicAatypeFor(kind, letter);
  return code == "N" ? nucleicAatypeFor("rna", 'N') : code == "DN" ? nucleicAatypeFor("dna", 'N') : UNK_AATYPE;
}

// Chai-lab v0.6.1 get_restype uses RX/DX only for codes that Gemmi
// recognises as nucleic acids. All other modified bases get X (20).
// Generated with gemmi 0.6.7 find_tabulated_residue(code).is_nucleic_acid()
// over all one- to three-character alphanumeric CCD codes.
inline bool chaiNucleic(const std::string& code) {
  static const std::set<std::string> bases = {
      "1MA", "1MG", "2MA", "2MG", "3DR", "4OC", "4SU", "5BU", "5CM", "5MU", "6MZ", "7MG", "8OG",
      "A", "BRU", "C", "CBR", "CCC", "DA", "DC", "DG", "DI", "DN", "DOC", "DT", "DU", "G", "H2U", "I",
      "M2G", "MA6", "MIA", "N", "OMC", "OMG", "OMU", "PSU", "U", "UR3",
  };
  return bases.count(code) != 0;
}

struct Gather { std::vector<int> indices; std::vector<float> mask; int count = 0; };
inline Gather gather(int count) { Gather g; g.indices.assign(count, 0); g.mask.assign(count, 0); g.count = count; return g; }

struct LigandSpan { int from, count; std::string code; std::vector<CompBond> bonds; };
struct ModifiedSpan {
  int from, count; std::string code; int residue;
  std::vector<CompAtom> atoms; std::vector<CompBond> bonds; bool oneToken = false;
  bool standard = false;    // a standard residue rf3 or openbind0 atomised for its ligand bond
};

struct FeaturiseOptions {
  std::vector<Component> ligands;                 // resolved components (a chain of several: ligandChain)
  struct Mod { int chain; int position; Component component; };
  std::vector<Mod> modifications;
  std::vector<DeclaredBond> bonds;
  std::vector<DeclaredBond> coordinationBonds;     // metalc: resolved and refused like a bond, read by no feature (featurise.js)
  std::vector<bool> topologyCovalentBonds;         // explicit covalent/disulfide bonds from annotated structure topology
  std::vector<bool> topologySingleBonds;          // canonical backbone exceptions require single order
  bool annotated = false;
  bool annotatedPolymerBonds = false;             // AF3/IntelliFold: retain non-implicit annotated polymer links
  bool atomizedTopologyBonds = false;             // OpenBind annotated graph: both endpoints must be atomized
  std::map<int, std::vector<int>> modelResidueNumbers;  // one-based asym ID -> model positions, including crop gaps
  std::vector<std::string> chainKinds;
  std::vector<std::string> chainIds;   // rf3: each chain's id in asym order ("" or missing: named A, B, ... as atomworks names it)
  bool symmetriseBonds = false, centreRefConformers = false, paddedAtomKeys = false, qblockAtomKeys = false;
  bool rawLastConformer = false;
  int declaredPolymerBonds = 0;
  int ccdUnknownResidue = 0;                      // an unknown amino acid's atoms: 0 glycine's, 1 the CCD's UNK, 2 UNK without its CG
  bool declaredBondFeature = false;               // chai1: every declared bond, [from][to], in declaredBondMatrix
  bool chaiConformers = false;                    // chai1: standard residues on chai-lab's conformers
  bool protenixConformers = false;                // protenix2, mol1, opendde: on Protenix's CCD-cache conformers
  bool ccdIdealConformers = false;                // helico: a standard residue on its CCD entry's ideal coordinates
  bool boltz2ConformerSets = false;               // boltz2: each residue drawn from Boltz-2's ten stored (conformerSeed)
  bool intellifold2Conformers = false;            // intellifold2: on its CCD cache's Computed conformer, uncentred
  bool esmfold2Conformers = false;                // esmfold2: on biohub's ccd.pkl Computed conformer, as-is
  int translateConformers = 0; double conformerSeed = 0;   // 0 none, 1 Protenix U(-1, 1), 2 AF3 N(0, 1) (tables.h)
  bool bondedLigandLeavingAll = false;            // esmfold2: a CCD ligand named by any declared bond drops every leaving atom
  bool declaredBondLeavingAtoms = false;          // opendde, protenix: the leaving group at each declared bond dropped   // opendde, protenix: each conformer moved by U(-1, 1)
  bool keepLigandLeavingAtoms = false;            // boltz2, intellifold2, chai1: a glycan ligand keeps its O1 (glycanO1Leaving)
  int entityKey = 2;                              // what one entity's chains share: 0 their letters, 1 their kind too, 2 their modifications too,
                                                  // 3 Helico, 4 nothing (nucleo1: a chain an entity)
  bool nucleicUnknownRepC1 = false;               // nucleo1: an unknown nucleotide's representative atom its C1'
  bool dnaGapMsa = false;                         // openbind0: a DNA chain gap in every MSA row, DNA and ligand profiles zero
  bool modifiedLeavingAtEnds = false;             // openbind0: a modified residue's CCD leaving atoms at the chain ends too
  bool modifiedNucleotideKeepsOp3 = false;        // intellifold2, chai1: a modified nucleotide keeps its OP3 mid-chain
  bool modifiedProteinLetter = false;             // intellifold2: a modified residue's restype its CCD one-letter code (protein table)
  bool ccdRestype = false;                        // Protenix/Mol-1/OpenDDE: a modified residue's restype from its CCD type and one-letter code
  bool ccdLigandRestype = false;                  // ...a ligand's too: their inference alone, as their training types every ligand UNK
  bool typedQueryRow = false;                     // ...and the MSA's query row has the letter typed there, not the CCD parent's
  bool ccdLigandBackboneBonds = false;            // Protenix/Mol-1/OpenDDE: a CCD non-polymer component (an ACE cap) in a chain keeps its declared links
  bool unresolvedLeavingAtoms = false;            // chai1: a ligand's leaving group at a declared bond a token it does not place
  int mseResidue = 1;                             // selenomethionine: 0 methionine, 1 atomised, 2 AF3's one token (featurise.js)
  bool ligandResidueRestype = false;              // rosettafold3: a ligand token's restype is its residue name's (featurise.js)
  bool ligandMsaUnk = false;                      // boltz2: a ligand token's MSA query row the protein UNK, not the gap
  bool proteinOnlyMsa = false, zeroDeletions = false, profileOverAllRows = false;   // boltz2 (rf3: the first): featurise.js
  bool atomizeLigandBonded = false, declaredBondCharge = false;   // rosettafold3 (atomworks): featurise.js
  // (chain, position): standard residues atomised as rosettafold3 atomises one for its ligand bond, in their own chain -
  // RF3's training (atomworks' RandomAtomizeResidues; train-rf3 through af3-featurise --atomize)
  std::vector<std::pair<int, int>> atomize;
  bool modifiedTerminalLast = false;              // esmfold2: a modified residue keeps its leaving atoms only as the chain's last
  int terminalAtoms = 0;                         // 0 the AF3 rule, 1 none (false), 2 a nucleotide's only ("nucleic"), 3 a protein's only ("protein")
  bool duplicateQueryRow = false, msaCoversNucleic = false;
  bool queryOnce = false;                         // dedupeSelfMsa true: an MSA that is all the query, one row (featurise.js)
  bool nativeNonproteinMsa = false;               // opendde, protenix: a ligand UNK in the MSA and profile, a nucleic chain's gap rows its query
  bool atomizedElementNames = false, atomizedUnknownMsa = false;
  int atomizedUnknownRestype = 0;                 // 0 false, 1 an amino acid's, 2 "nucleic" (a base's too), 3 "chai" (tabulated bases use 30), 4 "aatype" (2 on the restype alone)
  int atomizedBackboneBonds = 0;                  // 0 none, 1 to every neighbour, 2 between two atomised residues alone, 3 as 1 in proteins alone
  bool modifiedAsOneToken = false;
  bool wideTokens = false;                        // ...in more than DENSE slots where it needs them (--wide-tokens)
  // the alignment's rows (msa-features.js): a byte a code and a byte a deletion count (<= 127), as AF3 holds them
  std::vector<std::vector<int8_t>> msa;
  std::vector<std::vector<uint8_t>> deletionMatrix;
  bool hasUnpairedFrom = false; int unpairedFrom = 0;
  std::vector<std::vector<int>> profileMsa;
  std::vector<std::vector<float>> profileDeletionMatrix;
};

struct Batch {
  std::string sequence;
  std::vector<std::string> chains, chainKinds;
  std::vector<float> chainLengths;
  int tokens = 0, dense = DENSE, subsets = 0, atomCount = 0, sequences = 0, keys = 0;
  int pairedRows = 0;                              // the paired block's row count (chai-1's IsPairedMSA)
  std::vector<int> aatype; std::vector<float> profile, deletionMean;
  // the MSA pool, three bytes a cell as AF3 holds it (int8 codes, a 0/1 mask, int8 deletion counts): it is up to
  // 16384 rows, drawn from afresh every trunk pass (msa_draw.h), and a backend widens the rows a pass reads
  std::vector<int8_t> msa; std::vector<uint8_t> msaMask, deletionMatrix;
  std::vector<int> residueIndex, tokenIndex, asymId, entityId, symId; std::vector<float> seqMask;
  std::vector<int> outputAsymId;                  // original chains, before RF3 groups covalent components into model units
  std::vector<float> refPos, refMask, predDenseAtomMask; std::vector<int> refElement; std::vector<float> refCharge;
  std::vector<int> refAtomNameChars, refSpaceUid, displayAtomNameChars;
  bool hasBonds = false; std::vector<float> bondMatrix, bondOrderMatrix;
  std::vector<float> declaredBondMatrix;           // chai1's declared-bond feature, empty when there is none
  // a job's pocket and contact constraints (constraints.h), empty when it has none: boltz2's contact conditioning
  // (classes, as floats) and threshold, chai-1's two distance restraints (-1 where none); each tokens x tokens
  std::vector<float> contactConditioning, contactThreshold, tokenDistanceRestraint, tokenPairPocketRestraint;
  std::vector<float> contactState;                 // helico's contact map (helico_contacts.h): 0 unknown, 1 absent, 2 present
  std::vector<float> contactMap, contactMapMask;   // nucleo1's signed contact map (nucleo_cond.h), empty when nothing is known
  std::vector<LigandSpan> ligandSpans; std::vector<ModifiedSpan> modifiedSpans;
  std::vector<int> residueOfToken; std::vector<float> chainOfResidue;
  std::vector<int> chiralKeys;                     // rf3's chiral plane-pair keys, dense slots four at a time (chiralKeysOf)
  std::vector<int> isDna, isRna, isLigand, isModified;
  // chai1's per-cell database and IsPairedMSA, sequences x tokens (chai_msa.h, chai-lab's own); empty for the rest
  std::vector<int> msaSource, msaPaired;
  bool msaPairedBits = false;                      // msaPaired rides in the pool's packed cells (Boltz-2's, drawn per pass)
  double numMsa = 0;                              // the trunk's rows a pass (af3BatchFromA3m's batch.numMsa); 0 unset
  Gather tokenAtomsToQueries, queriesToKeys, queriesToTokenAtoms, tokensToQueries, tokensToKeys, tokenAtomsToPseudoBeta;
};

inline void writeAtomName(std::vector<int>& target, int flat, const std::string& name, int element, bool elementNames) {
  std::string text = name;
  if (elementNames) {
    const auto& s = elementSymbols();
    text = element >= 1 && element <= (int)s.size() ? s[element - 1] : "C";
  }
  for (int c = 0; c < 4; ++c) target[flat * 4 + c] = c < (int)text.size() ? (unsigned char)text[c] - 32 : 0;
}

inline void atomGathers(Batch& b, const std::vector<int>& realAtoms, const std::vector<int>& pseudoBetaSlot,
                        bool paddedKeys, bool qblockKeys) {
  int tokens = b.tokens, dense = b.dense, atomCount = (int)realAtoms.size();
  int subsets = std::max(1, (atomCount + QUERIES - 1) / QUERIES);
  b.tokenAtomsToQueries = gather(subsets * QUERIES);
  for (int q = 0; q < atomCount; ++q) { b.tokenAtomsToQueries.indices[q] = realAtoms[q]; b.tokenAtomsToQueries.mask[q] = 1; }
  b.queriesToTokenAtoms = gather(tokens * dense);
  for (int q = 0; q < atomCount; ++q) { b.queriesToTokenAtoms.indices[realAtoms[q]] = q; b.queriesToTokenAtoms.mask[realAtoms[q]] = 1; }
  int keys = paddedKeys ? KEYS : std::min(KEYS, atomCount);   // (a centred window is 128 wide however few the atoms)
  b.queriesToKeys = gather(subsets * keys);
  b.tokensToQueries = gather(subsets * QUERIES);
  b.tokensToKeys = gather(subsets * keys);
  std::vector<int> tokenOfQuery(atomCount);
  for (int q = 0; q < atomCount; ++q) tokenOfQuery[q] = realAtoms[q] / dense;
  int edge = qblockKeys ? ((atomCount + QUERIES - 1) / QUERIES) * QUERIES : atomCount;
  int lastStart = std::max(0, edge - (qblockKeys ? KEYS : keys));   // (the full 128-key window: featurise.js)
  for (int s = 0; s < subsets; ++s) {
    // (keys - QUERIES) / 2 in JavaScript is a double: with keys < 32 it can be fractional, and min/max keep it
    double startD = paddedKeys ? (double)(s * QUERIES + (QUERIES >> 1) - (keys >> 1))
                               : std::min(std::max(s * QUERIES - (keys - QUERIES) / 2.0, 0.0), (double)lastStart);
    for (int k = 0; k < keys; ++k) {
      double queryD = startD + k;
      int at = s * keys + k;
      if (queryD < 0 || queryD >= atomCount || std::floor(queryD) != queryD) continue;
      int query = (int)queryD;
      b.queriesToKeys.indices[at] = query; b.queriesToKeys.mask[at] = 1;
      b.tokensToKeys.indices[at] = tokenOfQuery[query]; b.tokensToKeys.mask[at] = 1;
    }
    for (int slot = 0; slot < QUERIES; ++slot) {
      int query = s * QUERIES + slot;
      if (query >= atomCount) continue;
      b.tokensToQueries.indices[query] = tokenOfQuery[query]; b.tokensToQueries.mask[query] = 1;
    }
  }
  b.tokenAtomsToPseudoBeta = gather(tokens);
  for (int t = 0; t < tokens; ++t) {
    b.tokenAtomsToPseudoBeta.indices[t] = t * dense + pseudoBetaSlot[t];
    b.tokenAtomsToPseudoBeta.mask[t] = pseudoBetaSlot[t] >= 0 ? 1 : 0;
  }
  b.subsets = subsets;
  b.keys = keys;
  b.atomCount = atomCount;
}

// protenix's and OpenDDE's leaving groups at the declared bonds (shared/af3/featurise/declared-leaving.js): the atoms
// (indices into the component) of the first `count` leaving groups at `centre`, within [from, from + length)
inline std::vector<int> leavingGroups(const Component& c, int from, int length, const std::string& centre, int count) {
  int at = -1;
  for (int k = from; k < from + length; ++k) if (c.atoms[k].name == centre) { at = k; break; }
  if (at < 0) return {};
  std::map<int, std::vector<int>> nbrs;
  for (auto& b : c.bonds) { nbrs[b.from].push_back(b.to); nbrs[b.to].push_back(b.from); }
  std::vector<int> starts;
  for (int m : nbrs[at]) if (c.atoms[m].leaving) starts.push_back(m);
  std::sort(starts.begin(), starts.end());
  std::vector<std::set<int>> groups;
  for (int start : starts) {
    std::set<int> group; std::vector<int> todo{start};
    while (!todo.empty()) {
      int k = todo.back(); todo.pop_back();
      if (group.count(k)) continue;
      group.insert(k);
      for (int m : nbrs[k]) if (c.atoms[m].leaving && m != at) todo.push_back(m);
    }
    if (std::find(groups.begin(), groups.end(), group) == groups.end()) groups.push_back(group);
  }
  std::vector<int> out;
  for (size_t g = 0; g < groups.size() && (int)g < count; ++g) out.insert(out.end(), groups[g].begin(), groups[g].end());
  return out;
}
// featurise.js standardCode: a standard residue's CCD code from its chain's letter, or ""
inline std::string standardCode(const std::string& kind, char letter) {
  static const std::map<char, std::string> three = {{'A', "ALA"}, {'R', "ARG"}, {'N', "ASN"}, {'D', "ASP"}, {'C', "CYS"},
    {'Q', "GLN"}, {'E', "GLU"}, {'G', "GLY"}, {'H', "HIS"}, {'I', "ILE"}, {'L', "LEU"}, {'K', "LYS"}, {'M', "MET"},
    {'F', "PHE"}, {'P', "PRO"}, {'S', "SER"}, {'T', "THR"}, {'W', "TRP"}, {'Y', "TYR"}, {'V', "VAL"}};
  if (kind == "protein") { auto it = three.find(letter); return it == three.end() ? "" : it->second; }
  if (kind == "dna") return std::string("ACGT").find(letter) != std::string::npos && letter ? std::string("D") + letter : "";
  if (kind == "rna") return std::string("ACGU").find(letter) != std::string::npos && letter ? std::string(1, letter) : "";
  return "";
}
// featurise.js proteinLetterAatype: a CCD one-letter code in AF3's amino-acid order, else the unknown amino acid
inline int proteinLetterAatype(const std::string& letter) {
  static const std::string letters = "ARNDCQEGHILKMFPSTWYV";
  size_t at = letter.size() == 1 ? letters.find(letter[0]) : std::string::npos;
  return at == std::string::npos ? 20 : (int)at;
}
// Protenix add_cano_seq_resname: the component's own CCD type and one-letter code, not its typed parent
// (PCA is Q, despite its GLU parent) - protenix/data/core/parser.py:2789-2830, mol_type from _chem_comp.type
// (protenix/data/ccd.py get_mol_type)
template <class ComponentOrPart> std::string ccdKind(const ComponentOrPart& c) {   // "" for a ligand
  if (c.type.find("PEPTIDE") != std::string::npos && c.type != "PEPTIDE-LIKE") return "protein";
  return c.type.find("DNA") != std::string::npos ? "dna" : c.type.find("RNA") != std::string::npos ? "rna" : "";
}
template <class ComponentOrPart> int ccdRestype(const ComponentOrPart& c) {
  std::string kind = ccdKind(c);
  if (kind == "protein") return proteinLetterAatype(c.oneLetter);
  if (kind.empty()) return UNK_AATYPE;
  int a = c.oneLetter.size() == 1 ? nucleicAatypeFor(kind, c.oneLetter[0]) : -1;
  return a < 0 ? 30 : a;
}
inline Component withoutAtoms(const Component& l, const std::set<int>& drop) {
  if (drop.empty()) return l;
  Component out = l;
  out.atoms.clear(); out.bonds.clear();
  std::map<int, int> renumber;
  for (int k = 0; k < (int)l.atoms.size(); ++k) if (!drop.count(k)) { renumber[k] = (int)out.atoms.size(); out.atoms.push_back(l.atoms[k]); }
  for (auto& b : l.bonds)
    if (renumber.count(b.from) && renumber.count(b.to)) out.bonds.push_back({renumber[b.from], renumber[b.to], b.order});
  for (size_t p = 0; p < l.residues.size(); ++p) {
    int kept = 0, first = -1;
    for (int k = l.residues[p].from; k < l.residues[p].from + l.residues[p].count; ++k) {
      auto it = renumber.find(k);
      if (it == renumber.end()) continue;
      if (first < 0) first = it->second;
      ++kept;
    }
    out.residues[p].from = first < 0 ? (int)out.atoms.size() : first; out.residues[p].count = kept;
  }
  return out;
}
// chai1's unplaced leaving groups (declared-leaving.js declaredLigandLeavingAtoms): each ligand's atoms that its
// declared bonds' leaving groups name, kept as tokens and left out of the predicted-atom mask
inline std::vector<std::set<int>> declaredLigandLeavingAtoms(int chainCount, const std::vector<Component>& ligands,
                                                            const FeaturiseOptions& o) {
  std::vector<std::pair<std::tuple<int, int, std::string>, int>> count;
  for (auto& bond : o.bonds)
    for (const BondEnd* e : {&bond.from, &bond.to}) {
      if (!e->hasAtom || e->atom.empty()) continue;
      auto key = std::make_tuple(e->asym, e->residue, e->atom);
      bool found = false;
      for (auto& [k, n] : count) if (k == key) { ++n; found = true; }
      if (!found) count.push_back({key, 1});
    }
  std::vector<std::set<int>> out(ligands.size());
  for (auto& [key, n] : count) {
    auto [asym, residue, atom] = key;
    int li = asym - chainCount;
    if (li < 0 || li >= (int)ligands.size()) continue;
    const Component& l = ligands[li];
    CompPart whole{l.code, 0, (int)l.atoms.size()};
    const CompPart* part = l.residues.empty() ? &whole
      : (residue - 1 >= 0 && residue - 1 < (int)l.residues.size() ? &l.residues[residue - 1] : nullptr);
    if (!part) continue;
    for (int k : leavingGroups(l, part->from, part->count, atom, n)) out[li].insert(k);
  }
  return out;
}
// Ordinary JSON keeps AF3's O1 rule; authored glycans lose O1 only at a linked anomeric C1.
inline std::vector<Component> glycanO1Leaving(int chainCount, const std::vector<Component>& ligands, const FeaturiseOptions& o) {
  std::vector<BondEnd> bonded;
  for (auto& bond : o.bonds)
    for (const BondEnd* e : {&bond.from, &bond.to})
      if (e->hasAtom && (e->atom == "O1" || e->atom == "C1")) bonded.push_back(*e);
  std::vector<Component> out;
  for (size_t k = 0; k < ligands.size(); ++k) {
    const Component& l = ligands[k];
    int asym = chainCount + (int)k;
    std::vector<CompPart> parts = l.residues;
    if (parts.empty()) parts.push_back({l.code, 0, (int)l.atoms.size(), l.glycan});
    std::set<int> drop;
    for (size_t p = 0; p < parts.size(); ++p) {
      if (!parts[p].glycan) continue;
      bool oxygenBonded = false, carbonBonded = false;
      for (const auto& e : bonded) if (e.asym == asym && (parts.size() == 1 || e.residue == (int)p + 1)) {
        oxygenBonded |= e.atom == "O1";
        carbonBonded |= e.atom == "C1";
      }
      if (oxygenBonded || (o.annotated && !carbonBonded)) continue;
      for (int at = parts[p].from; at < parts[p].from + parts[p].count; ++at) if (l.atoms[at].name == "O1") drop.insert(at);
    }
    out.push_back(withoutAtoms(l, drop));
  }
  return out;
}
// -> the ligands without their leaving groups, and the (chain, index) of each chain-end residue whose terminal atom goes
inline std::vector<Component> declaredBondLeaving(const std::vector<std::string>& chains, const std::vector<std::string>& kinds,
                                                  const FeaturiseOptions& o, std::set<std::pair<int, int>>& terminalDropped) {
  std::vector<std::pair<std::tuple<int, int, std::string>, int>> count;     // (in first-seen order, as a Map)
  for (auto& bond : o.bonds)
    for (const BondEnd* e : {&bond.from, &bond.to}) {
      if (!e->hasAtom || e->atom.empty()) continue;
      auto key = std::make_tuple(e->asym, e->residue, e->atom);
      bool found = false;
      for (auto& [k, n] : count) if (k == key) { ++n; found = true; }
      if (!found) count.push_back({key, 1});
    }
  std::vector<std::set<int>> dropOf(o.ligands.size());
  for (auto& [key, n] : count) {
    auto [asym, residue, atom] = key;
    if (asym >= (int)chains.size()) {
      int li = asym - (int)chains.size();
      if (li >= (int)o.ligands.size()) continue;
      const Component& l = o.ligands[li];
      if (o.bondedLigandLeavingAll) {   // (esm prepare_input tokenize_ligand_ccd: has_covalent_bond -> every CCD leaving atom)
        for (int k = 0; k < (int)l.atoms.size(); ++k) if (l.atoms[k].leaving) dropOf[li].insert(k);
        continue;
      }
      CompPart whole{l.code, 0, (int)l.atoms.size()};
      const CompPart* part = l.residues.empty() ? &whole
        : (residue - 1 >= 0 && residue - 1 < (int)l.residues.size() ? &l.residues[residue - 1] : nullptr);
      if (!part) continue;
      for (int k : leavingGroups(l, part->from, part->count, atom, n)) dropOf[li].insert(k);
      continue;
    }
    const std::string kind = asym < (int)kinds.size() ? kinds[asym] : "protein";
    int at = residue - 1, length = asym >= 0 && asym < (int)chains.size() ? (int)chains[asym].size() : 0;
    bool end = kind == "protein" ? at == length - 1 : at == 0;
    if (!end) continue;
    const std::string terminalAtom = kind == "protein" ? "OXT" : "OP3";
    const FeaturiseOptions::Mod* mod = nullptr;
    for (auto& m : o.modifications) if (m.chain == asym && m.position == residue) { mod = &m; break; }
    bool drops = false;
    if (mod) {
      for (int k : leavingGroups(mod->component, 0, (int)mod->component.atoms.size(), atom, n))
        if (mod->component.atoms[k].name == terminalAtom) drops = true;
    } else {
      drops = atom == (kind == "protein" ? "C" : "P");
    }
    if (drops) terminalDropped.insert({asym, at});
  }
  std::vector<Component> out;
  for (size_t k = 0; k < o.ligands.size(); ++k) out.push_back(withoutAtoms(o.ligands[k], dropOf[k]));
  return out;
}

// a CCD component's stereocentres, as rf3's featuriser finds them (atomworks 3.0.4 get_chiral_centers on the
// component's RDKit molecule; colabfold-jax chiral_features._cif_centres): RDKit's legacy perception on the molecule its
// conformer hands - the ideal coordinates, else the model ones - with every atom whose chiral tag survives (a CIP-coded
// centre, a ring cis/trans atom); a component with no hydrogens, or with no usable conformer (none, or flat), takes
// every possible centre (implicit hydrogens). Never a metal, an aromatic atom bonded to one, or a P or S bonded to two
// oxygens. Built-in and userCCD
// components alike, checked against stock RF3. Per atom of
// `atoms` (by name), [from, from + count) (featurise.js twin).
inline std::vector<char> componentStereoCentres(const CompGraph& graph, const std::vector<CompAtom>& atoms, int from, int count) {
  std::vector<char> out(atoms.size(), 0);
  auto isH = [](const std::string& e) { const std::string u = upper(e); return u == "H" || u == "D"; };
  bool heavyOnly = true;   // (as _cif_centres asks it)
  for (auto& e : graph.elements) if (upper(e) == "H") heavyOnly = false;
  chem::Graph g;
  std::vector<int> heavyOf(graph.names.size(), -1);
  for (size_t k = 0; k < graph.names.size(); ++k) {
    if (isH(graph.elements[k])) continue;
    heavyOf[k] = (int)g.atoms.size();
    chem::Atom a;
    a.symbol = upper(graph.elements[k]); a.element = elementNumber(a.symbol);
    a.charge = k < graph.charges.size() ? graph.charges[k] : 0;
    a.hasHydrogens = true; a.hydrogens = 0;
    g.atoms.push_back(a);
  }
  std::vector<int> valence(g.atoms.size(), 0);
  for (auto& [x, y, order] : graph.bonds) {
    const auto fx = std::find(graph.names.begin(), graph.names.end(), x), fy = std::find(graph.names.begin(), graph.names.end(), y);
    if (fx == graph.names.end() || fy == graph.names.end()) continue;
    const int hx = heavyOf[fx - graph.names.begin()], hy = heavyOf[fy - graph.names.begin()];
    const int o = order == "DOUB" ? 2 : order == "TRIP" ? 3 : order == "QUAD" ? 4 : 1;
    if (hx >= 0 && hy >= 0) {
      chem::Bond b{}; b.from = hx; b.to = hy; b.order = o;
      g.bonds.push_back(b);
      valence[hx] += o; valence[hy] += o;
    } else if (hx >= 0) ++g.atoms[hx].hydrogens;
    else if (hy >= 0) ++g.atoms[hy].hydrogens;
  }
  if (heavyOnly) {   // (RDKit's implicit hydrogens: the first allowed valence the bonds and the charge reach)
    static const std::map<std::string, std::vector<int>> VALENCES = {{"B", {3}}, {"C", {4}}, {"N", {3}}, {"O", {2}},
        {"P", {3, 5}}, {"S", {2, 4, 6}}, {"SE", {2, 4, 6}}, {"F", {1}}, {"CL", {1}}, {"BR", {1}}, {"I", {1}}};
    for (size_t i = 0; i < g.atoms.size(); ++i) {
      const auto it = VALENCES.find(g.atoms[i].symbol);
      if (it == VALENCES.end()) continue;
      const int shift = g.atoms[i].symbol == "B" ? -g.atoms[i].charge : g.atoms[i].charge;
      for (int v : it->second) if (v + shift >= valence[i]) { g.atoms[i].hydrogens = v + shift - valence[i]; break; }
    }
  }
  g.writtenNeighbours.assign(g.atoms.size(), {});
  for (size_t k = 0; k < g.bonds.size(); ++k) { g.writtenNeighbours[g.bonds[k].from].push_back((int)k); g.writtenNeighbours[g.bonds[k].to].push_back((int)k); }
  std::map<std::string, int> index;
  for (size_t k = 0; k < graph.names.size(); ++k) index.emplace(graph.names[k], (int)k);
  std::vector<std::vector<int>> neighbours(graph.names.size());
  for (auto& [x, y, order] : graph.bonds) {
    const auto fx = index.find(x), fy = index.find(y);
    if (fx == index.end() || fy == index.end()) continue;
    neighbours[fx->second].push_back(fy->second); neighbours[fy->second].push_back(fx->second);
  }
  // (a metal: an aromatic atom bonded to one is not a centre, below. A component whose valences RDKit would refuse
  // still has its centres - atomworks rescues its sanitisation by re-deriving charges, ccd_code_to_rdkit)
  static const std::set<std::string> NON_METALS = {"H", "D", "HE", "B", "C", "N", "O", "F", "NE", "SI", "P", "S", "CL", "AR",
                                                   "AS", "SE", "BR", "KR", "TE", "I", "XE", "AT", "RN"};
  std::vector<char> metal(graph.names.size());
  for (size_t k = 0; k < graph.names.size(); ++k) metal[k] = !NON_METALS.count(upper(graph.elements[k]));
  // (the hand its conformer gives each atom - RDKit's assignChiralTypesFrom3D: an atom with 3+ explicit neighbours
  // and 4 in all (3 for S, Se, P, As) is tagged by the signed volume of its first three neighbours in bond order,
  // |V| > 0.1, CCW when positive; with no usable conformer - none, or a flat one, every z the same - atomworks embeds
  // its own and every possible centre has a hand: featurise.js componentStereoCentres)
  bool flat = !graph.hasConformer;
  if (!flat) {
    flat = true;
    for (auto& p : graph.conformer) if (p[2] != graph.conformer[0][2]) flat = false;
  }
  std::vector<int> handed(g.atoms.size(), chem::canon::CHI_UNSPECIFIED);
  std::vector<std::vector<int>> orders(g.atoms.size());
  if (!flat) for (size_t k = 0; k < graph.names.size(); ++k) {
    const int h = heavyOf[k];
    if (h < 0) continue;
    const std::vector<int>& n = neighbours[k];
    const int total = (int)n.size() + (heavyOnly ? g.atoms[h].hydrogens : 0);
    const std::string e = upper(graph.elements[k]);
    const bool special = e == "S" || e == "SE" || e == "P" || e == "AS";
    if (n.size() < 3 || total > 4 || (!special && total != 4)) continue;
    const auto& p0 = graph.conformer[k];
    double v[3][3];
    for (int j = 0; j < 3; ++j) for (int a = 0; a < 3; ++a) v[j][a] = graph.conformer[n[j]][a] - p0[a];
    const double volume = v[0][0] * (v[1][1] * v[2][2] - v[1][2] * v[2][1])
        - v[0][1] * (v[1][0] * v[2][2] - v[1][2] * v[2][0]) + v[0][2] * (v[1][0] * v[2][1] - v[1][1] * v[2][0]);
    if (std::fabs(volume) <= 0.1) continue;
    for (int m : n) orders[h].push_back(heavyOf[m] < 0 ? -1 : heavyOf[m]);
    handed[h] = volume > 0 ? chem::canon::CHI_CCW : chem::canon::CHI_CW;
  }
  std::vector<char> centres = chem::canon::conformerStereoCentres(g, handed, orders, heavyOnly || flat);
  // (atomworks' _is_false_positive_tetrahedral: an aromatic atom bonded to a metal - a ferrocene's ring carbons. Its
  // near-planar test reads atomworks' own embedded conformer, not the dictionary's, and is not taken here: featurise.js)
  std::vector<char> aromaticAtom(graph.names.size(), 0);
  for (size_t b = 0; b < graph.bonds.size(); ++b) {
    if (b >= graph.aromatic.size() || !graph.aromatic[b]) continue;
    const auto fx = index.find(graph.bonds[b][0]), fy = index.find(graph.bonds[b][1]);
    if (fx != index.end()) aromaticAtom[fx->second] = 1;
    if (fy != index.end()) aromaticAtom[fy->second] = 1;
  }
  for (size_t k = 0; k < graph.names.size(); ++k) {
    const int h = heavyOf[k];
    if (h < 0 || !centres[h]) continue;
    std::vector<int> heavy;
    for (int m : neighbours[k]) if (heavyOf[m] >= 0) heavy.push_back(m);
    bool toMetalAtom = false;
    for (int m : heavy) if (metal[m]) toMetalAtom = true;
    if (aromaticAtom[k] && toMetalAtom) centres[h] = 0;
    // (and a metal never. atomworks tags one, or not, by RDKit's 3D perception on the conformer it reads - square
    // planar or see-saw for a metal of atomic number 15 or more whose bonds pair up trans, else tetrahedral - and that
    // conformer is its own bundled dictionary's or its own embedding, not the RCSB's: over 101 metal atoms in 63
    // components, five seeds each, the perception on the RCSB's ideal coordinates matches its majority on 84, on its
    // bundled dictionary's 95, and "never" on 85. Stock tags chlorophyll's magnesium at 5 of 5 seeds, cobalamin's
    // cobalt and F430's nickel at 5, a heme's iron at none: featurise.js)
    if (metal[k]) centres[h] = 0;
    // (nor a phosphorus or sulfur bonded to two oxygens or more - a phosphate's, a sulfate's: _is_false_positive_tetrahedral)
    const std::string element = upper(graph.elements[k]);
    int oxygens = 0;
    for (int m : heavy) if (upper(graph.elements[m]) == "O") ++oxygens;
    if ((element == "P" || element == "S") && oxygens >= 2) centres[h] = 0;
  }
  for (int i = from; i < from + count; ++i) {
    const auto f = std::find(graph.names.begin(), graph.names.end(), atoms[i].name);
    if (f != graph.names.end() && heavyOf[f - graph.names.begin()] >= 0) out[i] = centres[heavyOf[f - graph.names.begin()]];
  }
  return out;
}

// a component's chiral plane-pair keys, as its own atom indices - RoseTTAFold3's featuriser (atomworks chirals.py,
// take_first_chiral_subordering false): every stereocentre with 3 or 4 explicit heavy neighbours, those sorted, each
// side (i, j, k) of them and each pair in it, all keys sorted; [from, from + count) one component of a ligand chain
// (featurise.js chiralKeysOf)
inline std::vector<std::array<int, 4>> chiralKeysOf(const std::vector<CompAtom>& atoms, const std::vector<CompBond>& bonds,
                                                    int from = 0, int count = -1, const std::vector<char>* stereo = nullptr) {
  if (count < 0) count = (int)atoms.size();
  std::map<int, std::vector<int>> nb;
  for (auto& bd : bonds) {
    if (bd.from < from || bd.from >= from + count || bd.to < from || bd.to >= from + count) continue;
    nb[bd.from].push_back(bd.to); nb[bd.to].push_back(bd.from);
  }
  std::vector<std::array<int, 4>> keys;
  for (int c = from; c < from + count; ++c) {
    if (!(stereo ? (*stereo)[c] != 0 : atoms[c].stereo)) continue;
    std::vector<int> bonded = nb[c];
    std::sort(bonded.begin(), bonded.end());
    if (bonded.size() != 3 && bonded.size() != 4) continue;
    // (not a P or S bonded to two oxygens, R or S in the CCD as ATP's PA and PB are: atomworks get_chiral_centers)
    if ((atoms[c].element == 15 || atoms[c].element == 16) &&
        std::count_if(bonded.begin(), bonded.end(), [&](int k) { return atoms[k].element == 8; }) >= 2) continue;
    const int n = (int)bonded.size();
    for (int a = 0; a < n; ++a) for (int b = a + 1; b < n; ++b) for (int d = b + 1; d < n; ++d) {
      int side[3] = {bonded[a], bonded[b], bonded[d]};
      static const int order[3][3] = {{0, 1, 2}, {0, 2, 1}, {1, 2, 0}};
      for (auto& o : order) keys.push_back({c, side[o[0]], side[o[1]], side[o[2]]});
    }
  }
  std::sort(keys.begin(), keys.end());
  return keys;
}

inline Batch featuriseProtein(const std::string& sequence, const FeaturiseOptions& o) {
  // a coordination bond (metalc) is left out of every model's features but RoseTTAFold3's, which keeps it in its
  // retained bond graph (colabfold-jax _declared_polymer_bonds 'ligand'): not built yet, so refused (featurise.js)
  if (!o.coordinationBonds.empty() && o.declaredPolymerBonds == 3)
    throw std::runtime_error("a coordination bond (bondedAtomTypes metalc) is one this model keeps in its bond graph, which is not"
                             " built yet - declare it covale, or leave it out");
  // selenomethionine as each family's own featuriser reads it (featurise.js mseResidue)
  bool mseModified = false, mseLigand = false;
  for (auto& m : o.modifications) mseModified = mseModified || m.component.code == "MSE";
  // (an MSE LIGAND only where stock was read: the Protenix family, whose free standard residue is one token)
  for (auto& l : o.ligands) mseLigand = mseLigand || (o.ccdLigandRestype && l.code == "MSE" && l.residues.empty() && !l.smiles);
  if (mseModified && o.mseResidue == 2)
    throw std::runtime_error("MSE is not supported yet for this model (AlphaFold 3 folds it as one methionine token with its "
                             "selenium in SD's place)");
  if (o.mseResidue == 0 && (mseModified || mseLigand)) {
    FeaturiseOptions met = o;
    met.modifications.clear();
    auto toSd = [&](int asym, int residue) {   // (a declared bond to its selenium is to methionine's SD)
      for (auto& bond : met.bonds)
        for (BondEnd* end : {&bond.from, &bond.to})
          if (end->asym == asym && end->residue == residue && end->atom == "SE") end->atom = "SD";
    };
    std::vector<std::string> polymers;   // (the residue becomes MET whatever its letter: colabfold-jax _mse_to_met)
    {
      size_t s = 0, d;
      while ((d = sequence.find(':', s)) != std::string::npos) { if (d > s) polymers.push_back(sequence.substr(s, d - s)); s = d + 1; }
      if (s < sequence.size()) polymers.push_back(sequence.substr(s));
    }
    for (auto& x : o.modifications) {
      if (x.component.code != "MSE") { met.modifications.push_back(x); continue; }
      if (x.chain >= 0 && x.chain < (int)polymers.size() && x.position >= 1 && x.position <= (int)polymers[x.chain].size())
        polymers[x.chain][x.position - 1] = 'M';
      toSd(x.chain, x.position);
    }
    // ...and an MSE ligand is a MET ligand, its atoms in MSE's order with the selenium SD, a sulphur (protenix's
    // mse_to_met renames the atom array's residue and atom): free, it is one MET token (freeResidue)
    for (size_t k = 0; k < met.ligands.size(); ++k) {
      Component& l = met.ligands[k];
      if (!o.ccdLigandRestype || l.code != "MSE" || !l.residues.empty() || l.smiles) continue;
      l.code = "MET"; l.parent = "";
      for (auto& a : l.atoms) if (a.name == "SE") { a.name = "SD"; a.element = 16; }
      toSd((int)(polymers.size() + k), 1);
    }
    std::string metSequence;
    for (size_t k = 0; k < polymers.size(); ++k) metSequence += (k ? ":" : "") + polymers[k];
    return featuriseProtein(metSequence, met);
  }
  Batch b;
  {
    size_t s = 0, d;
    std::vector<std::string> parts;
    while ((d = sequence.find(':', s)) != std::string::npos) { parts.push_back(sequence.substr(s, d - s)); s = d + 1; }
    parts.push_back(sequence.substr(s));
    for (auto& p : parts) if (!p.empty()) b.chains.push_back(p);
  }
  const auto& chains = b.chains;
  for (auto& c : chains) b.sequence += c;
  int residueCount = (int)b.sequence.size();
  for (size_t i = 0; i < chains.size(); ++i) b.chainKinds.push_back(i < o.chainKinds.size() ? o.chainKinds[i] : "protein");
  const auto& kinds = b.chainKinds;
  for (size_t i = 0; i < chains.size(); ++i) {      // (--kinds and --sequence arrive unchecked; a job's are checked in job.h)
    if (kinds[i] == "protein") continue;
    if (kinds[i] != "dna" && kinds[i] != "rna") throw std::runtime_error("--kinds takes protein, dna or rna, not '" + kinds[i] + "'");
    for (char c : chains[i])
      if (!nucleicEntry(kinds[i], c)) throw std::runtime_error(std::string(1, c) + " is not a base of " + upper(kinds[i]));
  }
  // (protenix and OpenDDE: the leaving group at each declared bond goes before tokenising)
  std::set<std::pair<int, int>> terminalDropped;
  const std::vector<Component> leftLigands = o.declaredBondLeavingAtoms ? declaredBondLeaving(chains, kinds, o, terminalDropped)
                                                                        : std::vector<Component>{};
  // (and AF3's own rule after it: a glycan residue's O1 goes unless it is bonded)
  const std::vector<Component> ligands = o.keepLigandLeavingAtoms ? (o.declaredBondLeavingAtoms ? leftLigands : o.ligands)
                                                                  : glycanO1Leaving((int)chains.size(), o.declaredBondLeavingAtoms ? leftLigands : o.ligands, o);
  int ligandTokens = 0;
  // protenix and OpenDDE tokenise a ligand that is a standard residue - Protenix's STD_RESIDUES: the twenty amino acids
  // and UNK, A G C U N, DA DG DC DT DN - whose CCD type is a polymer's as that residue, one token (tokenizer.py). A
  // bonded one stays atomised here: one token cannot say which atom the bond is on, and the bond comes apart
  // (featurise.js freeResidue)
  auto freeResidue = [&](size_t k) {
    if (!o.ccdLigandRestype || !ligands[k].residues.empty() || ligands[k].smiles || ligands[k].atoms.size() > (size_t)DENSE) return false;
    for (auto& bond : o.bonds) if (bond.from.asym == (int)(chains.size() + k) || bond.to.asym == (int)(chains.size() + k)) return false;
    const std::string& code = ligands[k].code;
    const bool standard = parentLetter(code, "protein") || parentLetter(code, "rna") || parentLetter(code, "dna")
                       || code == "UNK" || code == "N" || code == "DN";
    return standard && !ccdKind(ligands[k]).empty();
  };
  for (size_t k = 0; k < ligands.size(); ++k) ligandTokens += freeResidue(k) ? 1 : (int)ligands[k].atoms.size();
  auto parentAatype = [&](const std::string& kind, char code) {
    if (kind == "protein") return aatypeFor(code);
    int a = nucleicAatypeFor(kind, code);
    return a >= 0 ? a : UNK_AATYPE;
  };
  std::map<std::pair<int, int>, const FeaturiseOptions::Mod*> modificationOf;
  for (auto& m : o.modifications) modificationOf[{m.chain, m.position}] = &m;
  // rf3 atomises a standard residue a declared bond ties to a ligand, from its CCD entry (featurise.js)
  std::vector<FeaturiseOptions::Mod> standardMods;
  standardMods.reserve(o.bonds.size() + o.atomize.size());
  struct Bonded { int chain, position, ligand; };
  std::vector<Bonded> ligandBonded;
  // ...and so does openbind0, in the residue's own chain: OpenFold3's token bonds join atomised tokens alone. Not at a bond to
  // a metal, which it drops before tokenising
  auto nonMetal = [&](const BondEnd& l) {
    static const std::set<int> elements = {5, 6, 7, 8, 9, 14, 15, 16, 17, 33, 34, 35, 53};
    const size_t at = l.asym - chains.size();
    if (at < ligands.size()) for (auto& a : ligands[at].atoms) if (a.name == l.atom) return elements.count(a.element) > 0;
    return false;
  };
  if (o.atomizeLigandBonded || o.atomizedBackboneBonds == 2)
    for (auto& bond : o.bonds) {
      const bool fromPoly = bond.from.asym < (int)chains.size();
      const BondEnd& p = fromPoly ? bond.from : bond.to;
      const BondEnd& l = fromPoly ? bond.to : bond.from;
      if (!(p.asym < (int)chains.size()) || !(l.asym >= (int)chains.size())) continue;
      if (o.atomizeLigandBonded) ligandBonded.push_back({p.asym, p.residue, l.asym});
      else if (!p.hasAtom || p.atom.empty() || !nonMetal(l)) continue;   // (a bond that names no atom of it needs the whole token)
      if (modificationOf.count({p.asym, p.residue})) continue;
      if (p.residue < 1 || p.residue > (int)chains[p.asym].size()) continue;
      std::string code = standardCode(kinds[p.asym], chains[p.asym][p.residue - 1]);
      if (code.empty()) continue;
      Component c = parseCcdComponent(standardComponentTexts().at(code));
      c.standard = true;
      standardMods.push_back({p.asym, p.residue, c});
      modificationOf[{p.asym, p.residue}] = &standardMods.back();
    }
  for (auto& [chain, position] : o.atomize) {
    if (chain < 0 || chain >= (int)chains.size() || position < 1 || position > (int)chains[chain].size())
      throw std::runtime_error("--atomize: no residue " + std::to_string(position) + " in chain " + std::to_string(chain));
    if (modificationOf.count({chain, position})) continue;
    std::string code = standardCode(kinds[chain], chains[chain][position - 1]);
    if (code.empty()) throw std::runtime_error("--atomize: residue " + std::to_string(position) + " of chain " + std::to_string(chain) + " is not a standard one");
    Component c = parseCcdComponent(standardComponentTexts().at(code));
    c.standard = true;
    standardMods.push_back({chain, position, c});
    modificationOf[{chain, position}] = &standardMods.back();
  }
  // ...and rf3 atomises an unknown amino acid, as it does every residue outside the twenty: the CCD's UNK
  FeaturiseOptions::Mod unknown{};
  if (o.atomizeLigandBonded) {
    Component& c = unknown.component;
    c.code = "UNK"; c.standard = true;
    for (auto& a : unkCcdConformer().internal) {   // N, CA, C, O, CB, CG
      CompAtom& atom = c.atoms.emplace_back();
      atom.name = a.name; atom.element = a.element; atom.x = a.x; atom.y = a.y; atom.z = a.z;
    }
    c.bonds = {{0, 1, 1}, {1, 2, 1}, {2, 3, 2}, {1, 4, 1}, {4, 5, 1}};
    for (int ci = 0; ci < (int)chains.size(); ++ci)
      for (int at = 0; kinds[ci] == "protein" && at < (int)chains[ci].size(); ++at)
        if (standardCode("protein", chains[ci][at]).empty()) modificationOf.insert({{ci, at + 1}, &unknown});
  }

  struct Residue { char code; std::string kind; bool terminal; bool modified; Component modification; int tokens; };
  std::vector<Residue> residues;
  std::vector<int> chainOfResidue;
  for (int ci = 0; ci < (int)chains.size(); ++ci) {
    const std::string& chain = chains[ci];
    bool protein = kinds[ci] == "protein";
    for (int at = 0; at < (int)chain.size(); ++at) {
      auto asked = modificationOf.find({ci, at + 1});
      Residue r;
      r.kind = kinds[ci];
      r.modified = asked != modificationOf.end();
      const bool dropsTerminal = terminalDropped.count({ci, at}) > 0;
      if (r.modified) {
        // (openbind0, modifiedLeavingAtEnds: the CCD leaving atoms at the ends too, OXT or OP3/O3P where none is flagged)
        Component source = asked->second->component;
        bool flagged = false;
        for (auto& a : source.atoms) flagged = flagged || a.leaving;
        if (o.modifiedLeavingAtEnds && !flagged)
          for (auto& a : source.atoms) a.leaving = protein ? a.name == "OXT" : a.name == "OP3" || a.name == "O3P";
        // (only boltz2, openbind0 and esmfold2 drop every flagged atom. The rest drop the link's own - OCS keeps its OD2, 8OG
        // its OP2 - and all but protenix's lineage drop it unflagged too. Where the CCD flags another link atom, as for IAS, its flags stand)
        if (!o.modifiedAsOneToken && !o.modifiedLeavingAtEnds && !o.modifiedTerminalLast) {
          const std::string link = protein ? "OXT" : "OP3";
          bool drops = false;
          for (auto& a : source.atoms) if (a.name == link) drops = a.leaving || (!flagged && !o.protenixConformers);
          std::set<int> gone;   // (...and the group at a declared bond, as for a ligand)
          for (auto& bond : o.bonds)
            for (const BondEnd* e : {&bond.from, &bond.to})
              if (o.declaredBondLeavingAtoms && e->asym == ci && e->residue == at + 1)
                for (int k : leavingGroups(source, 0, (int)source.atoms.size(), e->atom, 1)) gone.insert(k);
          for (int k = 0; drops && k < (int)source.atoms.size(); ++k) source.atoms[k].leaving = source.atoms[k].name == link || gone.count(k);
        }
        if (!protein && o.modifiedNucleotideKeepsOp3)   // (intellifold2, chai1: a modified nucleotide keeps its OP3)
          for (auto& a : source.atoms) if (a.name == "OP3") a.leaving = false;
        const bool endsHere = o.modifiedTerminalLast ? at == (int)chain.size() - 1 : (protein ? at == (int)chain.size() - 1 : at == 0);
        r.modification = polymerResidue(source, endsHere && !dropsTerminal
                                        && !o.modifiedAsOneToken && !o.modifiedLeavingAtEnds, protein ? "OXT" : "OP3");   // (boltz2: no terminal atom - featurise.js)
      }
      char parent = r.modified && !o.typedQueryRow ? parentLetter(r.modification.parent, kinds[ci]) : 0;
      r.code = parent ? parent : chain[at];
      const bool keepTerminal = o.terminalAtoms == 0 || o.terminalAtoms == (protein ? 3 : 2);
      r.terminal = keepTerminal && !dropsTerminal && (protein ? at == (int)chain.size() - 1 : at == 0);
      r.tokens = !r.modified || o.modifiedAsOneToken ? 1 : (int)r.modification.atoms.size();
      residues.push_back(std::move(r));
      chainOfResidue.push_back(ci);
    }
  }
  std::vector<int> msaColumnOfResidue(residueCount, -1);
  {
    int column = 0;
    for (int r = 0; r < residueCount; ++r) {
      if (residues[r].kind != "protein" && !o.msaCoversNucleic) continue;
      msaColumnOfResidue[r] = column++;
    }
  }
  int polymerTokens = 0;
  for (auto& r : residues) polymerTokens += r.tokens;
  int tokens = polymerTokens + ligandTokens;
  if (tokens == 0) throw std::runtime_error("featuriseProtein: empty sequence");
  for (auto& c : chains) b.chainLengths.push_back((float)c.size());
  // chainIdentity / residueIndexPerChain (shared/input/chains.js), over residues, counted from zero
  std::vector<int> idAsym(residueCount), idEntity(residueCount), idSym(residueCount), withinChain(residueCount);
  {
    std::vector<std::string> entityKeys;
    std::vector<std::string_view> proteinReps;
    std::map<int, int> copiesSeen;
    int residue = 0;
    for (size_t c = 0; c < chains.size(); ++c) {
      std::string key = o.entityKey > 0 ? kinds[c] + ":" : "";
      bool nearMatch = o.entityKey == 3 && kinds[c] == "protein";
      for (size_t w = 0; w < chains[c].size(); ++w) {
        const Residue& r = residues[residue + w];
        if (o.entityKey >= 2 && r.modified && !r.modification.standard) {
          key += "(" + r.modification.code + ")";
          nearMatch = false;   // Helico's sequence API cannot represent modifications. Keep their exact identity.
        } else key += chains[c][w];
      }
      if (o.entityKey == 4) key = "#" + std::to_string(c);   // (nucleo1: every polymer chain its own entity)
      int entity = -1;
      for (size_t k = 0; k < entityKeys.size(); ++k) {
        if (entityKeys[k] == key || (nearMatch && !proteinReps[k].empty() && helicoSameEntity(proteinReps[k], chains[c]))) {
          entity = (int)k;
          break;
        }
      }
      if (entity < 0) {
        entity = (int)entityKeys.size();
        entityKeys.push_back(key);
        if (o.entityKey == 3) proteinReps.emplace_back(nearMatch ? std::string_view(chains[c]) : std::string_view{});
      }
      int copy = copiesSeen[entity]++;
      for (size_t w = 0; w < chains[c].size(); ++w) {
        idAsym[residue] = (int)c; idEntity[residue] = entity; idSym[residue] = copy; withinChain[residue] = (int)w;
        ++residue;
      }
    }
  }
  b.tokens = tokens;
  // boltz2 keeps every atom of a one-token modified residue (a 5' GTP has 32): the batch's tokens are as wide as the largest
  if (o.modifiedAsOneToken && o.wideTokens)
    for (auto& r : residues) if (r.modified) b.dense = std::max(b.dense, ((int)r.modification.atoms.size() + 7) / 8 * 8);
  const int DENSE = b.dense;
  b.aatype.assign(tokens, 0); b.refPos.assign(tokens * DENSE * 3, 0); b.refMask.assign(tokens * DENSE, 0);
  b.refElement.assign(tokens * DENSE, 0); b.refCharge.assign(tokens * DENSE, 0); b.refAtomNameChars.assign(tokens * DENSE * 4, 0);
  b.refSpaceUid.assign(tokens * DENSE, 0); b.residueIndex.assign(tokens, 0); b.tokenIndex.assign(tokens, 0);
  b.asymId.assign(tokens, 0); b.entityId.assign(tokens, 0); b.symId.assign(tokens, 0); b.seqMask.assign(tokens, 0);
  std::vector<int> realAtoms, pseudoBetaSlot(tokens, -1);
  b.residueOfToken.assign(tokens, -1);
  auto setAtom = [&](int flat, int element, double charge, double x, double y, double z) {
    b.refMask[flat] = 1; b.refElement[flat] = element; b.refCharge[flat] = (float)charge;
    b.refPos[flat * 3] = (float)x; b.refPos[flat * 3 + 1] = (float)y; b.refPos[flat * 3 + 2] = (float)z;
  };
  auto setToken = [&](int token, int aatype, int number, int asym, int entity, int sym, int residue) {
    b.aatype[token] = aatype; b.residueIndex[token] = number; b.tokenIndex[token] = token + 1;
    b.asymId[token] = asym; b.entityId[token] = entity; b.symId[token] = sym; b.seqMask[token] = 1;
    b.residueOfToken[token] = residue;
  };
  int token = 0, space = 0;
  for (int residue = 0; residue < residueCount; ++residue) {
    const Residue& R = residues[residue];
    int asym = idAsym[residue] + 1, entity = idEntity[residue] + 1, sym = idSym[residue] + 1, number = withinChain[residue] + 1;
    if (!R.modified) {
      int aatype = R.kind == "protein" ? aatypeFor(R.code) : parentAatype(R.kind, R.code);
      setToken(token, aatype, number, asym, entity, sym, residue);
      const std::vector<ConformerAtom>* atoms;
      if (R.kind == "protein") {
        bool standard = R.code != 'X';
        if (standard) { standard = false; for (auto& e : proteinConformers()) if (e.code == R.code) standard = true; }
        atoms = o.ccdUnknownResidue && !standard ? (R.terminal ? &unkCcdConformer().terminal : &unkCcdConformer().internal)
                                                 : &conformerFor(R.code, R.terminal);
      }
      else {
        const ConformerEntry* e = nucleicEntry(R.kind, R.code);
        atoms = e ? (R.terminal ? &e->terminal : &e->internal) : &conformerFor('X', false);
      }
      for (auto& a : *atoms) {
        if (o.ccdUnknownResidue == 2 && aatype == UNK_AATYPE && std::string(a.name) == "CG") continue;
        int flat = token * DENSE + a.slot;
        setAtom(flat, a.element, a.charge, a.x, a.y, a.z);
        std::string name = a.name;
        for (int c = 0; c < 4; ++c) b.refAtomNameChars[flat * 4 + c] = c < (int)name.size() ? (unsigned char)name[c] - 32 : 0;
        realAtoms.push_back(flat);
      }
      bool purine = R.code == 'A' || R.code == 'G';
      const ConformerAtom* beta = nullptr;
      if (R.kind == "protein") {
        for (auto& a : *atoms) if (std::string(a.name) == "CB") { beta = &a; break; }
        if (!beta) for (auto& a : *atoms) if (std::string(a.name) == "CA") { beta = &a; break; }
      } else {
        for (auto& a : *atoms) if (std::string(a.name) == (purine ? "C4" : "C2")) { beta = &a; break; }
        // (nucleo1: N and DN, which have no base, on their C1' - Nucleo's distogram_rep_atom_mask)
        if (!beta && o.nucleicUnknownRepC1) for (auto& a : *atoms) if (std::string(a.name) == "C1'") { beta = &a; break; }
      }
      if (beta) pseudoBetaSlot[token] = beta->slot;
      else if (!atoms->empty() && !(R.kind != "protein" && number == 1 && (o.terminalAtoms == 1 || o.terminalAtoms == 3)))
        pseudoBetaSlot[token] = (*atoms)[0].slot;      // (AF3's first held atom; masked at a dropped 5' OP3: featurise.js)
      for (int s = 0; s < DENSE; ++s) b.refSpaceUid[token * DENSE + s] = space;
      ++space; ++token;
      continue;
    }
    const Component& M = R.modification;
    int uid = space++;
    if (o.modifiedAsOneToken) {
      ModifiedSpan span{token, 1, M.code, residue, M.atoms, M.bonds, true};
      b.modifiedSpans.push_back(span);
      // (the chain's unknown, as genuine Boltz-2's get_unk_token: a nucleic chain's 30, a DNA one's DN row added - featurise.js)
      setToken(token, o.atomizedUnknownRestype != 0 ? (R.kind != "protein" ? 30 : UNK_AATYPE) : parentAatype(R.kind, R.code), number, asym, entity, sym, residue);
      auto slotOf = [&](size_t k) { return (int)k; };   // (compacted, as genuine Boltz-2 lists them: featurise.js)
      for (size_t atom = 0; atom < M.atoms.size(); ++atom) {
        const CompAtom& s = M.atoms[atom];
        int slotHere = slotOf(atom);
        if (slotHere >= DENSE) {
          fprintf(stderr, "%s: atom %s is past the token's %d slots and is dropped\n",
                  M.code.c_str(), s.name.c_str(), DENSE);
          continue;
        }
        int flat = token * DENSE + slotHere;
        setAtom(flat, s.element, s.charge, s.x, s.y, s.z);
        writeAtomName(b.refAtomNameChars, flat, s.name, s.element, o.atomizedElementNames);
        realAtoms.push_back(flat);
      }
      // (its representative atom is its first, as genuine Boltz-2's atom_center/atom_disto 0: featurise.js)
      int firstHeld = 0;
      while (firstHeld < DENSE - 1 && !b.refMask[token * DENSE + firstHeld]) ++firstHeld;
      pseudoBetaSlot[token] = firstHeld;
      for (int s = 0; s < DENSE; ++s) b.refSpaceUid[token * DENSE + s] = uid;
      ++token;
      continue;
    }
    b.modifiedSpans.push_back({token, (int)M.atoms.size(), M.code, residue, M.atoms, M.bonds, false, M.standard});
    for (size_t atom = 0; atom < M.atoms.size(); ++atom) {
      const CompAtom& s = M.atoms[atom];
      setToken(token, M.standard ? parentAatype(R.kind, R.code)
                      : o.ccdRestype ? ccdRestype(M)
                      : o.modifiedProteinLetter ? proteinLetterAatype(M.oneLetter)
                      : o.atomizedUnknownRestype == 2 || o.atomizedUnknownRestype == 4 || ((o.atomizedUnknownRestype == 1 || o.atomizedUnknownRestype == 3) && R.kind == "protein") ? UNK_AATYPE
                      : o.atomizedUnknownRestype == 3 ? (chaiNucleic(M.code) ? 30 : UNK_AATYPE) : parentAatype(R.kind, R.code),
               number, asym, entity, sym, residue);
      int flat = token * DENSE;
      setAtom(flat, s.element, s.charge, s.x, s.y, s.z);
      writeAtomName(b.refAtomNameChars, flat, s.name, s.element, o.atomizedElementNames);
      realAtoms.push_back(flat);
      pseudoBetaSlot[token] = 0;
      for (int k = 0; k < DENSE; ++k) b.refSpaceUid[token * DENSE + k] = uid;
      ++token;
    }
  }

  int asym = (int)chains.size();
  int polymerEntities = 0;
  for (int e : idEntity) polymerEntities = std::max(polymerEntities, e + 1);
  std::vector<std::string> entityOfLigand;
  std::map<int, int> copiesOfEntity;
  int ligandToken = polymerTokens;
  std::vector<int> ligandStart;
  std::vector<std::string> ligandIdentity;   // (each ligand's entity key, for rf3's bonded units below)
  auto partsOf = [](const Component& l) {
    return l.residues.empty() ? std::vector<CompPart>{{l.code, 0, (int)l.atoms.size()}} : l.residues;
  };
  for (size_t index = 0; index < ligands.size(); ++index) {
    const auto& ligand = ligands[index];
    ++asym;
    ligandStart.push_back(ligandToken);
    auto parts = partsOf(ligand);
    const bool oneToken = freeResidue(index);
    for (auto& part : parts) {
      if (oneToken) { b.ligandSpans.push_back({ligandToken, 1, part.code, {}}); break; }
      LigandSpan span{ligandToken + part.from, part.count, part.code, {}};
      for (auto& bd : ligand.bonds)
        if (bd.from >= part.from && bd.from < part.from + part.count) span.bonds.push_back({bd.from - part.from, bd.to - part.from, bd.order});
      b.ligandSpans.push_back(span);
    }
    // (the entity is the ligand as the job gives it, before a declared bond takes a leaving atom from one copy: AF3,
    // Protenix and Boltz keep every copy of a job entry one entity - 9sql's seven cacodylates, 9yrb's eight NAGs)
    const Component& given = index < o.ligands.size() ? o.ligands[index] : ligand;
    std::string identity = given.code + "|" + std::to_string(given.atoms.size()) + "|";
    for (size_t k = 0; k < given.atoms.size(); ++k)
      identity += (k ? "," : "") + std::to_string(given.atoms[k].element) + ":" + jsNumber(given.atoms[k].charge);
    identity += "|";
    for (size_t k = 0; k < given.bonds.size(); ++k)
      identity += (k ? "," : "") + std::to_string(given.bonds[k].from) + "-" + std::to_string(given.bonds[k].to) + ":" + std::to_string(given.bonds[k].order);
    int entity = -1;
    for (size_t k = 0; k < entityOfLigand.size(); ++k) if (entityOfLigand[k] == identity) entity = (int)k;
    if (entity < 0) { entity = (int)entityOfLigand.size(); entityOfLigand.push_back(identity); }
    ligandIdentity.push_back(identity);
    int copy = ++copiesOfEntity[entity];
    std::vector<int> uidOfPart;
    for (size_t p = 0; p < parts.size(); ++p) uidOfPart.push_back(space++);
    if (oneToken) {
      const int t = ligandToken++;
      setToken(t, ccdRestype(ligand), 1, asym, polymerEntities + entity + 1, copy, -1);
      // (its centre a polymer residue's: CB, CA for a glycine, C4 for a purine and C2 for a pyrimidine, else its first atom)
      const std::string kind = ccdKind(ligand);
      const bool purine = ligand.code == "A" || ligand.code == "G" || ligand.code == "DA" || ligand.code == "DG";
      const std::string centre = kind == "protein" ? (ligand.code == "GLY" ? "CA" : "CB") : purine ? "C4" : "C2";
      for (int k = 0; k < (int)ligand.atoms.size(); ++k) {
        const CompAtom& s = ligand.atoms[k];
        setAtom(t * DENSE + k, s.element, s.charge, s.x, s.y, s.z);
        writeAtomName(b.refAtomNameChars, t * DENSE + k, s.name, s.element, false);
        realAtoms.push_back(t * DENSE + k);
        if (k == 0 || s.name == centre) pseudoBetaSlot[t] = k;
      }
      std::fill_n(b.refSpaceUid.begin() + t * DENSE, DENSE, uidOfPart[0]);
      continue;
    }
    for (size_t atom = 0; atom < ligand.atoms.size(); ++atom) {
      int t = ligandToken + (int)atom;
      const CompAtom& s = ligand.atoms[atom];
      int part = 0;
      for (size_t p = 0; p < parts.size(); ++p)
        if ((int)atom >= parts[p].from && (int)atom < parts[p].from + parts[p].count) { part = (int)p; break; }
      b.aatype[t] = UNK_AATYPE; b.residueIndex[t] = part + 1; b.tokenIndex[t] = t + 1;
      if (o.atomizedUnknownRestype == 4 && !ligand.smiles)   // (openbind0 types every token by its residue name: a free GLU's too)
        for (const char* kind : {"protein", "rna", "dna"})
          if (char letter = parentLetter(parts[part].code, kind)) b.aatype[t] = parentAatype(kind, letter);
      if (o.ligandResidueRestype && !ligand.smiles) b.aatype[t] = residueNameRestype(parts[part].code);   // (rosettafold3: featurise.js)
      b.asymId[t] = asym; b.entityId[t] = polymerEntities + entity + 1; b.symId[t] = copy; b.seqMask[t] = 1;
      int flat = t * DENSE;
      setAtom(flat, s.element, s.charge, s.x, s.y, s.z);
      writeAtomName(b.refAtomNameChars, flat, s.name, s.element, o.atomizedElementNames);
      realAtoms.push_back(flat);
      pseudoBetaSlot[t] = 0;
      for (int k = 0; k < DENSE; ++k) b.refSpaceUid[t * DENSE + k] = uidOfPart[part];
    }
    ligandToken += (int)ligand.atoms.size();
  }

  b.outputAsymId = b.asymId;
  struct Group { int base; const std::vector<CompBond>* bonds; };
  std::vector<Group> bondedGroups;
  for (auto& span : b.modifiedSpans) if (!span.oneToken) bondedGroups.push_back({span.from, &span.bonds});
  for (size_t k = 0; k < ligands.size(); ++k) if (!freeResidue(k)) bondedGroups.push_back({ligandStart[k], &ligands[k].bonds});
  int chainCount = (int)chains.size();
  auto globalResidue = [&](const BondEnd& e) {
    int global = e.residue - 1;
    for (int before = 0; before < e.asym; ++before) global += (int)chains[before].size();
    return global;
  };
  auto tokenOfEndpoint = [&](const BondEnd& e, const std::string& where) -> int {
    if (e.asym < 0) throw std::runtime_error(where + ": chain " + std::to_string(e.asym) + " is not one this batch has");
    if (e.asym >= chainCount) {
      int li = e.asym - chainCount;
      if (li >= (int)ligands.size()) throw std::runtime_error(where + ": no chain " + std::to_string(e.asym));
      const Component& ligand = ligands[li];
      auto parts = partsOf(ligand);
      const CompPart* part = parts.size() == 1 ? &parts[0] : (e.residue - 1 >= 0 && e.residue - 1 < (int)parts.size() ? &parts[e.residue - 1] : nullptr);
      if (!part) throw std::runtime_error(where + ": " + ligand.code + " has no residue " + std::to_string(e.residue));
      for (int k = 0; k < part->count; ++k)
        if (e.hasAtom && ligand.atoms[part->from + k].name == e.atom) return ligandStart[li] + part->from + k;
      throw std::runtime_error(where + ": " + part->code + " has no atom " + (e.hasAtom ? e.atom : "undefined"));
    }
    if (e.residue < 1 || e.residue > (int)chains[e.asym].size())
      throw std::runtime_error(where + ": residue " + std::to_string(e.residue) + " is past the end of chain " + std::to_string(e.asym));
    const int global = globalResidue(e);
    const ModifiedSpan* span = nullptr;
    for (auto& s : b.modifiedSpans) if (s.residue == global) { span = &s; break; }
    if (!span) {
      for (int t = 0; t < tokens; ++t) if (b.residueOfToken[t] == global) {
        // ...and a named atom must be one the token has (featurise.js)
        if (e.hasAtom && !e.atom.empty()) {
          bool found = false;
          for (int k = 0; k < DENSE && !found; ++k) {
            const int flat = t * DENSE + k;
            if (b.refMask[flat] == 0) continue;
            std::string name;
            for (int c = 0; c < 4; ++c) { int v = b.refAtomNameChars[flat * 4 + c]; if (v >= 0 && v < 64) name += (char)(v + 32); }
            while (!name.empty() && name.back() == ' ') name.pop_back();
            while (!name.empty() && name.front() == ' ') name.erase(name.begin());
            found = name == e.atom;
          }
          if (!found) throw std::runtime_error(where + ": " + std::string(1, residues[global].code) + " " + std::to_string(e.residue) + " has no atom " + e.atom);
        }
        return t;
      }
      throw std::runtime_error(where + ": residue " + std::to_string(e.residue) + " has no token");
    }
    if (span->oneToken) return span->from;
    for (size_t k = 0; k < span->atoms.size(); ++k) if (e.hasAtom && span->atoms[k].name == e.atom) return span->from + (int)k;
    throw std::runtime_error(where + ": " + span->code + " has no atom " + (e.hasAtom ? e.atom : "undefined"));
  };
  // each family's rule for the declared bonds (featurise.js, af3-any-model 964990e)
  struct Resolved { int from, to, order; bool bothWays; };
  std::vector<Resolved> declared;
  auto isLigandEnd = [&](const BondEnd& e) { return e.asym >= chainCount; };
  auto isModifiedEnd = [&](const BondEnd& e) {
    const int global = globalResidue(e);
    for (auto& s : b.modifiedSpans) if (s.residue == global && !s.standard) return true;   // (rf3's atomised standard one is not)
    return false;
  };
  auto modelPosition = [&](const BondEnd& e) {
    auto it = o.modelResidueNumbers.find(e.asym + 1);
    return it == o.modelResidueNumbers.end() ? e.residue : it->second.at(e.residue - 1);
  };
  auto linearPolymerBackbone = [&](const BondEnd& a, const BondEnd& c) {
    if (a.asym != c.asym || std::abs(modelPosition(a) - modelPosition(c)) != 1 || !a.hasAtom || !c.hasAtom) return false;
    const BondEnd& earlier = a.residue < c.residue ? a : c;
    const BondEnd& later = a.residue < c.residue ? c : a;
    const auto& kind = kinds[a.asym];
    return kind == "protein" ? earlier.atom == "C" && later.atom == "N" :
           (kind == "dna" || kind == "rna") && earlier.atom == "O3'" && later.atom == "P";
  };
  auto isAtomizedPolymerEnd = [&](const BondEnd& e, bool includeStandard = false) {
    if (isLigandEnd(e)) return false;
    const int global = globalResidue(e);
    for (auto& s : b.modifiedSpans) if (s.residue == global && !s.oneToken && (includeStandard || !s.standard)) return true;
    return false;
  };
  // Protenix types each residue's atoms by its CCD _chem_comp.type, so a NON-POLYMER cap such as ACE inside a protein
  // chain is a LIGAND, and its link to the chain a polymer-ligand bond the bond feature keeps
  // (protenix/data/core/parser.py:2545-2570; featurizer.py:483-498)
  auto isCcdLigandEnd = [&](const BondEnd& e) {
    if (isLigandEnd(e)) return true;
    const int global = globalResidue(e);
    const auto& kind = residues[global].modification.type;
    return (o.annotated && kind == "PEPTIDE-LIKE") || (!kind.empty() && kind.find("PEPTIDE") == std::string::npos &&
           kind.find("DNA") == std::string::npos && kind.find("RNA") == std::string::npos);
  };
  // Protenix/Mol/OpenDDE remove continuous polymer bonds from the network. Only the
  // canonical backbone is implicit in relative positions; refuse other authored links.
  auto polymerKind = [&](const BondEnd& e) {
    if (isLigandEnd(e)) return 0;
    const int global = globalResidue(e);
    if (!residues[global].modified) return kinds[e.asym] == "protein" ? 1 : 2;
    const auto& type = residues[global].modification.type;
    if (type.find("PEPTIDE") != std::string::npos && type != "PEPTIDE-LIKE") return 1;
    return type.find("DNA") != std::string::npos || type.find("RNA") != std::string::npos ? 2 : 0;
  };
  // (a declared bond between two adjacent residues of one polymer chain that is not their backbone link:
  // colabfold-jax's _filter_continuous_polymer_bonds refuses it - a coordination bond in every job; a covalent one is
  // refused here only from an annotated structure, a JSON job's being dropped from the features, as it was)
  auto refuseAdjacentPolymerBond = [&](const BondEnd& f, const BondEnd& t, const std::string& where) {
    if (o.declaredPolymerBonds == 2 && !isLigandEnd(f) && !isLigandEnd(t) && f.asym == t.asym &&
        std::abs(modelPosition(f) - modelPosition(t)) == 1 && polymerKind(f) && polymerKind(t) &&
        (polymerKind(f) != polymerKind(t) || !linearPolymerBackbone(f, t)))
      throw std::runtime_error("Protenix/Mol1/OpenDDE cannot represent an explicit non-backbone bond between adjacent polymer residues (" + where + ")");
  };
  // (a coordination bond's endpoints are resolved as a covalent bond's are, and refused in the same words - numbered
  // after the covalent bonds - though no feature reads one: colabfold-jax refuses a bad metalc endpoint for every model)
  for (size_t i = 0; i < o.coordinationBonds.size(); ++i) {
    const std::string where = "bond " + std::to_string(o.bonds.size() + i + 1);
    tokenOfEndpoint(o.coordinationBonds[i].from, where + " from");
    tokenOfEndpoint(o.coordinationBonds[i].to, where + " to");
    refuseAdjacentPolymerBond(o.coordinationBonds[i].from, o.coordinationBonds[i].to, where);
  }
  for (size_t i = 0; i < o.bonds.size(); ++i) {
    std::string where = "bond " + std::to_string(i + 1);
    const BondEnd &f = o.bonds[i].from, &t = o.bonds[i].to;
    const int from = tokenOfEndpoint(f, where + " from"), to = tokenOfEndpoint(t, where + " to");
    // Sequence inputs leave backbone links implicit only at adjacent model positions.
    // Project only their neural bond features; retain the complete o.bonds graph.
    if (o.annotated && (o.declaredBondFeature || o.declaredPolymerBonds == 1) &&
        i < o.topologyCovalentBonds.size() && o.topologyCovalentBonds[i] &&
        i < o.topologySingleBonds.size() && o.topologySingleBonds[i] &&
        f.asym == t.asym && !isLigandEnd(f) && f.hasAtom && t.hasAtom) {
      const auto &a = residues[globalResidue(f)], &c = residues[globalResidue(t)];
      if (implicitBackboneLink(kinds[f.asym], a.code, c.code, a.modified, c.modified,
                               modelPosition(f), f.atom, modelPosition(t), t.atom)) continue;
    }
    if (o.declaredBondFeature) {
      if (b.declaredBondMatrix.empty()) b.declaredBondMatrix.assign((size_t)tokens * tokens, 0);
      b.declaredBondMatrix[(size_t)from * tokens + to] = 1;
    }
    const bool fl = isLigandEnd(f), tl = isLigandEnd(t);
    if (o.annotated) refuseAdjacentPolymerBond(f, t, where);
    const bool rf3Topology = o.declaredPolymerBonds == 3 && i < o.topologyCovalentBonds.size() && o.topologyCovalentBonds[i];
    const bool rf3Atomized = rf3Topology && (isAtomizedPolymerEnd(f, true) || isAtomizedPolymerEnd(t, true));
    if (rf3Topology && !fl && !tl && from != to && !rf3Atomized &&
        !(i < o.topologySingleBonds.size() && o.topologySingleBonds[i] && linearPolymerBackbone(f, t)))
      throw std::runtime_error("RoseTTAFold3 cannot encode annotated link between two standard residue tokens (" + where + ")");
    bool added;
    if (fl && tl) added = false;
    else if (fl || tl) added = o.declaredPolymerBonds != 0 && isModifiedEnd(fl ? t : f);   // (AF3's own; a rule adds it both ways)
    else if (o.annotatedPolymerBonds && i < o.topologyCovalentBonds.size() && o.topologyCovalentBonds[i] &&
             (f.asym != t.asym || f.residue != t.residue) && from != to &&
             (!linearPolymerBackbone(f, t) || isAtomizedPolymerEnd(f) || isAtomizedPolymerEnd(t))) added = false;
    else if (o.atomizedTopologyBonds && i < o.topologyCovalentBonds.size() && o.topologyCovalentBonds[i] &&
             (f.asym != t.asym || f.residue != t.residue) && from != to) {
      if (isAtomizedPolymerEnd(f, true) && isAtomizedPolymerEnd(t, true)) added = true;
      else if (!linearPolymerBackbone(f, t))
        throw std::runtime_error("OpenBind cannot encode annotated noncanonical polymer link: both endpoints must be atomized (" + where + ")");
      else continue;
    }
    else if (o.ccdLigandBackboneBonds && (isCcdLigandEnd(f) || isCcdLigandEnd(t))) added = true;
    else if (o.declaredPolymerBonds == 1) added = true;
    else if (o.declaredPolymerBonds == 2 && !(f.asym == t.asym && std::abs(modelPosition(f) - modelPosition(t)) <= 1)) added = true;
    else if (rf3Atomized) added = true;
    else if (o.declaredPolymerBonds == 3 && (isModifiedEnd(f) || isModifiedEnd(t))) added = true;   // (rf3: from a modified residue)
    else continue;
    if (added && from == to) continue;
    declared.push_back({from, to, 5, added});
  }
  // protenix and OpenDDE bond a terminal ACE or NME cap to its chain (_add_bonds_to_terminal_residues), and keep that as
  // a token bond, declared or not
  if (o.ccdLigandBackboneBonds)
    for (auto& s : b.modifiedSpans) {
      const int chain = chainOfResidue[s.residue], at = withinChain[s.residue], last = (int)chains[chain].size() - 1;
      const int first = s.code == "ACE" && at == 0 ? s.residue : s.code == "NME" && at == last ? s.residue - 1 : -1;
      if (first < 0 || last < 1 || kinds[chain] != "protein") continue;
      auto tokenOf = [&](int residue, const char* atom) {
        const int t = (int)(std::find(b.residueOfToken.begin(), b.residueOfToken.end(), residue) - b.residueOfToken.begin());
        if (!residues[residue].modified) return t;
        const auto& atoms = residues[residue].modification.atoms;
        for (size_t k = 0; k < atoms.size(); ++k) if (atoms[k].name == atom) return t + (int)k;
        return -1;
      };
      const int from = tokenOf(first, "C"), to = tokenOf(first + 1, "N");
      if (from >= 0 && to >= 0) declared.push_back({from, to, 1, true});
    }
  // rf3's charges at a declared bond: atomworks 3.0.4's link chemistry (rf3_link_chemistry.h; featurise.js
  // declaredBondCharge, twin for twin)
  if (o.declaredBondCharge && !o.bonds.empty()) {
    auto label = [](int asym) {
      std::string text;
      for (int at = asym; at >= 0; at = (int)std::floor(at / 26.0) - 1) text = std::string(1, (char)(65 + at % 26)) + text;
      return text;
    };
    struct Described {
      int asym, number; std::string code; const CompGraph* graph; std::string kind; int length;
      std::vector<std::pair<std::string, std::vector<int>>> slots;   // (atom name, its live dense slots)
    };
    auto addSlot = [](Described& d, const std::string& name, int flat) {
      for (auto& [n, v] : d.slots) if (n == name) { v.push_back(flat); return; }
      d.slots.push_back({name, {flat}});
    };
    std::map<std::string, CompGraph> standardGraphs;
    auto describe = [&](int asym, int number, Described& d) -> bool {
      d.asym = asym; d.number = number; d.length = 0; d.graph = nullptr;
      if (asym >= chainCount) {
        const int k = asym - chainCount;
        if (k >= (int)ligands.size()) return false;
        const Component& ligand = ligands[k];
        auto parts = partsOf(ligand);
        if (parts.size() != 1 && (number < 1 || number > (int)parts.size())) return false;
        const CompPart& part = parts.size() == 1 ? parts[0] : parts[number - 1];
        // (the component's graph as the job gave it: the leaving atoms a bond removes are still in it)
        const Component& whole = k < (int)o.ligands.size() ? o.ligands[k] : ligand;
        const CompGraph* graph = whole.residues.empty() ? &whole.graph
            : (number - 1 >= 0 && number - 1 < (int)whole.residues.size() ? &whole.residues[number - 1].graph
               : whole.residues.size() == 1 ? &whole.residues[0].graph : nullptr);
        if (!graph || graph->names.empty()) return false;
        d.code = part.code.empty() ? ligand.code : part.code; d.graph = graph; d.kind = "ligand";
        for (int at = 0; at < part.count; ++at) addSlot(d, ligand.atoms[part.from + at].name, (ligandStart[k] + part.from + at) * DENSE);
        return true;
      }
      if (number < 1 || number > (int)chains[asym].size()) return false;
      BondEnd e; e.asym = asym; e.residue = number;
      const int global = globalResidue(e);
      d.kind = residues[global].kind; d.length = (int)chains[asym].size();
      const ModifiedSpan* span = nullptr;
      for (auto& sp : b.modifiedSpans) if (sp.residue == global) { span = &sp; break; }
      if (span) {
        if (span->oneToken || residues[global].modification.graph.names.empty()) return false;
        d.code = residues[global].modification.code; d.graph = &residues[global].modification.graph;
        for (size_t at = 0; at < span->atoms.size(); ++at) addSlot(d, span->atoms[at].name, (span->from + (int)at) * DENSE);
        return true;
      }
      const std::string standard = standardCode(residues[global].kind, residues[global].code);
      if (standard.empty() || !standardComponentTexts().count(standard)) return false;
      if (!standardGraphs.count(standard)) standardGraphs[standard] = parseCcdComponent(standardComponentTexts().at(standard)).graph;
      d.code = standard; d.graph = &standardGraphs[standard];
      for (int token = 0; token < tokens; ++token) {
        if (b.residueOfToken[token] != global) continue;
        for (int slot = 0; slot < DENSE; ++slot) {
          const int flat = token * DENSE + slot;
          if (b.refMask[flat] == 0) continue;
          std::string name;
          for (int c = 0; c < 4; ++c) { int v = b.refAtomNameChars[flat * 4 + c]; if (v >= 0 && v < 64) name += (char)(v + 32); }
          while (!name.empty() && name.back() == ' ') name.pop_back();
          while (!name.empty() && name.front() == ' ') name.erase(name.begin());
          addSlot(d, name, flat);
        }
      }
      return true;
    };
    std::vector<LinkResidue> linkResidues;
    std::vector<Described> described;
    std::vector<std::pair<std::pair<int, int>, int>> index;   // ((asym, number), residue or -1), insertion order
    auto residueOf = [&](int asym, int number) {
      for (auto& [key, r] : index) if (key.first == asym && key.second == number) return r;
      Described d;
      if (!describe(asym, number, d)) { index.push_back({{asym, number}, -1}); return -1; }
      const CompGraph& graph = *d.graph;
      LinkResidue lr;
      lr.code = d.code; lr.names = graph.names; lr.leaving = graph.leaving; lr.finite = d.kind == "ligand";
      for (auto& e : graph.elements) lr.elements.push_back(upper(e));
      lr.charges = graph.charges.size() == graph.names.size() ? graph.charges : std::vector<int>(graph.names.size(), 0);
      for (size_t k = 0; k < graph.bonds.size(); ++k) {
        const auto& [x, y, order] = graph.bonds[k];
        const auto fx = std::find(graph.names.begin(), graph.names.end(), x), fy = std::find(graph.names.begin(), graph.names.end(), y);
        if (fx == graph.names.end() || fy == graph.names.end()) continue;
        const int value = order == "SING" ? 1 : order == "DOUB" ? 2 : order == "TRIP" ? 3 : order == "QUAD" ? 4 : 1;
        lr.bonds.push_back({(int)(fx - graph.names.begin()), (int)(fy - graph.names.begin()), value,
                            k < graph.aromatic.size() && graph.aromatic[k]});
      }
      const int r = (int)linkResidues.size();
      linkResidues.push_back(std::move(lr));
      described.push_back(std::move(d));
      index.push_back({{asym, number}, r});
      return r;
    };
    auto atomOf = [&](int r, const std::string& name) {
      const auto& names = linkResidues[r].names;
      const auto f = std::find(names.begin(), names.end(), name);
      return f == names.end() ? -1 : (int)(f - names.begin());
    };
    std::vector<LinkBond> links;
    for (auto& bond : o.bonds) {
      const BondEnd &from = bond.from, &to = bond.to;
      if (!from.hasAtom || from.atom.empty() || !to.hasAtom || to.atom.empty()) continue;
      if (from.asym == to.asym && from.residue == to.residue) continue;   // (within one residue: no link)
      const int ra = residueOf(from.asym, from.residue), rb = residueOf(to.asym, to.residue);
      if (ra < 0 || rb < 0) continue;   // (not in the batch, or a ligand with no CCD graph)
      const int xa = atomOf(ra, from.atom), xb = atomOf(rb, to.atom);
      if (xa < 0 || xb < 0)
        throw std::runtime_error("rosettafold3: a declared bond names " + label(from.asym) + "/" + std::to_string(from.residue) + "/"
                                 + from.atom + " - " + label(to.asym) + "/" + std::to_string(to.residue) + "/" + to.atom
                                 + ", an atom its component does not have");
      // (the job's bondedAtomOrders: "?" inferred, "arom" refused - atomworks' bonds.py, colabfold-jax _declared_bond_charge)
      if (bond.linkOrder < 0)
        throw std::runtime_error("rosettafold3: bond order 'arom' on " + label(from.asym) + "/" + std::to_string(from.residue) + "/"
                                 + from.atom + " - " + label(to.asym) + "/" + std::to_string(to.residue) + "/" + to.atom
                                 + " is not one atomworks takes (sing, doub, trip, quad, or ? / . to infer it)");
      const int order = bond.linkOrder == 0 ? inferLinkOrder(linkResidues[ra], from.atom, linkResidues[rb], to.atom) : bond.linkOrder;
      links.push_back({ra, xa, rb, xb, order});
    }
    if (!links.empty()) {
      // (the polymer links of every linked polymer residue: the leaving groups they take - H2, OXT - are in the product)
      const auto snapshot = index;
      for (auto& [key, r] : snapshot) {
        if (r < 0) continue;
        const int asym = described[r].asym, number = described[r].number, length = described[r].length;
        const std::string kind = described[r].kind;
        if (kind == "ligand") continue;
        const bool nucleic = kind == "dna" || kind == "rna";
        const std::string first = nucleic ? "P" : "N", last = nucleic ? "O3'" : "C";
        const std::tuple<int, std::string, std::string> sides[2] = {{number - 1, first, last}, {number + 1, last, first}};
        for (auto& [other, mine, theirs] : sides) {
          if (other < 1 || other > length) continue;
          const int q = residueOf(asym, other);
          if (q < 0) continue;
          const int x = atomOf(r, mine), y = atomOf(q, theirs);
          if (x >= 0 && y >= 0) links.push_back({r, x, q, y, 1});
        }
      }
      for (auto& [r, name, charge] : linkProductCharges(linkResidues, links))
        for (auto& [n, flats] : described[r].slots)
          if (n == name) for (int flat : flats) b.refCharge[flat] = (float)charge;
    }
  }
  // boltz2's one-token modified residue: one self-bond, its last bond's order (featurise.js selfBonds)
  std::vector<std::pair<int, int>> selfBonds;
  for (auto& span : b.modifiedSpans)
    if (span.oneToken && !span.bonds.empty()) selfBonds.push_back({span.from, span.bonds.back().order});
  bool anyBond = !declared.empty() || !selfBonds.empty();
  for (auto& g : bondedGroups) if (!g.bonds->empty()) anyBond = true;
  if (anyBond) {
    b.hasBonds = true;
    b.bondMatrix.assign((size_t)tokens * tokens, 0);
    b.bondOrderMatrix.assign((size_t)tokens * tokens, 0);
    auto set = [&](int i, int j, int order) {
      b.bondMatrix[(size_t)i * tokens + j] = 1;
      b.bondOrderMatrix[(size_t)i * tokens + j] = (float)order;
    };
    for (auto& g : bondedGroups)
      for (auto& bd : *g.bonds) {
        set(g.base + bd.from, g.base + bd.to, bd.order);
        if (o.symmetriseBonds) set(g.base + bd.to, g.base + bd.from, bd.order);
      }
    for (auto& d : declared) {
      set(d.from, d.to, d.order);
      if (o.symmetriseBonds || d.bothWays) set(d.to, d.from, d.order);
    }
    if (o.atomizedBackboneBonds) {
      for (auto& span : b.modifiedSpans) {
        auto slotOf = [&](const std::string& name) {
          for (size_t k = 0; k < span.atoms.size(); ++k) if (span.atoms[k].name == name) return (int)k;
          return -1;
        };
        bool nucleic = residues[span.residue].kind != "protein";
        if (nucleic && o.atomizedBackboneBonds == 3) continue;
        int nitrogen = slotOf(nucleic ? "P" : "N"), carbon = slotOf(nucleic ? "O3'" : "C");
        auto sameChain = [&](int r) { return r >= 0 && r < residueCount && chainOfResidue[r] == chainOfResidue[span.residue]; };
        auto link = [&](int a, int c) {
          if (a < 0 || c < 0 || a >= tokens || c >= tokens) return;
          b.bondMatrix[(size_t)a * tokens + c] = 1; b.bondMatrix[(size_t)c * tokens + a] = 1;
          b.bondOrderMatrix[(size_t)a * tokens + c] = 1; b.bondOrderMatrix[(size_t)c * tokens + a] = 1;
        };
        auto spanOf = [&](int r) -> const ModifiedSpan* {
          for (auto& s : b.modifiedSpans) if (s.residue == r) return &s;
          return nullptr;
        };
        const bool both = o.atomizedBackboneBonds == 2;
        if (!both && nitrogen >= 0 && sameChain(span.residue - 1) && spanOf(span.residue - 1) == nullptr) link(span.from - 1, span.from + nitrogen);
        if (carbon >= 0 && sameChain(span.residue + 1) && (!both || spanOf(span.residue + 1) != nullptr)) {
          const ModifiedSpan* next = spanOf(span.residue + 1);
          int into = 0;
          if (next) {
            into = -1;
            for (size_t k = 0; k < next->atoms.size(); ++k) if (next->atoms[k].name == (nucleic ? "P" : "N")) { into = (int)k; break; }
          }
          if (into >= 0) link(span.from + carbon, span.from + span.count + into);
        }
      }
    }
    b.bondMatrix[0] = 0;
    b.bondOrderMatrix[0] = 0;
    for (auto& [token, order] : selfBonds) {   // (after the (0, 0) reset)
      b.bondMatrix[(size_t)token * tokens + token] = 1;
      b.bondOrderMatrix[(size_t)token * tokens + token] = (float)order;
    }
  }

  atomGathers(b, realAtoms, pseudoBetaSlot, o.paddedAtomKeys, o.qblockAtomKeys);

  // ---- the MSA
  const auto& extra = o.msa;
  bool duplicateQuery = extra.empty() && o.duplicateQueryRow;
  int sequences = 1 + (int)extra.size() + (duplicateQuery ? 1 : 0);
  b.sequences = sequences;
  b.msa.assign((size_t)sequences * tokens, 0);
  b.msaMask.assign((size_t)sequences * tokens, 1);
  b.deletionMatrix.assign((size_t)sequences * tokens, 0);
  // rf3: ligand chains a declared bond joins are one unit (atomworks' pn_unit): one asym_id - the first chain's - and an
  // entity of their own; its copy is numbered below with every unit's (featurise.js)
  if (o.atomizeLigandBonded && ligands.size() > 1) {
    const int base = (int)chains.size(), L = (int)ligands.size();
    std::vector<int> root(L);
    for (int k = 0; k < L; ++k) root[k] = k;
    std::function<int(int)> find = [&](int k) { return root[k] == k ? k : (root[k] = find(root[k])); };
    bool merged = false;
    for (auto& bond : o.bonds) {
      int a = bond.from.asym - base, c = bond.to.asym - base;
      if (a < 0 || c < 0 || a >= L || c >= L || a == c) continue;
      int ra = find(a), rc = find(c);
      if (ra != rc) { root[std::max(ra, rc)] = std::min(ra, rc); merged = true; }
    }
    if (merged) {
      std::map<int, std::string> keyOf;
      for (int k = 0; k < L; ++k) { int r = find(k); keyOf[r] += (keyOf[r].empty() ? "" : std::string("\x01")) + ligandIdentity[k]; }
      std::vector<std::string> keys; std::map<int, int> unitEntity;
      for (int k = 0; k < L; ++k) {
        if (find(k) != k) continue;
        int e = -1;
        for (size_t q = 0; q < keys.size(); ++q) if (keys[q] == keyOf[k]) e = (int)q;
        if (e < 0) { e = (int)keys.size(); keys.push_back(keyOf[k]); }
        unitEntity[k] = polymerEntities + e + 1;
      }
      for (int k = 0; k < L; ++k) {
        int r = find(k), from = ligandStart[k], to = from + (int)ligands[k].atoms.size();
        for (int t = from; t < to; ++t) { b.asymId[t] = b.asymId[ligandStart[r]]; b.entityId[t] = unitEntity[r]; }
      }
    }
  }
  // rf3: a residue a declared bond ties to a ligand moves into the ligand's unit (atomworks'
  // flag_and_reassign_covalent_modifications). Only polymer-ligand links assign it - a peptide bond declared at the same
  // residue neither moves it back nor consumes a copy - and a residue bridging two ligands takes the unit of its LAST
  // declared polymer-ligand bond (atomworks reassigns at each bond, in the job's order) (featurise.js)
  if (o.atomizeLigandBonded && !ligandBonded.empty()) {
    std::vector<int> residueStart; { int at = 0; for (auto& c : chains) { residueStart.push_back(at); at += (int)c.size(); } }
    std::map<int, int> destinations;
    for (const auto& mv : ligandBonded) {
      const int ligandAt = mv.ligand - (int)chains.size();   // (the unit it joins: its ligand's asym_id, merged above or not)
      destinations[residueStart[mv.chain] + mv.position - 1] =
          ligandAt >= 0 && ligandAt < (int)ligandStart.size() ? b.asymId[ligandStart[ligandAt]] : mv.ligand + 1;
    }
    for (auto& span : b.modifiedSpans) {
      auto it = destinations.find(span.residue);
      if (it != destinations.end()) std::fill_n(b.asymId.begin() + span.from, span.count, it->second);
    }
  }
  // rf3 numbers its units as atomworks does (encoding.py): a unit is its pn_unit_iid - a chain's id with "_1", and a
  // ligand unit its member chains' ids sorted, each with "_1", joined by commas - and asym_id is the unit's rank among
  // every unit, sym_id its rank among the units of its entity, both by the iid AS TEXT. So a homodimer given as B, A is
  // asym and copy 2, 1, a moved residue is a copy of its entity under the ligand's iid, and a chain whose every residue
  // moved leaves no copy behind. A chain with no id (a --sequence input) is named as atomworks names one: the first of
  // A, B, ..., Z, AA, ... no other chain holds (featurise.js)
  if (o.atomizeLigandBonded) {
    const int units = (int)(chains.size() + ligands.size());
    std::vector<std::string> ids(o.chainIds.begin(), o.chainIds.begin() + std::min((int)o.chainIds.size(), units));
    ids.resize(units);
    auto label = [](int a) { std::string s; for (long at = a; at >= 0; at = at / 26 - 1) s.insert(s.begin(), (char)('A' + at % 26)); return s; };
    int next = 0;
    for (auto& id : ids)
      if (id.empty()) {
        std::string l;
        do { l = label(next++); } while (std::find(ids.begin(), ids.end(), l) != ids.end());
        id = l;
      }
    std::map<int, std::vector<std::string>> members;   // a ligand unit's asym_id here -> its chains' ids
    for (int k = 0; k < (int)ligands.size(); ++k)
      if (!ligands[k].atoms.empty()) members[b.asymId[ligandStart[k]]].push_back(ids[chains.size() + k]);
    std::map<int, std::string> nameOf;
    for (int a = 0; a < units; ++a) nameOf[a + 1] = ids[a] + "_1";
    for (auto& unit : members) {
      std::sort(unit.second.begin(), unit.second.end());
      std::string name;
      for (const auto& id : unit.second) name += (name.empty() ? "" : ",") + id + "_1";
      nameOf[unit.first] = name;
    }
    std::vector<std::string> name(tokens);
    for (int t = 0; t < tokens; ++t) name[t] = nameOf.at(b.asymId[t]);
    std::vector<std::string> every(name);
    std::map<int, std::vector<std::string>> ofEntity;
    for (int t = 0; t < tokens; ++t) ofEntity[b.entityId[t]].push_back(name[t]);
    auto ranked = [](std::vector<std::string>& v) { std::sort(v.begin(), v.end()); v.erase(std::unique(v.begin(), v.end()), v.end()); };
    auto rank = [](const std::vector<std::string>& v, const std::string& x) { return (int)(std::lower_bound(v.begin(), v.end(), x) - v.begin()) + 1; };
    ranked(every);
    for (auto& entity : ofEntity) ranked(entity.second);
    for (int t = 0; t < tokens; ++t) { b.asymId[t] = rank(every, name[t]); b.symId[t] = rank(ofEntity[b.entityId[t]], name[t]); }
  }
  std::vector<int> queryRow = b.aatype;
  // (ccdRestype changes the token's restype, not the alignment: the query row keeps the chain's own residue)
  if (o.ccdRestype || ((o.atomizedUnknownRestype == 1 || o.atomizedUnknownRestype == 3 || o.atomizedUnknownRestype == 4) && !o.atomizedUnknownMsa))
    for (auto& span : b.modifiedSpans) {
      // (genuine Boltz-2's one-token residue reads the protein unknown in the query row: featurise.js)
      int parent = span.oneToken ? UNK_AATYPE : parentAatype(residues[span.residue].kind, residues[span.residue].code);
      for (int at = 0; at < span.count; ++at) queryRow[span.from + at] = parent;
    }
  if (o.modifiedProteinLetter)   // (intellifold2: its query row, and so its profile)
    for (auto& span : b.modifiedSpans)
      for (int at = 0; at < span.count; ++at) queryRow[span.from + at] = proteinLetterAatype(residues[span.residue].modification.oneLetter);
  for (int t = polymerTokens; t < tokens; ++t)   // (boltz2: protein UNK; rosettafold3: the token's restype)
    queryRow[t] = o.ligandResidueRestype ? b.aatype[t] : o.ligandMsaUnk ? UNK_AATYPE : MSA_GAP;
  std::copy(queryRow.begin(), queryRow.end(), b.msa.begin());
  if (duplicateQuery) std::copy(queryRow.begin(), queryRow.end(), b.msa.begin() + tokens);
  std::vector<int> msaColumnOfToken(tokens, -1);
  std::vector<char> nucleicToken(tokens, 0);
  for (int t = 0; t < tokens; ++t) {
    int r = b.residueOfToken[t];
    if (r < 0) continue;
    msaColumnOfToken[t] = msaColumnOfResidue[r];
    if (residues[r].kind != "protein") nucleicToken[t] = 1;
  }
  int unpairedFrom = o.hasUnpairedFrom ? o.unpairedFrom : (extra.empty() ? 0 : 1);
  b.pairedRows = unpairedFrom;
  std::vector<char> unknownEverywhere(tokens, 0);
  if (o.atomizedUnknownMsa)
    for (auto& span : b.modifiedSpans) std::fill(unknownEverywhere.begin() + span.from, unknownEverywhere.begin() + span.from + span.count, 1);
  int nucleicRow = unpairedFrom;
  for (int row = 0; row < (int)extra.size(); ++row) {
    size_t base = (size_t)(row + 1) * tokens;
    const std::vector<uint8_t>* deletions = row < (int)o.deletionMatrix.size() ? &o.deletionMatrix[row] : nullptr;
    bool own = row + 1 == nucleicRow;
    for (int t = 0; t < tokens; ++t) {
      int column = msaColumnOfToken[t];
      if (column < 0 && nucleicToken[t]) { b.msa[base + t] = own ? b.aatype[t] : MSA_GAP; continue; }
      b.msa[base + t] = unknownEverywhere[t] ? queryRow[t]
                      : column < 0 ? MSA_GAP : (column < (int)extra[row].size() ? extra[row][column] : MSA_GAP);
      if (deletions) b.deletionMatrix[base + t] = column < 0 ? 0 : std::min<int>(column < (int)deletions->size() ? (*deletions)[column] : 0, 127);   // (AF3's int8)
    }
  }
  // boltz2's and rf3's alignment is the protein chains' (featurise.js proteinOnlyMsa): a nucleic chain gap past the
  // query, a row that was only a nucleic chain's dropped; and boltz2 keeps no deletion (zeroDeletions).
  // (rf3's RNA rows come in afterwards, with its own pool: rf3_pool.h)
  if (o.proteinOnlyMsa) {
    for (int row = 1; row < sequences; ++row)
      for (int t = 0; t < polymerTokens; ++t)
        if (nucleicToken[t]) { b.msa[(size_t)row * tokens + t] = MSA_GAP; b.deletionMatrix[(size_t)row * tokens + t] = 0; }
    if (sequences > 1) {
      std::vector<int> keep{0};
      for (int row = 1; row < sequences; ++row) {
        bool gap = true;
        for (int t = 0; t < tokens && gap; ++t) gap = b.msa[(size_t)row * tokens + t] == MSA_GAP;
        if (!gap) keep.push_back(row);
      }
      if ((int)keep.size() < sequences) {
        auto take = [&](auto& v) {
          std::remove_reference_t<decltype(v)> out((size_t)keep.size() * tokens);
          for (size_t at = 0; at < keep.size(); ++at)
            std::copy(v.begin() + (size_t)keep[at] * tokens, v.begin() + (size_t)(keep[at] + 1) * tokens, out.begin() + at * tokens);
          v.swap(out);
        };
        take(b.msa); take(b.msaMask); take(b.deletionMatrix);
        sequences = (int)keep.size(); b.sequences = sequences;
      }
    }
  }
  if (o.zeroDeletions) std::fill(b.deletionMatrix.begin(), b.deletionMatrix.end(), 0.f);
  bool useProfileRows = !o.profileMsa.empty();
  b.profile.assign((size_t)tokens * RESTYPES, 0);
  b.deletionMean.assign(tokens, 0);
  int profileDepth = !useProfileRows ? std::max(1, sequences - unpairedFrom) : std::max(1, (int)o.profileMsa.size());
  auto codeAt = [&](int row, int t) -> int {
    if (!useProfileRows) return b.msa[(size_t)(unpairedFrom + row) * tokens + t];
    int column = msaColumnOfToken[t];
    if (column < 0) return MSA_GAP;
    if (row >= (int)o.profileMsa.size()) return -1;
    return unknownEverywhere[t] ? queryRow[t] : o.profileMsa[row][column];
  };
  auto deletionAt = [&](int row, int t) -> double {
    if (!useProfileRows) return b.deletionMatrix[(size_t)(unpairedFrom + row) * tokens + t];
    int column = msaColumnOfToken[t];
    if (column < 0) return 0;
    if (row >= (int)o.profileDeletionMatrix.size() || column >= (int)o.profileDeletionMatrix[row].size()) return 0;
    return o.profileDeletionMatrix[row][column];
  };
  auto ownProfile = [&](int t) { return nucleicToken[t] && (msaColumnOfToken[t] < 0 || o.proteinOnlyMsa); };
  std::map<int, int> depthOfChain;
  for (int t = 0; t < polymerTokens; ++t) {
    if (ownProfile(t) || msaColumnOfToken[t] < 0 || unknownEverywhere[t]) continue;
    int chain = chainOfResidue[b.residueOfToken[t]];
    int deepest = depthOfChain.count(chain) ? depthOfChain[chain] : 1;
    for (int row = profileDepth - 1; row >= deepest; --row) {
      int code = codeAt(row, t);
      if (code >= 0 && code != MSA_GAP) { deepest = row + 1; break; }
    }
    depthOfChain[chain] = deepest;
  }
  auto depthOf = [&](int t) {
    if (t < polymerTokens && b.residueOfToken[t] >= 0) {
      auto it = depthOfChain.find(chainOfResidue[b.residueOfToken[t]]);
      return it == depthOfChain.end() ? profileDepth : it->second;
    }
    return profileDepth;
  };
  for (int t = 0; t < tokens; ++t) {
    if (ownProfile(t)) continue;
    int depth = depthOf(t);
    // counted, then divided once, as AF3's compute_msa_profile counts (a float add of 1/depth a row drifts by ~1e-4 at
    // depth 10k); the deletion sum likewise
    std::vector<long> counts(RESTYPES, 0); double deletions = 0;
    for (int row = 0; row < depth; ++row) {
      int code = codeAt(row, t);
      if (code >= 0 && code < RESTYPES) ++counts[code];
      deletions += deletionAt(row, t);
    }
    for (int k = 0; k < RESTYPES; ++k) if (counts[k]) b.profile[(size_t)t * RESTYPES + k] = (float)((double)counts[k] / depth);
    b.deletionMean[t] = (float)(deletions / depth);
  }
  for (int t = 0; t < tokens; ++t) if (ownProfile(t)) b.profile[(size_t)t * RESTYPES + queryRow[t]] = 1;
  if (o.ligandMsaUnk)   // (a ligand's profile UNK's one-hot: featurise.js)
    for (int t = polymerTokens; t < tokens; ++t) {
      std::fill(b.profile.begin() + (size_t)t * RESTYPES, b.profile.begin() + (size_t)(t + 1) * RESTYPES, 0.f);
      b.profile[(size_t)t * RESTYPES + (o.ligandResidueRestype ? queryRow[t] : UNK_AATYPE)] = 1;
    }
  // boltz2's profile and deletion mean over every distinct row, keyed on the protein columns (featurise.js)
  if (o.profileOverAllRows) {
    std::vector<int> proteinTokens;
    for (int t = 0; t < polymerTokens; ++t) if (!nucleicToken[t]) proteinTokens.push_back(t);
    std::set<std::vector<int>> seen;
    std::vector<int> rows;
    // (the query as its alignments spell it is seen from row 1 on: a block's copy of it is no row - featurise.js)
    std::vector<int> letters;
    for (int t : proteinTokens)
      letters.push_back(b.residueOfToken[t] >= 0 ? parentAatype(residues[b.residueOfToken[t]].kind, residues[b.residueOfToken[t]].code)
                                                 : b.msa[t]);
    for (int row = 0; row < sequences; ++row) {
      std::vector<int> key;
      for (int t : proteinTokens) key.push_back(b.msa[(size_t)row * tokens + t]);
      if (row == 1) seen.insert(letters);
      if (!seen.insert(key).second) continue;
      rows.push_back(row);
    }
    std::fill(b.profile.begin(), b.profile.end(), 0.f);
    std::fill(b.deletionMean.begin(), b.deletionMean.end(), 0.f);
    for (int row : rows)
      for (int t = 0; t < tokens; ++t) {
        int code = b.msa[(size_t)row * tokens + t];
        if (code >= 0 && code < RESTYPES) {
          float& p = b.profile[(size_t)t * RESTYPES + code];
          p = (float)((double)p + 1.0 / (double)rows.size());
        }
        b.deletionMean[t] = (float)((double)b.deletionMean[t] + b.deletionMatrix[(size_t)row * tokens + t] / (double)rows.size());
      }
  }
  // a self-MSA is the query once, for the dedupeSelfMsa families: every row the query, one row (featurise.js)
  if (o.queryOnce && sequences > 1) {
    bool self = true;
    for (size_t at = tokens; at < (size_t)sequences * tokens && self; ++at) self = b.msa[at] == b.msa[at % tokens];
    if (self) {
      sequences = 1; b.sequences = 1;
      b.msa.resize(tokens); b.msaMask.resize(tokens); b.deletionMatrix.resize(tokens);
    }
  }
  // (a one-token modified residue whose profile is just the parent's one-hot reads UNK's, as genuine Boltz-2: featurise.js)
  for (auto& span : b.modifiedSpans) {
    if (!span.oneToken) continue;
    int parent = parentAatype(residues[span.residue].kind, residues[span.residue].code);
    size_t row = (size_t)span.from * RESTYPES;
    float total = 0;
    for (int k = 0; k < RESTYPES; ++k) total += b.profile[row + k];
    if (b.profile[row + parent] == 1.f && total == 1.f) { b.profile[row + parent] = 0; b.profile[row + UNK_AATYPE] = 1; }
  }
  // opendde's and protenix's MSA on a non-protein token: a ligand UNK in every row and its profile, a nucleic chain's
  // all-gap rows its query (featurise.js, af3-any-model's _native_nonprotein_msa)
  if (o.nativeNonproteinMsa) {
    for (int row = 0; row < sequences; ++row)
      std::fill(b.msa.begin() + (size_t)row * tokens + polymerTokens, b.msa.begin() + (size_t)(row + 1) * tokens, UNK_AATYPE);
    for (int t = polymerTokens; t < tokens; ++t) {
      std::fill(b.profile.begin() + (size_t)t * RESTYPES, b.profile.begin() + (size_t)(t + 1) * RESTYPES, 0.f);
      b.profile[(size_t)t * RESTYPES + UNK_AATYPE] = 1;
    }
    std::vector<int> chainOrder; std::map<int, std::vector<int>> nucleicChains;
    for (int t = 0; t < polymerTokens; ++t) {
      int r = b.residueOfToken[t];
      if (r < 0 || residues[r].kind == "protein") continue;
      int chain = chainOfResidue[r];
      if (!nucleicChains.count(chain)) chainOrder.push_back(chain);
      nucleicChains[chain].push_back(t);
    }
    for (int chain : chainOrder) {
      const auto& ts = nucleicChains[chain];
      for (int row = 1; row < sequences; ++row) {
        size_t base = (size_t)row * tokens;
        bool gap = true;
        for (int t : ts) if (b.msa[base + t] != MSA_GAP) { gap = false; break; }
        if (gap) for (int t : ts) b.msa[base + t] = b.msa[t];
      }
    }
  }
  // OpenBind-0's MSA has no DNA (featurise.js dnaGapMsa): a DNA chain gap in every row, DNA and ligand profiles zero
  if (o.dnaGapMsa) {
    auto dna = [&](int t) { return t < polymerTokens && b.residueOfToken[t] >= 0 && residues[b.residueOfToken[t]].kind == "dna"; };
    bool otherPolymer = false;
    for (int t = 0; t < tokens; ++t) {
      if (t >= polymerTokens || dna(t)) {
        std::fill(b.profile.begin() + (size_t)t * RESTYPES, b.profile.begin() + (size_t)(t + 1) * RESTYPES, 0.f);
        if (dna(t)) b.deletionMean[t] = 0;
      } else otherPolymer = true;
    }
    for (int row = 0; row < sequences; ++row)
      for (int t = 0; t < polymerTokens; ++t)
        if (dna(t)) { b.msa[(size_t)row * tokens + t] = MSA_GAP; b.deletionMatrix[(size_t)row * tokens + t] = 0; }
    if (!otherPolymer && sequences > 1) {
      sequences = 1; b.sequences = 1;
      b.msa.resize(tokens); b.msaMask.resize(tokens); b.deletionMatrix.resize(tokens);
    }
  }
  // the predicted-atom mask: the reference's, but for chai1's unplaced leaving groups (featurise.js unresolvedMask)
  b.predDenseAtomMask = b.refMask;
  if (o.unresolvedLeavingAtoms) {
    auto groups = declaredLigandLeavingAtoms((int)chains.size(), ligands, o);
    int base = polymerTokens;
    for (size_t k = 0; k < ligands.size(); ++k) {
      for (int atom : groups[k]) b.predDenseAtomMask[(size_t)(base + atom) * DENSE] = 0;
      base += (int)ligands[k].atoms.size();
    }
  }

  b.displayAtomNameChars = b.refAtomNameChars;
  if (o.atomizedElementNames) {
    auto restore = [&](int base, const std::vector<CompAtom>& atoms) {
      for (size_t at = 0; at < atoms.size(); ++at) writeAtomName(b.displayAtomNameChars, (base + (int)at) * DENSE, atoms[at].name, atoms[at].element, false);
    };
    for (auto& span : b.modifiedSpans) restore(span.from, span.atoms);
    int base = polymerTokens;
    for (auto& l : ligands) { restore(base, l.atoms); base += (int)l.atoms.size(); }
  }

  // a token that is not atomised takes the table's position of each atom its residue's entry names (featurise.js)
  static const char* NAMES[] = { "ALA", "ARG", "ASN", "ASP", "CYS", "GLN", "GLU", "GLY", "HIS", "ILE", "LEU", "LYS", "MET",
                                 "PHE", "PRO", "SER", "THR", "TRP", "TYR", "VAL", "UNK", "-", "A", "G", "C", "U", "DA", "DG",
                                 "DC", "DT", "N" };
  std::map<std::pair<int, int>, int> share;
  for (int t = 0; t < tokens; ++t) share[{ b.asymId[t], b.residueIndex[t] }] += 1;
  auto overrideConformer = [&](int t, const std::vector<RawConformer>& table) {
    if (share[{ b.asymId[t], b.residueIndex[t] }] > 1) return;
    if (b.aatype[t] < 0 || b.aatype[t] > 30) return;
    // (boltz2's one-token modified residue reads UNK or N but keeps its own conformer, whole)
    if (b.residueOfToken[t] >= 0 && residues[b.residueOfToken[t]].modified) return;
    const RawConformer* entry = nullptr;
    for (auto& e : table) if (std::string(e.residue) == NAMES[b.aatype[t]]) entry = &e;
    if (!entry) return;
    for (int k = 0; k < DENSE; ++k) {
      const int flat = t * DENSE + k;
      if (b.refMask[flat] == 0) continue;
      std::string name;
      for (int c = 0; c < 4; ++c) { int v = b.refAtomNameChars[flat * 4 + c]; if (v >= 0 && v < 64) name += (char)(v + 32); }
      while (!name.empty() && name.back() == ' ') name.pop_back();
      while (!name.empty() && name.front() == ' ') name.erase(name.begin());
      for (auto& a : entry->atoms) if (name == a.name) {
        b.refPos[flat * 3] = (float)a.x; b.refPos[flat * 3 + 1] = (float)a.y; b.refPos[flat * 3 + 2] = (float)a.z;
        break;
      }
    }
  };
  // chai1: every standard residue on chai-lab's conformer; protenix2, mol1, opendde: on Protenix's CCD cache's one;
  // boltz2: the last conformer group's on Boltz-2's stored one, raw - or, with its sets, every residue's drawn from the
  // ten Boltz-2 stores (one uniform a residue in token order, the fold's seed). The tables go in before the centring,
  // which skips boltz2's raw last group (featurise.js)
  if (o.chaiConformers) for (int t = 0; t < tokens; ++t) overrideConformer(t, chai1Conformers());
  if (o.protenixConformers) for (int t = 0; t < tokens; ++t) overrideConformer(t, protenixConformers());
  // helico: every standard residue on its CCD entry's ideal coordinates, matched by atom name (Helico's data.py
  // to_features reads pdbx_model_Cartn_*_ideal for each residue it tokenises); the centring below as for any family.
  // The entries are the ones this featuriser carries (tables.inc standardComponentTexts, the same text LocalFold's
  // standard-components.js holds) - never fetched, so a fold needs no network and both sides read one text
  if (o.ccdIdealConformers) {
    std::map<std::string, Component> entries;
    for (int t = 0; t < tokens; ++t) {
      if (share[{ b.asymId[t], b.residueIndex[t] }] > 1 || b.aatype[t] < 0 || b.aatype[t] > 30) continue;
      const std::string code = NAMES[b.aatype[t]];
      if (!standardComponentTexts().count(code)) continue;     // (UNK, N, DN, the gap: no entry, the shared conformer kept)
      auto it = entries.find(code);
      // Helico centers the retained atoms once, after removing leaving atoms.
      // Rounding the full component first can change relative coordinates by 0.001 A.
      if (it == entries.end())
        it = entries.emplace(code, parseCcdComponent(standardComponentTexts().at(code), false, CcdCoordinates::RawIdeal)).first;
      for (int k = 0; k < DENSE; ++k) {
        const int flat = t * DENSE + k;
        if (b.refMask[flat] == 0) continue;
        std::string name;
        for (int c = 0; c < 4; ++c) { int v = b.refAtomNameChars[flat * 4 + c]; if (v >= 0 && v < 64) name += (char)(v + 32); }
        while (!name.empty() && name.back() == ' ') name.pop_back();
        while (!name.empty() && name.front() == ' ') name.erase(name.begin());
        for (auto& a : it->second.atoms) if (name == a.name) {
          b.refPos[flat * 3] = (float)a.x; b.refPos[flat * 3 + 1] = (float)a.y; b.refPos[flat * 3 + 2] = (float)a.z;
          break;
        }
      }
    }
  }
  if (o.intellifold2Conformers) for (int t = 0; t < tokens; ++t) overrideConformer(t, intellifold2Conformers());
  if (o.esmfold2Conformers) {   // (esmfold2: biohub's ccd.pkl, as-is - a ligand it lists too, one atom a token)
    for (int t = 0; t < tokens; ++t) overrideConformer(t, esmfold2Conformers());
    for (auto& span : b.ligandSpans) {
      const RawConformer* entry = nullptr;
      for (auto& c : esmfold2Conformers()) if (span.code == c.residue) { entry = &c; break; }
      if (!entry) continue;
      for (int t = span.from; t < span.from + span.count; ++t)
        for (int slot = 0; slot < DENSE; ++slot) {
          int flat = t * DENSE + slot;
          if (b.refMask[flat] == 0) continue;
          std::string name;
          for (int c = 0; c < 4; ++c) { int v = b.refAtomNameChars[flat * 4 + c]; if (v >= 0 && v < 64) name += (char)(v + 32); }
          while (!name.empty() && name.back() == ' ') name.pop_back();
          while (!name.empty() && name.front() == ' ') name.erase(name.begin());
          for (auto& a : entry->atoms) if (name == a.name) {
            b.refPos[flat * 3] = (float)a.x; b.refPos[flat * 3 + 1] = (float)a.y; b.refPos[flat * 3 + 2] = (float)a.z;
            break;
          }
        }
    }
  }
  bool rawLastAny = false; int rawLast = 0;
  Uniform boltzUniform(o.conformerSeed);   // (boltz2's draw: the conformers, then each group's rotation and translation)
  if (o.rawLastConformer) {
    for (int slot = 0; slot < tokens * DENSE; ++slot)
      if (b.refMask[slot] != 0) { rawLast = rawLastAny ? std::max(rawLast, b.refSpaceUid[slot]) : b.refSpaceUid[slot]; rawLastAny = true; }
    if (o.boltz2ConformerSets) {
      Uniform& uniform = boltzUniform;
      std::map<std::pair<int, int>, int> drawn;
      for (int t = 0; t < tokens; ++t) {
        if (b.aatype[t] < 0 || b.aatype[t] > 30) continue;
        const RawConformerSet* sets = nullptr;
        for (auto& e : boltz2ConformerSets()) if (std::string(e.residue) == NAMES[b.aatype[t]]) sets = &e;
        std::pair<int, int> key{ b.asymId[t], b.residueIndex[t] };
        if (!sets || share[key] > 1) continue;
        if (!drawn.count(key)) drawn[key] = std::min((int)sets->sets.size() - 1, (int)std::floor(uniform() * (double)sets->sets.size()));
        overrideConformer(t, std::vector<RawConformer>{ { sets->residue, sets->sets[drawn[key]] } });
      }
    } else {
      for (int t = 0; rawLastAny && t < tokens; ++t) {
        bool inLast = false;
        for (int k = 0; k < DENSE && !inLast; ++k) inLast = b.refMask[t * DENSE + k] != 0 && b.refSpaceUid[t * DENSE + k] == rawLast;
        if (inLast) overrideConformer(t, boltz2RawConformers());
      }
    }
  }


  if (o.centreRefConformers) {
    std::map<int, std::array<double, 4>> sums;
    std::vector<int> order;
    for (int slot = 0; slot < tokens * DENSE; ++slot) {
      if (b.refMask[slot] == 0) continue;
      int uid = b.refSpaceUid[slot];
      auto& e = sums[uid];
      e[0] += b.refPos[slot * 3]; e[1] += b.refPos[slot * 3 + 1]; e[2] += b.refPos[slot * 3 + 2]; e[3] += 1;
    }
    for (int slot = 0; slot < tokens * DENSE; ++slot) {
      if (b.refMask[slot] == 0 || (rawLastAny && b.refSpaceUid[slot] == rawLast)) continue;
      auto it = sums.find(b.refSpaceUid[slot]);
      if (it == sums.end() || it->second[3] == 0) continue;
      auto& e = it->second;
      b.refPos[slot * 3] = (float)((double)b.refPos[slot * 3] - e[0] / e[3]);
      b.refPos[slot * 3 + 1] = (float)((double)b.refPos[slot * 3 + 1] - e[1] / e[3]);
      b.refPos[slot * 3 + 2] = (float)((double)b.refPos[slot * 3 + 2] - e[2] / e[3]);
    }
  }

  // boltz2: genuine Boltz-2 rotates and moves each centred group (center_random_augmentation: a uniform random rotation,
  // then N(0, 1) per axis), all but the raw last one - four normals (a quaternion) and three (the shift) a group in
  // ascending ref_space_uid, Box-Muller, on from the conformer draw (featurise.js: unrotated, 6MRR pLDDT 84.4 not 96.5)
  if (o.boltz2ConformerSets && o.rawLastConformer) {
    auto normal = [&]() { double u1 = boltzUniform(), u2 = boltzUniform();
                          return std::sqrt(-2 * jsmath::log(u1)) * jsmath::cos(2 * 3.141592653589793 * u2); };
    std::set<int> uids;
    for (int slot = 0; slot < tokens * DENSE; ++slot)
      if (b.refMask[slot] != 0 && !(rawLastAny && b.refSpaceUid[slot] == rawLast)) uids.insert(b.refSpaceUid[slot]);
    std::map<int, std::array<double, 12>> motion;
    for (int uid : uids) {
      double a = normal(), bq = normal(), c = normal(), d = normal();
      const double n = std::sqrt(a * a + bq * bq + c * c + d * d);
      a /= n; bq /= n; c /= n; d /= n;
      std::array<double, 12> m{a * a + bq * bq - c * c - d * d, 2 * (bq * c - a * d), 2 * (bq * d + a * c),
                               2 * (bq * c + a * d), a * a - bq * bq + c * c - d * d, 2 * (c * d - a * bq),
                               2 * (bq * d - a * c), 2 * (c * d + a * bq), a * a - bq * bq - c * c + d * d, 0, 0, 0};
      m[9] = normal(); m[10] = normal(); m[11] = normal();
      motion[uid] = m;
    }
    for (int slot = 0; slot < tokens * DENSE; ++slot) {
      if (b.refMask[slot] == 0 || (rawLastAny && b.refSpaceUid[slot] == rawLast)) continue;
      const auto& m = motion[b.refSpaceUid[slot]];
      const double x = b.refPos[slot * 3], y = b.refPos[slot * 3 + 1], z = b.refPos[slot * 3 + 2];
      b.refPos[slot * 3] = (float)(m[0] * x + m[1] * y + m[2] * z + m[9]);
      b.refPos[slot * 3 + 1] = (float)(m[3] * x + m[4] * y + m[5] * z + m[10]);
      b.refPos[slot * 3 + 2] = (float)(m[6] * x + m[7] * y + m[8] * z + m[11]);
    }
  }

  // each conformer turned by a uniform random rotation and moved, as every reference but Boltz-2's (above) and chai-1's
  // and IntelliFold-2's (their own) does at inference: 1 (opendde, protenix2, mol1) Protenix's random_transform, centred,
  // Rotation.random(), U(-1, 1) per axis; 2 (alphafold3, rosettafold3, openbind0) AF3's random_augmentation - centred
  // here if the family does not already centre - a uniform rotation, N(0, 1) per axis. Four normals (a quaternion,
  // Box-Muller) then three draws a reference space, ascending ref_space_uid, from the fold's seed (featurise.js)
  // 3 (intellifold2): ONE rotation and N(0, 1) shift for the whole ref_pos, uncentred - its featurizer's
  // center_random_augmentation(ref_pos[None], ..., centering=False), a single draw over every atom
  if (o.translateConformers == 3) {
    Uniform uniform(o.conformerSeed);
    auto normal = [&]() { double u1 = uniform(), u2 = uniform();
                          return std::sqrt(-2 * jsmath::log(u1)) * jsmath::cos(2 * 3.141592653589793 * u2); };
    double a = normal(), bq = normal(), c = normal(), d = normal();
    const double n = std::sqrt(a * a + bq * bq + c * c + d * d);
    a /= n; bq /= n; c /= n; d /= n;
    const double tx = normal(), ty = normal(), tz = normal();
    const double m[9] = {a * a + bq * bq - c * c - d * d, 2 * (bq * c - a * d), 2 * (bq * d + a * c),
                         2 * (bq * c + a * d), a * a - bq * bq + c * c - d * d, 2 * (c * d - a * bq),
                         2 * (bq * d - a * c), 2 * (c * d + a * bq), a * a - bq * bq - c * c + d * d};
    for (int slot = 0; slot < tokens * DENSE; ++slot) {
      if (b.refMask[slot] == 0) continue;
      const double x = b.refPos[slot * 3], y = b.refPos[slot * 3 + 1], z = b.refPos[slot * 3 + 2];
      b.refPos[slot * 3] = (float)(m[0] * x + m[1] * y + m[2] * z + tx);
      b.refPos[slot * 3 + 1] = (float)(m[3] * x + m[4] * y + m[5] * z + ty);
      b.refPos[slot * 3 + 2] = (float)(m[6] * x + m[7] * y + m[8] * z + tz);
    }
  } else if (o.translateConformers != 0) {
    std::set<int> uids;
    for (int slot = 0; slot < tokens * DENSE; ++slot) if (b.refMask[slot] != 0) uids.insert(b.refSpaceUid[slot]);
    if (o.translateConformers == 2 && !o.centreRefConformers) {
      std::map<int, std::array<double, 4>> sums;
      for (int slot = 0; slot < tokens * DENSE; ++slot) {
        if (b.refMask[slot] == 0) continue;
        auto& e = sums[b.refSpaceUid[slot]];
        e[0] += b.refPos[slot * 3]; e[1] += b.refPos[slot * 3 + 1]; e[2] += b.refPos[slot * 3 + 2]; e[3] += 1;
      }
      for (int slot = 0; slot < tokens * DENSE; ++slot) {
        if (b.refMask[slot] == 0) continue;
        auto& e = sums[b.refSpaceUid[slot]];
        for (int k = 0; k < 3; ++k) b.refPos[slot * 3 + k] = (float)((double)b.refPos[slot * 3 + k] - e[k] / e[3]);
      }
    }
    Uniform uniform(o.conformerSeed);
    auto normal = [&]() { double u1 = uniform(), u2 = uniform();
                          return std::sqrt(-2 * jsmath::log(u1)) * jsmath::cos(2 * 3.141592653589793 * u2); };
    std::map<int, std::array<double, 12>> motion;
    for (int uid : uids) {
      double a = normal(), bq = normal(), c = normal(), d = normal();
      const double n = std::sqrt(a * a + bq * bq + c * c + d * d);
      a /= n; bq /= n; c /= n; d /= n;
      const bool gaussian = o.translateConformers == 2;
      const double x = gaussian ? normal() : 2 * uniform() - 1, y = gaussian ? normal() : 2 * uniform() - 1,
                   z = gaussian ? normal() : 2 * uniform() - 1;
      motion[uid] = {a * a + bq * bq - c * c - d * d, 2 * (bq * c - a * d), 2 * (bq * d + a * c),
                     2 * (bq * c + a * d), a * a - bq * bq + c * c - d * d, 2 * (c * d - a * bq),
                     2 * (bq * d - a * c), 2 * (c * d + a * bq), a * a - bq * bq - c * c + d * d, x, y, z};
    }
    for (int slot = 0; slot < tokens * DENSE; ++slot) {
      if (b.refMask[slot] == 0) continue;
      const auto& m = motion[b.refSpaceUid[slot]];
      const double x = b.refPos[slot * 3], y = b.refPos[slot * 3 + 1], z = b.refPos[slot * 3 + 2];
      b.refPos[slot * 3] = (float)(m[0] * x + m[1] * y + m[2] * z + m[9]);
      b.refPos[slot * 3 + 1] = (float)(m[3] * x + m[4] * y + m[5] * z + m[10]);
      b.refPos[slot * 3 + 2] = (float)(m[6] * x + m[7] * y + m[8] * z + m[11]);
    }
  }

  // protenix's add_cano_seq_resname on a ligand: GDP reads G. After the MSA and the conformers, which take it as UNK
  if (o.ccdLigandRestype)
    for (size_t k = 0; k < ligands.size(); ++k)
      for (auto& p : partsOf(ligands[k]))
        if (!freeResidue(k) && !standardComponentTexts().count(p.code))   // (a free residue is one token, typed already)
          std::fill_n(b.aatype.begin() + ligandStart[k] + p.from, p.count, ligands[k].residues.empty() ? ccdRestype(ligands[k]) : ccdRestype(p));
  b.isDna.assign(tokens, 0); b.isRna.assign(tokens, 0); b.isLigand.assign(tokens, 0); b.isModified.assign(tokens, 0);
  for (int t = 0; t < tokens; ++t) {
    int r = b.residueOfToken[t];
    if (r < 0) continue;
    const std::string& kind = kinds[chainOfResidue[r]];
    b.isDna[t] = kind == "dna"; b.isRna[t] = kind == "rna";
  }
  for (auto& s : b.ligandSpans) std::fill(b.isLigand.begin() + s.from, b.isLigand.begin() + s.from + s.count, 1);
  for (size_t k = 0; k < ligands.size(); ++k)   // (it has a residue's frame, and its kind's flag)
    if (freeResidue(k)) { b.isLigand[ligandStart[k]] = 0; b.isDna[ligandStart[k]] = ccdKind(ligands[k]) == "dna"; b.isRna[ligandStart[k]] = ccdKind(ligands[k]) == "rna"; }
  for (auto& s : b.modifiedSpans) std::fill(b.isModified.begin() + s.from, b.isModified.begin() + s.from + s.count, 1);
  for (int r : chainOfResidue) b.chainOfResidue.push_back((float)r);
  // rf3's chiral centres: every CCD stereocentre, each residue's keys in token order as dense slots, a key naming an atom
  // the fold does not place dropped; the signs are the conformer's (af3_extras.h addChiralCentres; featurise.js)
  {
    auto slotOf = [&](int token) {
      std::map<std::string, int> map;
      for (int slot = 0; slot < DENSE; ++slot) {
        const int flat = token * DENSE + slot;
        if (b.refMask[flat] == 0) continue;
        std::string name;
        for (int c = 0; c < 4; ++c) { int v = b.refAtomNameChars[flat * 4 + c]; if (v >= 0 && v < 64) name += (char)(v + 32); }
        while (!name.empty() && name.back() == ' ') name.pop_back();
        while (!name.empty() && name.front() == ' ') name.erase(name.begin());
        map[name] = flat;
      }
      return map;
    };
    auto emit = [&](const std::array<std::string, 4>& names, const std::map<std::string, int>& where) {
      std::array<int, 4> flats{};
      for (int k = 0; k < 4; ++k) { auto it = where.find(names[k]); if (it == where.end()) return; flats[k] = it->second; }
      b.chiralKeys.insert(b.chiralKeys.end(), flats.begin(), flats.end());
    };
    for (int r = 0; r < (int)residues.size(); ++r) {
      const ModifiedSpan* span = nullptr;
      for (auto& sp : b.modifiedSpans) if (sp.residue == r) { span = &sp; break; }
      if (span) {
        if (span->oneToken || !residues[r].modified) continue;
        std::map<std::string, int> where;
        for (size_t k = 0; k < span->atoms.size(); ++k) where[span->atoms[k].name] = (span->from + (int)k) * DENSE;
        const Component& whole = residues[r].modification;
        // (a standard residue rf3 atomised for its ligand bond keeps its own table: the built-in standard components
        // carry no stereo column - featurise.js)
        if (whole.standard) {
          auto st = chiralKeyTable().find(whole.code);
          if (st != chiralKeyTable().end()) for (auto& key : st->second) emit({key[0], key[1], key[2], key[3]}, where);
          continue;
        }
        const std::vector<char> centres = !whole.graph.fromCcd ? std::vector<char>()
            : componentStereoCentres(whole.graph, whole.atoms, 0, (int)whole.atoms.size());
        for (auto& key : chiralKeysOf(whole.atoms, whole.bonds, 0, -1, !whole.graph.fromCcd ? nullptr : &centres))
          emit({whole.atoms[key[0]].name, whole.atoms[key[1]].name, whole.atoms[key[2]].name, whole.atoms[key[3]].name}, where);
        continue;
      }
      int token = -1;
      for (int t = 0; t < tokens; ++t) if (b.residueOfToken[t] == r) { token = t; break; }
      if (token < 0) continue;
      std::string code = standardCode(residues[r].kind, residues[r].code);
      if (code.empty()) code = residues[r].kind == "protein" ? "UNK" : residues[r].kind == "dna" ? "DN" : "N";
      auto it = chiralKeyTable().find(code);
      if (it == chiralKeyTable().end()) continue;
      auto where = slotOf(token);
      for (auto& key : it->second) emit({key[0], key[1], key[2], key[3]}, where);
    }
    for (size_t k = 0; k < ligands.size(); ++k) {
      if (freeResidue(k)) continue;
      const Component& ligand = ligands[k];
      const Component& whole = k < o.ligands.size() ? o.ligands[k] : ligand;
      auto placedParts = partsOf(ligand), wholeParts = partsOf(whole);
      for (size_t p = 0; p < wholeParts.size() && p < placedParts.size(); ++p) {
        std::map<std::string, int> where;
        for (int i = placedParts[p].from; i < placedParts[p].from + placedParts[p].count; ++i) where[ligand.atoms[i].name] = (ligandStart[k] + i) * DENSE;
        const CompGraph& graph = whole.residues.empty() ? whole.graph : wholeParts[p].graph;
        const std::vector<char> centres = !graph.fromCcd ? std::vector<char>()
            : componentStereoCentres(graph, whole.atoms, wholeParts[p].from, wholeParts[p].count);
        for (auto& key : chiralKeysOf(whole.atoms, whole.bonds, wholeParts[p].from, wholeParts[p].count,
                                      !graph.fromCcd ? nullptr : &centres))
          emit({whole.atoms[key[0]].name, whole.atoms[key[1]].name, whole.atoms[key[2]].name, whole.atoms[key[3]].name}, where);
      }
    }
  }
  return b;
}

}  // namespace lf
