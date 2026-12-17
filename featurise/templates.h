// Templates, as the page builds them: web/template-source.js buildTemplate (a PDB or mmCIF chain, aligned to the
// query by a BLOSUM62 local alignment, or mapped by the job's own indices), shared/af3/featurise/
// template-input.js (the dense-24 and atom37 slots, merging), template-features.js (AF3's template geometry -
// pseudo-beta distogram, backbone frames, unit vectors - chai's distogram, rf3's CA histogram, boltz2's 109
// columns) and template-fused-features.js (protenix's 108, and the sparse rows every fused embedder reads).
#pragma once
#include <algorithm>
#include <array>
#include <cmath>
#include <functional>
#include <map>
#include <set>
#include <sstream>
#include <memory>
#include <optional>
#include <regex>
#include <stdexcept>
#include <string>
#include <vector>

#include "ccd.h"
#include "featurise.h"
#include "jsmath.h"
#include "jsnum.h"
#include "tables.h"

namespace lf {

constexpr int GAP_AATYPE = 21, NUM_DENSE = 24;

inline const std::vector<std::string>& atom37Names() {
  static const std::vector<std::string> a = {"N", "CA", "C", "CB", "O", "CG", "CG1", "CG2", "OG", "OG1", "SG", "CD", "CD1", "CD2",
    "ND1", "ND2", "OD1", "OD2", "SD", "CE", "CE1", "CE2", "CE3", "NE", "NE1", "NE2", "OE1", "OE2", "CH2", "NH1", "NH2", "OH", "CZ",
    "CZ2", "CZ3", "NZ", "OXT"};
  return a;
}
inline char oneLetter(const std::string& three) {
  static const std::map<std::string, char> m = {{"ALA", 'A'}, {"ARG", 'R'}, {"ASN", 'N'}, {"ASP", 'D'}, {"CYS", 'C'}, {"GLN", 'Q'},
    {"GLU", 'E'}, {"GLY", 'G'}, {"HIS", 'H'}, {"ILE", 'I'}, {"LEU", 'L'}, {"LYS", 'K'}, {"MET", 'M'}, {"PHE", 'F'}, {"PRO", 'P'},
    {"SER", 'S'}, {"THR", 'T'}, {"TRP", 'W'}, {"TYR", 'Y'}, {"VAL", 'V'}};
  auto it = m.find(three);
  return it == m.end() ? 0 : it->second;
}

// ---------------------------------------------------------------- the structure's residues
struct TemplateResidue {
  std::string number;
  std::string resName;                  // the raw name (template-input.js: a model's template policy reads it)
  bool hasLabel = false; int labelSeq = 0;
  char code = 'X';
  std::vector<std::pair<std::string, std::array<double, 3>>> atoms;   // a Map: the first atom of a name kept
  double confidence = 0;
  int atomCount = 0;
  const std::array<double, 3>* atom(const std::string& name) const {
    for (auto& [n, p] : atoms) if (n == name) return &p;
    return nullptr;
  }
};
struct TemplateStructure {
  bool hasChain = false; std::string chain; std::vector<TemplateResidue> residues; std::string sequence;
  int counted = 0;                      // an mmCIF that lists no sequence: how many residues its chain has (else 0)
  bool hasFullSequence = false;         // policy.boltzOffsets: the chain's full sequence (SEQRES, _entity_poly_seq)
  std::vector<std::string> fullSequence;
};

// a template's policy (template-input.js, dialect.js templatePolicyFor): how a modified residue reads - 0 its parent
// (AF3), 1 an UNK holding its N ("unk_n"), 2 the hit dropped ("drop_hit"), 3 an UNK holding N/CA/C/CB ("unk_restype")
// - and each residue's first altloc where altlocFirst
// - and boltzOffsets: Boltz-2's own alignment of the template to its query (boltzTemplateMap)
struct TemplatePolicy { int modified = 0; bool altlocFirst = false; bool arginines = true; bool seqres = false; bool boltzOffsets = false; };
inline bool isStandardAmino(const std::string& name) {
  static const std::set<std::string> s = {"ALA", "ARG", "ASN", "ASP", "CYS", "GLN", "GLU", "GLY", "HIS", "ILE", "LEU",
                                          "LYS", "MET", "PHE", "PRO", "SER", "THR", "TRP", "TYR", "VAL"};
  return s.count(name) > 0;
}
inline bool keepsHetero(const std::string& name) { return name == "MSE" || modifiedParents().count(name) > 0; }
inline char residueCode(const std::string& name) {
  char one = oneLetter(name);
  if (one) return one;
  if (name == "MSE") return 'M';
  auto it = modifiedParents().find(name);
  if (it != modifiedParents().end()) { char p = oneLetter(it->second); if (p) return p; }
  return 'X';
}
// AF3's fix_mse_residues and fix_arginines (template-input.js finishResidue)
inline void finishResidue(TemplateResidue& r, bool arginines = true) {
  if (r.resName == "MSE" && r.atom("SE") && !r.atom("SD")) {
    std::array<double, 3> se = *r.atom("SE");
    r.atoms.erase(std::find_if(r.atoms.begin(), r.atoms.end(), [](auto& e) { return e.first == "SE"; }));
    r.atoms.push_back({"SD", se});
  }
  if (arginines && r.resName == "ARG") {   // (not AlphaFold 2's layout: template-input.js)
    auto find = [&](const char* n) { return std::find_if(r.atoms.begin(), r.atoms.end(), [&](auto& e) { return e.first == n; }); };
    auto cd = find("CD"), nh1 = find("NH1"), nh2 = find("NH2");
    if (cd != r.atoms.end() && nh1 != r.atoms.end() && nh2 != r.atoms.end()) {
      auto d = [](const std::array<double, 3>& a, const std::array<double, 3>& b) {
        return (a[0] - b[0]) * (a[0] - b[0]) + (a[1] - b[1]) * (a[1] - b[1]) + (a[2] - b[2]) * (a[2] - b[2]); };
      if (d(nh1->second, cd->second) > d(nh2->second, cd->second)) std::swap(nh1->second, nh2->second);
    }
  }
}

// chosenAltLocs: each residue's alternate location of highest mean occupancy (ties to the first in name order), or
// its first (boltz's, atomworks')
struct AltAtom { std::string key, altLoc; double occupancy; };
inline std::map<std::string, std::string> chosenAltLocs(const std::vector<AltAtom>& atoms, bool first = false) {
  if (first) {
    std::map<std::string, std::string> chosen;
    for (auto& a : atoms) if (!a.altLoc.empty() && !chosen.count(a.key)) chosen[a.key] = a.altLoc;
    return chosen;
  }
  std::vector<std::pair<std::string, std::vector<std::pair<std::string, std::array<double, 2>>>>> totals;
  for (auto& a : atoms) {
    if (a.altLoc.empty()) continue;
    auto t = std::find_if(totals.begin(), totals.end(), [&](auto& e) { return e.first == a.key; });
    if (t == totals.end()) { totals.push_back({a.key, {}}); t = totals.end() - 1; }
    auto p = std::find_if(t->second.begin(), t->second.end(), [&](auto& e) { return e.first == a.altLoc; });
    if (p == t->second.end()) t->second.push_back({a.altLoc, {a.occupancy, 1}});
    else { p->second[0] = p->second[0] + a.occupancy; p->second[1] += 1; }
  }
  std::map<std::string, std::string> chosen;
  for (auto& [key, per] : totals) {
    auto sorted = per;
    std::stable_sort(sorted.begin(), sorted.end(), [](auto& a, auto& b) { return a.first < b.first; });
    std::string best;
    double bestOccupancy = -INFINITY;
    for (auto& [alt, sc] : sorted) if (sc[0] / sc[1] > bestOccupancy) { best = alt; bestOccupancy = sc[0] / sc[1]; }
    chosen[key] = best;
  }
  return chosen;
}

// chainResidues over shared/heads/superpose-pdb.js coordinateAtoms: a PDB's ATOM/HETATM records by fixed column
inline TemplateStructure chainResidues(const std::string& text, const std::string* chain, const TemplatePolicy& policy = {}) {
  struct A { std::array<double, 3> p; std::string name; bool hasChain; char chain; std::string resName, residue; double b; bool hetero; std::string alt; double occ; };
  std::vector<A> atoms;
  size_t start = 0;
  while (start <= text.size()) {
    size_t end = text.find('\n', start);
    if (end == std::string::npos) end = text.size();
    std::string line = text.substr(start, end - start);
    start = end + 1;
    auto slice = [&](size_t a, size_t b) { return a >= line.size() ? std::string() : line.substr(a, b - a); };
    std::string record = slice(0, 6);
    if (record != "ATOM  " && record != "HETATM") { if (end == text.size()) break; continue; }
    double x = jsNumberOf(slice(30, 38)), y = jsNumberOf(slice(38, 46)), z = jsNumberOf(slice(46, 54));
    if (!std::isfinite(x) || !std::isfinite(y) || !std::isfinite(z)) { if (end == text.size()) break; continue; }
    A a;
    a.p = {x, y, z};
    a.name = trimWs(slice(12, 16));
    a.hasChain = line.size() > 21; a.chain = a.hasChain ? line[21] : 0;
    a.resName = trimWs(slice(17, 20));
    a.residue = trimWs(slice(22, 27));
    double b = jsNumberOf(slice(60, 66));
    a.b = std::isfinite(b) ? b : 0;
    a.hetero = record == "HETATM";
    a.alt = line.size() > 16 ? trimWs(std::string(1, line[16])) : "";
    double occ = jsNumberOf(slice(54, 60));
    a.occ = std::isfinite(occ) ? occ : 1;
    atoms.push_back(a);
    if (end == text.size()) break;
  }
  TemplateStructure s;
  bool hasWanted = false;
  char wanted = 0;
  if (chain) { hasWanted = true; wanted = chain->empty() ? 0 : (*chain)[0]; }
  else if (!atoms.empty()) {
    int first = -1;
    for (size_t i = 0; i < atoms.size(); ++i) if (!atoms[i].hetero) { first = (int)i; break; }
    const A& w = atoms[first >= 0 ? first : 0];
    hasWanted = w.hasChain; wanted = w.chain;
  }
  bool wantedNamesOne = !chain || chain->size() == 1;      // a chain id of two letters matches no PDB column
  // (a record too short for the column has no chain - undefined - which matches an undefined wanted chain)
  auto inChain = [&](const A& a) { return wantedNamesOne && hasWanted == a.hasChain && (!hasWanted || a.chain == wanted); };
  std::vector<AltAtom> alts;
  for (auto& a : atoms) alts.push_back({a.residue, inChain(a) ? a.alt : "", a.occ});
  auto keep = chosenAltLocs(alts, policy.altlocFirst);
  std::vector<std::string> order;
  for (auto& a : atoms) {
    if (!inChain(a)) continue;
    if (!a.alt.empty()) { auto k = keep.find(a.residue); if (k == keep.end() || k->second != a.alt) continue; }
    if (a.hetero && !keepsHetero(a.resName)) continue;
    auto r = std::find_if(s.residues.begin(), s.residues.end(), [&](const TemplateResidue& x) { return x.number == a.residue; });
    if (r == s.residues.end()) {
      TemplateResidue nr;
      nr.number = a.residue;
      nr.code = residueCode(a.resName);
      nr.resName = a.resName;
      s.residues.push_back(nr);
      r = s.residues.end() - 1;
    }
    if (!r->atom(a.name)) {
      r->atoms.push_back({a.name, a.p});
      r->atomCount += 1;
      r->confidence += (a.b - r->confidence) / r->atomCount;
    }
  }
  for (auto& r : s.residues) finishResidue(r, policy.arginines);
  s.hasChain = hasWanted;
  s.chain = hasWanted ? std::string(1, wanted) : "";
  if (chain) s.chain = *chain;
  for (auto& r : s.residues) s.sequence += r.code;
  return s;
}

// cpu/design/mpnn/pdb.js parseCIFAtoms: the first _atom_site loop's first model
struct CifAtom { bool hetero; std::string name, altLoc, resName, chain; double resSeq, labelSeq; std::string iCode; double x, y, z, occupancy; std::string entity; };
inline std::vector<CifAtom> parseCifAtoms(const std::string& text) {
  std::vector<std::string> lines;
  { size_t s = 0, e; while ((e = text.find('\n', s)) != std::string::npos) { lines.push_back(text.substr(s, e - s)); s = e + 1; } lines.push_back(text.substr(s)); }
  std::vector<CifAtom> atoms;
  static const std::regex TOKEN(R"('[^']*'|"[^"]*"|\S+)");
  size_t i = 0;
  bool haveFirst = false;
  std::string firstModel;
  while (i < lines.size()) {
    if (trimWs(lines[i]) != "loop_") { ++i; continue; }
    size_t j = i + 1;
    std::vector<std::string> columns;
    while (j < lines.size() && trimWs(lines[j]).compare(0, 1, "_") == 0) {
      std::string t = trimWs(lines[j]);
      columns.push_back(t.substr(0, t.find_first_of(" \t\r\n\f\v")));
      ++j;
    }
    if (columns.empty() || columns[0].compare(0, 11, "_atom_site.") != 0) { i = j; continue; }
    std::map<std::string, size_t> col;
    for (size_t k = 0; k < columns.size(); ++k) {
      std::string c = columns[k];
      size_t at = c.find("_atom_site.");
      if (at != std::string::npos) c.erase(at, 11);
      col[c] = k;
    }
    for (; j < lines.size(); ++j) {
      std::string line = trimWs(lines[j]);
      if (line.empty() || line[0] == '#' || line.compare(0, 5, "loop_") == 0) break;
      std::vector<std::string> row;
      for (auto it = std::sregex_iterator(line.begin(), line.end(), TOKEN); it != std::sregex_iterator(); ++it) {
        std::string t = it->str();
        if (t.size() >= 2 && (t.front() == '\'' || t.front() == '"') && t.back() == t.front()) t = t.substr(1, t.size() - 2);
        row.push_back(t);
      }
      if (row.empty() || row.size() < columns.size()) continue;
      auto pick = [&](const std::string& key, const std::string& fallback) { auto it = col.find(key); return it == col.end() ? fallback : row[it->second]; };
      std::string model = pick("pdbx_PDB_model_num", "1");
      if (model == "." || model == "?") model = "1";
      if (!haveFirst) { firstModel = model; haveFirst = true; }
      if (model != firstModel) continue;
      CifAtom a;
      std::string iCode = pick("pdbx_PDB_ins_code", ""), altLoc = pick("label_alt_id", "");
      a.hetero = upper(pick("group_PDB", "ATOM")) != "ATOM";
      a.name = pick("auth_atom_id", pick("label_atom_id", ""));
      a.altLoc = altLoc == "." || altLoc == "?" ? "" : altLoc;
      a.resName = upper(pick("auth_comp_id", pick("label_comp_id", "")));
      a.chain = pick("auth_asym_id", pick("label_asym_id", "A"));
      a.resSeq = jsParseInt(pick("auth_seq_id", pick("label_seq_id", "0")));
      a.labelSeq = jsParseInt(pick("label_seq_id", "."));
      a.entity = pick("label_entity_id", "");
      a.iCode = iCode == "." || iCode == "?" ? "" : iCode;
      a.x = jsParseFloat(pick("Cartn_x", "0")); a.y = jsParseFloat(pick("Cartn_y", "0")); a.z = jsParseFloat(pick("Cartn_z", "0"));
      double occ = jsParseFloat(pick("occupancy", "1"));
      a.occupancy = std::isnan(occ) || occ == 0 ? 0 : occ;
      atoms.push_back(a);
    }
    i = j;
  }
  return atoms;
}

// _entity_poly_seq: an entity's whole sequence, unresolved residues included - {entity: [(num, mon_id)]}, the first
// monomer where a position is heterogeneous (AF3's template reader takes the full sequence, not only the resolved atoms)
inline std::map<std::string, std::vector<std::pair<int, std::string>>> parseCifPolySeq(const std::string& text) {
  std::map<std::string, std::vector<std::pair<int, std::string>>> out;
  std::vector<std::string> lines;
  { size_t s = 0, e; while ((e = text.find('\n', s)) != std::string::npos) { lines.push_back(text.substr(s, e - s)); s = e + 1; } lines.push_back(text.substr(s)); }
  static const std::regex TOKEN(R"('[^']*'|"[^"]*"|\S+)");
  for (size_t i = 0; i < lines.size(); ++i) {
    if (trimWs(lines[i]) != "loop_") continue;
    size_t j = i + 1;
    std::vector<std::string> columns;
    while (j < lines.size() && trimWs(lines[j]).compare(0, 1, "_") == 0) {
      std::string t = trimWs(lines[j]);
      columns.push_back(t.substr(0, t.find_first_of(" \t\r\n\f\v")));
      ++j;
    }
    if (columns.empty() || columns[0].compare(0, 17, "_entity_poly_seq.") != 0) continue;
    int ce = -1, cn = -1, cm = -1;
    for (size_t k = 0; k < columns.size(); ++k) {
      if (columns[k] == "_entity_poly_seq.entity_id") ce = (int)k;
      if (columns[k] == "_entity_poly_seq.num") cn = (int)k;
      if (columns[k] == "_entity_poly_seq.mon_id") cm = (int)k;
    }
    if (ce < 0 || cn < 0 || cm < 0) continue;
    std::set<std::pair<std::string, int>> seen;
    for (; j < lines.size(); ++j) {
      std::string line = trimWs(lines[j]);
      if (line.empty() || line[0] == '#' || line[0] == '_' || line.compare(0, 5, "loop_") == 0) break;
      std::vector<std::string> row;
      for (auto it = std::sregex_iterator(line.begin(), line.end(), TOKEN); it != std::sregex_iterator(); ++it) row.push_back(it->str());
      if (row.size() < columns.size()) continue;
      int num = (int)jsParseInt(row[cn]);
      if (!seen.insert({row[ce], num}).second) continue;
      out[row[ce]].push_back({num, upper(row[cm])});
    }
    i = j - 1;
  }
  return out;
}

inline TemplateStructure residuesFromCif(const std::string& text, const std::string* chain, const TemplatePolicy& policy = {}) {
  std::vector<CifAtom> atoms;
  auto labelled = [](const CifAtom& a) { return std::isfinite(a.labelSeq) && std::floor(a.labelSeq) == a.labelSeq; };
  std::vector<CifAtom> parsed = parseCifAtoms(text);
  // (AF3 counts unresolved residues only where the file lists its sequence; otherwise a chain's i-th residue is its number i)
  std::map<std::string, std::map<std::pair<double, std::string>, int>> rank;
  if (text.find("_entity_poly_seq.") == std::string::npos && text.find("_pdbx_poly_seq_scheme.") == std::string::npos)
    for (auto& a : parsed)
      if (labelled(a)) { auto& r = rank[a.chain]; a.labelSeq = r.insert({{a.labelSeq, a.iCode}, (int)r.size() + 1}).first->second; }
  // (an atom at occupancy 0 is still an atom of the template, as AlphaFold 3 has it: its template atom mask is 1 for every
  // atom present and occupancy is only recorded beside it (structure.py to_res_arrays). Occupancy only chooses between
  // alternate locations below. colabfold-cpp#3: a template whose atoms were all 0.00 aborted the whole job.)
  for (auto& a : parsed)
    if ((!a.hetero || a.resName == "MSE" || (keepsHetero(a.resName) && labelled(a))) && std::isfinite(a.x))
      atoms.push_back(a);
  TemplateStructure s;
  bool hasWanted = chain != nullptr || !atoms.empty();
  std::string wanted = chain ? *chain : (atoms.empty() ? "" : atoms[0].chain);
  s.counted = (int)rank[wanted].size();
  auto keyOf = [](const CifAtom& a) { return jsNumber(a.resSeq) + a.iCode; };
  std::vector<AltAtom> alts;
  for (auto& a : atoms) if (hasWanted && a.chain == wanted) alts.push_back({keyOf(a), a.altLoc, a.occupancy});
  auto keep = chosenAltLocs(alts, policy.altlocFirst);
  for (auto& a : atoms) {
    if (!hasWanted || a.chain != wanted) continue;
    if (!a.altLoc.empty()) { auto k = keep.find(keyOf(a)); if (k == keep.end() || k->second != a.altLoc) continue; }
    std::string number = keyOf(a);
    auto r = std::find_if(s.residues.begin(), s.residues.end(), [&](const TemplateResidue& x) { return x.number == number; });
    if (r == s.residues.end()) {
      TemplateResidue nr;
      nr.number = number;
      nr.hasLabel = std::isfinite(a.labelSeq) && std::floor(a.labelSeq) == a.labelSeq; nr.labelSeq = nr.hasLabel ? (int)a.labelSeq : 0;
      nr.code = residueCode(a.resName);
      nr.resName = a.resName;
      s.residues.push_back(nr);
      r = s.residues.end() - 1;
    }
    if (!r->atom(a.name)) r->atoms.push_back({a.name, {a.x, a.y, a.z}});
  }
  for (auto& r : s.residues) finishResidue(r, policy.arginines);
  // (AF3: the chain's unresolved residues too, from its entity's _entity_poly_seq - each with its restype and no atoms,
  // numbered by label_seq_id so a job's templateIndices reach it; the resolved residues keep their order)
  if (policy.seqres && !s.residues.empty()
      && std::all_of(s.residues.begin(), s.residues.end(), [](const TemplateResidue& r) { return r.hasLabel; })) {
    std::string entity;
    for (auto& a : atoms) if (hasWanted && a.chain == wanted && !a.entity.empty()) { entity = a.entity; break; }
    auto seq = parseCifPolySeq(text);
    auto it = seq.find(entity);
    if (!entity.empty() && it != seq.end()) {
      std::set<int> have;
      for (auto& r : s.residues) have.insert(r.labelSeq);
      for (auto& [num, mon] : it->second) {
        if (have.count(num)) continue;
        TemplateResidue nr;
        nr.number = "seqres:" + std::to_string(num);
        nr.hasLabel = true; nr.labelSeq = num;
        nr.code = residueCode(mon); nr.resName = mon;
        s.residues.push_back(nr);
      }
      std::stable_sort(s.residues.begin(), s.residues.end(),
                       [](const TemplateResidue& a, const TemplateResidue& b) { return a.labelSeq < b.labelSeq; });
    }
  }
  // (Boltz-2, policy.boltzOffsets: the chain's entity sequence, which it aligns the residues to - boltzTemplateMap; a row
  // repeating a num is microheterogeneity, and gemmi's first_mon keeps the first, as parseCifPolySeq does)
  if (policy.boltzOffsets) {
    std::string entity;
    for (auto& a : atoms) if (hasWanted && a.chain == wanted && !a.entity.empty()) { entity = a.entity; break; }
    auto seq = parseCifPolySeq(text);
    auto it = seq.find(entity);
    if (!entity.empty() && it != seq.end()) {
      s.hasFullSequence = true;
      for (const auto& mon : it->second) s.fullSequence.push_back(mon.second);
    }
  }
  s.hasChain = hasWanted;
  s.chain = wanted;
  for (auto& r : s.residues) s.sequence += r.code;
  return s;
}

// ---------------------------------------------------------------- the query map
inline int blosum62(char a, char b) {
  static const std::string order = "ARNDCQEGHILKMFPSTWYV";
  static const int8_t S[20][20] = {
    { 4,-1,-2,-2, 0,-1,-1, 0,-2,-1,-1,-1,-1,-2,-1, 1, 0,-3,-2, 0},
    {-1, 5, 0,-2,-3, 1, 0,-2, 0,-3,-2, 2,-1,-3,-2,-1,-1,-3,-2,-3},
    {-2, 0, 6, 1,-3, 0, 0, 0, 1,-3,-3, 0,-2,-3,-2, 1, 0,-4,-2,-3},
    {-2,-2, 1, 6,-3, 0, 2,-1,-1,-3,-4,-1,-3,-3,-1, 0,-1,-4,-3,-3},
    { 0,-3,-3,-3, 9,-3,-4,-3,-3,-1,-1,-3,-1,-2,-3,-1,-1,-2,-2,-1},
    {-1, 1, 0, 0,-3, 5, 2,-2, 0,-3,-2, 1, 0,-3,-1, 0,-1,-2,-1,-2},
    {-1, 0, 0, 2,-4, 2, 5,-2, 0,-3,-3, 1,-2,-3,-1, 0,-1,-3,-2,-2},
    { 0,-2, 0,-1,-3,-2,-2, 6,-2,-4,-4,-2,-3,-3,-2, 0,-2,-2,-3,-3},
    {-2, 0, 1,-1,-3, 0, 0,-2, 8,-3,-3,-1,-2,-1,-2,-1,-2,-2, 2,-3},
    {-1,-3,-3,-3,-1,-3,-3,-4,-3, 4, 2,-3, 1, 0,-3,-2,-1,-3,-1, 3},
    {-1,-2,-3,-4,-1,-2,-3,-4,-3, 2, 4,-2, 2, 0,-3,-2,-1,-2,-1, 1},
    {-1, 2, 0,-1,-3, 1, 1,-2,-1,-3,-2, 5,-1,-3,-1, 0,-1,-3,-2,-2},
    {-1,-1,-2,-3,-1, 0,-2,-3,-2, 1, 2,-1, 5, 0,-2,-1,-1,-1,-1, 1},
    {-2,-3,-3,-3,-2,-3,-3,-3,-1, 0, 0,-3, 0, 6,-4,-2,-2, 1, 3,-1},
    {-1,-2,-2,-1,-3,-1,-1,-2,-2,-3,-3,-1,-2,-4, 7,-1,-1,-4,-3,-2},
    { 1,-1, 1, 0,-1, 0, 0, 0,-1,-2,-2, 0,-1,-2,-1, 4, 1,-3,-2,-2},
    { 0,-1, 0,-1,-1,-1,-1,-2,-2,-1,-1,-1,-1,-2,-1, 1, 5,-2,-2, 0},
    {-3,-3,-4,-4,-2,-2,-3,-2,-2,-3,-2,-3,-1, 1,-4,-3,-2,11, 2,-3},
    {-2,-2,-2,-3,-2,-1,-2,-3, 2,-1,-1,-2,-1, 3,-3,-2,-2, 2, 7,-1},
    { 0,-3,-3,-3,-1,-2,-2,-3,-3, 3, 1,-2, 1,-1,-2,-2, 0,-3,-1, 4}};
  size_t i = order.find(a), j = order.find(b);
  if (i == std::string::npos || j == std::string::npos) return a == b ? 1 : -1;   // (a run of X still aligns to a run of UNK)
  return S[i][j];
}
// Smith-Waterman as BLAST and MMseqs2 score it: BLOSUM62, a gap of k costing 11 + k; ties to the diagonal, then up
inline std::vector<std::pair<int, int>> alignPositions(const std::string& a, const std::string& b) {
  int n = (int)a.size(), m = (int)b.size();
  if (n == 0 || m == 0) return {};
  const int OPEN = 12, EXTEND = 1;
  std::vector<int> score((size_t)(n + 1) * (m + 1), 0), up(score), left(score);
  auto at = [&](int i, int j) { return (size_t)i * (m + 1) + j; };
  auto diagonal = [&](int i, int j) { return score[at(i - 1, j - 1)] + blosum62(a[i - 1], b[j - 1]); };
  int bestI = 0, bestJ = 0;
  for (int i = 1; i <= n; ++i)
    for (int j = 1; j <= m; ++j) {
      up[at(i, j)] = std::max(score[at(i - 1, j)] - OPEN, up[at(i - 1, j)] - EXTEND);
      left[at(i, j)] = std::max(score[at(i, j - 1)] - OPEN, left[at(i, j - 1)] - EXTEND);
      score[at(i, j)] = std::max({0, diagonal(i, j), up[at(i, j)], left[at(i, j)]});
      if (score[at(i, j)] > score[at(bestI, bestJ)]) { bestI = i; bestJ = j; }
    }
  std::vector<std::pair<int, int>> pairs;
  int i = bestI, j = bestJ;
  while (score[at(i, j)] > 0) {
    if (score[at(i, j)] == diagonal(i, j)) { pairs.push_back({i - 1, j - 1}); --i; --j; }
    else if (score[at(i, j)] == up[at(i, j)]) { while (up[at(i, j)] != score[at(i - 1, j)] - OPEN) --i; --i; }
    else { while (left[at(i, j)] != score[at(i, j - 1)] - OPEN) --j; --j; }
  }
  std::reverse(pairs.begin(), pairs.end());
  return pairs;
}

// Biopython 1.84's PairwiseAligner(scoring="blastp") substitution matrix - BLOSUM62 over its alphabet, the 26 letters
// and "*" - which Boltz-2's get_local_alignments scores with (align.js BLASTP_MATRIX)
inline std::vector<int> blastpCodes(const std::string& s, const char* what) {
  static const std::string alphabet = "ABCDEFGHIJKLMNOPQRSTUVWXYZ*";
  std::vector<int> codes(s.size());
  for (size_t k = 0; k < s.size(); ++k) {
    size_t c = alphabet.find(s[k]);
    if (c == std::string::npos)
      throw std::runtime_error(std::string(what) + " has \"" + s[k] + "\" at " + std::to_string(k + 1) + ", outside Boltz-2's BLASTP alphabet");
    codes[k] = (int)c;
  }
  return codes;
}
// Where each optimal local alignment of query against template starts, in the order Boltz-2 2.2.1 reads them: its
// get_local_alignments (boltz/data/parse/schema.py) iterates Biopython's PairwiseAligner - scoring "blastp", mode
// "local", every gap -1000 - and this is that aligner's Smith-Waterman fill and path generator
// (Bio/Align/_pairwisealigner.c SMITHWATERMAN_ALIGN, PathGenerator_next_smithwaterman, Biopython 1.84) step for step:
// the same ties, end points and order. Every score is an integer, so its epsilon comparisons are exact ones here.
// align.js boltzLocalStarts is the twin.
inline std::vector<std::pair<int, int>> boltzLocalStarts(const std::string& query, const std::string& tmpl) {
  static const int8_t M[27][27] = {
    { 4,-2, 0,-2,-1,-2, 0,-2,-1,-1,-1,-1,-1,-2,-1,-1,-1,-1, 1, 0, 0, 0,-3,-1,-2,-1,-4},
    {-2, 4,-3, 4, 1,-3,-1, 0,-3,-3, 0,-4,-3, 4,-1,-2, 0,-1, 0,-1,-3,-3,-4,-1,-3, 0,-4},
    { 0,-3, 9,-3,-4,-2,-3,-3,-1,-1,-3,-1,-1,-3,-1,-3,-3,-3,-1,-1, 9,-1,-2,-1,-2,-3,-4},
    {-2, 4,-3, 6, 2,-3,-1,-1,-3,-3,-1,-4,-3, 1,-1,-1, 0,-2, 0,-1,-3,-3,-4,-1,-3, 1,-4},
    {-1, 1,-4, 2, 5,-3,-2, 0,-3,-3, 1,-3,-2, 0,-1,-1, 2, 0, 0,-1,-4,-2,-3,-1,-2, 4,-4},
    {-2,-3,-2,-3,-3, 6,-3,-1, 0, 0,-3, 0, 0,-3,-1,-4,-3,-3,-2,-2,-2,-1, 1,-1, 3,-3,-4},
    { 0,-1,-3,-1,-2,-3, 6,-2,-4,-4,-2,-4,-3, 0,-1,-2,-2,-2, 0,-2,-3,-3,-2,-1,-3,-2,-4},
    {-2, 0,-3,-1, 0,-1,-2, 8,-3,-3,-1,-3,-2, 1,-1,-2, 0, 0,-1,-2,-3,-3,-2,-1, 2, 0,-4},
    {-1,-3,-1,-3,-3, 0,-4,-3, 4, 3,-3, 2, 1,-3,-1,-3,-3,-3,-2,-1,-1, 3,-3,-1,-1,-3,-4},
    {-1,-3,-1,-3,-3, 0,-4,-3, 3, 3,-3, 3, 2,-3,-1,-3,-2,-2,-2,-1,-1, 2,-2,-1,-1,-3,-4},
    {-1, 0,-3,-1, 1,-3,-2,-1,-3,-3, 5,-2,-1, 0,-1,-1, 1, 2, 0,-1,-3,-2,-3,-1,-2, 1,-4},
    {-1,-4,-1,-4,-3, 0,-4,-3, 2, 3,-2, 4, 2,-3,-1,-3,-2,-2,-2,-1,-1, 1,-2,-1,-1,-3,-4},
    {-1,-3,-1,-3,-2, 0,-3,-2, 1, 2,-1, 2, 5,-2,-1,-2, 0,-1,-1,-1,-1, 1,-1,-1,-1,-1,-4},
    {-2, 4,-3, 1, 0,-3, 0, 1,-3,-3, 0,-3,-2, 6,-1,-2, 0, 0, 1, 0,-3,-3,-4,-1,-2, 0,-4},
    {-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-4},
    {-1,-2,-3,-1,-1,-4,-2,-2,-3,-3,-1,-3,-2,-2,-1, 7,-1,-2,-1,-1,-3,-2,-4,-1,-3,-1,-4},
    {-1, 0,-3, 0, 2,-3,-2, 0,-3,-2, 1,-2, 0, 0,-1,-1, 5, 1, 0,-1,-3,-2,-2,-1,-1, 4,-4},
    {-1,-1,-3,-2, 0,-3,-2, 0,-3,-2, 2,-2,-1, 0,-1,-2, 1, 5,-1,-1,-3,-3,-3,-1,-2, 0,-4},
    { 1, 0,-1, 0, 0,-2, 0,-1,-2,-2, 0,-2,-1, 1,-1,-1, 0,-1, 4, 1,-1,-2,-3,-1,-2, 0,-4},
    { 0,-1,-1,-1,-1,-2,-2,-2,-1,-1,-1,-1,-1, 0,-1,-1,-1,-1, 1, 5,-1, 0,-2,-1,-2,-1,-4},
    { 0,-3, 9,-3,-4,-2,-3,-3,-1,-1,-3,-1,-1,-3,-1,-3,-3,-3,-1,-1, 9,-1,-2,-1,-2,-3,-4},
    { 0,-3,-1,-3,-2,-1,-3,-3, 3, 2,-2, 1, 1,-3,-1,-2,-2,-3,-2, 0,-1, 4,-3,-1,-1,-2,-4},
    {-3,-4,-2,-4,-3, 1,-2,-2,-3,-2,-3,-2,-1,-4,-1,-4,-2,-3,-3,-2,-2,-3,11,-1, 2,-2,-4},
    {-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-4},
    {-2,-3,-2,-3,-2, 3,-3, 2,-1,-1,-2,-1,-1,-2,-1,-3,-1,-2,-2,-2,-2,-1, 2,-1, 7,-2,-4},
    {-1, 0,-3, 1, 4,-3,-2, 0,-3,-3, 1,-3,-1, 0,-1,-1, 4, 0, 0,-1,-3,-2,-2,-1,-2, 4,-4},
    {-4,-4,-4,-4,-4,-4,-4,-4,-4,-4,-4,-4,-4,-4,-4,-4,-4,-4,-4,-4,-4,-4,-4,-4,-4,-4, 1},
  };
  const int nA = (int)query.size(), nB = (int)tmpl.size();
  if (nA == 0 || nB == 0) return {};
  const std::vector<int> sA = blastpCodes(query, "the query"), sB = blastpCodes(tmpl, "the template");
  const int GAP = -1000;
  const uint8_t H = 0x1, V = 0x2, D = 0x4, START = 0x8, END = 0x10, DONE = 0x3, NONE = 0x7;
  const size_t width = (size_t)nB + 1;
  std::vector<uint8_t> trace((size_t)(nA + 1) * width, 0), path((size_t)(nA + 1) * width, 0);
  for (int i = 0; i <= nA; ++i) trace[(size_t)i * width] = START;
  for (int j = 1; j <= nB; ++j) trace[j] = START;
  std::vector<int> row((size_t)nB + 1, 0);
  int im = nA, jm = nB, maximum = 0;
  // (SELECT_TRACE_SMITH_WATERMAN_HVD: the interior; _D: the last row and column, which take no gap)
  auto cell = [&](int i, int j, int diagonal, bool gaps) {
    int score = diagonal + M[sA[i - 1]][sB[j - 1]];
    uint8_t t = D;
    if (gaps) {
      int temp = row[j - 1] + GAP;
      if (temp > score) { score = temp; t = H; } else if (temp == score) t |= H;
      temp = row[j] + GAP;
      if (temp > score) { score = temp; t = V; } else if (temp == score) t |= V;
    }
    if (score <= 0) {
      score = 0;
      if (gaps) t = START;
    } else if ((t & D) && score >= maximum) {
      if (score > maximum) {
        for (; im < i; ++im, jm = 0) for (; jm <= nB; ++jm) trace[(size_t)im * width + jm] &= (uint8_t)~END;
        for (; jm < j; ++jm) trace[(size_t)im * width + jm] &= (uint8_t)~END;
        im = i;
        jm = j;
      }
      t |= END;
    }
    trace[(size_t)i * width + j] = t;
    if (score > maximum) maximum = score;
    int old = row[j];
    row[j] = score;
    return old;
  };
  int i = 1;
  for (; i < nA; ++i) {
    int diagonal = 0;
    for (int j = 1; j < nB; ++j) diagonal = cell(i, j, diagonal, true);
    cell(i, nB, diagonal, false);
  }
  {
    int diagonal = 0;
    for (int j = 1; j < nB; ++j) diagonal = cell(i, j, diagonal, false);
    cell(i, nB, diagonal, false);
  }
  // no zero-score extension: a point no START reaches loses its traces and cannot end a path, and nothing extends past
  // an end point
  for (int j = 0; j <= nB; ++j) path[j] = 1;
  for (int a = 1; a <= nA; ++a) {
    path[(size_t)a * width] = 1;
    for (int b = 1; b <= nB; ++b) {
      uint8_t t = trace[(size_t)a * width + b];
      if (!path[(size_t)(a - 1) * width + b - 1]) t &= (uint8_t)~D;
      if (!path[(size_t)a * width + b - 1]) t &= (uint8_t)~H;
      if (!path[(size_t)(a - 1) * width + b]) t &= (uint8_t)~V;
      if (t & (START | H | V | D)) path[(size_t)a * width + b] = (t & END) ? 0 : 1;
      else { path[(size_t)a * width + b] = 0; t = 0; }
      trace[(size_t)a * width + b] = t;
    }
  }
  path[0] = maximum == 0 ? NONE : 0;
  // PathGenerator_next_smithwaterman, until it is done
  std::vector<std::pair<int, int>> starts;
  int iA = 0, iB = 0;
  auto at = [&](int a, int b) { return (size_t)a * width + b; };
  for (;;) {
    if (path[0] == DONE || path[0] == NONE) break;
    int a = iA, b = iB;
    uint8_t t = 0;
    uint8_t p = path[at(a, b)];
    if (p) {
      for (;;) {
        if (p == H) {
          t = trace[at(a, ++b)];
          if (t & V) { path[at(--a, b)] = V; break; }
          if (t & D) { --a; --b; path[at(a, b)] = D; break; }
        } else if (p == V) {
          t = trace[at(++a, b)];
          if (t & D) { --a; --b; path[at(a, b)] = D; break; }
        } else { ++a; ++b; }
        p = path[at(a, b)];
        if (!p) break;
      }
    }
    if (p) t = trace[at(a, b)];
    else {
      bool found = false;
      for (;;) {
        if (b < nB) ++b;
        else if (a < nA) { ++a; b = 0; }
        else break;
        t = trace[at(a, b)];
        if (t & END) { t &= D; found = true; break; }
      }
      if (!found) { path[0] = DONE; break; }
      path[at(a, b)] = 0;
    }
    for (;;) {
      if (t & H) { --b; path[at(a, b)] = H; }
      else if (t & V) { --a; path[at(a, b)] = V; }
      else if (t & D) { --a; --b; path[at(a, b)] = D; }
      else if (t & START) { iA = a; iB = b; starts.push_back({a, b}); break; }
      else throw std::runtime_error("boltzLocalStarts: a path with no start");
      t = trace[at(a, b)];
    }
  }
  return starts;
}
// Boltz-2's query-to-template map for a template it aligns itself (colabfold-jax template_policy.boltz_offset_map):
// each optimal local alignment's offset, template start less query start, applied by process_template_features
// (boltz/data/feature/featurizerv2.py) to every query residue with a template residue at that offset - inside the
// aligned block or not - a later alignment overwriting an earlier one. Empty when nothing aligns: Boltz-2 then has no
// template there. In insertion order, as align.js boltzOffsetMap's Map.
inline std::vector<std::pair<int, int>> boltzOffsetMap(const std::string& query, const std::string& tmpl) {
  std::vector<std::pair<int, int>> map;
  std::vector<int> slot(query.size(), -1);
  for (const auto& s : boltzLocalStarts(query, tmpl)) {
    int offset = s.second - s.first;
    for (int q = std::max(0, -offset); q < std::min((int)query.size(), (int)tmpl.size() - offset); ++q) {
      if (slot[q] < 0) { slot[q] = (int)map.size(); map.push_back({q, q + offset}); }
      else map[slot[q]].second = q + offset;
    }
  }
  return map;
}

// a JS Map<number, number>, in insertion order (a re-set key keeps its place)
struct IndexMap {
  std::vector<std::pair<int, int>> e;
  void set(int k, int v) {
    for (auto& p : e) if (p.first == k) { p.second = v; return; }
    e.push_back({k, v});
  }
};

// gemmi.one_letter_code, as Boltz-2's parse_polymer spells a template chain's sequence (gemmi 0.6.5): the twenty, and
// SEC U, PYL O, ASX B, GLX Z, TRY W; every other name X - MSE and a modified residue among them
inline char gemmiOneLetter(const std::string& name) {
  static const std::map<std::string, char> letters = {
      {"ALA", 'A'}, {"ARG", 'R'}, {"ASN", 'N'}, {"ASP", 'D'}, {"CYS", 'C'}, {"GLN", 'Q'}, {"GLU", 'E'}, {"GLY", 'G'},
      {"HIS", 'H'}, {"ILE", 'I'}, {"LEU", 'L'}, {"LYS", 'K'}, {"MET", 'M'}, {"PHE", 'F'}, {"PRO", 'P'}, {"SER", 'S'},
      {"THR", 'T'}, {"TRP", 'W'}, {"TYR", 'Y'}, {"VAL", 'V'},
      {"SEC", 'U'}, {"PYL", 'O'}, {"ASX", 'B'}, {"GLX", 'Z'}, {"TRY", 'W'}};
  auto it = letters.find(name);
  return it == letters.end() ? 'X' : it->second;
}
// gemmi's are_connected3 for a polypeptide (gemmi 0.6.5 polyheur.hpp): C to the next N within 1.5 peptide bonds, else
// CA to CA within 5 A, else not connected
inline bool gemmiConnected(const TemplateResidue& r1, const TemplateResidue& r2) {
  auto near = [](const std::array<double, 3>& a, const std::array<double, 3>& b, double limit) {
    const double dx = a[0] - b[0], dy = a[1] - b[1], dz = a[2] - b[2];
    return dx * dx + dy * dy + dz * dz < limit * limit;
  };
  const auto* c = r1.atom("C");
  const auto* n = r2.atom("N");
  if (c && n) return near(*c, *n, 1.341 * 1.5);
  const auto* a = r1.atom("CA");
  const auto* b = r2.atom("CA");
  if (a && b) return near(*a, *b, 5.0);
  return false;
}

// gemmi.align_sequence_to_polymer with gemmi.AlignmentScoring() (match 1, mismatch -1, gap open -1, extend -1, a gap
// between two connected residues -2 to open, between two that are not 0), as Boltz-2's parse_polymer calls it: the full
// sequence (query) aligned globally to the structure's residues (target), and its match string - '|' a residue on its own
// name, '.' on another, ' ' a gap. A literal port of gemmi 0.6.5 seqalign.hpp align_sequences and AlignmentResult's
// backtrack, ties included. template-source.js gemmiMatchString is the twin.
inline std::string gemmiMatchString(const std::vector<std::string>& full, const std::vector<TemplateResidue>& residues) {
  std::map<std::string, int> encoding;
  for (const auto& r : residues) encoding.emplace(r.resName, (int)encoding.size());
  for (const auto& name : full) encoding.emplace(name, (int)encoding.size());
  if (encoding.size() > 255) return "";
  std::vector<int> query, target;
  for (const auto& name : full) query.push_back(encoding.at(name));
  for (const auto& r : residues) target.push_back(encoding.at(r.resName));
  std::vector<int> gapo{0};
  for (size_t k = 0; k + 1 < residues.size(); ++k) gapo.push_back(gemmiConnected(residues[k], residues[k + 1]) ? -2 : 0);
  gapo.push_back(0);
  const int Q = (int)query.size(), T = (int)target.size(), gape = -1, gapoe = -1 + gape;
  std::vector<int32_t> H(Q + 1), E(Q + 1);
  const int32_t gap0 = gapo[0] + gape;
  H[0] = 0; E[0] = gap0 + gapoe;
  for (int j = 1; j <= Q; ++j) { H[j] = gap0 + gape * (j - 1); E[j] = gap0 + gapoe + gape * j; }
  std::vector<uint8_t> z((size_t)Q * T);
  for (int i = 0; i < T; ++i) {
    int32_t h1 = gapoe + gape * i, f = gapoe + gapoe + gape * i;
    const int32_t gapx = i + 1 < (int)gapo.size() ? gapo[i + 1] + gape : gapoe;
    for (int j = 0; j < Q; ++j) {
      int32_t h = H[j], e = E[j];
      H[j] = h1;
      h += query[j] == target[i] ? 1 : -1;
      uint8_t direction = 0;
      if (h < e) { direction = 1; h = e; }
      if (h <= f) { direction = 2; h = f; }
      h1 = h;
      h += gapoe;
      e += gape;
      if (e > h) direction |= 0x08; else e = h;
      h = h1 + gapx;
      E[j] = e;
      f += gape;
      if (f > h) direction |= 0x10; else f = h;
      z[(size_t)i * Q + j] = direction;
    }
    H[Q] = h1;
    E[Q] = -0x40000000;
  }
  // the backtrack, as (op, length): 0 match, 1 the full sequence alone, 2 the structure alone
  std::vector<std::pair<int, int>> cigar;
  auto push = [&](int op, int length) {
    if (cigar.empty() || cigar.back().first != op) cigar.push_back({op, length});
    else cigar.back().second += length;
  };
  int i = T - 1, j = Q - 1, state = 0;
  while (i >= 0 && j >= 0) {
    const uint32_t tmp = z[(size_t)i * Q + j];
    if (state == 0 || (tmp & (1u << (state + 2))) == 0) state = (int)(tmp & 7);
    if (state == 0) { push(0, 1); --i; --j; }
    else if (state == 1) { push(2, 1); --i; }
    else { push(1, 1); --j; }
  }
  if (i >= 0) push(2, i + 1);
  else if (j >= 0) push(1, j + 1);
  std::reverse(cigar.begin(), cigar.end());
  std::string out;
  int p1 = 0, p2 = 0;
  for (const auto& item : cigar) {
    if (item.first == 0) {
      for (int k = 0; k < item.second; ++k, ++p1, ++p2) out += query[p1] == target[p2] ? '|' : '.';
    } else {
      (item.first == 1 ? p1 : p2) += item.second;
      out.append(item.second, ' ');
    }
  }
  return out;
}

// Boltz-2's map of a template onto its query chain. Its parse_polymer aligns the chain's full sequence (SEQRES in a PDB,
// _entity_poly_seq in an mmCIF) to the residues (gemmiMatchString) and walks the match string: position j of the
// sequence takes the next unread residue at a '|' and is unresolved otherwise, and it fails - its IndexError and
// "Alignment mismatch!" - where the walk runs past the sequence or reaches a residue of another name, which this refuses
// in its place. The template's sequence, in gemmi's one-letter codes, is then aligned to the query (boltzOffsetMap); a
// position the walk left unresolved maps to nothing. Empty (nullopt) when no local alignment scores above zero: Boltz-2
// has no template there (the hit is dropped). template-source.js boltzTemplateMap is the twin.
inline std::optional<IndexMap> boltzTemplateMap(const TemplateStructure& s, const std::string& query) {
  if (!s.hasFullSequence || s.fullSequence.empty())
    throw std::runtime_error("template chain " + s.chain + " lists no sequence (SEQRES, or _entity_poly_seq in an mmCIF), "
                             "and Boltz-2 aligns a template through it");
  const auto& full = s.fullSequence;
  const std::string match = gemmiMatchString(full, s.residues);
  std::vector<int> residueAt(full.size(), -1);
  size_t next = 0;
  for (size_t j = 0; j < match.size(); ++j) {
    if (j >= full.size() || (match[j] == '|' && s.residues[next].resName != full[j]))
      throw std::runtime_error("template chain " + s.chain + "'s residues do not align to its sequence as Boltz-2 reads "
                               "them (its parse_polymer fails on this file)");
    if (match[j] == '|') residueAt[j] = (int)next++;
  }
  std::string letters;
  for (const auto& name : full) letters += gemmiOneLetter(name);
  auto offsets = boltzOffsetMap(query, letters);
  if (offsets.empty()) return std::nullopt;
  IndexMap map;
  for (const auto& qa : offsets) if (residueAt[qa.second] >= 0) map.set(qa.first, residueAt[qa.second]);
  return map;
}

// a PDB's SEQRES records for one chain, as residue names (empty when it has none) - template-source.js pdbSeqres
inline std::vector<std::string> pdbSeqres(const std::string& text, const std::string& chain) {
  std::vector<std::string> out;
  size_t at = 0;
  while (at < text.size()) {
    size_t nl = text.find('\n', at);
    if (nl == std::string::npos) nl = text.size();
    const std::string line = text.substr(at, nl - at);
    at = nl + 1;
    if (line.compare(0, 6, "SEQRES") != 0 || line.size() < 12 || std::string(1, line[11]) != chain) continue;
    std::istringstream fields(line.size() > 19 ? line.substr(19, 61) : std::string());
    for (std::string name; fields >> name;) out.push_back(name);
  }
  return out;
}

struct TemplateSlot {
  int slots = NUM_DENSE;
  std::vector<int> aatype; std::vector<float> atomPositions, atomMask;
  int covered = 0, atoms = 0;
};

// templateSlot / templateSlotAtom37: each mapped residue's atoms in the layout - dense-24 by the conformer's own atom
// order, atom37 by name - the aatype the residue's letter, the gap where nothing maps
inline TemplateSlot buildSlot(const TemplateStructure& s, int tokens, const IndexMap& map, int offset,
                              const std::function<int(int)>* tokenOf, bool atom37, const TemplatePolicy& policy = {}) {
  TemplateSlot t;
  t.slots = atom37 ? 37 : NUM_DENSE;
  t.aatype.assign(tokens, GAP_AATYPE);
  t.atomPositions.assign((size_t)tokens * t.slots * 3, 0);
  t.atomMask.assign((size_t)tokens * t.slots, 0);
  for (auto& [q, ti] : map.e) {
    int token = tokenOf ? (*tokenOf)(q) : q + offset;
    if (token < 0 || token >= tokens || ti < 0 || ti >= (int)s.residues.size()) continue;
    const TemplateResidue& r = s.residues[ti];
    // (a residue outside the 20 by its raw name, as the model's template policy reads it: template-input.js)
    const bool nonStandard = !atom37 && !r.resName.empty() && !isStandardAmino(r.resName);
    if (nonStandard && policy.modified == 1 && r.resName != "MSE" && r.resName != "UNK") {
      t.aatype[token] = 20;
      if (const auto* n = r.atom("N")) {
        for (int slot = 0; slot < NUM_DENSE; ++slot) {
          size_t base = ((size_t)token * t.slots + slot) * 3;
          t.atomPositions[base] = (float)(*n)[0]; t.atomPositions[base + 1] = (float)(*n)[1]; t.atomPositions[base + 2] = (float)(*n)[2];
          t.atomMask[(size_t)token * t.slots + slot] = 1;
        }
        ++t.atoms;
      }
      ++t.covered;
      continue;
    }
    if (nonStandard && policy.modified == 3) {
      const char* names[4] = {"N", "CA", "C", "CB"};
      const int slots[4] = {0, 1, 2, 4};
      bool all = true;
      for (auto* nm : names) all = all && r.atom(nm) != nullptr;
      if (!all) continue;
      t.aatype[token] = 20;
      for (int k = 0; k < 4; ++k) {
        const auto* p = r.atom(names[k]);
        size_t base = ((size_t)token * t.slots + slots[k]) * 3;
        t.atomPositions[base] = (float)(*p)[0]; t.atomPositions[base + 1] = (float)(*p)[1]; t.atomPositions[base + 2] = (float)(*p)[2];
        t.atomMask[(size_t)token * t.slots + slots[k]] = 1;
      }
      t.atoms += 4;
      ++t.covered;
      continue;
    }
    t.aatype[token] = aatypeFor(r.code);
    auto place = [&](int slot, const std::string& name) {
      const auto* p = r.atom(name);
      if (!p) return;
      size_t base = ((size_t)token * t.slots + slot) * 3;
      t.atomPositions[base] = (float)(*p)[0]; t.atomPositions[base + 1] = (float)(*p)[1]; t.atomPositions[base + 2] = (float)(*p)[2];
      t.atomMask[(size_t)token * t.slots + slot] = 1;
      ++t.atoms;
    };
    if (atom37) for (int slot = 0; slot < 37; ++slot) place(slot, atom37Names()[slot]);
    else {
      const auto& layout = conformerFor(r.code, false);
      for (int slot = 0; slot < (int)layout.size() && slot < NUM_DENSE; ++slot) place(slot, layout[slot].name);
    }
    ++t.covered;
  }
  return t;
}

struct BuildOptions {
  std::string text;
  const std::string* chain = nullptr;
  std::string query;
  int tokens = 0, offset = 0;
  const std::function<int(int)>* tokenOf = nullptr;
  const std::vector<std::pair<int, int>>* mapping = nullptr;
  const std::vector<ModifiedSpan>* atomizedCenters = nullptr;  // RF3: each atomised token is its own centre atom
  bool atom37 = false;
  TemplatePolicy policy;
};
struct Built { TemplateSlot slot; int residues = 0, of = 0; std::string chain; bool dropped = false; std::string dropReason; };

// /^\s*(data_|#|loop_|_)/m over the first 4096 characters, and an _atom_site. anywhere: an mmCIF, not a PDB
// (a line scan rather than std::regex's multiline, which older libstdc++ lacks)
inline bool looksLikeCif(const std::string& text) {
  std::string head = text.substr(0, 4096);
  bool start = false;
  for (size_t at = 0; at < head.size() && !start; ) {
    size_t i = at;
    while (i < head.size() && std::isspace((unsigned char)head[i])) ++i;   // (\s also crosses line ends, as in JS)
    if (i < head.size() && (head.compare(i, 5, "data_") == 0 || head[i] == '#' || head.compare(i, 5, "loop_") == 0 || head[i] == '_'))
      start = true;
    size_t nl = head.find('\n', at);
    if (nl == std::string::npos) break;
    at = nl + 1;
  }
  return start && text.find("_atom_site.") != std::string::npos;
}

inline std::array<int, 3> backboneSlots(int code);
inline Built buildTemplate(const BuildOptions& o) {
  TemplatePolicy read = o.policy;
  if (o.atom37) read.arginines = false;
  const bool cif = looksLikeCif(o.text);
  TemplateStructure s = cif ? residuesFromCif(o.text, o.chain, read) : chainResidues(o.text, o.chain, read);
  if (!cif && read.boltzOffsets) { s.fullSequence = pdbSeqres(o.text, s.chain); s.hasFullSequence = true; }
  if (s.residues.empty())
    throw std::runtime_error(o.chain == nullptr ? "that structure has no protein chain this can read" : "that structure has no chain " + *o.chain);
  if (o.policy.modified == 2)   // (chai1: a hit holding a residue outside its standard codes is dropped - buildTemplate)
    for (auto& r : s.residues)
      if (!r.resName.empty() && r.resName != "UNK" && !isStandardAmino(r.resName)) {
        Built b; b.dropped = true; b.dropReason = "this model reads no hit with a modified residue"; return b;
      }
  IndexMap map;
  if (o.policy.boltzOffsets && !o.query.empty()) {
    // (Boltz-2 aligns every template itself, a job's mapping or not - colabfold-jax template_policy "boltz_offset")
    auto aligned = boltzTemplateMap(s, o.query);
    if (!aligned) { Built b; b.dropped = true; b.dropReason = "no local alignment to its query chain"; return b; }
    map = *aligned;
  } else if (o.mapping) {
    std::map<int, int> byLabel;
    // (a JS Map: a later residue of the same label overwrites)
    for (size_t at = 0; at < s.residues.size(); ++at) if (s.residues[at].hasLabel) byLabel[s.residues[at].labelSeq - 1] = (int)at;
    bool labelled = !byLabel.empty();
    for (auto& [q, ti] : *o.mapping) {
      if (!o.query.empty() && q >= (int)o.query.size())
        throw std::runtime_error("template mapping: query index " + std::to_string(q) + " is past the " + std::to_string(o.query.size()) + "-residue chain");
      if (s.counted && ti >= s.counted)
        throw std::runtime_error("template mapping: template index " + std::to_string(ti) + " is past its " + std::to_string(s.counted)
                                 + " residues (this mmCIF lists no sequence, so templateIndices count the residues present, from 0)");
      if (labelled) { auto it = byLabel.find(ti); if (it != byLabel.end()) map.set(q, it->second); continue; }
      if (ti >= (int)s.residues.size())
        throw std::runtime_error("template mapping: template index " + std::to_string(ti) + " is past its " + std::to_string(s.residues.size()) + " residues");
      map.set(q, ti);
    }
  } else if (o.query.empty() || o.query == s.sequence) {
    for (int i = 0; i < (int)s.residues.size(); ++i) map.set(i, i);
  } else {
    for (auto& [q, ti] : alignPositions(o.query, s.sequence)) map.set(q, ti);
  }
  Built b;
  b.slot = buildSlot(s, o.tokens, map, o.offset, o.tokenOf, o.atom37, o.policy);
  if (b.slot.covered == 0) throw std::runtime_error("that template covers none of the chain");
  // RF3 conditions every token on its CENTRE atom (rf3/data/ground_truth_template.py:41,63-66), and an atomised
  // residue's tokens are its atoms: each takes that atom's template coordinate, in the slot rosettafold3Rows reads
  // (backboneSlots(aatype)[1]); an atom the template lacks stays unset
  if (o.atomizedCenters) for (const auto& [q, ti] : map.e) {
    int first = o.tokenOf ? (*o.tokenOf)(q) : q + o.offset;
    if (first < 0 || first >= o.tokens || ti < 0 || ti >= (int)s.residues.size()) continue;
    for (const auto& span : *o.atomizedCenters) {
      if (span.from != first || span.oneToken) continue;
      const auto& residue = s.residues[ti];
      int restype = b.slot.aatype[first];
      int center = backboneSlots(restype)[1];
      for (int a = 0; a < span.count; ++a) {
        int token = first + a;
        b.slot.aatype[token] = restype;
        std::fill_n(b.slot.atomMask.begin() + (size_t)token * NUM_DENSE, NUM_DENSE, 0);
        std::fill_n(b.slot.atomPositions.begin() + (size_t)token * NUM_DENSE * 3, NUM_DENSE * 3, 0);
        const auto* position = residue.atom(span.atoms[a].name);
        // (the shared reader names MSE's selenium SD; an atomised MSE's token is still SE)
        if (!position && residue.resName == "MSE" && span.atoms[a].name == "SE") position = residue.atom("SD");
        if (!position) continue;
        b.slot.atomMask[(size_t)token * NUM_DENSE + center] = 1;
        for (int x = 0; x < 3; ++x) b.slot.atomPositions[((size_t)token * NUM_DENSE + center) * 3 + x] = (float)(*position)[x];
      }
    }
  }
  b.residues = b.slot.covered;
  b.of = !o.query.empty() ? (int)o.query.size() : (int)s.residues.size();
  b.chain = s.chain;
  return b;
}

// mergeTemplateSlots: several chains' dense slots as one, each token from the one part that covers it
inline TemplateSlot mergeTemplateSlots(const std::vector<TemplateSlot>& slots) {
  if (slots.empty()) throw std::runtime_error("no template slots to merge");
  if (slots.size() == 1) return slots[0];
  int tokens = (int)slots[0].aatype.size();
  TemplateSlot m;
  m.aatype.assign(tokens, GAP_AATYPE);
  m.atomPositions.assign((size_t)tokens * NUM_DENSE * 3, 0);
  m.atomMask.assign((size_t)tokens * NUM_DENSE, 0);
  std::vector<char> taken(tokens, 0);
  for (auto& s : slots) {
    if ((int)s.aatype.size() != tokens)
      throw std::runtime_error("template slots disagree on token count: " + std::to_string(s.aatype.size()) + " against " + std::to_string(tokens));
    for (int t = 0; t < tokens; ++t) {
      bool any = false;
      for (int k = 0; k < NUM_DENSE; ++k) if (s.atomMask[(size_t)t * NUM_DENSE + k] > 0) { any = true; break; }
      if (!any) continue;
      if (taken[t]) throw std::runtime_error("two template slots both cover token " + std::to_string(t));
      taken[t] = 1;
      m.aatype[t] = s.aatype[t];
      for (int k = 0; k < NUM_DENSE; ++k) {
        size_t at = (size_t)t * NUM_DENSE + k;
        m.atomMask[at] = s.atomMask[at];
        for (int x = 0; x < 3; ++x) m.atomPositions[at * 3 + x] = s.atomPositions[at * 3 + x];
        if (s.atomMask[at] > 0) ++m.atoms;
      }
      ++m.covered;
    }
  }
  return m;
}

// mergeAtom37Templates: the chain parts of one AF2 template slot
inline TemplateSlot mergeAtom37Templates(const std::vector<Built>& built, int tokens) {
  TemplateSlot m;
  m.slots = 37;
  m.aatype.assign(tokens, GAP_AATYPE);
  m.atomPositions.assign((size_t)tokens * 37 * 3, 0);
  m.atomMask.assign((size_t)tokens * 37, 0);
  for (auto& b : built)
    for (int t = 0; t < tokens; ++t) {
      if (b.slot.aatype[t] == GAP_AATYPE) continue;
      if (m.aatype[t] != GAP_AATYPE) throw std::runtime_error("two templates cover token " + std::to_string(t));
      m.aatype[t] = b.slot.aatype[t];
      std::copy(b.slot.atomMask.begin() + (size_t)t * 37, b.slot.atomMask.begin() + (size_t)(t + 1) * 37, m.atomMask.begin() + (size_t)t * 37);
      std::copy(b.slot.atomPositions.begin() + (size_t)t * 111, b.slot.atomPositions.begin() + (size_t)(t + 1) * 111, m.atomPositions.begin() + (size_t)t * 111);
    }
  for (auto& b : built) { m.covered += b.slot.covered; m.atoms += b.slot.atoms; }
  return m;
}

// ---------------------------------------------------------------- template-features.js
inline int pseudoBetaSlot(int code) {
  static const int T[31] = {4, 4, 4, 4, 4, 4, 4, 1, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 0, 0, 22, 23, 14, 14, 21, 22, 13, 13, 0};
  return code >= 0 && code < 31 ? T[code] : T[20];
}
inline std::array<int, 3> backboneSlots(int code) {
  if (code < 0 || code >= 31) code = 20;
  if (code < 20) return {2, 1, 0};
  if (code == 20 || code == 21 || code == 30) return {0, 0, 0};
  return {12, 8, 6};
}

inline std::vector<float> multichainMaskFor(const std::vector<int>& asymId, int tokens, const std::vector<float>* coverage, bool spanChains) {
  std::vector<float> mask((size_t)tokens * tokens);
  for (int i = 0; i < tokens; ++i)
    for (int j = 0; j < tokens; ++j) {
      bool same = asymId[i] == asymId[j];
      bool spanned = spanChains && coverage && (*coverage)[i] > 0 && (*coverage)[j] > 0;
      mask[(size_t)i * tokens + j] = same || spanned ? 1 : 0;
    }
  return mask;
}
inline std::vector<float> coverageOf(const TemplateSlot& t, int tokens) {
  std::vector<float> c(tokens, 0);
  for (int token = 0; token < tokens; ++token)
    for (int k = 0; k < t.slots; ++k) if (t.atomMask[(size_t)token * t.slots + k] > 0) { c[token] = 1; break; }
  return c;
}

// pseudoBeta (dense layout): each token's pseudo-beta atom and whether it is there
inline void pseudoBeta(const std::vector<int>& aatype, const std::vector<float>& positions, const std::vector<float>& mask, int tokens,
                       std::vector<float>& out, std::vector<float>& present) {
  out.assign((size_t)tokens * 3, 0);
  present.assign(tokens, 0);
  for (int t = 0; t < tokens; ++t) {
    int slot = pseudoBetaSlot(aatype[t]);
    size_t base = ((size_t)t * NUM_DENSE + slot) * 3;
    out[t * 3] = positions[base]; out[t * 3 + 1] = positions[base + 1]; out[t * 3 + 2] = positions[base + 2];
    present[t] = mask[(size_t)t * NUM_DENSE + slot] > 0 ? 1 : 0;
  }
}

struct Geometry { std::vector<int> bin; int bins = 39; std::vector<float> pseudoBetaMask2d, unitVector, backboneMask2d; };

// templateGeometry (dense): each pair's distogram bin (-1 for none), masks and unit vector; chai's own distogram
inline Geometry templateGeometry(const TemplateSlot& t, const std::vector<float>& multichain, int tokens, bool chai,
                                 bool addFrameEpsilon = false) {
  const int DGRAM_BINS = 39;
  const double DGRAM_MIN = 3.25, DGRAM_MAX = 50.75;
  std::vector<float> positions((size_t)tokens * NUM_DENSE * 3);
  for (size_t slot = 0; slot < (size_t)tokens * NUM_DENSE; ++slot) {
    float keep = t.atomMask[slot] > 0 ? 1 : 0;
    for (int x = 0; x < 3; ++x) positions[slot * 3 + x] = (float)((double)t.atomPositions[slot * 3 + x] * keep);
  }
  std::vector<float> beta, betaMask;
  pseudoBeta(t.aatype, positions, t.atomMask, tokens, beta, betaMask);
  // backboneFrames
  // IntelliFold 2.0.4, Protenix, Mol-1, and OpenDDE
  // TemplateFeatures.compute_template_unit_vector add epsilon=1e-6 after each
  // norm, including the two frame axes.
  const double frameEpsilon = addFrameEpsilon ? 1e-6 : 0.;
  std::vector<float> rot((size_t)tokens * 9), trans((size_t)tokens * 3), frameMask(tokens);
  for (int token = 0; token < tokens; ++token) {
    auto bb = backboneSlots(t.aatype[token]);
    int c = bb[0], b = bb[1], a = bb[2];
    auto at = [&](int slot, int axis) { return (double)positions[((size_t)token * NUM_DENSE + slot) * 3 + axis]; };
    frameMask[token] = (t.atomMask[(size_t)token * NUM_DENSE + a] > 0 && t.atomMask[(size_t)token * NUM_DENSE + b] > 0
                        && t.atomMask[(size_t)token * NUM_DENSE + c] > 0) ? 1 : 0;
    for (int x = 0; x < 3; ++x) trans[token * 3 + x] = (float)at(b, x);
    double e1[3] = {at(c, 0) - at(b, 0), at(c, 1) - at(b, 1), at(c, 2) - at(b, 2)};
    double v2[3] = {at(a, 0) - at(b, 0), at(a, 1) - at(b, 1), at(a, 2) - at(b, 2)};
    double n1 = jsmath::hypot(e1[0], e1[1], e1[2]) + frameEpsilon;
    if (n1 == 0 || std::isnan(n1)) n1 = 1;
    for (double& v : e1) v /= n1;
    double dot = e1[0] * v2[0] + e1[1] * v2[1] + e1[2] * v2[2];
    double e2[3] = {v2[0] - dot * e1[0], v2[1] - dot * e1[1], v2[2] - dot * e1[2]};
    double n2 = jsmath::hypot(e2[0], e2[1], e2[2]) + frameEpsilon;
    if (n2 == 0 || std::isnan(n2)) n2 = 1;
    for (double& v : e2) v /= n2;
    double e3[3] = {e1[1] * e2[2] - e1[2] * e2[1], e1[2] * e2[0] - e1[0] * e2[2], e1[0] * e2[1] - e1[1] * e2[0]};
    for (int x = 0; x < 3; ++x) {
      rot[token * 9 + x * 3] = (float)e1[x]; rot[token * 9 + x * 3 + 1] = (float)e2[x]; rot[token * 9 + x * 3 + 2] = (float)e3[x];
    }
  }
  Geometry g;
  size_t pairs = (size_t)tokens * tokens;
  g.pseudoBetaMask2d.assign(pairs, 0); g.backboneMask2d.assign(pairs, 0); g.unitVector.assign(pairs * 3, 0); g.bin.assign(pairs, -1);
  for (int i = 0; i < tokens; ++i)
    for (int j = 0; j < tokens; ++j) {
      size_t pair = (size_t)i * tokens + j;
      double chain = multichain[pair];
      g.pseudoBetaMask2d[pair] = (float)((double)betaMask[i] * betaMask[j] * chain);
      float backbone = (float)((double)frameMask[i] * frameMask[j] * chain);
      g.backboneMask2d[pair] = backbone;
      double dx = (double)trans[j * 3] - trans[i * 3], dy = (double)trans[j * 3 + 1] - trans[i * 3 + 1], dz = (double)trans[j * 3 + 2] - trans[i * 3 + 2];
      size_t row = (size_t)i * 9;
      double x = (double)rot[row] * dx + (double)rot[row + 3] * dy + (double)rot[row + 6] * dz;
      double y = (double)rot[row + 1] * dx + (double)rot[row + 4] * dy + (double)rot[row + 7] * dz;
      double z = (double)rot[row + 2] * dx + (double)rot[row + 5] * dy + (double)rot[row + 8] * dz;
      double length = std::sqrt(x * x + y * y + z * z);
      double norm = addFrameEpsilon ? length + frameEpsilon : std::max(length, 1e-6);
      g.unitVector[pair * 3] = (float)((x / norm) * backbone);
      g.unitVector[pair * 3 + 1] = (float)((y / norm) * backbone);
      g.unitVector[pair * 3 + 2] = (float)((z / norm) * backbone);
    }
  if (chai) {
    // chai-lab 0.6.1 TemplateHit.indices_query includes internal gaps and
    // trims the ends. LoadedTemplate gives a missing beta within that span
    // distance 100 (class 37). align_2d leaves each flank at zero.
    const auto covered = coverageOf(t, tokens);
    std::vector<bool> aligned(tokens);
    for (int i = 0; i < tokens; ++i) {
      bool left = false, right = false;
      for (int j = 0; j < tokens; ++j) {
        if (!covered[j] || !multichain[(size_t)i * tokens + j]) continue;
        left |= j <= i;
        right |= j >= i;
      }
      aligned[i] = left && right;
    }
    for (int i = 0; i < tokens; ++i)
      for (int j = 0; j < tokens; ++j) {
        size_t pair = (size_t)i * tokens + j;
        // TemplateDistogramGenerator reserves 38 for different chains.
        int cls = !multichain[pair] ? 38 : (aligned[i] && aligned[j] ? 37 : 0);
        if (g.pseudoBetaMask2d[pair] > 0) {
          double sq = 1e-10;
          for (int k = 0; k < 3; ++k) { double d = (double)beta[i * 3 + k] - beta[j * 3 + k]; sq += d * d; }
          float distance = (float)std::sqrt(sq);
          cls = 0;
          for (int e = 1; e < 38; ++e) if (distance > (float)(3.25 + (47.5 * e) / 37)) ++cls;
        }
        g.bin[pair] = cls;
      }
    return g;
  }
  double lower[39];
  for (int bin = 0; bin < DGRAM_BINS; ++bin) {
    double edge = DGRAM_MIN + (DGRAM_MAX - DGRAM_MIN) * ((double)bin / (DGRAM_BINS - 1));
    lower[bin] = edge * edge;
  }
  for (int i = 0; i < tokens; ++i)
    for (int j = 0; j < tokens; ++j) {
      size_t pair = (size_t)i * tokens + j;
      if (g.pseudoBetaMask2d[pair] == 0) continue;
      double dx = (double)beta[i * 3] - beta[j * 3], dy = (double)beta[i * 3 + 1] - beta[j * 3 + 1], dz = (double)beta[i * 3 + 2] - beta[j * 3 + 2];
      double d2 = dx * dx + dy * dy + dz * dz;
      for (int bin = 0; bin < DGRAM_BINS; ++bin) {
        double upperEdge = bin + 1 < DGRAM_BINS ? lower[bin + 1] : 1e8;
        if (d2 > lower[bin] && d2 < upperEdge) { g.bin[pair] = bin; break; }
      }
    }
  return g;
}

// A fused embedder's feature row for one pair (dense, `width` columns) - protenix's 108, boltz2's 109, rf3's 66
struct FusedRows {
  int width = 0, tokens = 0;
  std::function<void(int i, int j, std::vector<float>& row)> fill;   // row zeroed by the caller
};

inline FusedRows rosettafold3Rows(const TemplateSlot& t, const std::vector<float>& asymMask, int tokens) {
  std::vector<double> bounds;
  for (int at = 0; at < 30; ++at) bounds.push_back(1.0 + at * 0.1);
  for (int at = 0; at < 33; ++at) bounds.push_back(4.0 + at * 0.5);
  auto ca = std::make_shared<std::vector<float>>((size_t)tokens * 3);
  auto caMask = std::make_shared<std::vector<float>>(tokens);
  for (int token = 0; token < tokens; ++token) {
    int slot = backboneSlots(t.aatype[token])[1];
    (*caMask)[token] = t.atomMask[(size_t)token * NUM_DENSE + slot];
    for (int x = 0; x < 3; ++x) (*ca)[token * 3 + x] = t.atomPositions[((size_t)token * NUM_DENSE + slot) * 3 + x];
  }
  // RF3 inference conditions every template token at noise scale 1e-5 (rf3/inference_engines/rf3.py:251,309-311;
  // configs/inference_engine/rf3.yaml:17) and the pair feature is the JOINT scale sqrt(ns_i^2 + ns_j^2) through
  // AF3's noise-level transform (rf3/model/layers/pairformer_layers.py:730-734)
  const double noiseLevel = (std::log(std::sqrt(2.0) * 1e-5 / 16.0) + 1.2) / 1.5;
  FusedRows r;
  r.width = 66; r.tokens = tokens;
  r.fill = [=, &asymMask](int i, int j, std::vector<float>& row) {
    double has = (double)(*caMask)[i] * (*caMask)[j] * asymMask[(size_t)i * tokens + j];
    if (!(has > 0)) return;
    double squared = 1e-10;
    for (int x = 0; x < 3; ++x) { double d = (double)(*ca)[i * 3 + x] - (*ca)[j * 3 + x]; squared += d * d; }
    double distance = std::isfinite(squared) ? std::sqrt(squared) : 1e9;
    int bin = 0;
    for (double b : bounds) if (distance > b) ++bin;
    row[bin] = (float)has;
    row[64] = (float)has;
    row[65] = (float)(noiseLevel * has);
  };
  return r;
}

inline FusedRows boltz2Rows(const TemplateSlot& t, const std::vector<float>& asymMask, int tokens) {
  const int BINS = 38, RESTYPES = 33, WIDTH = BINS + 1 + 3 + 1 + RESTYPES * 2, restypeAt = BINS + 1 + 3 + 1;
  auto cb = std::make_shared<std::vector<float>>(), cbMask = std::make_shared<std::vector<float>>();
  pseudoBeta(t.aatype, t.atomPositions, t.atomMask, tokens, *cb, *cbMask);
  auto rotation = std::make_shared<std::vector<float>>((size_t)tokens * 9), translation = std::make_shared<std::vector<float>>((size_t)tokens * 3);
  auto frameMask = std::make_shared<std::vector<float>>(tokens), covered = std::make_shared<std::vector<float>>(tokens);
  auto ca = std::make_shared<std::vector<float>>((size_t)tokens * 3);
  for (int token = 0; token < tokens; ++token) {
    double any = 0;
    for (int k = 0; k < NUM_DENSE; ++k) any += t.atomMask[(size_t)token * NUM_DENSE + k];
    (*covered)[token] = any > 0 ? 1 : 0;
    auto bb = backboneSlots(t.aatype[token]);
    auto at = [&](int slot, int axis) { return (double)t.atomPositions[((size_t)token * NUM_DENSE + slot) * 3 + axis]; };
    (*frameMask)[token] = (float)((double)t.atomMask[(size_t)token * NUM_DENSE + bb[0]] * t.atomMask[(size_t)token * NUM_DENSE + bb[1]]
                                  * t.atomMask[(size_t)token * NUM_DENSE + bb[2]]);
    double v1[3], v2[3];
    for (int x = 0; x < 3; ++x) { v1[x] = at(bb[0], x) - at(bb[1], x); v2[x] = at(bb[2], x) - at(bb[1], x); }
    auto norm = [](const double* v) { return std::sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]) + 1e-10; };   // (x ** 2 is x * x in V8)
    double e1[3];
    for (int x = 0; x < 3; ++x) e1[x] = v1[x] / norm(v1);
    double dot = e1[0] * v2[0] + e1[1] * v2[1] + e1[2] * v2[2];
    double u2[3];
    for (int x = 0; x < 3; ++x) u2[x] = v2[x] - e1[x] * dot;
    double e2[3];
    for (int x = 0; x < 3; ++x) e2[x] = u2[x] / norm(u2);
    double e3[3] = {e1[1] * e2[2] - e1[2] * e2[1], e1[2] * e2[0] - e1[0] * e2[2], e1[0] * e2[1] - e1[1] * e2[0]};
    for (int d = 0; d < 3; ++d) {
      (*rotation)[token * 9 + d * 3] = (float)e1[d]; (*rotation)[token * 9 + d * 3 + 1] = (float)e2[d]; (*rotation)[token * 9 + d * 3 + 2] = (float)e3[d];
    }
    for (int x = 0; x < 3; ++x) { (*translation)[token * 3 + x] = (float)at(bb[1], x); (*ca)[token * 3 + x] = (float)at(bb[1], x); }
  }
  std::vector<double> edges;
  for (int i = 0; i < 37; ++i) edges.push_back(3.25 + (50.75 - 3.25) * i / 36);
  auto aatype = std::make_shared<std::vector<int>>(t.aatype);
  FusedRows r;
  r.width = WIDTH; r.tokens = tokens;
  r.fill = [=, &asymMask](int i, int j, std::vector<float>& row) {
    size_t pair = (size_t)i * tokens + j;
    double asym = asymMask[pair];
    double squared = 1e-10;
    for (int x = 0; x < 3; ++x) { double d = (double)(*cb)[i * 3 + x] - (*cb)[j * 3 + x]; squared += d * d; }
    double distance = std::sqrt(squared);
    int bin = 0;
    for (double e : edges) if (distance > e) ++bin;
    row[bin] = (float)asym;
    row[BINS] = (float)((double)(*cbMask)[i] * (*cbMask)[j] * asym);
    for (int k = 0; k < 3; ++k) {
      double value = 0;
      for (int d = 0; d < 3; ++d) value += (double)(*rotation)[j * 9 + d * 3 + k] * ((double)(*ca)[i * 3 + d] - (*translation)[j * 3 + d]);
      double sign = value > 0 ? 1 : value < 0 ? -1 : value;
      row[BINS + 1 + k] = (float)(sign * asym);
    }
    row[BINS + 4] = (float)((double)(*frameMask)[i] * (*frameMask)[j] * asym);
    int ti = (*covered)[i] != 0 ? (*aatype)[i] + 2 : 0, tj = (*covered)[j] != 0 ? (*aatype)[j] + 2 : 0;
    if (ti >= 0 && ti < RESTYPES) row[restypeAt + ti] = 1;
    if (tj >= 0 && tj < RESTYPES) row[restypeAt + RESTYPES + tj] = 1;
  };
  return r;
}

// protenix's 108: the nine-projection embedder's own features, concatenated
inline FusedRows protenixRows(const TemplateSlot& t, const std::vector<float>& mask, int tokens, int distogramBins, int restypes, int width) {
  if (distogramBins != 39) throw std::runtime_error("this dialect wants " + std::to_string(distogramBins) + " distogram bins and templateGeometry computes 39");
  // Protenix and Mol-1 TemplateFeatures.compute_template_unit_vector add epsilon=1e-6 after each norm, matching OpenDDE.
  auto g = std::make_shared<Geometry>(templateGeometry(t, mask, tokens, false, true));
  auto aatype = std::make_shared<std::vector<int>>(t.aatype);
  FusedRows r;
  r.width = width; r.tokens = tokens;
  int restypeI = distogramBins + 1, restypeJ = restypeI + restypes, vectorAt = restypeJ + restypes;
  r.fill = [=](int i, int j, std::vector<float>& row) {
    size_t pair = (size_t)i * tokens + j;
    if (g->bin[pair] >= 0) row[g->bin[pair]] = 1;
    row[distogramBins] = g->pseudoBetaMask2d[pair];
    // a_proj one-hots the vendor's 32-class order (protenix/data/constants.py:315 STD_RESIDUES_WITH_GAP: RNA A G C U N
    // 21-25, DNA DA DG DC DT DN 26-30, GAP 31); a TemplateSlot holds the 31-class order with GAP 21, A G C U 22-25,
    // DA..DT 26-29, N 30
    static constexpr int vendorRestype[] = {
      0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20,
      31, 21, 22, 23, 24, 26, 27, 28, 29, 25
    };
    auto mapped = [&](int code) { return code >= 0 && code < 31 ? vendorRestype[code] : -1; };
    int ci = mapped((*aatype)[j]), cj = mapped((*aatype)[i]);
    if (ci >= 0 && ci < restypes) row[restypeI + ci] = 1;
    if (cj >= 0 && cj < restypes) row[restypeJ + cj] = 1;
    for (int x = 0; x < 3; ++x) row[vectorAt + x] = g->unitVector[pair * 3 + x];
    row[vectorAt + 3] = g->backboneMask2d[pair];
  };
  return r;
}

// sparseTemplateFeatures over rows: K the most nonzeros any row has (at least 1), each row's (column, value) in column
// order, padding -1 / 0
inline void sparseRows(const std::function<void(size_t row, std::vector<float>& dense)>& rowAt, size_t rows, int width,
                       std::vector<int>& idx, std::vector<float>& val, int& K) {
  std::vector<float> dense(width);
  K = 1;
  for (size_t r = 0; r < rows; ++r) {
    std::fill(dense.begin(), dense.end(), 0.0f);
    rowAt(r, dense);
    int nz = 0;
    for (float v : dense) if (v != 0) ++nz;
    K = std::max(K, nz);
  }
  idx.assign(rows * K, -1);
  val.assign(rows * K, 0.0f);
  for (size_t r = 0; r < rows; ++r) {
    std::fill(dense.begin(), dense.end(), 0.0f);
    rowAt(r, dense);
    int k = 0;
    for (int c = 0; c < width; ++c) if (dense[c] != 0) { idx[r * K + k] = c; val[r * K + k] = dense[c]; ++k; }
  }
}

}  // namespace lf
