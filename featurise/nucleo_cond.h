// Nucleo's conditioning (--model=nucleo1): the native twin of shared/af3/featurise/constraints.js (parseDotBracket,
// nucleoFeatures) and rna-template.js, matching their behaviour and refusals.
//   - the ContactMapModule's signed contact map (nucleo/data/conditioning/contacts.py), tokens x tokens: a value > 0
//     IN CONTACT, < 0 APART, 0 NEITHER, and a mask of the pairs that say anything; every other pair is unknown. From
//       --ss=<dot-bracket>     a secondary structure: () [] {} <> and Aa Bb .. pair (so a pseudoknot is written),
//                              . - , _ are unpaired, and ':' or '&' separate the chains - never anything else
//       --contacts=<file>      a pair a line, `i j [weight]` or `A:i B:j [weight]` (A the first polymer chain; weight
//                              1 when absent), `#` a comment
//     or the job's "nucleo": {"secondaryStructure": ..., "contacts": [{"residue1": ["A", 1], "residue2": ["A", 28],
//     "weight": -1}], "contactMatrix": {"contactMap": [...], "contactMapMask": [...]}}. The matrix is read first, the
//     listed pairs next and the secondary structure last, so a base pair wins its pair. A structure pairs the LAST
//     token of each residue; an empty one, or one of dots alone, is no map at all.
//   - the RnaTemplateEmbedder's slots (nucleo/data/conditioning/template_cif.py), four at most: a PDB or mmCIF file's
//     RNA ATOM C1' (C1* where there is no C1') from Model 1 at each RNA token, as the pairwise distance and its bin of
//     39 (3.25 .. 52 A in 1.25 A steps, both ends open). From
//       --template=<file>[:<chain>][@<query chain>][#<lo>-<hi>[+<lo>-<hi>]]     comma-separated slots
//     or the job's "nucleo": {"templates": [{"path" | "text", "chain", "queryChain", "chainMap", "residueOffset",
//     "residueMap", "ranges"}]}. With no chain named, RNA query chains match RNA template chains by chain ID when any
//     matches, else positionally among RNA chains alone; non-RNA chains are never conditioned.
// Residues are numbered 1.. within their chain. Neither is a feature unless asked for: the trunk skips a module with
// no input, and refuses one its bundle does not carry.
#pragma once
#include <algorithm>
#include <array>
#include <cerrno>
#include <climits>
#include <cmath>
#include <filesystem>
#include <map>
#include <optional>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>
#include "ccd.h"
#include "constraints.h"
#include "entries.h"
#include "featurise.h"
#include "json.h"
#include "jsnum.h"
#include "templates.h"

namespace lf {

inline constexpr int RNA_TEMPLATE_BINS = 39, MAX_RNA_TEMPLATE_SLOTS = 4;

struct NucleoContact { ResolvedEnd a, b; double weight = 1; };
struct RnaPositions {
  std::map<std::string, std::array<double, 3>> c1;            // "chain:residue" (RNA ATOM C1'/C1*, Model 1 only)
  std::set<std::string> exact;                                // the residues whose C1' is a C1' and not a C1*
  std::vector<std::string> chainOrder;                        // RNA chains that yielded >= 1 C1'/C1*, in first-seen file order
};
struct RnaTemplateSpec { std::string text, label; Json options; std::optional<RnaPositions> parsed; };
struct NucleoInput {
  Json secondaryStructure;                     // a string, a list a chain, or a map by chain; null when absent
  std::vector<NucleoContact> contacts;
  bool hasMatrix = false; std::vector<double> matrix, matrixMask;
  std::vector<RnaTemplateSpec> templates;
};

// ---------------------------------------------------------------- constraints.js parseDotBracket
inline std::string dbnStrip(const std::string& s) {
  std::string out;
  for (char c : s) if (!std::isspace((unsigned char)c)) out += c;
  return out;
}
inline std::string dbnQuote(const std::string& s) { return "\"" + s + "\""; }
// normalizeSecondaryStructure: nothing, or nothing but whitespace, is no structure
inline bool dotBracketAbsent(const Json& v) {
  auto blank = [](const Json& x) { return x.isNull() || (x.isString() && dbnStrip(x.s).empty()); };
  if (v.isArray()) return std::all_of(v.a.begin(), v.a.end(), blank);
  if (v.isObject()) return std::all_of(v.o.begin(), v.o.end(), [&](auto& kv) { return blank(kv.second); });
  return blank(v);
}
// a map's chain key: 2 or "2", "chain_2", a job chain ID (when chainIds is given), or a letter A..; -1 for anything else
inline int nucleoChainKey(const std::string& key, const std::vector<std::string>* chainIds = nullptr) {
  auto parseIdx = [](const std::string& s) -> int {
    if (s.empty() || !std::all_of(s.begin(), s.end(), [](unsigned char c) { return std::isdigit(c) != 0; })) return -1;
    errno = 0;
    char* stop = nullptr;
    const long long v = std::strtoll(s.c_str(), &stop, 10);
    if (*stop || errno == ERANGE || v > INT_MAX) return INT_MAX;
    return (int)v;
  };
  if (int v = parseIdx(key); v >= 0) return v;
  if (key.rfind("chain_", 0) == 0) {
    if (int v = parseIdx(key.substr(6)); v >= 0) return v;
  }
  if (chainIds) {
    for (size_t i = 0; i < chainIds->size(); ++i)
      if (!(*chainIds)[i].empty() && (*chainIds)[i] == key) return (int)i;
  }
  if (key.size() == 1 && key[0] >= 'A' && key[0] <= 'Z') return key[0] - 'A';
  return -1;
}

struct DbnEnd { int chain, index; };
// the pairs of a dot-bracket structure, each end a (chain, 0-based residue); `lengths` the polymer chains' residues
inline std::vector<std::pair<DbnEnd, DbnEnd>> parseDotBracket(const Json& structure, const std::vector<int>& lengths,
                                                              const std::vector<std::string>* chainIds = nullptr) {
  const std::string S = "secondaryStructure";
  const int chains = (int)lengths.size();
  std::vector<std::pair<int, std::string>> segments;
  auto entry = [&](int chain, const Json& text) {
    if (text.isNull() || (text.isString() && dbnStrip(text.s).empty())) return;
    if (!text.isString()) throw std::runtime_error(S + " chain " + std::to_string(chain) + ": expected dot-bracket string");
    segments.push_back({chain, dbnStrip(text.s)});
  };
  if (structure.isString()) {
    const std::string cleaned = dbnStrip(structure.s);
    if (chains > 1) {
      int total = 0;
      for (int n : lengths) total += n;
      if (cleaned.find_first_of("&:") != std::string::npos) {
        size_t from = 0, cut;
        while ((cut = cleaned.find_first_of("&:", from)) != std::string::npos) {
          segments.push_back({(int)segments.size(), cleaned.substr(from, cut - from)});
          from = cut + 1;
        }
        segments.push_back({(int)segments.size(), cleaned.substr(from)});
        if ((int)segments.size() != chains)
          throw std::runtime_error(S + " has " + std::to_string(segments.size()) + " chain segment(s) for " + std::to_string(chains) + " polymer chains");
      } else if ((int)cleaned.size() == total) {
        for (int c = 0, offset = 0; c < chains; offset += lengths[c++]) segments.push_back({c, cleaned.substr(offset, lengths[c])});
      } else {
        throw std::runtime_error(S + " has " + std::to_string(cleaned.size()) + " characters for " + std::to_string(total) + " residues across "
                                 + std::to_string(chains) + " chains");
      }
    } else segments.push_back({0, cleaned});
  } else if (structure.isArray()) {
    if ((int)structure.a.size() > chains)
      throw std::runtime_error(S + " has " + std::to_string(structure.a.size()) + " entries for " + std::to_string(chains) + " polymer chains");
    for (size_t c = 0; c < structure.a.size(); ++c) entry((int)c, structure.a[c]);
  } else if (structure.isObject()) {
    for (auto& [key, text] : structure.o) {
      int chain = nucleoChainKey(key, chainIds);
      if (chain < 0) throw std::runtime_error(S + ": invalid chain key " + dbnQuote(key));
      if (chain >= chains) throw std::runtime_error(S + ": chain " + dbnQuote(key) + " out of range for " + std::to_string(chains) + " polymer chains");
      entry(chain, text);
    }
  } else throw std::runtime_error(S + " must be a dot-bracket string, array of strings, or chain map");
  for (auto& [chain, text] : segments)
    if (chain >= chains || (int)text.size() != lengths[chain])
      throw std::runtime_error(S + " chain " + std::to_string(chain) + ": " + std::to_string(text.size()) + " characters for "
                               + (chain < chains ? std::to_string(lengths[chain]) : "0") + " residues");
  // one stack an opener, shared by the chains: a pair may close in another chain
  std::vector<std::pair<char, std::vector<DbnEnd>>> stacks;
  auto stackOf = [&](char opener, bool make) -> std::vector<DbnEnd>* {
    for (auto& s : stacks) if (s.first == opener) return &s.second;
    if (!make) return nullptr;
    stacks.push_back({opener, {}});
    return &stacks.back().second;
  };
  static const std::string OPEN = "([{<", CLOSE = ")]}>", UNPAIRED = ".-,_";
  std::vector<std::pair<DbnEnd, DbnEnd>> pairs;
  for (auto& [chain, text] : segments) {
    for (int k = 0; k < (int)text.size(); ++k) {
      const char ch = text[k];
      const std::string where = S + " chain " + std::to_string(chain) + ": ", at = " at position " + std::to_string(k + 1);
      if (OPEN.find(ch) != std::string::npos || (ch >= 'A' && ch <= 'Z')) stackOf(ch, true)->push_back({chain, k});
      else if (CLOSE.find(ch) != std::string::npos || (ch >= 'a' && ch <= 'z')) {
        auto* stack = stackOf(ch >= 'a' && ch <= 'z' ? (char)(ch - 'a' + 'A') : OPEN[CLOSE.find(ch)], false);
        if (!stack || stack->empty()) throw std::runtime_error(where + "unbalanced " + dbnQuote(std::string(1, ch)) + at);
        pairs.push_back({stack->back(), {chain, k}});
        stack->pop_back();
      } else if (UNPAIRED.find(ch) == std::string::npos) throw std::runtime_error(where + "unknown character " + dbnQuote(std::string(1, ch)) + at);
    }
  }
  for (auto& [opener, stack] : stacks)
    if (!stack.empty())
      throw std::runtime_error(S + " chain " + std::to_string(stack.back().chain) + ": unclosed " + dbnQuote(std::string(1, opener)) + " at position "
                               + std::to_string(stack.back().index + 1));
  return pairs;
}

// ---------------------------------------------------------------- constraints.js nucleoFeatures
// the batch's contactMap and contactMapMask, and a line saying what they hold; neither, and "", when nothing is known
inline std::string nucleoContactMap(Batch& b, const NucleoInput& in, const std::vector<std::string>* chainIds = nullptr) {
  ConstraintTokens t = constraintTokens(b.tokens, b.dense, b.asymId, b.residueIndex, b.refMask, b.refAtomNameChars, b.chains, b.chainKinds);
  const int n = t.tokens;
  const size_t N = (size_t)n;
  std::vector<float> map(N * N, 0.f), mask(N * N, 0.f);
  bool known = false;
  auto set = [&](int i, int j, double v) {
    map[i * N + j] = map[j * N + i] = (float)v;
    mask[i * N + j] = mask[j * N + i] = 1.f;
    known = true;
  };
  if (in.hasMatrix) {
    const std::string where = "contactMatrix";
    if (in.matrix.size() != N * N || in.matrixMask.size() != N * N)
      throw std::runtime_error(where + ": contactMatrix expects length " + std::to_string(N * N) + " arrays");
    for (int i = 0; i < n; ++i) for (int j = i; j < n; ++j) {
      const std::string at = " at (" + std::to_string(i) + ", " + std::to_string(j) + ")";
      const double mi = in.matrixMask[i * N + j], mj = in.matrixMask[j * N + i], vi = in.matrix[i * N + j], vj = in.matrix[j * N + i];
      if (!std::isfinite(mi) || !std::isfinite(mj)) throw std::runtime_error(where + ": contactMapMask contains non-finite value" + at);
      if (!(mi > 0) && !(mj > 0)) continue;
      if (i == j) throw std::runtime_error(where + ": diagonal contact" + at + " is not allowed");
      if ((mi > 0 && !std::isfinite(vi)) || (mj > 0 && !std::isfinite(vj))) throw std::runtime_error(where + ": contactMap contains non-finite value" + at);
      if (mi > 0 && mj > 0 && vi != vj) throw std::runtime_error(where + ": contactMap is asymmetric" + at);
      set(i, j, mi > 0 ? vi : vj);     // (one triangle is mirrored)
    }
  }
  for (size_t k = 0; k < in.contacts.size(); ++k) {
    const std::string where = "contacts[" + std::to_string(k) + "]";
    auto token = [&](const ResolvedEnd& end, const char* which) {
      int picked = -1;      // (the LAST token of the residue: a modified one's is its last atom)
      for (int i = 0; i < n; ++i)
        if (t.asym[i] == end.asym && t.residue[i] == end.residue && (!end.hasAtom || end.atom.empty() || t.names[i].count(end.atom))) picked = i;
      if (picked < 0) throw std::runtime_error(where + " " + which + " " + describeEnd(end) + " names no token of the input");
      return picked;
    };
    if (!std::isfinite(in.contacts[k].weight)) throw std::runtime_error(where + ": weight must be a finite number");
    const int i = token(in.contacts[k].a, "residue1"), j = token(in.contacts[k].b, "residue2");
    if (i == j) throw std::runtime_error(where + ": self-contact on token " + std::to_string(i) + " is not allowed");
    set(i, j, in.contacts[k].weight);
  }
  if (!dotBracketAbsent(in.secondaryStructure)) {
    std::vector<std::map<int, int>> last(t.polymerChains);      // a polymer chain's residue -> its last token
    for (int i = 0; i < n; ++i) if (t.asym[i] >= 0 && t.asym[i] < t.polymerChains) last[t.asym[i]][t.residue[i]] = i;
    std::vector<std::vector<int>> tokenOf;
    std::vector<int> lengths;
    for (auto& chain : last) {
      tokenOf.push_back({});
      for (auto& [residue, token] : chain) tokenOf.back().push_back(token);
      lengths.push_back((int)chain.size());
    }
    for (auto& [x, y] : parseDotBracket(in.secondaryStructure, lengths, chainIds)) set(tokenOf[x.chain][x.index], tokenOf[y.chain][y.index], 1.0);
  }
  if (!known) return "";         // (a structure of dots alone: no map, the fold unconditioned)
  int contact = 0, apart = 0, neither = 0;
  for (int i = 0; i < n; ++i) for (int j = i + 1; j < n; ++j) {
    if (mask[i * N + j] == 0) continue;
    const float v = map[i * N + j];
    ++(v > 0 ? contact : v < 0 ? apart : neither);
  }
  b.contactMap = std::move(map); b.contactMapMask = std::move(mask);
  return "contact map: " + std::to_string(contact) + " pairs in contact, " + std::to_string(apart) + " apart, " + std::to_string(neither)
         + " neither; every other pair unknown";
}

// --contacts=<file> under nucleo1: `i j [weight]` or `A:i B:j [weight]` a line
inline std::vector<NucleoContact> nucleoContactFile(const std::string& path, const std::string& text) {
  std::vector<NucleoContact> out;
  std::istringstream in(text);
  std::string line;
  for (int lineNo = 1; std::getline(in, line); ++lineNo) {
    const std::string where = path + ":" + std::to_string(lineNo) + ": ";
    line = line.substr(0, line.find('#'));
    std::istringstream fields(line);
    std::vector<std::string> w;
    for (std::string x; fields >> x;) w.push_back(x);
    if (w.empty()) continue;
    if (w.size() != 2 && w.size() != 3) throw std::runtime_error(where + "want `i j [weight]`");
    auto end = [&](const std::string& field) {
      const size_t colon = field.find(':');
      const std::string id = colon == std::string::npos ? "A" : field.substr(0, colon), number = field.substr(colon == std::string::npos ? 0 : colon + 1);
      if (id.size() != 1 || id[0] < 'A' || id[0] > 'Z') throw std::runtime_error(where + "a chain is one letter A.. (the polymer chains in order), not " + id);
      errno = 0;
      char* stop = nullptr;
      const long long v = std::strtoll(number.c_str(), &stop, 10);
      if (number.empty() || *stop || errno == ERANGE || v < 1 || v > INT_MAX) throw std::runtime_error(where + "not a residue number: " + field);
      return ResolvedEnd{id[0] - 'A', (int)v, false, ""};
    };
    NucleoContact c{end(w[0]), end(w[1]), 1.0};
    if (w.size() == 3) {
      char* stop = nullptr;
      c.weight = std::strtod(w[2].c_str(), &stop);
      if (*stop || !std::isfinite(c.weight)) throw std::runtime_error(where + "a weight is a finite number (> 0 in contact, < 0 apart, 0 neither), not " + w[2]);
    }
    out.push_back(c);
  }
  return out;
}

// ---------------------------------------------------------------- rna-template.js
inline bool isRnaTemplateResidue(const std::string& rawResName) {
  const std::string r = upper(trimWs(rawResName));
  if (r.empty() || r == "." || r == "?") return false;
  static const std::set<std::string> nonRna = {
    // 20 standard amino acids + non-canonical/unknown protein residues
    "ALA", "ARG", "ASN", "ASP", "CYS", "GLN", "GLU", "GLY", "HIS", "ILE",
    "LEU", "LYS", "MET", "PHE", "PRO", "SER", "THR", "TRP", "TYR", "VAL",
    "UNK", "MSE", "SEC", "PYL",
    // standard DNA residues
    "DA", "DC", "DG", "DT", "DN", "DI", "DU",
  };
  return nonRna.count(r) == 0;
}

inline RnaPositions rnaTemplatePositions(const std::string& text) {
  RnaPositions out;
  auto record = [&](const std::string& chain, long long residue, const std::string& name, const std::array<double, 3>& pos) {
    if (name != "C1'" && name != "C1*") return;
    if (std::find(out.chainOrder.begin(), out.chainOrder.end(), chain) == out.chainOrder.end()) out.chainOrder.push_back(chain);
    const std::string key = chain + ":" + std::to_string(residue);
    if (name == "C1'") { if (out.exact.insert(key).second) out.c1[key] = pos; }
    else out.c1.emplace(key, pos);
  };
  if (text.find("_atom_site.") != std::string::npos) {
    // parseCifAtoms already tracks the first observed pdbx_PDB_model_num and skips subsequent models
    const auto raw = parseCifAtoms(text);
    std::vector<const CifAtom*> kept;
    kept.reserve(raw.size());
    for (auto& a : raw) {
      if (a.hetero) continue;
      if (!isRnaTemplateResidue(a.resName)) continue;
      if (!std::isfinite(a.x) || !std::isfinite(a.y) || !std::isfinite(a.z) || !std::isfinite(a.resSeq)
          || a.resSeq < -2147483648.0 || a.resSeq > 2147483647.0) continue;
      kept.push_back(&a);
    }
    auto residueKey = [](const CifAtom& a) { return a.chain + ":" + std::to_string((long long)a.resSeq) + a.iCode; };
    std::vector<AltAtom> alts;
    alts.reserve(kept.size());
    for (auto* a : kept) alts.push_back({residueKey(*a), a->altLoc, a->occupancy});
    const auto keep = chosenAltLocs(alts);
    for (auto* a : kept) {
      if (auto k = keep.find(residueKey(*a)); !a->altLoc.empty() && (k == keep.end() || k->second != a->altLoc)) continue;
      record(a->chain, (long long)a->resSeq, a->name, {a->x, a->y, a->z});
    }
    return out;
  }
  // PDB ATOM records by fixed column (Model 1 only: accept atoms before any MODEL or inside the first MODEL;
  // stop recording coordinates once the first ENDMDL or a second MODEL is reached)
  struct A { std::string chain, residue, name, alt; double occupancy; std::array<double, 3> p; };
  std::vector<A> atoms;
  std::vector<AltAtom> alts;
  std::istringstream in(text);
  bool seenModel = false;
  for (std::string line; std::getline(in, line);) {
    if (!line.empty() && line.back() == '\r') line.pop_back();
    auto slice = [&](size_t a, size_t b) { return a >= line.size() ? std::string() : line.substr(a, b - a); };
    const std::string rec = slice(0, 6);
    if (rec.compare(0, 5, "MODEL") == 0 && (rec.size() == 5 || std::isspace((unsigned char)rec[5]))) {
      if (seenModel) break;
      seenModel = true;
      continue;
    }
    if (rec == "ENDMDL" && (line.size() == 6 || std::isspace((unsigned char)line[6]))) break;
    if (rec != "ATOM  ") continue;
    if (line.size() < 54) continue;
    if (!isRnaTemplateResidue(slice(17, 20))) continue;
    const std::string xs = trimWs(slice(30, 38)), ys = trimWs(slice(38, 46)), zs = trimWs(slice(46, 54));
    if (xs.empty() || ys.empty() || zs.empty()) continue;
    const double x = jsNumberOf(xs), y = jsNumberOf(ys), z = jsNumberOf(zs), occupancy = jsNumberOf(slice(54, 60));
    if (!std::isfinite(x) || !std::isfinite(y) || !std::isfinite(z)) continue;
    atoms.push_back({slice(21, 22), trimWs(slice(22, 27)), trimWs(slice(12, 16)), trimWs(slice(16, 17)), std::isfinite(occupancy) ? occupancy : 1, {x, y, z}});
    alts.push_back({atoms.back().chain + ":" + atoms.back().residue, atoms.back().alt, atoms.back().occupancy});
  }
  const auto keep = chosenAltLocs(alts);
  for (auto& a : atoms) {
    if (auto k = keep.find(a.chain + ":" + a.residue); !a.alt.empty() && (k == keep.end() || k->second != a.alt)) continue;
    const double residue = jsParseInt(a.residue);
    if (std::isfinite(residue) && residue >= -2147483648.0 && residue <= 2147483647.0) record(a.chain, (long long)residue, a.name, a.p);
  }
  return out;
}

// a per-chain option's entry for a query chain: by its number, job chain ID, letter A.., or chain_<number>
inline const Json* rnaPerChain(const Json& spec, int asym, const std::vector<std::string>* chainIds = nullptr) {
  if (const Json* v = spec.get(std::to_string(asym))) return v;
  const std::string jobId = (chainIds && asym >= 0 && asym < (int)chainIds->size()) ? (*chainIds)[asym] : std::string();
  if (!jobId.empty()) {
    if (const Json* v = spec.get(jobId)) return v;
  }
  if (asym >= 0 && asym < 26) {
    const std::string letter(1, (char)('A' + asym));
    bool belongsToOther = false;
    if (chainIds) {
      for (size_t i = 0; i < chainIds->size(); ++i)
        if ((int)i != asym && (*chainIds)[i] == letter) { belongsToOther = true; break; }
    }
    if (!belongsToOther) {
      if (const Json* v = spec.get(letter)) return v;
    }
  }
  return spec.get("chain_" + std::to_string(asym));
}
inline long long rnaInteger(const Json& v, const std::string& what, bool numberOnly = false) {
  const double n = (!numberOnly && v.isString()) ? jsNumberOf(v.s) : v.isNumber() ? v.n : NAN;
  if (!std::isfinite(n) || n != std::floor(n) || n < -2147483648.0 || n > 2147483647.0)
    throw std::runtime_error("RNA template " + what + " must be an integer");
  return (long long)n;
}

inline std::map<int, std::string> resolveRnaTemplateChainMap(const Json& o, const RnaPositions& file,
                                                             const std::vector<std::string>& chainKinds,
                                                             const std::vector<std::string>* chainIds,
                                                             int& singleQueryOut) {
  static const std::set<std::string> known = {"path", "text", "chain", "queryChain", "chainMap", "residueOffset", "residueMap", "ranges"};
  for (auto& [key, value] : o.o) if (!known.count(key)) throw std::runtime_error("RNA template: unsupported field " + key);
  const int polymers = (int)chainKinds.size();
  const Json* chain = o.get("chain"), *queryChain = o.get("queryChain"), *chains = o.get("chainMap");
  if (Json::absent(chain)) chain = nullptr;
  if (Json::absent(queryChain)) queryChain = nullptr;
  if (chain && !chain->isString()) throw std::runtime_error("RNA template chain must be the file's chain ID");
  std::vector<int> rnaQueryAsyms;
  for (int asym = 0; asym < polymers; ++asym)
    if (chainKinds[asym] == "rna") rnaQueryAsyms.push_back(asym);
  auto requireRnaQueryAsym = [&](int asym, const std::string& label) {
    if (asym < 0 || asym >= polymers || chainKinds[asym] != "rna") {
      const std::string kind = (asym >= 0 && asym < polymers) ? chainKinds[asym] : "non-polymer/out-of-range";
      throw std::runtime_error("RNA template " + label + " targets non-RNA chain " + std::to_string(asym) + " (" + kind
                               + "); RNA templates can only condition RNA chains");
    }
  };
  auto queryChainId = [&](int asym) -> std::string {
    if (chainIds && asym >= 0 && asym < (int)chainIds->size() && !(*chainIds)[asym].empty()) return (*chainIds)[asym];
    return asym >= 0 && asym < 26 ? std::string(1, (char)('A' + asym)) : std::string();
  };
  singleQueryOut = -1;
  std::map<int, std::string> chainMap;       // query RNA asym -> the file's RNA chain
  if (!Json::absent(chains)) {
    if (!chains->isObject()) throw std::runtime_error("RNA template chainMap must map query chains to the file's chain IDs");
    for (auto& [key, fileChain] : chains->o) {
      const int asym = nucleoChainKey(key, chainIds);
      if (asym < 0) throw std::runtime_error("rnaTemplateSlotFromStructure: invalid chain key " + dbnQuote(key));
      if (!fileChain.isString()) throw std::runtime_error("RNA template chainMap must map query chains to the file's chain IDs");
      requireRnaQueryAsym(asym, "chainMap[" + dbnQuote(key) + "]");
      chainMap[asym] = fileChain.s;
    }
    if (file.chainOrder.empty())
      throw std::runtime_error("RNA template structure mapped 0 tokens: no RNA chains with C1' atoms found in template");
  } else if (chain) {
    if (queryChain) {
      singleQueryOut = (int)rnaInteger(*queryChain, "queryChain", true);
      requireRnaQueryAsym(singleQueryOut, "queryChain");
    } else {
      if (rnaQueryAsyms.empty())
        throw std::runtime_error("RNA template cannot condition this job: query has no RNA chains");
      singleQueryOut = rnaQueryAsyms[0];
    }
    if (file.chainOrder.empty())
      throw std::runtime_error("RNA template structure mapped 0 tokens: no RNA chains with C1' atoms found in template");
    chainMap[singleQueryOut] = chain->s;
  } else if (queryChain) {
    singleQueryOut = (int)rnaInteger(*queryChain, "queryChain", true);
    requireRnaQueryAsym(singleQueryOut, "queryChain");
    if (file.chainOrder.empty())
      throw std::runtime_error("RNA template structure mapped 0 tokens: no RNA chains with C1' atoms found in template");
    chainMap[singleQueryOut] = file.chainOrder[0];
  } else {
    if (file.chainOrder.empty())
      throw std::runtime_error("RNA template structure mapped 0 tokens: no RNA chains with C1' atoms found in template");
    if (rnaQueryAsyms.empty())
      throw std::runtime_error("RNA template structure mapped 0 tokens: query has no RNA chains");
    // Default auto-mapping: match RNA query chains to extracted RNA template chains by chain ID first;
    // only fall back to positional RNA-to-RNA matching when 0 RNA query chains match by ID.
    for (int asym : rnaQueryAsyms) {
      const std::string id = queryChainId(asym);
      if (!id.empty() && std::find(file.chainOrder.begin(), file.chainOrder.end(), id) != file.chainOrder.end())
        chainMap[asym] = id;
    }
    if (chainMap.empty()) {
      const size_t n = std::min(rnaQueryAsyms.size(), file.chainOrder.size());
      for (size_t i = 0; i < n; ++i) chainMap[rnaQueryAsyms[i]] = file.chainOrder[i];
    }
  }
  return chainMap;
}

// pre-search validation: parse template coordinates once and refuse invalid options, non-RNA targets,
// empty RNA templates, or RNA-less queries before --searched or MMseqs2 touches disk/network
inline void validateRnaTemplatePreSearch(RnaTemplateSpec& spec, const std::vector<std::string>& chainKinds,
                                         const std::vector<std::string>* chainIds = nullptr) {
  if (!spec.parsed) spec.parsed = rnaTemplatePositions(spec.text);
  int ignoredQuery = -1;
  (void)resolveRnaTemplateChainMap(spec.options, *spec.parsed, chainKinds, chainIds, ignoredQuery);
}

struct RnaTemplateSlot { std::vector<float> coords, mask; int covered = 0, of = 0; };
// one slot off a structure (rnaTemplateSlotFromStructure): `o` the slot's options, an object
inline RnaTemplateSlot rnaTemplateSlot(const std::string& text, const Batch& b, const Json& o,
                                       const std::vector<std::string>* chainIds = nullptr,
                                       const RnaPositions* cached = nullptr) {
  const int tokens = b.tokens, polymers = (int)b.chains.size();
  const RnaPositions parsedOwned = cached ? RnaPositions() : rnaTemplatePositions(text);
  const RnaPositions& file = cached ? *cached : parsedOwned;
  std::vector<std::string> kinds(polymers, "protein");
  for (int asym = 0; asym < polymers && asym < (int)b.chainKinds.size(); ++asym) kinds[asym] = b.chainKinds[asym];
  int query = -1;
  const std::map<int, std::string> chainMap = resolveRnaTemplateChainMap(o, file, kinds, chainIds, query);
  const Json* chain = o.get("chain"), *queryChain = o.get("queryChain"), *ranges = o.get("ranges"),
            *offsets = o.get("residueOffset"), *residues = o.get("residueMap");
  if (Json::absent(chain)) chain = nullptr;
  if (Json::absent(queryChain)) queryChain = nullptr;
  auto checkPerChainKeys = [&](const Json& obj, const std::string& what) {
    for (auto& [key, val] : obj.o) {
      const int asym = nucleoChainKey(key, chainIds);
      if (asym < 0 || asym >= polymers)
        throw std::runtime_error("RNA template " + what + ": unknown chain key " + dbnQuote(key));
    }
  };
  if (!Json::absent(ranges) && ranges->isObject()) checkPerChainKeys(*ranges, "ranges");
  if (!Json::absent(offsets) && offsets->isObject()) checkPerChainKeys(*offsets, "residueOffset");
  // residueMap: {query residue: file residue} for every mapped chain, or such a map a chain
  bool perChainMap = false, expectMapped = false;
  if (!Json::absent(residues)) {
    if (!residues->isObject()) throw std::runtime_error("rnaTemplateSlotFromStructure: residueMap must be a Map or plain object");
    for (auto& [key, value] : residues->o) perChainMap = perChainMap || value.isObject() || value.isArray();
    if (perChainMap) checkPerChainKeys(*residues, "residueMap");
    expectMapped = !perChainMap && !residues->o.empty();
    for (auto& [key, value] : residues->o) expectMapped = expectMapped || (value.isObject() && !value.o.empty());
  }
  RnaTemplateSlot slot;
  slot.coords.assign((size_t)tokens * 3, 0.f); slot.mask.assign(tokens, 0.f);
  if (chain || queryChain) {
    slot.of = query >= 0 && query < polymers ? (int)b.chains[query].size() : 0;
  } else {
    for (int asym = 0; asym < polymers; ++asym)
      if (kinds[asym] == "rna") slot.of += (int)b.chains[asym].size();
  }
  int mapped = 0;
  for (int t = 0; t < tokens; ++t) {
    const int asym = b.asymId[t] - 1, residue = b.residueIndex[t];
    auto fileChain = chainMap.find(asym);
    if (fileChain == chainMap.end()) continue;
    if (!Json::absent(ranges)) {
      const Json* list = ranges->isArray() ? ranges : ranges->isObject() ? rnaPerChain(*ranges, asym, chainIds) : nullptr;
      if (!ranges->isArray() && !ranges->isObject()) throw std::runtime_error("RNA template ranges must be a list of [first, last]");
      bool inside = list == nullptr;
      if (list) {
        if (!list->isArray()) throw std::runtime_error("RNA template ranges must be a list of [first, last]");
        for (auto& r : list->a) {
          if (!r.isArray() || r.a.size() != 2) throw std::runtime_error("RNA template ranges must be a list of [first, last]");
          inside = inside || (residue >= rnaInteger(r.a[0], "ranges") && residue <= rnaInteger(r.a[1], "ranges"));
        }
      }
      if (!inside) continue;
    }
    const Json* map = Json::absent(residues) || residues->o.empty() ? nullptr : perChainMap ? rnaPerChain(*residues, asym, chainIds) : residues;
    if (map && !map->isObject()) map = nullptr;
    long long fileResidue;
    if (map) {
      const Json* to = map->get(std::to_string(residue));
      if (Json::absent(to)) continue;
      fileResidue = rnaInteger(*to, "residueMap");
    } else {
      const Json* offset = Json::absent(offsets) ? nullptr : offsets->isObject() ? rnaPerChain(*offsets, asym, chainIds) : offsets;
      fileResidue = (long long)residue - (Json::absent(offset) ? 0LL : rnaInteger(*offset, "residueOffset"));
    }
    const std::string key = fileChain->second + ":" + std::to_string(fileResidue);
    auto at = file.c1.find(key);
    if (at == file.c1.end()) continue;
    for (int d = 0; d < 3; ++d) slot.coords[(size_t)t * 3 + d] = (float)at->second[d];
    slot.mask[t] = 1.f;
    ++slot.covered;
    if (map) ++mapped;
  }
  if (expectMapped && mapped == 0) throw std::runtime_error("RNA template residueMap matched 0 tokens; check chain keys and residue numbering");
  if (slot.covered == 0) throw std::runtime_error("RNA template structure mapped 0 tokens; check chain/chainMap, residueOffset, or C1' atoms");
  return slot;
}

// a slot's pairwise geometry (packRnaTemplateSlot), in float32 as the JavaScript rounds it: each pair's distance, 0
// on the diagonal and where either token has no atom, and its bin + 1 - 0 outside every bin, whose ends are open
inline void packRnaTemplateSlot(const RnaTemplateSlot& slot, int tokens, std::vector<float>& bin, std::vector<float>& distance) {
  const size_t N = (size_t)tokens;
  bin.assign(N * N, 0.f); distance.assign(N * N, 0.f);
  for (int i = 0; i < tokens; ++i) for (int j = 0; j < tokens; ++j) {
    if (i == j || !(slot.mask[i] > 0) || !(slot.mask[j] > 0)) continue;
    double sum = 0;
    for (int d = 0; d < 3; ++d) { const double x = (float)((double)slot.coords[i * 3 + d] - slot.coords[j * 3 + d]); sum += x * x; }
    const float dist = (float)std::sqrt((double)(float)sum);
    distance[i * N + j] = dist;
    for (int k = 0; k < RNA_TEMPLATE_BINS; ++k) {
      const float lower = (float)(3.25 + 1.25 * k), upper = (float)(lower + 1.25);
      if (dist > lower && dist < upper) { bin[i * N + j] = (float)(k + 1); break; }
    }
  }
}

// --template= under nucleo1: <file>[:<chain>][@<query chain>][#<lo>-<hi>[+<lo>-<hi>]], comma-separated slots
inline std::vector<RnaTemplateSpec> rnaTemplateSpecs(const std::string& arg) {
  auto text = [](const std::string& s) { Json v; v.kind = Json::String; v.s = s; return v; };
  auto number = [](double n) { Json v; v.kind = Json::Number; v.n = n; return v; };
  std::vector<RnaTemplateSpec> out;
  std::istringstream slots(arg);
  for (std::string slot; std::getline(slots, slot, ',');) {
    if (slot.empty()) continue;
    RnaTemplateSpec spec;
    spec.label = slot;
    spec.options.kind = Json::Object;
    if (size_t hash = slot.rfind('#'); hash != std::string::npos && slot.find('/', hash) == std::string::npos) {
      Json ranges; ranges.kind = Json::Array;
      std::istringstream list(slot.substr(hash + 1));
      for (std::string r; std::getline(list, r, '+');) {
        errno = 0;
        char* stop = nullptr;
        const long long lo = std::strtoll(r.c_str(), &stop, 10);
        const long long hi = *stop == '-' ? std::strtoll(stop + 1, &stop, 10) : lo;
        if (r.empty() || *stop || errno == ERANGE || lo < 1 || hi < lo || hi > INT_MAX)
          throw std::runtime_error("--template=" + slot + ": a range is <first>-<last>, residues from 1");
        Json one; one.kind = Json::Array; one.a = {number((double)lo), number((double)hi)};
        ranges.a.push_back(one);
      }
      spec.options.o.push_back({"ranges", ranges});
      slot = slot.substr(0, hash);
    }
    if (size_t at = slot.rfind('@'); at != std::string::npos && slot.find('/', at) == std::string::npos) {
      errno = 0;
      char* stop = nullptr;
      const long long query = std::strtoll(slot.c_str() + at + 1, &stop, 10);
      if (at + 1 == slot.size() || *stop || errno == ERANGE || query < 0 || query > INT_MAX)
        throw std::runtime_error("--template=" + slot + ": @<query chain> counts the polymer chains from 0");
      spec.options.o.push_back({"queryChain", number((double)query)});
      slot = slot.substr(0, at);
    }
    if (size_t colon = slot.rfind(':'); colon != std::string::npos && slot.find('/', colon) == std::string::npos) {
      spec.options.o.push_back({"chain", text(slot.substr(colon + 1))});
      slot = slot.substr(0, colon);
    }
    spec.text = readFile(slot);
    out.push_back(spec);
  }
  return out;
}

// Keep the original pair tensors for readers that use them. The CUDA trunk
// also needs the mapped coordinates and mask to reproduce FP32 cdist.
inline void nucleoTemplates(Entries& E, std::vector<std::string>& said, const Batch& b, const std::vector<RnaTemplateSpec>& specs,
                            const std::vector<std::string>* chainIds = nullptr) {
  if ((int)specs.size() > MAX_RNA_TEMPLATE_SLOTS)
    throw std::runtime_error("Nucleo supports at most " + std::to_string(MAX_RNA_TEMPLATE_SLOTS) + " RNA template slots (got " + std::to_string(specs.size()) + ")");
  for (size_t k = 0; k < specs.size(); ++k) {
    RnaTemplateSlot slot = rnaTemplateSlot(specs[k].text, b, specs[k].options, chainIds, specs[k].parsed ? &*specs[k].parsed : nullptr);
    std::vector<float> bin, distance;
    packRnaTemplateSlot(slot, b.tokens, bin, distance);
    const std::string p = "batch.rnaTemplate." + std::to_string(k);
    E.t(p + ".distance", std::move(distance)); E.t(p + ".bin", std::move(bin));
    E.t(p + ".coords", std::move(slot.coords)); E.t(p + ".mask", std::move(slot.mask));
    said.push_back("rna template " + std::to_string(k) + ": " + specs[k].label + ", " + std::to_string(slot.covered) + "/" + std::to_string(slot.of) + " residues");
  }
  if (!specs.empty()) E.m("batch.rnaTemplates", (double)specs.size());
}

// ---------------------------------------------------------------- the job's "nucleo" block
inline std::optional<NucleoInput> nucleoFromJob(const Json& job, const std::string& family, bool reads,
                                                const std::string& jobDir = "") {
  const Json* block = job.get("nucleo");
  if (!block) return std::nullopt;
  if (!reads) throw std::runtime_error("the job's nucleo block (a secondary structure, contacts, RNA templates) is only read by nucleo1, not " + family);
  auto keys = [](const Json& value, const std::set<std::string>& allowed, const std::string& where) {
    if (!value.isObject()) throw std::runtime_error(where + " must be an object");
    for (auto& [key, item] : value.o) if (!allowed.count(key)) throw std::runtime_error(where + ": unsupported field " + key);
  };
  keys(*block, {"secondaryStructure", "contacts", "contactMatrix", "templates"}, "nucleo");
  NucleoInput out;
  if (const Json* ss = block->get("secondaryStructure")) out.secondaryStructure = *ss;
  // the job's chain IDs as asym numbers: the polymer chains in order, then the ligands (job.h)
  std::map<std::string, int> asymOf;
  if (const Json* sequences = job.get("sequences"); sequences && sequences->isArray()) {
    int asym = 0;
    for (bool ligands : {false, true}) for (auto& entry : sequences->a) {
      if (!entry.isObject() || entry.o.size() != 1 || (entry.o[0].first == "ligand") != ligands) continue;
      const Json* ids = entry.o[0].second.get("id");
      if (!ids) { ++asym; continue; }
      for (auto& id : ids->isArray() ? ids->a : std::vector<Json>{*ids}) asymOf.emplace(id.isString() ? id.s : "", asym++);
    }
  }
  if (const Json* contacts = block->get("contacts"); !Json::absent(contacts)) {
    if (!contacts->isArray()) throw std::runtime_error("nucleo.contacts must be a list");
    for (size_t k = 0; k < contacts->a.size(); ++k) {
      const std::string where = "contacts[" + std::to_string(k) + "]";
      keys(contacts->a[k], {"residue1", "residue2", "weight"}, where);
      auto end = [&](const char* which) {
        const Json* v = contacts->a[k].get(which);
        if (!v || !v->isArray() || (v->a.size() != 2 && v->a.size() != 3) || (v->a.size() == 3 && !v->a[2].isString()))
          throw std::runtime_error(where + " " + which + ": an end is [chain, residue] or [chain, residue, atom]");
        int asym = -1;
        if (v->a[0].isString()) {
          auto found = asymOf.find(v->a[0].s);
          if (found == asymOf.end()) throw std::runtime_error(where + " " + which + ": no chain \"" + v->a[0].s + "\" in this job");
          asym = found->second;
        } else if (v->a[0].isNumber() && std::isfinite(v->a[0].n) && v->a[0].n >= 0 && v->a[0].n <= (double)INT_MAX && v->a[0].n == std::floor(v->a[0].n)) asym = (int)v->a[0].n;
        else throw std::runtime_error(where + " " + which + ": asym must be a non-negative integer");
        if (!v->a[1].isNumber() || !std::isfinite(v->a[1].n) || v->a[1].n != std::floor(v->a[1].n) || v->a[1].n < 1 || v->a[1].n > (double)INT_MAX)
          throw std::runtime_error(where + " " + which + ": residue " + jsString(&v->a[1]) + " is not a position");
        return ResolvedEnd{asym, (int)v->a[1].n, v->a.size() == 3, v->a.size() == 3 ? v->a[2].s : ""};
      };
      NucleoContact c{end("residue1"), end("residue2"), 1.0};
      if (const Json* w = contacts->a[k].get("weight"); !Json::absent(w)) {
        if (!w->isNumber() || !std::isfinite(w->n)) throw std::runtime_error(where + ": weight must be a finite number");
        c.weight = w->n;
      }
      out.contacts.push_back(c);
    }
  }
  if (const Json* matrix = block->get("contactMatrix"); !Json::absent(matrix)) {
    keys(*matrix, {"contactMap", "contactMapMask"}, "contactMatrix");
    auto numbers = [&](const char* name) {
      const Json* list = matrix->get(name);
      if (!list || !list->isArray()) throw std::runtime_error(std::string("contactMatrix: ") + name + " must be a list of tokens x tokens numbers");
      std::vector<double> v;
      for (auto& x : list->a) v.push_back(x.isNumber() ? x.n : NAN);
      return v;
    };
    out.matrix = numbers("contactMap"); out.matrixMask = numbers("contactMapMask"); out.hasMatrix = true;
  }
  if (const Json* templates = block->get("templates"); !Json::absent(templates)) {
    if (!templates->isArray()) throw std::runtime_error("nucleo.templates must be a list");
    for (size_t k = 0; k < templates->a.size(); ++k) {
      const Json& one = templates->a[k];
      const Json* path = one.get("path"), *text = one.get("text");
      if (!one.isObject() || (path != nullptr) == (text != nullptr) || !(path ? path : text)->isString())
        throw std::runtime_error("nucleo.templates[" + std::to_string(k) + "]: a template names its structure by \"path\" or carries it as \"text\"");
      std::string resolvedPath;
      if (path) {
        const std::filesystem::path p(path->s);
        resolvedPath = (!jobDir.empty() && p.is_relative()) ? (std::filesystem::path(jobDir) / p).string() : path->s;
      }
      out.templates.push_back({path ? readFile(resolvedPath) : text->s, path ? path->s : "the job's template " + std::to_string(k), one, std::nullopt});
    }
  }
  return out;
}

}  // namespace lf
