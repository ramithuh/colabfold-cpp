// Nucleo's conditioning (--model=nucleo1): the native twin of shared/af3/featurise/constraints.js (parseDotBracket,
// nucleoFeatures) and rna-template.js, which this follows line for line, their refusals word for word.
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
//     C1' (C1* where there is no C1') at each polymer token, a ligand token's own atom, as the pairwise distance and
//     its bin of 39 (3.25 .. 52 A in 1.25 A steps, both ends open). From
//       --template=<file>[:<chain>][@<query chain>][#<lo>-<hi>[+<lo>-<hi>]]     comma-separated slots
//     or the job's "nucleo": {"templates": [{"path" | "text", "chain", "queryChain", "chainMap", "residueOffset",
//     "residueMap", "ranges"}]}. With no chain named, query chain k reads the file's chain A + k, else its k-th.
// Residues are numbered 1.. within their chain. Neither is a feature unless asked for: the trunk skips a module with
// no input, and refuses one its bundle does not carry.
#pragma once
#include <algorithm>
#include <array>
#include <cmath>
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
struct RnaTemplateSpec { std::string text, label; Json options; };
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
// a map's chain key: 2 or "2", "chain_2", or a letter A.. (the polymer chains in order); -1 for anything else
inline int nucleoChainKey(const std::string& key) {
  auto digits = [](const std::string& s) { return !s.empty() && std::all_of(s.begin(), s.end(), [](unsigned char c) { return std::isdigit(c) != 0; }); };
  if (digits(key)) return std::atoi(key.c_str());
  if (key.rfind("chain_", 0) == 0 && digits(key.substr(6))) return std::atoi(key.c_str() + 6);
  if (key.size() == 1 && key[0] >= 'A' && key[0] <= 'Z') return key[0] - 'A';
  return -1;
}

struct DbnEnd { int chain, index; };
// the pairs of a dot-bracket structure, each end a (chain, 0-based residue); `lengths` the polymer chains' residues
inline std::vector<std::pair<DbnEnd, DbnEnd>> parseDotBracket(const Json& structure, const std::vector<int>& lengths) {
  const std::string S = "secondaryStructure";
  const int chains = (int)lengths.size();
  std::vector<std::pair<int, std::string>> segments;
  auto entry = [&](int chain, const Json& text) {
    if (text.isNull() || (text.isString() && text.s.empty())) return;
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
      int chain = nucleoChainKey(key);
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
inline std::string nucleoContactMap(Batch& b, const NucleoInput& in) {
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
    for (auto& [x, y] : parseDotBracket(in.secondaryStructure, lengths)) set(tokenOf[x.chain][x.index], tokenOf[y.chain][y.index], 1.0);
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
      char* stop = nullptr;
      const long v = std::strtol(number.c_str(), &stop, 10);
      if (number.empty() || *stop) throw std::runtime_error(where + "not a residue number: " + field);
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
struct RnaPositions {
  std::map<std::string, std::array<double, 3>> c1, atoms;     // "chain:residue" and "chain:residue:atom"
  std::set<std::string> exact;                                // the residues whose C1' is a C1' and not a C1*
  std::vector<std::string> chainOrder;
};
inline RnaPositions rnaTemplatePositions(const std::string& text) {
  RnaPositions out;
  auto record = [&](const std::string& chain, long long residue, const std::string& name, const std::array<double, 3>& pos) {
    if (std::find(out.chainOrder.begin(), out.chainOrder.end(), chain) == out.chainOrder.end()) out.chainOrder.push_back(chain);
    const std::string key = chain + ":" + std::to_string(residue);
    if (name == "C1'") { if (out.exact.insert(key).second) out.c1[key] = pos; }
    else if (name == "C1*") out.c1.emplace(key, pos);
    out.atoms.emplace(key + ":" + name, pos);
  };
  if (text.find("_atom_site.") != std::string::npos) {
    const auto raw = parseCifAtoms(text);
    auto residueKey = [](const CifAtom& a) { return a.chain + ":" + (std::isfinite(a.resSeq) ? std::to_string((long long)a.resSeq) : "NaN") + a.iCode; };
    std::vector<AltAtom> alts;
    for (auto& a : raw) alts.push_back({residueKey(a), a.altLoc, a.occupancy});
    const auto keep = chosenAltLocs(alts);
    for (auto& a : raw) {
      if (!std::isfinite(a.x) || !std::isfinite(a.y) || !std::isfinite(a.z) || !std::isfinite(a.resSeq)) continue;
      if (auto k = keep.find(residueKey(a)); !a.altLoc.empty() && (k == keep.end() || k->second != a.altLoc)) continue;
      record(a.chain, (long long)a.resSeq, a.name, {a.x, a.y, a.z});
    }
    return out;
  }
  // a PDB's ATOM/HETATM records by fixed column (shared/heads/superpose-pdb.js coordinateAtoms)
  struct A { std::string chain, residue, name, alt; double occupancy; std::array<double, 3> p; };
  std::vector<A> atoms;
  std::vector<AltAtom> alts;
  std::istringstream in(text);
  for (std::string line; std::getline(in, line);) {
    auto slice = [&](size_t a, size_t b) { return a >= line.size() ? std::string() : line.substr(a, b - a); };
    if (slice(0, 6) != "ATOM  " && slice(0, 6) != "HETATM") continue;
    const double x = jsNumberOf(slice(30, 38)), y = jsNumberOf(slice(38, 46)), z = jsNumberOf(slice(46, 54)), occupancy = jsNumberOf(slice(54, 60));
    if (!std::isfinite(x) || !std::isfinite(y) || !std::isfinite(z)) continue;
    atoms.push_back({slice(21, 22), trimWs(slice(22, 27)), trimWs(slice(12, 16)), trimWs(slice(16, 17)), std::isfinite(occupancy) ? occupancy : 1, {x, y, z}});
    alts.push_back({atoms.back().chain + ":" + atoms.back().residue, atoms.back().alt, atoms.back().occupancy});
  }
  const auto keep = chosenAltLocs(alts);
  for (auto& a : atoms) {
    if (auto k = keep.find(a.chain + ":" + a.residue); !a.alt.empty() && (k == keep.end() || k->second != a.alt)) continue;
    const double residue = jsParseInt(a.residue);
    if (std::isfinite(residue)) record(a.chain, (long long)residue, a.name, a.p);
  }
  return out;
}

// a per-chain option's entry for a query chain: by its number, its letter, or chain_<number>
inline const Json* rnaPerChain(const Json& spec, int asym) {
  for (const std::string& key : {std::to_string(asym), asym < 26 ? std::string(1, (char)('A' + asym)) : std::string(), "chain_" + std::to_string(asym)})
    if (const Json* v = key.empty() ? nullptr : spec.get(key)) return v;
  return nullptr;
}
inline long long rnaInteger(const Json& v, const std::string& what) {
  const double n = v.isString() ? jsNumberOf(v.s) : v.isNumber() ? v.n : NAN;
  if (!std::isfinite(n) || n != std::floor(n)) throw std::runtime_error("RNA template " + what + " must be an integer");
  return (long long)n;
}

struct RnaTemplateSlot { std::vector<float> coords, mask; int covered = 0, of = 0; };
// one slot off a structure (rnaTemplateSlotFromStructure): `o` the slot's options, an object
inline RnaTemplateSlot rnaTemplateSlot(const std::string& text, const Batch& b, const Json& o) {
  static const std::set<std::string> known = {"path", "text", "chain", "queryChain", "chainMap", "residueOffset", "residueMap", "ranges"};
  for (auto& [key, value] : o.o) if (!known.count(key)) throw std::runtime_error("RNA template: unsupported field " + key);
  const int tokens = b.tokens, polymers = (int)b.chains.size();
  const RnaPositions file = rnaTemplatePositions(text);
  const Json* chain = o.get("chain"), *queryChain = o.get("queryChain"), *chains = o.get("chainMap"), *ranges = o.get("ranges"),
            *offsets = o.get("residueOffset"), *residues = o.get("residueMap");
  if (Json::absent(chain)) chain = nullptr;
  if (Json::absent(queryChain)) queryChain = nullptr;
  if (chain && !chain->isString()) throw std::runtime_error("RNA template chain must be the file's chain ID");
  const int query = queryChain ? (int)rnaInteger(*queryChain, "queryChain") : 0;
  std::map<int, std::string> chainMap;       // query asym -> the file's chain
  if (!Json::absent(chains)) {
    if (!chains->isObject()) throw std::runtime_error("RNA template chainMap must map query chains to the file's chain IDs");
    for (auto& [key, fileChain] : chains->o) {
      if (nucleoChainKey(key) < 0) throw std::runtime_error("rnaTemplateSlotFromStructure: invalid chain key " + dbnQuote(key));
      if (!fileChain.isString()) throw std::runtime_error("RNA template chainMap must map query chains to the file's chain IDs");
      chainMap[nucleoChainKey(key)] = fileChain.s;
    }
  } else if (chain) chainMap[query] = chain->s;
  else if (queryChain) { if (!file.chainOrder.empty()) chainMap[query] = file.chainOrder[0]; }
  else for (int asym = 0; asym < polymers; ++asym) {
    const std::string letter = asym < 26 ? std::string(1, (char)('A' + asym)) : std::string();
    if (!letter.empty() && std::find(file.chainOrder.begin(), file.chainOrder.end(), letter) != file.chainOrder.end()) chainMap[asym] = letter;
    else if (asym < (int)file.chainOrder.size()) chainMap[asym] = file.chainOrder[asym];
  }
  // residueMap: {query residue: file residue} for every mapped chain, or such a map a chain
  bool perChainMap = false, expectMapped = false;
  if (!Json::absent(residues)) {
    if (!residues->isObject()) throw std::runtime_error("rnaTemplateSlotFromStructure: residueMap must be a Map or plain object");
    for (auto& [key, value] : residues->o) perChainMap = perChainMap || value.isObject() || value.isArray();
    expectMapped = !perChainMap && !residues->o.empty();
    for (auto& [key, value] : residues->o) expectMapped = expectMapped || (value.isObject() && !value.o.empty());
  }
  RnaTemplateSlot slot;
  slot.coords.assign((size_t)tokens * 3, 0.f); slot.mask.assign(tokens, 0.f);
  slot.of = chain || queryChain ? (query >= 0 && query < polymers ? (int)b.chains[query].size() : 0) : tokens;
  int mapped = 0;
  for (int t = 0; t < tokens; ++t) {
    const int asym = b.asymId[t] - 1, residue = b.residueIndex[t];
    auto fileChain = chainMap.find(asym);
    if (fileChain == chainMap.end()) continue;
    if (!Json::absent(ranges)) {
      const Json* list = ranges->isArray() ? ranges : ranges->isObject() ? rnaPerChain(*ranges, asym) : nullptr;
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
    const Json* map = Json::absent(residues) || residues->o.empty() ? nullptr : perChainMap ? rnaPerChain(*residues, asym) : residues;
    if (map && !map->isObject()) map = nullptr;
    long long fileResidue;
    if (map) {
      const Json* to = map->get(std::to_string(residue));
      if (Json::absent(to)) continue;
      fileResidue = rnaInteger(*to, "residueMap");
    } else {
      const Json* offset = Json::absent(offsets) ? nullptr : offsets->isObject() ? rnaPerChain(*offsets, asym) : offsets;
      fileResidue = residue - (Json::absent(offset) ? 0 : rnaInteger(*offset, "residueOffset"));
    }
    const std::string key = fileChain->second + ":" + std::to_string(fileResidue);
    const std::array<double, 3>* pos = nullptr;
    if (asym < polymers) { if (auto at = file.c1.find(key); at != file.c1.end()) pos = &at->second; }
    else {
      std::string name;      // (a ligand token's atom: its first real slot's name)
      for (int s = 0; s < b.dense && name.empty(); ++s) {
        const size_t flat = (size_t)t * b.dense + s;
        if (b.refMask[flat] == 0) continue;
        for (int c = 0; c < 4; ++c) if (int v = b.refAtomNameChars[flat * 4 + c]; v > 0 && v < 64) name += (char)(v + 32);
        name = trimWs(name);
        break;
      }
      if (auto at = file.atoms.find(key + ":" + name); at != file.atoms.end()) pos = &at->second;
    }
    if (!pos) continue;
    for (int d = 0; d < 3; ++d) slot.coords[(size_t)t * 3 + d] = (float)(*pos)[d];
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
    if (size_t hash = slot.rfind('#'); hash != std::string::npos) {
      Json ranges; ranges.kind = Json::Array;
      std::istringstream list(slot.substr(hash + 1));
      for (std::string r; std::getline(list, r, '+');) {
        char* stop = nullptr;
        const long lo = std::strtol(r.c_str(), &stop, 10), hi = *stop == '-' ? std::strtol(stop + 1, &stop, 10) : lo;
        if (r.empty() || *stop || lo < 1 || hi < lo) throw std::runtime_error("--template=" + slot + ": a range is <first>-<last>, residues from 1");
        Json one; one.kind = Json::Array; one.a = {number(lo), number(hi)};
        ranges.a.push_back(one);
      }
      spec.options.o.push_back({"ranges", ranges});
      slot = slot.substr(0, hash);
    }
    if (size_t at = slot.rfind('@'); at != std::string::npos) {
      char* stop = nullptr;
      const long query = std::strtol(slot.c_str() + at + 1, &stop, 10);
      if (at + 1 == slot.size() || *stop || query < 0) throw std::runtime_error("--template=" + slot + ": @<query chain> counts the polymer chains from 0");
      spec.options.o.push_back({"queryChain", number(query)});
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

// the slots, written as the trunk reads them: batch.rnaTemplates of them, each batch.rnaTemplate.<k>.distance and .bin
inline void nucleoTemplates(Entries& E, std::vector<std::string>& said, const Batch& b, const std::vector<RnaTemplateSpec>& specs) {
  if ((int)specs.size() > MAX_RNA_TEMPLATE_SLOTS)
    throw std::runtime_error("Nucleo supports at most " + std::to_string(MAX_RNA_TEMPLATE_SLOTS) + " RNA template slots (got " + std::to_string(specs.size()) + ")");
  for (size_t k = 0; k < specs.size(); ++k) {
    const RnaTemplateSlot slot = rnaTemplateSlot(specs[k].text, b, specs[k].options);
    std::vector<float> bin, distance;
    packRnaTemplateSlot(slot, b.tokens, bin, distance);
    const std::string p = "batch.rnaTemplate." + std::to_string(k);
    E.t(p + ".distance", std::move(distance)); E.t(p + ".bin", std::move(bin));
    said.push_back("rna template " + std::to_string(k) + ": " + specs[k].label + ", " + std::to_string(slot.covered) + "/" + std::to_string(slot.of) + " residues");
  }
  if (!specs.empty()) E.m("batch.rnaTemplates", (double)specs.size());
}

// ---------------------------------------------------------------- the job's "nucleo" block
inline std::optional<NucleoInput> nucleoFromJob(const Json& job, const std::string& family, bool reads) {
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
        } else if (v->a[0].isNumber() && v->a[0].n >= 0 && v->a[0].n == std::floor(v->a[0].n)) asym = (int)v->a[0].n;
        else throw std::runtime_error(where + " " + which + ": asym must be a non-negative integer");
        if (!v->a[1].isNumber() || v->a[1].n != std::floor(v->a[1].n) || v->a[1].n < 1)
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
      out.templates.push_back({path ? readFile(path->s) : text->s, path ? path->s : "the job's template " + std::to_string(k), one});
    }
  }
  return out;
}

}  // namespace lf
