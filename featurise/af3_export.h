// af3/export-model.mjs --no-weights, natively: a job (or a sequence) in, the AF3-lineage input out - the
// batch, the family's extras, the template passes and the PDB records - byte-identical to the JavaScript exporter
// (tools/check-native-featuriser.py holds it to that).
//
//   af3-featurise <out dir> --family=<model> (--job=<AF3 job.json> | --sequence=<A:B> [--kinds= --ligands= --modify=])
//                 [--max-msa=1024] [--seed=20260831] [--a3m=<one a chain> [--paired-a3m=...]]
//                 [--wide-tokens]   (boltz2: keep a modified residue's atoms past 24, for a port that reads any batch.dense)
#pragma once
#include <optional>
#include <cstdio>
#include <functional>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

#include "af3_extras.h"
#include "af3_weights.h"     // (dialectNamed: a family's own msaDepth)
#include "boltz_affinity.h"
#include "ccd.h"
#include "entries.h"
#include "featurise.h"
#include "chai_msa.h"
#include "boltz_pool.h"
#include "rf3_pool.h"
#include "protenix_pool.h"
#include "job.h"
#include "msa.h"
#include "pdb.h"
#include "smiles_standardise.h"
#include "tables.h"
#include "search.h"
#include "templates.h"
#include "helico_contacts.h"
#include "nucleo_cond.h"
#include "annotated_policy.h"

namespace lf {


struct Args {
  std::vector<std::string> list;
  std::string positional;
  explicit Args(const std::vector<std::string>& a) : list(a) {
    for (auto& s : a) if (s.compare(0, 2, "--") != 0) { positional = s; break; }
  }
  std::string option(const std::string& name, const std::string& fallback = "") const {
    std::string key = "--" + name + "=";
    for (auto& s : list) if (s.compare(0, key.size(), key) == 0) return s.substr(key.size());
    return fallback;
  }
  bool has(const std::string& flag) const {
    for (auto& s : list) if (s == "--" + flag) return true;
    return false;
  }
};

inline std::vector<std::string> splitOn(const std::string& s, char sep) {   // s.split(sep)
  std::vector<std::string> out;
  size_t start = 0, at;
  while ((at = s.find(sep, start)) != std::string::npos) { out.push_back(s.substr(start, at - start)); start = at + 1; }
  out.push_back(s.substr(start));
  return out;
}
inline std::vector<std::string> splitNonEmpty(const std::string& s, char sep) {   // .split(sep).filter(Boolean)
  std::vector<std::string> out;
  for (auto& p : splitOn(s, sep)) if (!p.empty()) out.push_back(p);
  return out;
}

// one --modify entry, CODE@position[@chain]: the position from 1, the chain from 0. One that names no residue is refused
inline ChainModification modifySpec(const std::string& spec, const std::string& sequence) {
  const auto parts = splitOn(spec, '@'), chains = splitNonEmpty(sequence, ':');
  const double position = parts.size() > 1 ? jsNumberOf(parts[1]) : 0, chain = parts.size() > 2 ? jsNumberOf(parts[2]) : 0;
  if (!jsIsInteger(chain) || chain < 0 || chain >= (double)chains.size() ||
      !jsIsInteger(position) || position < 1 || position > (double)chains[(size_t)chain].size())
    throw std::runtime_error("--modify=" + spec + " names no residue: CODE@<position, from 1>[@<chain number, from 0>]");
  return {(int)chain, position, parts[0]};
}

// the job's userCCD (each data_ block a component), then a built-in crosslinker bridge, then a local CCD when one is
// named (--ccd), else the RCSB through the cache
struct ComponentSource {
  std::map<std::string, Component> user;
  std::string file;                  // --ccd=<components.cif[.gz]>
  bool annotated = false;
  bool rdkitBonds = false;           // boltz2: the dictionary's bonds typed by RDKit's aromaticity
  explicit ComponentSource(const Args& args) : file(args.option("ccd")), annotated(args.has("annotated-topology")) {}
  void addUserCcd(const std::string& text) {
    std::vector<size_t> starts;
    for (size_t at = 0; at < text.size(); at = text.find('\n', at), at = at == std::string::npos ? text.size() : at + 1)
      if (text.compare(at, 5, "data_") == 0) starts.push_back(at);
    // text.split(/^(?=data_)/m): the piece before the first data_ is a block too, kept only if it starts with data_
    for (size_t i = 0; i < starts.size(); ++i) {
      std::string block = text.substr(starts[i], (i + 1 < starts.size() ? starts[i + 1] : text.size()) - starts[i]);
      Component c = parseCcdComponent(block, annotated);
      user[upper(c.code)] = c;
    }
  }
  Component get(const std::string& code) const {
    auto it = user.find(upper(code));
    if (it != user.end()) return it->second;
    if (const std::string* block = crosslinkerComponent(code)) return parseCcdComponent(*block, annotated);   // crosslinks.h
    Component c = parseCcdComponent(file.empty() ? ccdText(code) : ccdFileText(file, code), annotated);
    return rdkitBonds ? chem::rdkitAromatic(c) : c;
  }
};

// what follows a --template part's "@"
inline int templateQueryChain(const std::string& text) {
  const double chain = jsNumberOf(text);
  if (!jsIsInteger(chain) || chain < 0 || chain > INT32_MAX)
    throw std::runtime_error("--template: \"@" + text + "\" is not a chain number, from 0 (as in a.pdb:A@0+b.pdb:A@1)");
  return (int)chain;
}

struct Af3Export {
  Entries entries;
  std::string pdb;          // template.pdb ("" when the writer could not)
  // components.txt: "<first token> <tokens> <CCD code>" for every ligand and modified residue - a PDB record has three
  // columns for its residue name, so template.pdb keeps A1J of A1J91, and the mmCIF writer takes the whole code here
  std::string components;
  std::vector<std::string> chainIds;   // chain_ids.txt: a job's chain ids in asym order (empty for a --sequence input)
  int tokens = 0;
  std::vector<std::string> said;   // what the JavaScript exporter prints (the worker reads template coverage off it)
  std::string searchA3m;           // one chain's searched alignment, as the search returned it (search.a3m)
  // a complex's searched alignment as the featuriser read it - its paired block (when there is one), its unpaired and
  // the unpaired rows its profile takes (search.paired.a3m, search.unpaired.a3m, search.profile.a3m): --searched=<dir>
  // reads them, or a monomer's search.a3m, back as the same alignment (train-rf3 re-featurises an entry per draw)
  bool searchBlocks = false, searchHasPaired = false;
  std::string searchPaired, searchUnpaired, searchProfile;
};

// The exporter's template stage: --template slots and the job's own templates, each part by buildTemplate (every
// chain's k-th in slot k, merged), rf3's stereocentres, then the embedder's passes - a repeat and an aatype each, and
// either a fused embedder's sparse feature rows or the nine-projection embedder's geometry - and their totals
// what --search found: the template hits by search chain, and which fold chain each search chain is
struct SearchState { bool searched = false; search::Hits hits; std::vector<int> proteinAt; };

struct TemplatePart { std::string text; bool hasChain = false; std::string chain; int queryChain = 0; std::string label;
                      bool hasMapping = false, coordinateTarget = false; std::vector<std::pair<int, int>> mapping; };
// opendde_v2 (variants.h unknownMasked): OpenDDE 2.0.0's masked positions - a protein, RNA or DNA token whose residue
// is the unknown one (UNK 20, N/DN 30), not a ligand's or a modified residue's (data/inference/featurizer.py)
inline std::vector<int> unknownMaskedTokens(const Batch& b) {
  std::vector<int> out;
  for (int t = 0; t < b.tokens; ++t) {
    if (b.isLigand[t] || b.isModified[t] || b.seqMask[t] == 0) continue;
    const bool nucleic = b.isRna[t] || b.isDna[t];
    if (nucleic ? b.aatype[t] == 30 : b.aatype[t] == UNK_AATYPE) out.push_back(t);
  }
  return out;
}
// ...and their MSA identity cleared (model_view.py sanitize_masked_external_features): every row GAP but the query's,
// which keeps its unknown; the profile rebuilt from that column, weighted by msa_mask as there; no deletions
inline void clearUnknownMsa(Batch& b, const std::vector<int>& masked) {
  const size_t T = (size_t)b.tokens;
  for (int t : masked) {
    std::vector<float> count(RESTYPES, 0.f);
    float weight = 0;
    for (int row = 0; row < b.sequences; ++row) {
      size_t at = (size_t)row * T + t;
      b.msa[at] = row == 0 ? (int8_t)b.aatype[t] : (int8_t)MSA_GAP;
      b.deletionMatrix[at] = 0;
      if (b.msaMask[at]) { count[b.msa[at]] += 1.f; weight += 1.f; }
    }
    for (int k = 0; k < RESTYPES; ++k) b.profile[(size_t)t * RESTYPES + k] = count[k] / std::max(weight, 1.f);
    b.deletionMean[t] = 0;
  }
}

inline void addTemplates(Af3Export& out, const Args& args, const Batch& batch, const FamilyFlags& D, const std::vector<std::string>& chains,
                         const std::vector<std::vector<JobTemplate>>& jobTemplates, const Expanded* request, const SearchState& found) {
  Entries& E = out.entries;
  // (--template-slots=N: a training entry's hits, more than the four slots a fold reads - train-of3 draws its four
  // from them a step; the divisor stays the four slots, N_TEMPLATES)
  const int N_TEMPLATES = 4;
  const int TEMPLATES = args.option("template-slots").empty() ? N_TEMPLATES : std::max(N_TEMPLATES, std::atoi(args.option("template-slots").c_str()));
  int tokens = batch.tokens;
  // which token each chain's residue occupies (a modified residue or ligand shifts them)
  std::vector<int> tokenOfResidue(batch.chainOfResidue.size(), -1);
  for (int t = 0; t < tokens; ++t) {
    int r = batch.residueOfToken[t];
    if (r >= 0 && tokenOfResidue[r] == -1) tokenOfResidue[r] = t;
  }
  std::vector<std::vector<int>> residuesOfChain;
  for (size_t r = 0; r < batch.chainOfResidue.size(); ++r) {
    int c = (int)batch.chainOfResidue[r];
    if ((int)residuesOfChain.size() <= c) residuesOfChain.resize(c + 1);
    residuesOfChain[c].push_back((int)r);
  }
  struct SlotMask { TemplateSlot slot; std::vector<float> mask; };
  std::vector<SlotMask> slots;
  const bool atomisedShareTemplate = !D.rosettafold3TemplateFeatures;
  auto buildPart = [&](const TemplatePart& p, int k) {
    std::function<int(int)> tokenOf = [&, chain = p.queryChain](int residue) {
      if (chain < 0 || chain >= (int)residuesOfChain.size() || residue < 0 || residue >= (int)residuesOfChain[chain].size()) return -1;
      int r = residuesOfChain[chain][residue];
      return r >= 0 && r < (int)tokenOfResidue.size() ? tokenOfResidue[r] : -1;
    };
    BuildOptions o;
    o.text = p.text;
    o.chain = p.hasChain ? &p.chain : nullptr;
    o.query = p.queryChain >= 0 && p.queryChain < (int)chains.size() ? chains[p.queryChain] : "";
    o.tokens = tokens;
    o.tokenOf = &tokenOf;
    o.mapping = p.hasMapping ? &p.mapping : nullptr;
    if (D.rosettafold3TemplateFeatures) o.atomizedCenters = &batch.modifiedSpans;
    o.policy.modified = D.templateModified; o.policy.altlocFirst = D.templateAltlocFirst;
    o.policy.seqres = !D.templateResolvedOnly;   // (AF3 reads a template chain's whole sequence: an unresolved residue keeps its restype)
    // Authored coordinates bypass search-hit rewriting; OpenBind's restype policy is model-facing.
    if (p.coordinateTarget && o.policy.modified != 3) o.policy.modified = 0;
    // (Boltz-2 aligns a search hit or a job's template itself - colabfold-jax realigns every template but a coordinate target)
    o.policy.boltzOffsets = D.templateBoltzOffsets && !p.coordinateTarget;
    Built b = buildTemplate(o);
    if (b.dropped) {
      out.said.push_back("template " + std::to_string(k) + ": " + p.label + " dropped (" + b.dropReason + ")");
      return std::optional<TemplateSlot>();
    }
    // An atomised query residue's atom tokens all read that residue's template row: AF3 and Protenix gather template
    // features by standard_token_idxs, which repeats the residue's index for each of its atom tokens
    // (alphafold3/model/features.py:250,269; protenix/data/template/template_featurizer.py:205, the same line in
    // Mol-1 and OpenDDE). OpenFold3, IntelliFold and Chai-1 repeat it too; rf3 has its own rule (atomizedCenters).
    if (atomisedShareTemplate) for (int t = 0; t < tokens; ++t) {
      int r = batch.residueOfToken[t];
      if (r < 0 || tokenOfResidue[r] == t) continue;
      int first = tokenOfResidue[r], n = b.slot.slots;
      b.slot.aatype[t] = b.slot.aatype[first];
      std::copy_n(b.slot.atomMask.begin() + (size_t)first * n, n, b.slot.atomMask.begin() + (size_t)t * n);
      std::copy_n(b.slot.atomPositions.begin() + (size_t)first * n * 3, n * 3, b.slot.atomPositions.begin() + (size_t)t * n * 3);
    }
    out.said.push_back("template " + std::to_string(k) + ": " + p.label + " -> query chain " + std::to_string(p.queryChain) + ", "
                       + std::to_string(b.residues) + "/" + std::to_string(b.of) + " residues"
                       + (!p.hasMapping ? "" : o.policy.boltzOffsets ? " (aligned as Boltz-2 aligns it, not by the job's mapping)" : " (the job's mapping)"));
    return std::optional<TemplateSlot>(b.slot);
  };
  // --template=<file>:<chain>[@<query chain>], comma-separated slots, "+"-joined parts sharing one
  auto specs = splitNonEmpty(args.option("template"), ',');
  if ((int)specs.size() > TEMPLATES) throw std::runtime_error("at most " + std::to_string(TEMPLATES) + " template slots");
  for (size_t k = 0; k < specs.size(); ++k) {
    std::vector<TemplateSlot> parts;
    // "+": one structure placing several chains, which may speak across them; "&": each chain's own template packed
    // into one slot as AF3 does, the cross-chain block masked (export-model.mjs says the same)
    bool packed = specs[k].find('&') != std::string::npos;
    if (packed && specs[k].find('+') != std::string::npos)
      throw std::runtime_error("template slot " + std::to_string(k) + " joins parts with both \"+\" and \"&\"");
    for (auto& part : splitOn(specs[k], packed ? '&' : '+')) {
      auto at = part.find('@');
      std::string where = part.substr(0, at), target = at == std::string::npos ? "0" : part.substr(at + 1);
      size_t cut = where.rfind(':');
      TemplatePart p;
      // (as the JavaScript slices it: with no ":", the path loses its last character and the chain is all of it)
      std::string path = cut == std::string::npos ? where.substr(0, where.empty() ? 0 : where.size() - 1) : where.substr(0, cut);
      std::string chainId = cut == std::string::npos ? where : where.substr(cut + 1);
      p.text = readFile(path);
      p.hasChain = !chainId.empty(); p.chain = chainId;
      p.queryChain = templateQueryChain(target);
      p.label = path + " chain " + (p.hasChain ? chainId : "undefined");
      if (auto one = buildPart(p, (int)k)) parts.push_back(*one);
    }
    if (parts.empty()) continue;   // (every part dropped by the model's template policy)
    TemplateSlot slot = parts.size() == 1 ? parts[0] : mergeTemplateSlots(parts);
    bool spanChains = parts.size() > 1 && !packed && !args.has("no-span-chains");
    std::vector<float> coverage = coverageOf(slot, tokens);
    slots.push_back({slot, multichainMaskFor(batch.asymId, tokens, &coverage, spanChains)});
  }
  // a job's own templates: every chain's k-th in slot k, each with the job's mapping where it gives one
  std::vector<std::vector<TemplatePart>> extra;
  if (!jobTemplates.empty()) {
    if (!specs.empty()) throw std::runtime_error("the job carries its templates; --template would replace them");
    for (auto& list : jobTemplates) {
      std::vector<TemplatePart> parts;
      for (auto& t : list) {
        TemplatePart p;
        p.text = t.text; p.queryChain = t.chain; p.label = t.label; p.hasMapping = t.hasMapping; p.mapping = t.mapping;
        p.coordinateTarget = t.coordinateTarget;
        parts.push_back(p);
      }
      extra.push_back(parts);
    }
  }
  if (request)
    for (auto& [chain, t] : request->templates)
      if (t.kind != "upload" && !args.has("search-templates"))
        throw std::runtime_error("chain " + std::to_string(chain) + ": the job asks for a template search - run with --search-templates,"
                                 " or give the structure with --template=<file>:<chain>@<query chain>");
  // --search-templates: each protein chain's best four hits from the same search, every chain's k-th in slot k
  if (args.has("search-templates")) {
    if (!specs.empty() || !extra.empty()) throw std::runtime_error("--search-templates and other templates both name the slots");
    std::vector<std::pair<int, std::vector<search::Hit>>> perChain;
    std::vector<std::string> targets;
    for (auto& [at, hits] : found.hits) {
      std::vector<search::Hit> best(hits.begin(), hits.begin() + std::min<size_t>(TEMPLATES, hits.size()));
      perChain.push_back({at < (int)found.proteinAt.size() ? found.proteinAt[at] : at, best});
      for (auto& h : best) targets.push_back(h.target);
    }
    auto structures = search::fetchTemplates(targets);
    for (int k = 0; k < TEMPLATES; ++k) {
      std::vector<TemplatePart> parts;
      for (auto& [chain, hits] : perChain) {
        if (k >= (int)hits.size()) continue;
        auto it = structures.find(hits[k].id);
        if (it == structures.end()) throw std::runtime_error("no structure came back for " + hits[k].target);
        TemplatePart p;
        p.text = it->second; p.hasChain = true; p.chain = hits[k].chain; p.queryChain = chain; p.label = "search hit " + hits[k].target;
        parts.push_back(p);
      }
      if (!parts.empty()) extra.push_back(parts);
    }
    if (extra.empty()) out.said.push_back("search: no template hits");
  }
  // --template-search-chains: the page's "from the MSA search" - each listed chain's BEST hit, every chain's in ONE slot as AF3
  // packs a chain's first template (web/af3-model.js packTemplateSlots; a slot a chain refused six copies of a homomer)
  auto searchChains = splitNonEmpty(args.option("template-search-chains"), ',');
  if (!searchChains.empty()) {
    if (!found.searched) throw std::runtime_error("--template-search-chains needs --search: the hits come from that search");
    std::map<int, std::vector<search::Hit>> byChain;
    for (auto& [at, hits] : found.hits) byChain[at < (int)found.proteinAt.size() ? found.proteinAt[at] : at] = hits;
    std::vector<TemplatePart> parts;
    for (auto& c : searchChains) {
      int chain = (int)jsNumberOf(c);
      auto it = byChain.find(chain);
      if (it == byChain.end() || it->second.empty()) throw std::runtime_error("the search found no template for chain " + std::to_string(chain + 1));
      const search::Hit& best = it->second[0];
      auto structures = search::fetchTemplates({best.target});
      auto st = structures.find(best.id);
      if (st == structures.end()) throw std::runtime_error("no structure came back for " + best.target);
      TemplatePart p;
      p.text = st->second; p.hasChain = true; p.chain = best.chain; p.queryChain = chain; p.label = "search hit " + best.target;
      parts.push_back(p);
    }
    extra.push_back(parts);
  }
  for (size_t k = 0; k < extra.size(); ++k) {
    std::vector<TemplateSlot> parts;
    for (auto& p : extra[k]) if (auto one = buildPart(p, (int)k)) parts.push_back(*one);
    if (parts.empty()) continue;
    TemplateSlot slot = parts.size() == 1 ? parts[0] : mergeTemplateSlots(parts);
    std::vector<float> coverage = coverageOf(slot, tokens);
    slots.push_back({slot, multichainMaskFor(batch.asymId, tokens, &coverage, false)});
  }
  // Protenix (and Mol-1, OpenDDE: the same TemplateFeatureAssemblyLine) pads each CHAIN's templates to max_templates
  // before concatenating chains: a chain with no template is one GAP slot then zero (ALA) slots, and a chain with k
  // templates has zero slots after its k-th (protenix/data/template/template_featurizer.py:150-195,
  // template_utils.py:178-186; mol/data/template/template_featurizer.py:190; opendde ...:110)
  if (D.protenixTemplateSlots) for (size_t k = 1; k < slots.size(); ++k) {
    auto& slot = slots[k].slot;
    std::set<int> coveredChains;
    for (int t = 0; t < tokens; ++t) if (slot.aatype[t] != GAP_AATYPE) coveredChains.insert(batch.asymId[t]);
    for (int t = 0; t < tokens; ++t) if (!coveredChains.count(batch.asymId[t])) slot.aatype[t] = 0;
  }
  // opendde_v2: no template atoms at a masked position, and a template's restype UNK at a protein one - in its empty
  // slots too (2.0.0 sanitises after its dummy templates are built)
  const std::vector<int> masked = D.unknownMasked ? unknownMaskedTokens(batch) : std::vector<int>{};
  for (auto& sm : slots)
    for (int t : masked) {
      std::fill(sm.slot.atomMask.begin() + (size_t)t * sm.slot.slots, sm.slot.atomMask.begin() + (size_t)(t + 1) * sm.slot.slots, 0.f);
      std::fill(sm.slot.atomPositions.begin() + (size_t)t * sm.slot.slots * 3,
                sm.slot.atomPositions.begin() + (size_t)(t + 1) * sm.slot.slots * 3, 0.f);
      if (!batch.isRna[t] && !batch.isDna[t]) sm.slot.aatype[t] = UNK_AATYPE;
    }
  if (D.chiralCentres) addChiralCentres(E, batch);

  bool fused = D.fusedDistogramBins > 0 || D.boltz2TemplateFeatures || D.rosettafold3TemplateFeatures;
  int width = D.boltz2TemplateFeatures ? 109 : D.rosettafold3TemplateFeatures ? 66
            : D.fusedDistogramBins > 0 ? D.fusedDistogramBins + 1 + 2 * D.fusedRestypes + 4 : 0;
  if ((int)slots.size() > TEMPLATES)
    throw std::runtime_error(std::to_string(slots.size()) + " template slots; every family folds with at most " + std::to_string(TEMPLATES));
  // a real slot's dense feature rows (fusedTemplateFeatures with a template)
  auto rowsFor = [&](const SlotMask& sm) {
    if (D.boltz2TemplateFeatures) return boltz2Rows(sm.slot, sm.mask, tokens);
    if (D.rosettafold3TemplateFeatures) return rosettafold3Rows(sm.slot, sm.mask, tokens);
    if (D.fusedDistogramBins <= 0) throw std::runtime_error("dialect.fusedTemplateLayout has no default");
    return protenixRows(sm.slot, sm.mask, tokens, D.fusedDistogramBins, D.fusedRestypes, width);
  };
  // the columns an empty slot sets (emptyTemplateColumns)
  auto emptyColumns = [&](bool useGap) {
    std::vector<int> columns;
    if (useGap) {
      if (D.emptyColumnsState != 2) throw std::runtime_error("dialect.emptyTemplateRestypeColumns has no default");
      columns = D.emptyColumns;
    } else if (D.fusedDistogramBins > 0 && D.emptyColumnsState != 1) {
      columns = {D.fusedDistogramBins + 1, D.fusedDistogramBins + 1 + D.fusedRestypes};
    }
    return columns;
  };
  struct Pass { int repeat; bool real = false; size_t slot = 0; int emptyAatype = 0; bool mean = false; };
  std::vector<Pass> passes;
  std::vector<float> meanFeatures;            // rf3's one pass, every slot merged: dense, float32 as the JavaScript holds it
  size_t pairs = (size_t)tokens * tokens;
  if (D.templateFeatureMeanOnePass) {
    std::vector<size_t> present;
    for (size_t k = 0; k < slots.size(); ++k)
      for (float v : slots[k].slot.atomMask) if (v > 0) { present.push_back(k); break; }
    meanFeatures.assign(pairs * width, 0.0f);
    if (present.empty()) {
      for (int c : emptyColumns(false)) for (size_t r = 0; r < pairs; ++r) meanFeatures[r * width + c] = 1;
    } else {
      std::vector<float> row(width);
      for (size_t at = 0; at < present.size(); ++at) {
        FusedRows rows = rowsFor(slots[present[at]]);
        for (size_t r = 0; r < pairs; ++r) {
          if (meanFeatures[r * width + 64] > 0) continue;   // (rf3 reads ONE one-hot distogram: the first slot covering the pair)
          std::fill(row.begin(), row.end(), 0.0f);
          rows.fill((int)(r / tokens), (int)(r % tokens), row);
          std::copy(row.begin(), row.end(), meanFeatures.begin() + r * width);
        }
      }
    }
    passes.push_back({N_TEMPLATES, false, 0, 0, true});
  } else {
    for (size_t k = 0; k < slots.size(); ++k) passes.push_back({1, true, k, 0, false});
    int empty = N_TEMPLATES - (int)slots.size();
    if (empty > 0 && D.templateGapWhereNoAtoms) passes.push_back({empty, false, 0, 21, false});   // (openbind0: every empty slot GAP)
    else if (slots.empty() && D.emptyTemplateGapAll) passes.push_back({empty, false, 0, 21, false});   // (opendde_v2: no template, all GAP)
    else if (empty > 0 && D.emptyTemplateAatype >= 0 && (slots.empty() || !D.protenixTemplateSlots)) {
      passes.push_back({1, false, 0, D.emptyTemplateAatype, false});
      if (empty > 1) passes.push_back({empty - 1, false, 0, 0, false});
    } else if (empty > 0) passes.push_back({empty, false, 0, 0, false});
  }
  for (size_t k = 0; k < passes.size(); ++k) {
    const Pass& p = passes[k];
    std::string q = "template." + std::to_string(k);
    bool covered = !((D.templateVisibilityByCoverage || D.chaiTemplates) && !p.real && !p.mean);
    E.m(q + ".repeat", covered ? p.repeat : 0);
    if (p.real) {
      const TemplateSlot& slot = slots[p.slot].slot;
      std::vector<int> aatype = slot.aatype;
      if (!D.templateUncoveredChainGap) {
        // AF3 pads a chain this template does not cover with zeros (empty_template_features, _pad_to), not the gap; an
        // unaligned residue of a covered chain stays the gap. IntelliFold pads the same way
        std::set<int> coveredChain;
        for (int t = 0; t < tokens; ++t) if (aatype[t] != GAP_AATYPE) coveredChain.insert(batch.asymId[t]);
        for (int t = 0; t < tokens; ++t) if (!coveredChain.count(batch.asymId[t])) aatype[t] = 0;
      }
      if (D.chaiTemplates || D.templateGapWhereNoAtoms)
        for (int t = 0; t < tokens; ++t) {
          bool any = false;
          for (int a = 0; a < batch.dense; ++a) if (slot.atomMask[(size_t)t * batch.dense + a] > 0) { any = true; break; }
          if (!any) aatype[t] = 21;
        }
      E.i(q + ".aatype", aatype);
    } else {
      std::vector<int> aatype(tokens, p.mean ? 0 : p.emptyAatype);
      for (int t : masked) if (!batch.isRna[t] && !batch.isDna[t]) aatype[t] = UNK_AATYPE;
      E.i(q + ".aatype", aatype);
    }
    if (fused) {
      std::vector<int> idx;
      std::vector<float> val;
      int K = 1;
      if (p.mean) {
        sparseRows([&](size_t r, std::vector<float>& d) { std::copy(meanFeatures.begin() + r * width, meanFeatures.begin() + (r + 1) * width, d.begin()); },
                   pairs, width, idx, val, K);
      } else if (p.real) {
        FusedRows rows = rowsFor(slots[p.slot]);
        sparseRows([&](size_t r, std::vector<float>& d) { rows.fill((int)(r / tokens), (int)(r % tokens), d); }, pairs, width, idx, val, K);
      } else {
        // fusedTemplateFeaturesSparse(undefined, ...): every row the empty columns, sorted, value 1
        std::vector<int> columns = emptyColumns(p.emptyAatype != 0);
        std::sort(columns.begin(), columns.end());
        K = std::max(1, (int)columns.size());
        idx.assign(pairs * K, -1);
        val.assign(pairs * K, 0.0f);
        for (size_t r = 0; r < pairs; ++r)
          for (int c = 0; c < (int)columns.size(); ++c) { idx[r * K + c] = columns[c]; val[r * K + c] = 1.0f; }
      }
      E.i(q + ".featuresIdx", idx);
      E.t(q + ".featuresVal", val);
      E.m(q + ".featuresK", K);
    } else if (p.real) {
      TemplateSlot read = slots[p.slot].slot;   // (openbind0: a modified residue is typed UNK, its N, CA, C and CB in ALA's slots)
      if (D.templateModified == 3) std::replace(read.aatype.begin(), read.aatype.end(), UNK_AATYPE, 0);
      Geometry g = templateGeometry(read, slots[p.slot].mask, tokens, D.chaiTemplates,
                                    D.name == "intellifold2" || familyBase(D.name) == "opendde");
      E.i(q + ".distogramBin", g.bin);
      E.m(q + ".distogramBins", g.bins);
      E.t(q + ".pseudoBetaMask2d", g.pseudoBetaMask2d);
      E.t(q + ".unitVector", g.unitVector);
      E.t(q + ".backboneMask2d", g.backboneMask2d);
      if (D.chaiTemplates) {
        // chai-1 masks each template's stack output by template_mask_i & template_mask_j (its trunk: template_input_masks
        // & token_pair_mask), template_mask = restype != gap - a resolved, aligned residue, the CB or not, and NO chain
        // term (the same-chain factor is only in its mask FEATURES). Resolved = has atoms here, as chai's own hit
        // sequence leaves the unresolved residues out.
        const auto coverage = coverageOf(slots[p.slot].slot, tokens);
        std::vector<float> mask(pairs);
        for (int i = 0; i < tokens; ++i) for (int j = 0; j < tokens; ++j) mask[(size_t)i * tokens + j] = coverage[i] * coverage[j];
        E.t(q + ".coverageMask2d", mask);
      }
    }
  }
  E.m("template.passes", (double)passes.size());
  // the template term's divisor: AF3 divides by every slot; chai-1 and boltz2 by the templates they have (boltz2's
  // template_mask.any(...).sum().clamp(min=1), its empty slots weighed zero) - by four, boltz2's one template reached the
  // trunk at a quarter of native's amplitude (export-model.mjs)
  // chai-1 counts a slot only if it carries a template atom (as the JAX reference's `present`, from the atom mask): a
  // supplied template that aligns no resolved residue adds nothing and must not dilute the mean
  int live = 0;
  for (auto& sm : slots) live += std::any_of(sm.slot.atomMask.begin(), sm.slot.atomMask.end(), [](float a) { return a > 0; });
  E.m("template.templates", D.chaiTemplates ? std::max(1, std::min(N_TEMPLATES, live))
                          : D.templateVisibilityByCoverage ? std::max(1, std::min(N_TEMPLATES, (int)slots.size())) : N_TEMPLATES);
  E.m("template.featureWidth", width);
  E.flag("template.outerResidual", D.templateStackOuterResidual);
}

using ResidueNumbers = std::map<int, std::vector<int>>;

// Model positions and authored output labels are separate. JSON bonds/templates
// always address sequence positions; the shared adapter supplies topology-aware
// model positions without making author-label gaps imply missing residues.
inline ResidueNumbers residueNumbers(const Json& job, const std::string& field) {
  const Json* numbering = job.get(field);
  if (Json::absent(numbering)) return {};
  if (!numbering->isObject()) throw std::runtime_error(field + " must map chain IDs to residue numbers");
  const bool modelField = field == "modelResidueNumbering";
  std::map<int, std::vector<int>> byAsym;
  int asym = 0;
  for (auto& entry : job.get("sequences")->a) {
    const auto& kind = entry.o.at(0).first;
    if (kind != "protein" && kind != "rna" && kind != "dna") continue;
    const auto& body = entry.o.at(0).second;
    const Json* id = body.get("id");
    std::vector<Json> ids = id->isArray() ? id->a : std::vector<Json>{*id};
    for (auto& chain : ids) {
      ++asym;
      const Json* values = numbering->get(chain.s);
      if (!values) continue;
      if (!values->isArray() || values->a.size() != body.get("sequence")->s.size())
        throw std::runtime_error(field + " length differs from sequence for " + chain.s);
      auto& numbers = byAsym[asym];
      std::set<int> seen;
      for (auto& value : values->a) {
        if (!value.isNumber() || !jsIsInteger(value.n))
          throw std::runtime_error(field + " must contain integers");
        const int v = (int)value.n;
        if (modelField) {
          if (value.n < 1 || value.n > 99999 || (!numbers.empty() && v <= numbers.back()))
            throw std::runtime_error(field + " must contain increasing integers in 1..99999");
        } else {
          if (value.n < -9999 || value.n > 99999 || !seen.insert(v).second)
            throw std::runtime_error(field + " must contain distinct integers in -9999..99999");
        }
        numbers.push_back(v);
      }
    }
  }
  return byAsym;
}

struct ResidueNumbering { ResidueNumbers model, output; };

inline ResidueNumbering readResidueNumbering(const Args& args) {
  if (args.option("job").empty()) return {};
  Json document = parseJson(readFile(args.option("job")));
  const Json& job = document.isArray() ? document.a.at(0) : document;
  if (job.get("_bondsAreTopology") && !args.has("annotated-topology"))
    throw std::runtime_error("_bondsAreTopology is reserved for prepare-input; use its featurise-flags.json");
  return {residueNumbers(job, "modelResidueNumbering"), residueNumbers(job, "residueNumbering")};
}

inline std::vector<int> numberedResidues(const Batch& batch, const ResidueNumbers& byAsym) {
  auto numbers = batch.residueIndex;
  for (int t = 0; t < batch.tokens; ++t) {
    auto it = byAsym.find(batch.outputAsymId.empty() ? batch.asymId[t] : batch.outputAsymId[t]);
    if (it != byAsym.end()) numbers[t] = it->second.at(batch.residueIndex[t] - 1);
  }
  return numbers;
}

inline void applyOutputResidueNumbering(Batch& batch, Expanded& request, const ResidueNumbers& byAsym) {
  batch.residueIndex = numberedResidues(batch, byAsym);
  for (auto& bond : request.bonds) for (auto* end : {&bond.from, &bond.to}) {
    auto it = byAsym.find(end->asym + 1);
    if (it != byAsym.end()) end->residue = it->second.at(end->residue - 1);
  }
}

inline std::string a3mQuery(const std::string& text) { return parseA3m(text.substr(0, text.find("\n>", text.find("\n>") + 1)), true).sequences[0]; }

// ColabFold's complex A3M ("#<lengths>\t<copies>", the paired block, then from ">101" each chain's own rows, padded with
// gaps) as that block and one alignment a chain. False, and nothing changed, for any other file
inline bool splitColabFoldA3m(std::vector<std::string>& unpaired, std::vector<std::string>& paired, const std::vector<std::string>& proteins) {
  const std::string& text = unpaired[0];
  const size_t header = text.find_first_not_of("#0123456789,\t"), at = text.find("\n>101\n");
  if (at == std::string::npos || text[0] != '#' || text.find("\n>101\t102") != header) return false;
  const std::string query = a3mQuery(text);
  std::vector<int> lengths, ids;      // the chains that it covers (not the header's lengths, which a trimmed file may keep)
  for (size_t c = 0, columns = 0; c < proteins.size() && columns < query.size(); ++c) {
    lengths.push_back((int)proteins[c].size()); ids.push_back((int)c + 1);
    columns += proteins[c].size();
  }
  paired = {text.substr(0, at + 1)};
  unpaired = chaiSplitMerged(">query\n" + query + text.substr(at), lengths, ids);
  return true;
}

// the chains that a ColabFold A3M holds: each distinct one once, if that is its width (else all, for the query check to judge)
inline std::vector<std::string> colabFoldChains(const std::string& text, const std::vector<std::string>& proteins) {
  std::vector<std::string> distinct;
  size_t columns = 0;
  for (auto& p : proteins) if (!std::count(distinct.begin(), distinct.end(), p)) { distinct.push_back(p); columns += p.size(); }
  return text[0] == '#' && a3mQuery(text).size() == columns ? distinct : proteins;
}

// the held chains' alignments (merged, or one each) as one for each protein chain: a copy takes its own chain's rows
inline void spreadOverCopies(std::vector<std::string>& a3ms, const std::vector<std::string>& held, const std::vector<std::string>& proteins) {
  if (a3ms.empty() || held == proteins) return;
  std::vector<int> lengths, ids;
  for (auto& p : held) { lengths.push_back((int)p.size()); ids.push_back((int)lengths.size()); }
  const std::vector<std::string> own = a3ms.size() == held.size() ? a3ms : chaiSplitMerged(a3ms[0], lengths, ids, true);
  a3ms.clear();
  for (auto& p : proteins) a3ms.push_back(own[std::find(held.begin(), held.end(), p) - held.begin()]);
}

inline Af3Export exportAf3(const Args& args) {
  Af3Export out;
  Entries& E = out.entries;
  if (!args.has("no-weights")) throw std::runtime_error("the native featuriser writes the input alone: pass --no-weights");
  std::string familyName = args.option("family");
  if (familyName.empty()) throw std::runtime_error("--family=<model> names the dialect (a native export reads no manifest)");
  const FamilyFlags& D = familyFor(familyName);

  std::string sequence = upper(trimWs(args.option("sequence")));
  bool haveJob = !args.option("job").empty();
  Expanded request;
  std::optional<HelicoContacts> helicoContacts;
  std::optional<NucleoInput> nucleo;                     // the job's "nucleo" block (nucleo_cond.h)
  std::vector<bool> topologyCovalentBonds, topologySingleBonds;
  std::vector<std::vector<JobTemplate>> jobTemplates;
  ComponentSource components(args);
  components.rdkitBonds = D.rdkitCcdBonds;
  Alignment alignment;
  bool annotated = args.has("annotated-topology");
  bool jobAlignment = false;
  bool trainingHits = false;                              // a training entry's UniProt hits: paired by species at any depths
  std::vector<std::string> chainUnpaired, chainPaired;   // a job's own alignments, one a polymer chain (chai-1's route)
  std::vector<std::string> msaColumnKinds;
  std::set<std::string> noMsa;                           // the protein chains the job folds with no alignment
  if (haveJob) {
    if (!sequence.empty()) throw std::runtime_error("--job and --sequence both name the input");
    const std::string jobPath = args.option("job");
    std::string text = readFile(jobPath);
    const std::string slots = args.option("template-slots");
    const std::filesystem::path jp(jobPath);
    const std::string jobDir = jp.has_parent_path() ? jp.parent_path().string() : ".";
    Job job = jobFromJson(text, &jobTemplates, slots.empty() ? 4 : (size_t)std::max(4, std::atoi(slots.c_str())), jobDir);
    // every modelSeed, where the page folds the first: af3 runs each (--seeds)
    std::vector<double> seeds;
    {
      Json raw = parseJson(text);
      const Json* first = raw.isArray() ? (raw.a.empty() ? nullptr : &raw.a[0]) : &raw;
      if (first) helicoContacts = helicoContactsFromJob(*first, familyName);
      if (first) nucleo = nucleoFromJob(*first, familyName, D.contactMapModule || D.rnaTemplateEmbedder, jobDir);
      const Json* ms = first ? first->get("modelSeeds") : nullptr;
      if (ms != nullptr && !ms->isNull()) {
        if (ms->isArray()) for (auto& v : ms->a) seeds.push_back(jsToNumber(&v));
        else seeds.push_back(jsToNumber(ms));
      }
      // The annotated-CIF bridge opts in explicitly; ordinary JSON retains its existing bond policy.
      const Json* topology = first ? first->get("_bondsAreTopology") : nullptr;
      if (topology != nullptr) {
        if (topology->kind != Json::Bool) throw std::runtime_error("_bondsAreTopology must be boolean");
        if (topology->b) {
          annotated = components.annotated = true;
          const Json* pairs = first->get("bondedAtomPairs");
          const size_t count = Json::absent(pairs) ? 0 : pairs->a.size();
          const Json* orders = first->get("bondedAtomOrders");
          const Json* types = first->get("bondedAtomTypes");
          // jobFromJson already validates typed-bond metadata - and keeps a metalc pair out of the expanded bonds
          // (Expanded::coordinationBonds), so these run over the covalent ones, in order
          topologyCovalentBonds.clear();
          topologySingleBonds.clear();
          for (size_t i = 0; i < count; ++i) {
            if (!Json::absent(types) && types->a[i].s == "metalc") continue;
            std::string order = Json::absent(orders) ? std::string("sing") : orders->a[i].s;
            for (auto& c : order) c = (char)std::tolower((unsigned char)c);
            topologyCovalentBonds.push_back(true);
            topologySingleBonds.push_back(order == "sing");
          }
        }
      }
    }
    for (double s : seeds) if (!jsIsInteger(s) || s < 0) throw std::runtime_error("modelSeeds: " + jsNumber(s) + " is not a seed");
    for (auto& note : job.notes) {
      if (seeds.size() > 1 && note.find("seeds in the file; folding the first") != std::string::npos)
        out.said.push_back("job: " + std::to_string(seeds.size()) + " seeds, each folded");
      else out.said.push_back("job: " + note);
    }
    if (seeds.size() > 1) {
      E.m("job.seeds.count", (double)seeds.size());
      for (size_t i = 0; i < seeds.size(); ++i) E.m("job.seeds." + std::to_string(i), seeds[i]);
    }
    request = expandEntities(job.entities);
    out.chainIds = chainIdsByAsym(request);
    if (topologyCovalentBonds.size() > request.bonds.size())
      throw std::runtime_error("Topology bond metadata exceeds the expanded bond graph");
    if (!job.userCcd.empty()) components.addUserCcd(job.userCcd);
    sequence = request.sequence;
    for (size_t i = 0; i < request.chains.size(); ++i)
      if (request.chainKinds[i] == "protein" && job.unpaired[i].present && job.unpaired[i].text.empty()) noMsa.insert(request.chains[i]);
    if (job.hasAlignments) {
      // mergeJobAlignments (shared/input/chains.js)
      if (job.unpaired.size() != request.chains.size() || job.paired.size() != request.chains.size())
        throw std::runtime_error("the job's alignments name " + std::to_string(job.unpaired.size()) + " chains and the fold has "
                                 + std::to_string(request.chains.size()));
      bool anyLetter = false;
      for (auto& k : request.chainKinds) if (k != "protein") anyLetter = true;
      auto merged = [&](const std::vector<OptText>& list, bool& has, std::string& text) {
        bool any = false;
        for (auto& t : list) if (t.present && !t.text.empty()) any = true;
        has = any;
        if (!any) return;
        std::vector<std::string> filled;
        for (size_t i = 0; i < list.size(); ++i)
          filled.push_back(list[i].present && !list[i].text.empty() ? list[i].text : ">query\n" + request.chains[i] + "\n");
        text = filled.size() == 1 ? filled[0] : mergeRowAlignedChainA3ms(filled, anyLetter);
      };
      alignment.present = true;
      alignment.blocks = true;
      for (size_t i = 0; i < request.chains.size(); ++i) {
        if (job.unpaired[i].present && !job.unpaired[i].text.empty())
          validateA3mQuery(job.unpaired[i].text, request.chains[i], request.chainKinds[i] != "protein");
        if (job.paired[i].present && !job.paired[i].text.empty()) {
          if (D.familyMsa == "nucleo") {
            // Nucleo drops a paired block whose first row does not match the chain sequence (paired_msa_misfit);
            // malformed or ragged A3M rows still throw inside parseA3m.
            if (!a3mQueryMatches(job.paired[i].text, request.chains[i], request.chainKinds[i] != "protein")) {
              job.paired[i].present = false;
              job.paired[i].text.clear();
            }
          } else {
            validateA3mQuery(job.paired[i].text, request.chains[i], request.chainKinds[i] != "protein");
          }
        }
        chainUnpaired.push_back(job.unpaired[i].present ? job.unpaired[i].text : "");
        chainPaired.push_back(job.paired[i].present ? job.paired[i].text : "");
      }
      merged(job.unpaired, alignment.hasUnpaired, alignment.unpaired);
      merged(job.paired, alignment.hasPaired, alignment.paired);
      if (D.familyMsa == "nucleo") alignment.present = alignment.hasUnpaired || alignment.hasPaired;
      // a pairedMsa naming UniProt species (AF3's own pipeline) is paired by species (pairA3msBySpecies)
      if (alignment.hasPaired && job.paired.size() > 1) {
        std::vector<std::string> filled;
        std::vector<bool> pairable;
        for (size_t i = 0; i < job.paired.size(); ++i) {
          filled.push_back(job.paired[i].present && !job.paired[i].text.empty() ? job.paired[i].text : ">query\n" + request.chains[i] + "\n");
          pairable.push_back(request.chainKinds[i] == "protein");
        }
        std::string bySpecies;
        std::vector<std::vector<int>> picked;
        if (pairA3msBySpecies(filled, anyLetter, pairable, bySpecies, &picked)) {
          alignment.paired = bySpecies;
          trainingHits = !slots.empty();   // (--template-slots: a training entry)
          // (af3 and openbind0 read that block; nucleo1 runs its own pre-dedup + species pairing in applyProtenixMsa;
          // the other families' pools read each chain's own rows)
          if (familyBase(familyName) != "alphafold3" && D.familyMsa != "nucleo" && D.mainMsaCap <= 0 &&
              rowAlignBySpecies(picked, D.protenixUnpairedMsa, trainingHits, chainPaired, chainUnpaired))
            out.said.push_back("job: the pairedMsa hits were not row-aligned; " + std::to_string(picked.size() - 1) + " rows paired by species");
        }
      }
      for (size_t i = 0; i < request.chains.size(); ++i)
        for (size_t r = 0; r < request.chains[i].size(); ++r) msaColumnKinds.push_back(request.chainKinds[i]);
      jobAlignment = true;
      int u = 0, p = 0;
      for (auto& t : job.unpaired) if (t.present && !t.text.empty()) ++u;
      for (auto& t : job.paired) if (t.present && !t.text.empty()) ++p;
      out.said.push_back("job: inline alignments for " + std::to_string(u) + " chains (unpaired), " + std::to_string(p) + " (paired)");
    }
    if (job.hasSeed) E.m("job.seed", job.seed);
  }
  if (sequence.empty() && !(annotated && !request.ligands.empty()))
    throw std::runtime_error("the native featuriser needs --job or --sequence (a batch dump is the JavaScript exporter's)");

  const std::vector<std::string> allChains = splitNonEmpty(sequence, ':');
  std::vector<std::string> allKinds = haveJob ? request.chainKinds : splitNonEmpty(args.option("kinds"), ',');
  allKinds.resize(allChains.size(), "protein");
  // --a3m / --paired-a3m: one path a chain, merged row by row; a single path is a monomer's (or a complex's merged A3M)
  {
    std::vector<std::string> proteins;
    std::string allQuery, proteinQuery;
    size_t allLength = 0;
    for (size_t i = 0; i < allChains.size(); ++i) {
      allLength += allChains[i].size();
      allQuery += allChains[i];
      if (allKinds[i] == "protein") {
        proteins.push_back(allChains[i]);
        proteinQuery += allChains[i];
      }
    }
    auto readList = [&](const std::string& spec, bool& has) {
      std::vector<std::string> list;
      has = !spec.empty();
      if (has) for (auto& path : splitOn(spec, ',')) list.push_back(readFile(trimWs(path)));
      return list;
    };
    bool hasU, hasP;
    auto unpaired = readList(args.option("a3m"), hasU), paired = readList(args.option("paired-a3m"), hasP);
    // a complex's saved search (<out>.a3m): its paired block, then from ">query_unpaired" its unpaired one
    if (const size_t at = !hasP && unpaired.size() == 1 ? unpaired[0].find("\n>query_unpaired\n") : std::string::npos; at != std::string::npos) {
      paired.push_back(unpaired[0].substr(0, at + 1)); unpaired[0].erase(0, at + 1); hasP = true;
    }
    if (jobAlignment && (hasU || hasP)) throw std::runtime_error("the job carries its alignments; --a3m would replace them");
    if (!jobAlignment && (hasU || hasP) && D.msaFree) {
      alignment.present = true;
    } else if (!jobAlignment && (hasU || hasP)) {
      const bool isNucleo = D.familyMsa == "nucleo";
      const bool hasNonProtein = proteins.size() < allChains.size();
      bool coversAllChains = false;
      bool unpairedMergedAll = false, pairedMergedAll = false;
      if (hasNonProtein) {
        if (unpaired.size() == 1 && !trimWs(unpaired[0]).empty() && a3mQuery(unpaired[0]).size() == allLength)
          unpairedMergedAll = true;
        if (paired.size() == 1 && !trimWs(paired[0]).empty()) {
          if (isNucleo) pairedMergedAll = a3mQueryMatches(paired[0], allQuery, true);
          else pairedMergedAll = a3mQuery(paired[0]).size() == allLength;
        }
        if (proteins.empty() || unpaired.size() == allChains.size() || paired.size() == allChains.size() ||
            unpairedMergedAll || pairedMergedAll)
          coversAllChains = true;
      }
      auto validateList = [&](std::vector<std::string>& list, bool isPaired, bool isMergedAll) {
        if (list.empty()) return;
        if (list.size() == 1) {
          if (isPaired && isNucleo) {
            if (trimWs(list[0]).empty()) { list[0].clear(); return; }
            if (coversAllChains) {
              if (isMergedAll) return;
              if (allChains.size() == 1) {
                if (!a3mQueryMatches(list[0], allChains[0], allKinds[0] != "protein")) list[0].clear();
              } else if (proteins.size() == 1) {
                if (!a3mQueryMatches(list[0], proteins[0], false)) list[0].clear();
              } else if (proteins.size() >= 2 && a3mQueryMatches(list[0], proteinQuery, false)) {
                std::vector<int> pLen, pIds;
                for (size_t p = 0; p < proteins.size(); ++p) { pLen.push_back((int)proteins[p].size()); pIds.push_back((int)p + 1); }
                list = chaiSplitMerged(list[0], pLen, pIds, true);
              } else {
                list[0].clear();
              }
            } else {
              if (!a3mQueryMatches(list[0], proteinQuery, false)) list[0].clear();
            }
          } else if (coversAllChains && allChains.size() > 1 && !isMergedAll && proteins.size() == 1) {
            if (trimWs(list[0]).empty()) list[0].clear();
            else validateA3mQuery(list[0], proteins[0], false);
          }
          return;
        }
        if (coversAllChains) {
          if (list.size() == allChains.size()) {
            for (size_t c = 0; c < allChains.size(); ++c) {
              if (trimWs(list[c]).empty()) { list[c].clear(); continue; }
              if (isPaired && isNucleo) {
                if (!a3mQueryMatches(list[c], allChains[c], allKinds[c] != "protein")) list[c].clear();
              } else {
                validateA3mQuery(list[c], allChains[c], allKinds[c] != "protein");
              }
            }
            return;
          }
          if (list.size() == proteins.size()) {
            size_t at = 0;
            for (size_t c = 0; c < allChains.size(); ++c) if (allKinds[c] == "protein") {
              if (trimWs(list[at]).empty()) { list[at].clear(); ++at; continue; }
              if (isPaired && isNucleo) {
                if (!a3mQueryMatches(list[at], allChains[c], false)) list[at].clear();
              } else {
                validateA3mQuery(list[at], allChains[c], false);
              }
              ++at;
            }
            return;
          }
          throw std::runtime_error(proteins.empty() ? "one MSA is required per chain" : "one MSA is required per protein chain");
        }
        size_t at = 0;
        for (size_t c = 0; c < allChains.size(); ++c) if (allKinds[c] == "protein") {
          if (at >= list.size()) throw std::runtime_error("one MSA is required per protein chain");
          if (isPaired && isNucleo) {
            if (trimWs(list[at]).empty() || !a3mQueryMatches(list[at], allChains[c], false)) list[at].clear();
          } else {
            validateA3mQuery(list[at], allChains[c]);
          }
          ++at;
        }
        if (at != list.size()) throw std::runtime_error("one MSA is required per protein chain");
      };
      validateList(unpaired, false, unpairedMergedAll);
      validateList(paired, true, pairedMergedAll);
      if (hasP && isNucleo) {
        bool anyP = false;
        for (auto& s : paired) if (!trimWs(s).empty()) anyP = true;
        hasP = anyP;
        if (!hasP) paired.clear();
      }
      if (!coversAllChains && !hasP && unpaired.size() == 1 && proteins.size() > 1) {
        const std::vector<std::string> held = colabFoldChains(unpaired[0], proteins);
        hasP = splitColabFoldA3m(unpaired, paired, held);
        spreadOverCopies(unpaired, held, proteins);
        spreadOverCopies(paired, held, proteins);
      }
      if (coversAllChains) {
        for (size_t i = 0; i < allChains.size(); ++i)
          for (size_t r = 0; r < allChains[i].size(); ++r) msaColumnKinds.push_back(allKinds[i]);
        auto expandProteinList = [&](std::vector<std::string>& list, bool has, bool isMergedAll) {
          if (!has || list.empty() || isMergedAll) return;
          if (list.size() == proteins.size() && list.size() != allChains.size()) {
            std::vector<std::string> expanded(allChains.size());
            size_t at = 0;
            for (size_t c = 0; c < allChains.size(); ++c)
              expanded[c] = allKinds[c] == "protein" ? list[at++] : "";
            list = std::move(expanded);
          }
        };
        expandProteinList(unpaired, hasU, unpairedMergedAll);
        expandProteinList(paired, hasP, pairedMergedAll);
        auto finalizeAllChains = [&](std::vector<std::string>& list, bool& has, std::vector<std::string>& chainOut) {
          if (!has) return;
          bool any = false;
          for (auto& s : list) if (!trimWs(s).empty()) any = true;
          has = any;
          if (!has) { list.clear(); return; }
          if (list.size() == allChains.size()) {
            chainOut = list;
            for (size_t c = 0; c < allChains.size(); ++c)
              if (trimWs(list[c]).empty()) list[c] = ">query\n" + allChains[c] + "\n";
          }
        };
        finalizeAllChains(unpaired, hasU, chainUnpaired);
        finalizeAllChains(paired, hasP, chainPaired);
      } else if (isNucleo) {
        auto finalizeProteins = [&](std::vector<std::string>& list, bool& has, std::vector<std::string>& chainOut) {
          if (!has) return;
          bool any = false;
          for (auto& s : list) if (!trimWs(s).empty()) any = true;
          has = any;
          if (!has) { list.clear(); return; }
          if (list.size() == proteins.size()) {
            chainOut.assign(allChains.size(), "");
            size_t at = 0;
            for (size_t c = 0; c < allChains.size(); ++c) if (allKinds[c] == "protein") {
              chainOut[c] = list[at];
              if (trimWs(list[at]).empty()) list[at] = ">query\n" + allChains[c] + "\n";
              ++at;
            }
          }
        };
        finalizeProteins(unpaired, hasU, chainUnpaired);
        finalizeProteins(paired, hasP, chainPaired);
      }
      const bool anyLetter = coversAllChains;
      alignment.present = isNucleo ? (hasU || hasP) : true;
      if (alignment.present) {
        if (!hasP && unpaired.size() == 1) alignment.single = unpaired[0];
        else {
          alignment.blocks = true;
          alignment.hasPaired = hasP; alignment.hasUnpaired = hasU;
          if (hasP) alignment.paired = paired.size() == 1 ? paired[0] : mergeRowAlignedChainA3ms(paired, anyLetter);
          if (hasU) alignment.unpaired = unpaired.size() == 1 ? unpaired[0] : mergeRowAlignedChainA3ms(unpaired, anyLetter);
        }
      }
    }
  }
  // msaFree (helico): an alignment would be read by nothing - the profile is zeroed and the MSA module skipped - so one
  // handed in is refused rather than dropped (and a search would send the sequences to a server for nothing)
  if (D.msaFree && (alignment.present || jobAlignment || args.has("search") || !args.option("searched").empty()))
    throw std::runtime_error(familyName + " reads no alignment (it was trained without one): drop --search/--a3m, and give it --contacts=");
  // noTemplateEmbedder: refuse every template source before --searched or MMseqs2 (--search-templates /
  // --template-search-chains) touches disk or network
  if (D.noTemplateEmbedder) {
    bool any = !args.option("template").empty() || args.has("search-templates") || !args.option("template-search-chains").empty()
               || (haveJob && !request.templates.empty());
    for (auto& list : jobTemplates) any = any || !list.empty();
    if (any) throw std::runtime_error(familyName + " takes no template (its bundle carries no template embedder)");
  }
  // rnaTemplateEmbedder (nucleo1): RnaTemplateEmbedder reads user-supplied RNA 3D templates (--template= or
  // nucleo.templates), not searched or protein templates; refuse searched/protein templates AND validate user RNA
  // templates (missing files, >4 slots, non-RNA targets, empty RNA templates, RNA-less query) before --searched or MMseqs2
  std::vector<RnaTemplateSpec> rnaTemplates;
  if (D.rnaTemplateEmbedder) {
    bool any = args.has("search-templates") || !args.option("template-search-chains").empty()
               || (haveJob && !request.templates.empty());
    for (auto& list : jobTemplates) any = any || !list.empty();
    if (any) throw std::runtime_error(familyName + " takes RNA templates alone (--template=<file>, or the job's nucleo.templates), not a searched or a protein one");
    if (nucleo) rnaTemplates = nucleo->templates;
    for (auto& spec : rnaTemplateSpecs(args.option("template"))) rnaTemplates.push_back(std::move(spec));
    if ((int)rnaTemplates.size() > MAX_RNA_TEMPLATE_SLOTS)
      throw std::runtime_error("Nucleo supports at most " + std::to_string(MAX_RNA_TEMPLATE_SLOTS) + " RNA template slots (got " + std::to_string(rnaTemplates.size()) + ")");
    for (auto& spec : rnaTemplates) validateRnaTemplatePreSearch(spec, allKinds, &out.chainIds);
  }
  // --searched=<dir>: a search an earlier featurisation saved there (featuriseAf3Into), read back as that search set it
  if (!args.option("searched").empty()) {
    if (alignment.present || jobAlignment || args.has("search") || args.has("search-templates"))
      throw std::runtime_error("--searched and another alignment both name the MSA");
    const std::string dir = args.option("searched");
    alignment.present = true;
    std::ifstream probe(dir + "/search.unpaired.a3m");
    if (!probe) alignment.single = readFile(dir + "/search.a3m");
    else {
      alignment.blocks = true;
      alignment.hasPaired = std::ifstream(dir + "/search.paired.a3m").good();
      if (alignment.hasPaired) alignment.paired = readFile(dir + "/search.paired.a3m");
      alignment.hasUnpaired = true; alignment.unpaired = readFile(dir + "/search.unpaired.a3m");
      alignment.hasUnpairedProfile = true; alignment.unpairedProfile = readFile(dir + "/search.profile.a3m");
    }
  }
  // --search: the protein chains' alignments from the ColabFold MMseqs2 server, the page's client and merge
  SearchState found;
  if (args.has("search") || args.has("search-templates")) {
    if (alignment.present) throw std::runtime_error("--search and an alignment both name the MSA");
    std::vector<std::string> proteins;
    for (size_t i = 0; i < allChains.size(); ++i)
      if (i < allKinds.size() && allKinds[i] == "protein") { proteins.push_back(allChains[i]); found.proteinAt.push_back((int)i); }
    if (proteins.empty()) throw std::runtime_error("--search: no protein chain to search for");
    // (where the job marks every chain so, the flag overrides it, as for AlphaFold 2)
    if (std::all_of(proteins.begin(), proteins.end(), [&](auto& p) { return noMsa.count(p); })) noMsa.clear();
    const bool wantHits = args.has("search-templates") || !args.option("template-search-chains").empty();
    auto started = std::chrono::steady_clock::now();
    auto say = [&](const std::string& m) { fprintf(stderr, "search: %s\n", m.c_str()); };
    alignment.present = true;
    if (proteins.size() == 1) {
      search::Searched one = search::searchOne(proteins[0], say);
      alignment.single = one.a3m;
      found.hits = one.hits;
      out.searchA3m = one.a3m;
    } else {
      search::ComplexSearched many = search::searchComplex(proteins, "af3", say, noMsa, wantHits);
      alignment.blocks = true;
      alignment.hasPaired = many.merged.hasPaired; alignment.paired = many.merged.paired;
      alignment.hasUnpaired = true; alignment.unpaired = many.merged.unpaired;
      alignment.hasUnpairedProfile = true; alignment.unpairedProfile = many.merged.unpairedProfile;
      found.hits = many.hits;
      out.searchA3m = many.merged.a3m;      // (a complex's merged alignment, paired block first, as the page keeps it)
      if (many.merged.hasPaired)            // (the blocks told apart, so that --a3m reads them back as they were)
        out.searchA3m = many.merged.paired + ">query_unpaired" + many.merged.unpairedProfile.substr(many.merged.unpairedProfile.find('\n'));
      out.searchBlocks = true; out.searchHasPaired = many.merged.hasPaired;
      out.searchPaired = many.merged.paired; out.searchUnpaired = many.merged.unpaired; out.searchProfile = many.merged.unpairedProfile;
    }
    found.searched = true;
    char took[64];
    snprintf(took, sizeof took, "%.1f", std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count());
    out.said.push_back("search: " + std::to_string(proteins.size()) + " protein chain(s) from api.colabfold.com in " + took + " s");
  }

  // the components: the request's (the page's own resolution), then --ligands / --modify
  FeaturiseOptions o;
  if (D.atomizeLigandBonded) o.chainIds = out.chainIds;
  std::string kinds = args.option("kinds");
  // Boltz-2 standardises an affinity binder's SMILES (smiles_standardise.h) before both of its passes, so its charges,
  // hydrogens and atom names are the standardised molecule's: the binder is --affinity=<chain> on the first featurisation
  // and --affinity-binder=<chain> on the second, ligand k being chain polymers + k + 1
  const std::string binderChain = !args.option("affinity-binder").empty() ? args.option("affinity-binder") : args.option("affinity");
  const int binderLigand = familyName == "boltz2" && !binderChain.empty()
      ? affinityChainAsym(binderChain) - (int)splitNonEmpty(sequence, ':').size() - 1 : -1;
  auto smilesLigand = [&](std::string smiles, const std::string& code) {
    if ((int)o.ligands.size() == binderLigand) {
      const std::string written = smiles;
      smiles = chem::standardisedSmiles(smiles);
      if (smiles != written) out.said.push_back("affinity: the binder standardised as Boltz-2 does, " + written + " -> " + smiles);
    }
    o.ligands.push_back(D.canonicalSmilesNames ? chem::canonicallyNamed(chem::smilesComponent(smiles, code)) : chem::smilesComponent(smiles, code));
  };
  if (haveJob) {
    for (auto& l : request.ligands) {
      if (l.kind == LigandRef::Code) o.ligands.push_back(components.get(l.code));
      else if (l.kind == LigandRef::Chain) {
        std::vector<Component> parts;
        for (auto& c : l.codes) parts.push_back(components.get(c));
        o.ligands.push_back(ligandChain(parts));
      } else {
        smilesLigand(l.smiles, l.code.empty() ? "LIG" : l.code);
      }
    }
    for (auto& m : request.modifications) o.modifications.push_back({m.chain, (int)m.position, components.get(m.code)});
    std::string k;
    for (size_t i = 0; i < request.chainKinds.size(); ++i) k += (i ? "," : "") + request.chainKinds[i];
    kinds = k;
    o.bonds = request.bonds;
    o.coordinationBonds = request.coordinationBonds;
  }
  for (auto& code : splitNonEmpty(args.option("ligands"), ',')) o.ligands.push_back(components.get(code));
  if (!args.option("smiles").empty()) {
    auto list = splitNonEmpty(args.option("smiles"), '|');
    std::vector<std::string> seen;
    for (auto& s : list) {        // nameSmilesLigands: one name a distinct SMILES
      size_t at = std::find(seen.begin(), seen.end(), s) - seen.begin();
      if (at == seen.size()) seen.push_back(s);
      smilesLigand(s, ligandName(at));
    }
  }
  for (auto& spec : splitNonEmpty(args.option("modify"), ',')) {
    const ChainModification m = modifySpec(spec, sequence);
    o.modifications.push_back({m.chain, (int)m.position, components.get(m.code)});
  }
  if (!kinds.empty()) o.chainKinds = splitOn(kinds, ',');
  // (UNK on an X, as a job made from an mmCIF may list it, modifies nothing: the labs' code reads it as the plain X)
  const auto typed = splitNonEmpty(sequence, ':');
  o.modifications.erase(std::remove_if(o.modifications.begin(), o.modifications.end(), [&](const FeaturiseOptions::Mod& m) {
    for (auto& bond : o.bonds)   // (unless a bond names its CB or CG, which an X may lack)
      for (const BondEnd* e : {&bond.from, &bond.to})
        if (e->asym == m.chain && e->residue == m.position && (e->atom == "CB" || e->atom == "CG")) return false;
    return m.component.code == "UNK" && typed.at(m.chain).at(m.position - 1) == 'X' && !D.unknownMasked;   // (opendde_v2 masks an X)
  }), o.modifications.end());
  // OpenFold's tokenizer atomizes both residues linked by a non-peptide/non-
  // phosphodiester bond before retaining only fully atomized token bonds.
  o.atomizedTopologyBonds = annotatedPolicy(familyBase(familyName)).atomizeLinks && !topologyCovalentBonds.empty();
  if (o.atomizedTopologyBonds) for (size_t i = 0; i < topologyCovalentBonds.size(); ++i) {
    if (!topologyCovalentBonds[i]) continue;
    const auto& bond = o.bonds[i];
    if (bond.from.asym == bond.to.asym && bond.from.residue == bond.to.residue) continue;
    const std::set<std::string> peptide{"N", "C"}, nucleic{"P", "O3'", "O5'"};
    if (peptide.count(bond.from.atom) && peptide.count(bond.to.atom)) {
      // Annotated cyclic/reversed peptide links need atom tokens too. Sequence
      // positions, not authored residue numbers, define ordinary C-to-N adjacency.
      const BondEnd& carbon = bond.from.atom == "C" ? bond.from : bond.to;
      const BondEnd& nitrogen = bond.from.atom == "N" ? bond.from : bond.to;
      auto standardProtein = [&](const BondEnd& end) {
        return end.asym >= 0 && end.asym < (int)allChains.size() && allKinds[end.asym] == "protein"
          && end.residue >= 1 && end.residue <= (int)allChains[end.asym].size()
          && !standardCode("protein", allChains[end.asym][end.residue - 1]).empty();
      };
      if (!topologySingleBonds[i] || bond.from.atom == bond.to.atom
          || !standardProtein(carbon) || !standardProtein(nitrogen)
          || (carbon.asym == nitrogen.asym && nitrogen.residue == carbon.residue + 1)) continue;
    }
    if (nucleic.count(bond.from.atom) && nucleic.count(bond.to.atom)) continue;
    for (const auto* end : {&bond.from, &bond.to})
      if (end->asym < (int)allChains.size()) o.atomize.push_back({end->asym, end->residue});
  }
  // --atomize=<position>@<chain>,...: rf3's training atomises standard residues at random (train-rf3)
  for (auto& spec : splitNonEmpty(args.option("atomize"), ',')) {
    if (!D.atomizeLigandBonded) throw std::runtime_error("--atomize: " + familyName + " does not atomise a standard residue");
    auto parts = splitOn(spec, '@');
    o.atomize.push_back({parts.size() > 1 ? (int)jsParseFloat(parts[1]) : 0, (int)jsParseFloat(parts[0])});
  }

  // af3BatchFromA3m: the rows (AF3's whole pool: the trunk draws a pass's own - msa_draw.h), then featuriseProtein with
  // the dialect's conventions. AF3 pairs only when more than one distinct protein sequence is present - which also
  // decides its query-only alignment below
  std::set<std::string> proteinSeqs;
  { auto seqs = splitOn(sequence, ':');
    for (size_t c = 0; c < seqs.size(); ++c)
      if ((c < o.chainKinds.size() ? o.chainKinds[c] : "protein") == "protein") proteinSeqs.insert(seqs[c]);
  }
  if (alignment.present) {
    // each column's chain: the chains the alignment spans (every polymer chain where the columns name their kinds, the
    // protein chains otherwise) - batch.js; and AF3's pairing rule, more than one unique protein sequence
    std::vector<int> chainOfColumn;
    std::string msaQuery;
    { auto seqs = splitOn(sequence, ':');
      for (size_t c = 0; c < seqs.size(); ++c) {
        const bool protein = (c < o.chainKinds.size() ? o.chainKinds[c] : "protein") == "protein";
        if (!msaColumnKinds.empty() || protein) {
          chainOfColumn.insert(chainOfColumn.end(), seqs[c].size(), (int)c);
          msaQuery += seqs[c];
        }
      } }
    // 🔴 OpenBind-0 (OpenFold3 v0.5.0) REFUSES a job whose precomputed paired alignments are not one row-aligned block:
    // each representative's (each distinct protein sequence's) paired file is cut at max_rows_paired 8,191 and every one
    // must then be the same depth (sample_processing/msa.py create_paired_from_precomputed raises, and the inference
    // dataset marks the sample invalid and folds nothing). CASP17's 9yw4 job carries per-chain files of 5,344 / 6,443 /
    // 1 / 9,944 / 4,272 rows: where this port padded them into one block and folded, OpenFold3 refuses - so does this.
    if (D.mainMsaCap > 0 && proteinSeqs.size() > 1 && !chainPaired.empty() && !trainingHits) {
      std::map<std::string, int> depthOf;   // (a representative: its sequence; a homomer's copies share one file)
      for (size_t i = 0; i < chainPaired.size() && i < request.chains.size(); ++i) {
        if (request.chainKinds[i] != "protein" || trimWs(chainPaired[i]).empty()) continue;
        int records = 0;
        for (size_t at = 0; (at = chainPaired[i].find('>', at)) != std::string::npos; ++at)
          if (at == 0 || chainPaired[i][at - 1] == '\n') ++records;
        depthOf[request.chains[i]] = std::min(records, 8191);
      }
      bool uniform = true;
      for (auto& kv : depthOf) uniform = uniform && kv.second == depthOf.begin()->second;
      if (!uniform) {
        std::string list;
        for (size_t i = 0; i < request.chains.size(); ++i)
          if (depthOf.count(request.chains[i])) {
            list += (list.empty() ? "" : ", ") + std::string("chain ") + std::to_string(i + 1) + " " + std::to_string(depthOf[request.chains[i]]);
            depthOf.erase(request.chains[i]);
          }
        throw std::runtime_error("openbind0 takes a job's paired alignments as one row-aligned block, as OpenFold3 does, and "
                                 "these are not: after its cut at 8,191 rows the chains' pairedMsa are " + list +
                                 " rows deep (OpenFold3 refuses such a job too: give every chain's pairedMsa the same rows, "
                                 "or none and let the search pair them)");
      }
    }
    MsaRows rows = af3MsaFromA3m(alignment, msaColumnKinds.empty() ? nullptr : &msaColumnKinds, D.mainMsaCap, &chainOfColumn,
                                 D.protenixUnpairedMsa, D.rf3ProfileMsa, D.if2ProfileMsa, proteinSeqs.size() > 1 ? 1 : 0, &msaQuery);
    o.msa = rows.msa; o.deletionMatrix = rows.deletionMatrix;
    o.profileMsa = rows.profileMsa; o.profileDeletionMatrix = rows.profileDeletionMatrix;
    o.hasUnpairedFrom = true; o.unpairedFrom = rows.unpairedFrom;
  } else {
    o.hasUnpairedFrom = true; o.unpairedFrom = 0;
  }
  o.symmetriseBonds = D.symmetriseBonds; o.centreRefConformers = D.centreRefConformers;
  o.annotated = annotated;
  o.topologyCovalentBonds = topologyCovalentBonds;
  o.topologySingleBonds = topologySingleBonds;
  o.annotatedPolymerBonds = annotatedPolicy(familyBase(familyName)).polymerLinks;
  o.rawLastConformer = D.rawLastConformer; o.declaredPolymerBonds = D.declaredPolymerBonds;
  const auto numbering = readResidueNumbering(args);
  o.modelResidueNumbers = numbering.model;
  o.ccdUnknownResidue = D.ccdUnknownResidue; o.declaredBondFeature = D.declaredBondFeature; o.chaiConformers = D.chaiConformers;
  o.protenixConformers = D.protenixConformers; o.boltz2ConformerSets = D.boltz2ConformerSets;
  o.intellifold2Conformers = D.intellifold2Conformers;
  o.ccdIdealConformers = D.ccdIdealConformers;
  o.declaredBondLeavingAtoms = D.declaredBondLeavingAtoms; o.keepLigandLeavingAtoms = D.keepLigandLeavingAtoms;
  o.dnaGapMsa = D.dnaGapMsa; o.modifiedLeavingAtEnds = D.modifiedLeavingAtEnds;
  o.modifiedNucleotideKeepsOp3 = D.modifiedNucleotideKeepsOp3; o.modifiedProteinLetter = D.modifiedProteinLetter;
  { // the Protenix lineage's CCD restype and CCD-ligand caps (featurise.h ccdRestype, isCcdLigandEnd)
    o.ccdRestype = D.ccdRestype;
    o.ccdLigandBackboneBonds = familyFor(familyBase(familyName)).ccdRestype;  // Helico keeps caps despite unknown restypes.
    o.typedQueryRow = o.ccdRestype;   // verified against OpenDDE 2.0.0: same as opendde v1
    // Both OpenDDE releases read ligand identity from the CCD. The v2 mask
    // only concerns unknown polymer residues (e.g. a ligand A3P is RNA A).
    o.ccdLigandRestype = o.ccdRestype && args.option("template-slots").empty();   // (--template-slots: a training entry)
  }
  o.unresolvedLeavingAtoms = D.unresolvedLeavingAtoms; o.ligandMsaUnk = D.ligandMsaUnk;
  o.ligandResidueRestype = D.ligandResidueRestype; o.mseResidue = D.mseResidue;
  o.atomizeLigandBonded = D.atomizeLigandBonded; o.declaredBondCharge = D.declaredBondCharge;
  o.proteinOnlyMsa = D.proteinOnlyMsa; o.zeroDeletions = D.zeroDeletions; o.profileOverAllRows = D.profileOverAllRows;
  o.translateConformers = D.translateConformers; o.conformerSeed = jsParseFloat(args.option("seed", "20260831"));
  o.paddedAtomKeys = D.paddedAtomKeys; o.qblockAtomKeys = D.qblockAtomKeys;
  o.atomizedElementNames = D.atomizedElementNames; o.atomizedUnknownRestype = D.atomizedUnknownRestype;
  o.atomizedUnknownMsa = D.atomizedUnknownMsa; o.atomizedBackboneBonds = D.atomizedBackboneBonds;
  o.modifiedAsOneToken = D.modifiedAsOneToken; o.entityKey = D.entityKey;
  o.nucleicUnknownRepC1 = D.nucleicUnknownRepC1;
  o.terminalAtoms = D.dropTerminalAtoms;
  // AlphaFold 3's query-only alignment (alphafold3/model/features.py:510-572): every chain's unpaired MSA is its query,
  // and so is its "paired" one; a monomer or homomer keeps both (no deduplication without pairing), a heteromer pairs
  // and deduplicate_unpaired_sequences drops the unpaired copy - one row - and a ligand-only job has its gap row alone
  // Protenix v2.0.0 and Mol-1 keep the paired and unpaired
  // queries until cleanup_unpaired_features runs for distinct proteins.
  const auto& base = D.base.empty() ? D.name : D.base;
  const bool pairDistinct = base == "alphafold3" || base == "protenix2" || base == "mol1";
  o.duplicateQueryRow = D.dedupeSelfMsa == 0 && (!pairDistinct || (!sequence.empty() && proteinSeqs.size() <= 1));
  o.queryOnce = D.dedupeSelfMsa == 1;
  o.nativeNonproteinMsa = D.nativeNonproteinMsa;
  for (auto& k : msaColumnKinds) if (k != "protein") o.msaCoversNucleic = true;
  o.wideTokens = args.has("wide-tokens");
  // opendde_v2: OpenDDE 2.0.0 tokenises a free UNK, N or DN as one masked design position - UNK's backbone alone, a
  // nucleotide without its OP3 - which is not written here: refused rather than folded with 1.1.0's atoms
  if (D.unknownMasked && o.ccdLigandRestype) {
    const int polymerCount = (int)splitNonEmpty(sequence, ':').size();
    for (size_t k = 0; k < o.ligands.size(); ++k) {
      const Component& l = o.ligands[k];
      if (!l.residues.empty() || l.smiles || (l.code != "UNK" && l.code != "N" && l.code != "DN")) continue;
      bool bonded = false;
      for (auto& bond : o.bonds) bonded = bonded || bond.from.asym == polymerCount + (int)k || bond.to.asym == polymerCount + (int)k;
      if (!bonded) throw std::runtime_error(D.name + " takes no free " + l.code + " ligand yet: OpenDDE 2.0.0 makes it a masked "
                                            "design position, which is not written");
    }
  }
  Batch batch = featuriseProtein(sequence, o);
  // Boltz-2's affinity pass: the first fold's best structure cropped around the binder, before any MSA rows are built
  // (boltz_affinity.h), and no templates (Boltz replaces them with empty ones there)
  const bool affinity = !args.option("affinity-coords").empty();
  if (affinity != !args.option("affinity-binder").empty())
    throw std::runtime_error("--affinity-coords and --affinity-binder go together");
  int affinityAsym = 0;
  if (affinity) {
    if (familyName != "boltz2") throw std::runtime_error("only boltz2 predicts affinity (--affinity)");
    if (!args.option("template").empty() || args.has("search-templates") || !args.option("template-search-chains").empty())
      throw std::runtime_error("Boltz-2's affinity pass folds without templates: give it none");
    affinityAsym = affinityChainAsym(args.option("affinity-binder"));
    const int before = batch.tokens;
    cropBatch(batch, boltzAffinityCrop(batch, readAffinityCoords(args.option("affinity-coords")), affinityAsym),
              o.paddedAtomKeys, o.qblockAtomKeys);
    out.said.push_back("affinity: " + std::to_string(batch.tokens) + " of " + std::to_string(before) + " tokens around chain " +
                       args.option("affinity-binder") + ", " + std::to_string(batch.atomCount) + " atoms");
    for (auto& list : jobTemplates) list.clear();
  }
  // chai-1: with no alignment, or one holding nothing but each chain's query (ColabFold ebbd90d), an all-gap one; with
  // one, its own profile, single-sequence context and row deduplication (chai_msa.h)
  // Boltz-2 (and IntelliFold-2, its fork): their own MSA rows - and Boltz-2's per-cell msa_paired - as genuine Boltz-2 and
  // IntelliFold build them (boltz_pool.h)
  // (D.familyMsa: a variant's MSA is its family's - variants.h)
  const bool if2Msa = D.familyMsa == "intellifold2";
  if ((D.familyMsa == "boltz2" || if2Msa) && alignment.present) {
    auto seqs = splitOn(sequence, ':');
    std::vector<int> lengths, ids;
    for (size_t c = 0; c < seqs.size(); ++c)
      if (o.msaCoversNucleic || (c < o.chainKinds.size() ? o.chainKinds[c] : "protein") == "protein") {
        lengths.push_back((int)seqs[c].size()); ids.push_back((int)c + 1);
      }
    std::vector<std::string> P = chainPaired, U = chainUnpaired;
    if (U.empty() || P.empty()) {
      auto split = [&](const std::string& text, bool keepGapRows) {
        std::vector<std::string> per = chaiSplitMerged(text, lengths, ids, keepGapRows), out(seqs.size());
        for (size_t k = 0; k < ids.size(); ++k) out[ids[k] - 1] = per[k];
        return out;
      };
      if (U.empty())
        U = split(!alignment.blocks ? alignment.single : alignment.hasUnpairedProfile ? alignment.unpairedProfile
                   : alignment.hasUnpaired ? alignment.unpaired : "", false);
      if (P.empty())
        P = alignment.blocks && alignment.hasPaired ? split(alignment.paired, true) : std::vector<std::string>(seqs.size());
    }
    std::vector<std::vector<BoltzSeq>> msas(seqs.size());
    for (size_t c = 0; c < seqs.size(); ++c) {
      const bool protein = (c < o.chainKinds.size() ? o.chainKinds[c] : "protein") == "protein";
      const std::string up = c < U.size() ? U[c] : "", pp = c < P.size() ? P[c] : "";
      if (protein && (!up.empty() || !pp.empty())) msas[c] = boltzChainMsa(pp, up, if2Msa ? 16384 : 8192);
    }
    applyBoltzMsa(batch, msas, if2Msa);
  }
  // Protenix-2, Mol-1 and OpenDDE: their own MSA rows, as genuine Protenix builds them (Mol-1's and OpenDDE's MSA code
  // is Protenix's, line for line) - species pairing, msa_pair_as_unpair (protenix_pool.h)
  // Nucleo's is Protenix's with an RNA-only alignment read, its own paired merge, and FeatureAssemblyLine run even
  // without an alignment (protenix_pool.h, `nucleo`: two query rows when <= 1 distinct protein chain, one when >= 2)
  if ((D.familyMsa == "protenix" && alignment.present) || (D.familyMsa == "nucleo" && !sequence.empty())) {
    auto seqs = splitNonEmpty(sequence, ':');
    std::vector<int> lengths, ids;
    for (size_t c = 0; c < seqs.size(); ++c)
      if (o.msaCoversNucleic || (c < o.chainKinds.size() ? o.chainKinds[c] : "protein") == "protein") {
        lengths.push_back((int)seqs[c].size()); ids.push_back((int)c + 1);
      }
    std::vector<std::string> P = chainPaired, U = chainUnpaired;
    if (alignment.present && (U.empty() || P.empty())) {
      auto split = [&](const std::string& text, bool keepGapRows) {
        std::vector<std::string> per = chaiSplitMerged(text, lengths, ids, keepGapRows), out(seqs.size());
        for (size_t k = 0; k < ids.size(); ++k) out[ids[k] - 1] = per[k];
        return out;
      };
      if (U.empty()) {
        U = split(!alignment.blocks ? alignment.single : alignment.hasUnpairedProfile ? alignment.unpairedProfile
                   : alignment.hasUnpaired ? alignment.unpaired : "", false);
      }
      if (P.empty()) {
        P = alignment.blocks && alignment.hasPaired ? split(alignment.paired, true) : std::vector<std::string>(seqs.size());
        // (a chain with no hit at all has only padding in the paired block, which would count in its profile as a row)
        auto queryOnly = [](const std::string& a3m) { return a3m.find("\n>") == std::string::npos; };
        std::vector<std::string> pairedHits;
        for (size_t c = 0; c < P.size(); ++c) {
          if (queryOnly(P[c]) || (c < U.size() && !queryOnly(U[c]))) continue;
          if (pairedHits.empty()) pairedHits = split(alignment.paired, false);
          if (queryOnly(pairedHits[c])) P[c].clear();
        }
      }
    }
    std::vector<PxChain> chains;
    for (size_t c = 0; c < seqs.size(); ++c)
      chains.push_back({seqs[c], c < o.chainKinds.size() ? o.chainKinds[c] : "protein", c < P.size() ? P[c] : "",
                        c < U.size() ? U[c] : ""});
    applyProtenixMsa(batch, chains, D.familyMsa == "nucleo");
  }
  // RoseTTAFold3: its own MSA rows and residue_is_paired, as atomworks builds them (rf3_pool.h)
  if (D.familyMsa == "rosettafold3" && alignment.present) {
    auto seqs = splitOn(sequence, ':');
    std::vector<std::string> kinds;
    std::vector<int> lengths, ids;
    for (size_t c = 0; c < seqs.size(); ++c) {
      kinds.push_back(c < o.chainKinds.size() ? o.chainKinds[c] : "protein");
      if (o.msaCoversNucleic || kinds.back() == "protein") { lengths.push_back((int)seqs[c].size()); ids.push_back((int)c + 1); }
    }
    std::vector<std::string> P = chainPaired, U = chainUnpaired;
    if (U.empty() || P.empty()) {
      auto split = [&](const std::string& text, bool keepGapRows) {
        std::vector<std::string> per = chaiSplitMerged(text, lengths, ids, keepGapRows), out(seqs.size());
        for (size_t k = 0; k < ids.size(); ++k) out[ids[k] - 1] = per[k];
        return out;
      };
      if (U.empty())
        U = split(!alignment.blocks ? alignment.single : alignment.hasUnpairedProfile ? alignment.unpairedProfile
                   : alignment.hasUnpaired ? alignment.unpaired : "", false);
      if (P.empty())
        P = alignment.blocks && alignment.hasPaired ? split(alignment.paired, true) : std::vector<std::string>(seqs.size());
    }
    applyRf3Msa(batch, seqs, kinds, P, U, rf3ModificationKeys(o.modifications, seqs.size()));
  }
  if (D.chaiMsaFeatures) {
    bool applied = false;
    if (alignment.present) {
      std::vector<ChaiChain> chains;
      auto seqs = splitOn(sequence, ':');
      std::vector<int> lengths, ids;
      for (size_t c = 0; c < seqs.size(); ++c) {
        ChaiChain one{seqs[c], c < o.chainKinds.size() ? o.chainKinds[c] : "protein"};
        chains.push_back(one);
        // (a merged header numbers the alignment's chains, not the job's)
        if (o.msaCoversNucleic || one.kind == "protein") { lengths.push_back((int)one.sequence.size()); ids.push_back((int)lengths.size()); }
      }
      // each chain's own alignment (chai_pool.h): a job's own unpairedMsa, else that chain's rows out of the merged
      // alignment
      std::vector<std::string> own = chainUnpaired;
      if (own.empty()) {
        const std::string& text = !alignment.blocks ? alignment.single
          : alignment.hasUnpairedProfile ? alignment.unpairedProfile : alignment.hasUnpaired ? alignment.unpaired : alignment.paired;
        std::vector<std::string> split = chaiSplitMerged(text, lengths, ids);
        for (size_t c = 0, at = 0; c < chains.size(); ++c)
          own.push_back(o.msaCoversNucleic || chains[c].kind == "protein" ? split[at++] : "");
      }
      // with ColabFold's paired rows (a complex's search, or a job's pairedMsa): chai-lab's own ColabFold-server route
      // (chaiServerTable: the paired rows keyed by their row, as the MMseqs2 pairing aligned them); else the a3m route
      std::vector<std::string> pairedOwn = chainPaired;
      if (pairedOwn.empty() && alignment.blocks && alignment.hasPaired) {
        std::vector<std::string> split = chaiSplitMerged(alignment.paired, lengths, ids, true);
        for (size_t c = 0, at = 0; c < chains.size(); ++c)
          pairedOwn.push_back(o.msaCoversNucleic || chains[c].kind == "protein" ? split[at++] : "");
      }
      bool serverRoute = false;
      for (size_t c = 0; c < pairedOwn.size(); ++c)
        if (c < chains.size() && chains[c].kind == "protein" && chaiFasta(pairedOwn[c]).size() > 1) serverRoute = true;
      std::vector<std::vector<ChaiTableRow>> tables(chains.size());
      for (size_t c = 0; c < chains.size() && c < own.size(); ++c) {
        if (chains[c].kind != "protein") continue;
        if (own[c].empty() && (c >= pairedOwn.size() || chaiFasta(pairedOwn[c]).size() < 2)) continue;   // (no rows of either kind)
        if (!serverRoute) { tables[c] = chaiA3mTable(own[c]); continue; }
        const std::string p = c < pairedOwn.size() && !pairedOwn[c].empty() ? pairedOwn[c] : ">query\n" + chains[c].sequence + "\n";
        tables[c] = chaiServerTable(p, own[c]);
      }
      applied = applyChaiMsa(batch, chains, tables, o.msaCoversNucleic);
    }
    if (!applied) {
      std::fill(batch.msaMask.begin(), batch.msaMask.end(), 0.0f);
      std::fill(batch.profile.begin(), batch.profile.end(), 0.0f);
      std::fill(batch.deletionMean.begin(), batch.deletionMean.end(), 0.0f);
    }
  }
  // the job's pocket and contact constraints, built on the finished batch as the family's own featuriser builds them
  // (constraints.h; shared/af3/featurise/batch.js applyConstraints), or refused by a family trained on neither
  if (haveJob && !request.constraints.empty()) {
    const std::string family = D.constraintFamily;
    checkConstraints(request.constraints, family, familyName);
    ConstraintTokens t = constraintTokens(batch.tokens, batch.dense, batch.asymId, batch.residueIndex, batch.refMask,
                                          batch.refAtomNameChars, batch.chains, batch.chainKinds);
    if (family == "boltz2") {
      std::vector<int> classes;
      boltz2ConstraintFeatures(t, request.constraints, classes, batch.contactThreshold);
      batch.contactConditioning.assign(classes.begin(), classes.end());
    } else {
      chai1ConstraintFeatures(t, request.constraints, batch.tokenDistanceRestraint, batch.tokenPairPocketRestraint);
    }
  }
  // OpenDDE's make_dummy_feature copies the final restype into both the
  // query and profile, including ligands. Real alignments use the MSA pool.
  if (familyBase(familyName) == "opendde" && !alignment.present && args.option("template-slots").empty()) {
    for (int t = 0; t < batch.tokens; ++t) {
      batch.msa[t] = batch.aatype[t];
      auto row = batch.profile.begin() + (size_t)t * RESTYPES;
      std::fill_n(row, RESTYPES, 0.f);
      row[batch.aatype[t]] = 1.f;
    }
  }
  if (D.unknownMasked) clearUnknownMsa(batch, unknownMaskedTokens(batch));   // (after every family's own MSA rows)
  // Protenix, Mol-1, and both OpenDDE releases remap DNA unknown (class 30) to
  // MSA alphabet slot 31, leaving the 31-class profile and RNA unknowns at 30
  // (protenixDnClass: af3-any-model's PROTENIX_DN_CLASS, evoformer.protenix_msa_rows).
  // Run after OpenDDE's single-sequence fill and unknownMasked query rewrite.
  if (!D.msaFree && D.protenixDnClass) protenixMsaDnaUnknown(batch);
  // helico (msaFree): trained with no alignment by any route - the port skips the MSA module, and s_inputs' profile and
  // deletion mean are zero whatever the job's alignment held (Helico's model/features.py build_s_inputs, use_msa=False)
  if (D.msaFree) {
    std::fill(batch.profile.begin(), batch.profile.end(), 0.0f);
    std::fill(batch.deletionMean.begin(), batch.deletionMean.end(), 0.0f);
  }
  // helico's contact map (helico_contacts.h), which no other family reads: refused for them rather than dropped
  if (helicoContacts) {
    if (!args.option("contacts").empty() || !args.option("contacts-top").empty())
      throw std::runtime_error("helicoContacts and --contacts/--contacts-top cannot be combined");
    out.said.push_back(helicoContactState(batch, *helicoContacts));
  } else if (D.contactMapModule) {
    // nucleo1's signed contact map (nucleo_cond.h): the job's block, then --contacts=, then --ss= over both
    if (!args.option("contacts-top").empty()) throw std::runtime_error("--contacts-top cuts Helico's contact map; " + familyName + " reads every pair it is given");
    if (!nucleo) nucleo.emplace();
    if (!args.option("contacts").empty()) {
      auto listed = nucleoContactFile(args.option("contacts"), readFile(args.option("contacts")));
      nucleo->contacts.insert(nucleo->contacts.end(), listed.begin(), listed.end());
    }
    if (!dbnStrip(args.option("ss")).empty()) {
      if (!dotBracketAbsent(nucleo->secondaryStructure)) throw std::runtime_error("--ss and the job's nucleo.secondaryStructure both name the secondary structure");
      nucleo->secondaryStructure.kind = Json::String; nucleo->secondaryStructure.s = args.option("ss");
    }
    const std::string held = nucleoContactMap(batch, *nucleo, &out.chainIds);
    if (!held.empty()) out.said.push_back(held);
  } else if (!args.option("ss").empty()) {
    throw std::runtime_error("--ss is Nucleo's secondary structure (--model=nucleo1); " + familyName + " reads none");
  } else if (!args.option("contacts").empty()) {
    if (dialectRow(familyName).name != "helico")
      throw std::runtime_error("--contacts is Helico's contact map (--model=helico) or Nucleo's (--model=nucleo1); " + familyName + " reads none");
    if (args.option("contacts") == "mfold") {      // (predicted here, by cf-mfold: helico_contacts.h predictedContacts)
      std::string from;
      const std::string text = predictedContacts(batch, args.option("mfold"), args.option("mfold-weights"),
                                                 args.option("mfold-ensemble"), (uint64_t)jsParseFloat(args.option("seed", "20260831")), from);
      out.said.push_back(from);
      if (!args.option("mfold-out").empty()) {      // (--mfold-out=<file>: the predicted map kept, for a page to draw)
        std::ofstream keep(args.option("mfold-out"), std::ios::binary);
        if (!(keep << text)) throw std::runtime_error("--mfold-out=" + args.option("mfold-out") + ": cannot write it");
      }
      out.said.push_back(helicoContactState(batch, "cf-mfold", text, args.option("contacts-top")));
    } else {
      out.said.push_back(helicoContactState(batch, args.option("contacts"), readFile(args.option("contacts")), args.option("contacts-top")));
    }
  } else if (!args.option("contacts-top").empty()) {
    throw std::runtime_error("--contacts-top cuts a --contacts file, and there is none");
  }
  // the trunk's rows a pass, drawn afresh each (msa_draw.h): AF3's num_msa 1024, or the family's own (dialect msaDepth:
  // OpenDDE's msa_depth 1280, config/data.py)
  const std::string stated = dialectRow(familyName).value("msaDepth");
  const std::string depth = stated == "null" ? "1024" : stated;
  batch.numMsa = jsParseFloat(args.option("max-msa", depth));
  const auto sequencePositions = batch.residueIndex;
  batch.residueIndex = numberedResidues(batch, numbering.model);
  addBatch(E, batch, !D.chaiTokenEmbedding);
  if (affinity) {   // the affinity head's own inputs (boltz_affinity.h), and the pass's method: "other"
    std::vector<int> binder(batch.tokens, 0);
    for (int t = 0; t < batch.tokens; ++t) binder[t] = batch.outputAsymId[t] == affinityAsym ? 1 : 0;
    E.i("batch.affinityBinder", binder);
    E.t("batch.affinityProfile", affinityProfile(batch));
    E.m("batch.method", 4);
  }
  E.i("batch.outputAsymId", batch.outputAsymId);
  if (D.chaiTokenEmbedding) addEsm2Inputs(E, batch, o);
  E.i("batch.contactClasses", af3ContactClasses(batch));
  if (D.structuralTokens) addStructural(E, batch);
  out.tokens = batch.tokens;
  batch.residueIndex = sequencePositions;

  // the template slots (templates.h, each part by the page's buildTemplate), rf3's stereocentres, then the embedder's
  // passes - in the exporter's order
  std::vector<std::string> chains = splitOn(sequence, ':');
  // helico: its template embedder never reads a template - it always builds Protenix's four dummy slots (Helico's
  // model/template.py) - so one handed in would be taken by weights that never saw one: refused, never folded
  if (dialectRow(familyName).name == "helico") {
    bool any = !args.option("template").empty() || args.has("search-templates") || !args.option("template-search-chains").empty();
    for (auto& list : jobTemplates) any = any || !list.empty();
    if (any) throw std::runtime_error("helico takes no template (its weights only ever saw empty slots); give it --contacts=");
  }
  // noTemplateEmbedder / rnaTemplateEmbedder (nucleo1): no AF3 protein template stack; RnaTemplateEmbedder reads RNA
  // C1' templates (--template= or nucleo.templates), while searched and protein templates were already refused above
  if (D.noTemplateEmbedder) {
    E.m("template.passes", 0);
  } else if (D.rnaTemplateEmbedder) {
    nucleoTemplates(E, out.said, batch, rnaTemplates, &out.chainIds);
    E.m("template.passes", 0);
  } else addTemplates(out, args, batch, D, chains, jobTemplates, haveJob ? &request : nullptr, found);
  // (the job's declared bonds as LINK records, as export-model.mjs passes them to toPdb)
  batch.asymId = batch.outputAsymId;
  applyOutputResidueNumbering(batch, request, numbering.output);
  try { out.pdb = pdbTemplateText(batch, haveJob ? &request.bonds : nullptr, &out.chainIds); }
  catch (const std::exception& e) { out.said.push_back(std::string("no PDB template (") + e.what() + "); the native writer will name residues itself"); }
  for (auto& sp : batch.ligandSpans) out.components += std::to_string(sp.from) + " " + std::to_string(sp.count) + " " + sp.code + "\n";
  for (auto& sp : batch.modifiedSpans) out.components += std::to_string(sp.from) + " " + std::to_string(sp.count) + " " + sp.code + "\n";
  return out;
}

}  // namespace lf
