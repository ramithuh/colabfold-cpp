// Protenix-2's MSA as genuine Protenix builds it (protenix/data/msa/msa_featurizer.py FeatureAssemblyLine, its inference
// config msa_pair_as_unpair True) - but paired as ColabFold's MMseqs2 pairing aligned the rows, not re-paired by species
// (MSAPairingEngine reads a UniProt entry name or a ColabFold UniRef100 header's taxon; every model here takes
// ColabFold's pairs as given, 2026-12-05).
//
//   each protein chain: its unpaired MSA is its paired rows then its unpaired ones, deduplicated ignoring insertions
//     (msa_pair_as_unpair); a chain of 4 residues or fewer reads none. The profile (32 classes, gap its own) and the
//     deletion mean are over that block
//   more than one unique protein sequence: the paired MSAs row for row, the query first (row-aligned across the protein
//     chains, refused otherwise), 8,192 at most - then each chain's unpaired rows equal to one of its paired rows
//     dropped, and paired rows all gap over the chains dropped
//   crop: paired to 8,192, unpaired to 16,384 less the paired; stacked side by side, row k beside row k; the paired rows
//     first. A non-protein chain's rows that are all gap in its columns read its query
// Build the alignment and profile in the shared alphabet (gap 21, RNA 22-25, both nucleic unknowns 30).
// Export restores the distinct DNA unknown in the MSA after computing the 31-class profile.
//
// Nucleo's (`nucleo`: nucleo/data/msa/msa_featurizer.py, Protenix's with two changes) reads an alignment when an RNA
// chain alone has one, and has no msa_pair_as_unpair: a protein chain's paired rows go AFTER its unpaired ones, and only
// where no pairing applies (merge_single_protein_paired_msa; its paired_msa_misfit, a paired block that does not fit the
// query, is refused before this: msa.h).
#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <map>
#include <regex>
#include <set>
#include <string>
#include <vector>

#include "featurise.h"

namespace lf {

struct PxMsa { std::vector<std::string> seqs, descs; };

// protenix/data/tools/common.py parse_fasta: lines stripped, blank and '#' lines skipped
inline PxMsa pxParse(const std::string& text) {
  PxMsa m;
  size_t at = 0;
  while (at <= text.size()) {
    size_t end = text.find('\n', at);
    if (end == std::string::npos) end = text.size();
    std::string line = text.substr(at, end - at);
    size_t a = line.find_first_not_of(" \t\r\f\v"), z = line.find_last_not_of(" \t\r\f\v");
    line = a == std::string::npos ? "" : line.substr(a, z - a + 1);
    at = end + 1;
    if (line.empty() || line[0] == '#') continue;
    if (line[0] == '>') { m.descs.push_back(line.substr(1)); m.seqs.push_back(""); }
    else if (!m.seqs.empty()) m.seqs.back() += line;
  }
  return m;
}
// RawMsa._deduplicate_sequences: a sequence repeating an earlier one, lower-case letters aside, goes
inline PxMsa pxDedup(const PxMsa& m) {
  PxMsa out; std::set<std::string> seen;
  for (size_t i = 0; i < m.seqs.size(); ++i) {
    std::string key;
    for (char c : m.seqs[i]) if (!(c >= 'a' && c <= 'z')) key += c;
    if (seen.insert(key).second) { out.seqs.push_back(m.seqs[i]); out.descs.push_back(m.descs[i]); }
  }
  return out;
}
// Protenix's codes (STD_RESIDUES_WITH_GAP: 20 amino acids, UNK 20, RNA A G C U N 21-25, DNA 26-30, gap 31); a nucleic
// chain's other capitals are its N (protenix/data/constants.py:350-369 MSA_RNA_SEQ_TO_ID, MSA_DNA_SEQ_TO_ID: A-Z first)
inline int pxCode(char c, const std::string& kind) {
  if (c == '-') return 31;
  if (kind == "rna") { switch (c) { case 'A': return 21; case 'G': return 22; case 'C': return 23; case 'U': return 24; } return c >= 'A' && c <= 'Z' ? 25 : -1; }
  if (kind == "dna") { switch (c) { case 'A': return 26; case 'G': return 27; case 'C': return 28; case 'T': return 29; } return c >= 'A' && c <= 'Z' ? 30 : -1; }
  static const std::string AA = "ARNDCQEGHILKMFPSTWYV";
  switch (c) { case 'B': return 3; case 'Z': return 6; case 'U': return 4; case 'J': case 'O': case 'X': return 20; }
  size_t k = AA.find(c);
  return k == std::string::npos ? -1 : (int)k;
}
inline int pxToAf3(int c) {           // Protenix's class -> AlphaFold 3's (both nucleic unknowns read N, 30)
  static const int map[32] = {0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20, 22,23,24,25,30, 26,27,28,29,30, 21};
  return c >= 0 && c < 32 ? map[c] : 21;
}
struct PxFeat { int rows = 0, cols = 0; std::vector<int> msa, del; };
// RawMsa.featurize (MSACore.sequences_to_array): the columns the query's mapped characters make; anything unmapped an
// insertion, counted before the next column
inline PxFeat pxFeaturize(const PxMsa& m, const std::string& kind) {
  PxFeat f;
  f.rows = (int)m.seqs.size();
  for (char c : m.seqs[0]) if (pxCode(c, kind) >= 0) ++f.cols;
  f.msa.assign((size_t)f.rows * f.cols, 0); f.del.assign((size_t)f.rows * f.cols, 0);
  for (int r = 0; r < f.rows; ++r) {
    int col = 0, ins = 0;
    for (char c : m.seqs[r]) {
      const int v = c >= 0 ? pxCode(c, kind) : -1;
      if (v < 0) { ++ins; continue; }
      if (col < f.cols) { f.msa[(size_t)r * f.cols + col] = v; f.del[(size_t)r * f.cols + col] = ins; }
      ++col; ins = 0;
    }
  }
  return f;
}

struct PxChain { std::string sequence, kind, paired, unpaired; };

// replaces the batch's MSA with Protenix's (`nucleo`: Nucleo's); `chains` one per fold chain (polymer chains in order).
// False, the batch untouched, when no protein chain (nucleo: nor RNA chain) has an alignment
inline bool applyProtenixMsa(Batch& b, const std::vector<PxChain>& chains, bool nucleo = false) {
  const int T = b.tokens, C = (int)chains.size();
  bool any = false;
  for (auto& c : chains)
    if ((c.kind == "protein" || (nucleo && c.kind == "rna")) && (pxParse(c.unpaired).seqs.size() > 1 || pxParse(c.paired).seqs.size() > 1)) any = true;
  if (!any) return false;
  std::set<std::string> uniqueProteins;
  for (auto& c : chains) if (c.kind == "protein") uniqueProteins.insert(c.sequence);
  const bool needPairing = uniqueProteins.size() > 1;
  const int MAX = 16384, MAXP = MAX / 2;
  // 1. each chain's unpaired (paired rows in it) and paired MSAs, featurised; the profile and deletion mean
  std::vector<PxFeat> up(C), pp(C);
  std::vector<std::vector<double>> prof(C); std::vector<std::vector<double>> delMean(C);
  for (int c = 0; c < C; ++c) {
    const auto& ch = chains[c];
    const bool polymer = ch.kind == "protein" || ch.kind == "rna" || ch.kind == "dna";
    const bool skip = !polymer || (int)ch.sequence.size() <= 4;
    std::string u = ch.unpaired, p = ch.paired;
    if (!nucleo && ch.kind == "protein" && !p.empty()) {         // msa_pair_as_unpair
      PxMsa joined = pxDedup(pxParse(p + (p.back() == '\n' ? "" : "\n") + u));
      u.clear();
      for (size_t i = 0; i < joined.seqs.size(); ++i) u += ">" + joined.descs[i] + "\n" + joined.seqs[i] + "\n";
    } else if (nucleo && !needPairing && !skip && ch.kind == "protein" && !p.empty()) {
      PxMsa joined = pxDedup(pxParse(u + (u.empty() || u.back() == '\n' ? "" : "\n") + p));   // merge_single_protein_paired_msa
      u.clear();
      for (size_t i = 0; i < joined.seqs.size(); ++i) u += ">" + joined.descs[i] + "\n" + joined.seqs[i] + "\n";
    }
    auto withQuery = [&](PxMsa m) { if (m.seqs.empty()) { m.seqs = {ch.sequence}; m.descs = {"Original query"}; } return m; };
    const std::string kind = polymer ? ch.kind : "protein";
    PxMsa um = withQuery(pxDedup(pxParse(!skip && (ch.kind == "protein" || ch.kind == "rna") ? u : "")));
    PxMsa pm = withQuery(pxParse(!skip && needPairing && ch.kind == "protein" ? p : ""));
    up[c] = pxFeaturize(um, kind); pp[c] = pxFeaturize(pm, kind);
    const int L = up[c].cols;
    prof[c].assign((size_t)L * 32, 0); delMean[c].assign(L, 0);
    for (int r = 0; r < up[c].rows; ++r)
      for (int k = 0; k < L; ++k) { prof[c][(size_t)k * 32 + up[c].msa[(size_t)r * L + k]] += 1; delMean[c][k] += up[c].del[(size_t)r * L + k]; }
    for (auto& v : prof[c]) v /= up[c].rows;
    for (auto& v : delMean[c]) v /= up[c].rows;
  }
  // 2. the paired rows as ColabFold's MMseqs2 pairing aligned them - row k of every chain one organism - not re-paired
  // by the species in their headers; then the unpaired rows a paired row repeats dropped
  std::vector<std::vector<int>> pairedRows(C);        // rows of pp[c] the paired block takes (-1: padding)
  for (int c = 0; c < C; ++c) for (int r = 0; r < pp[c].rows; ++r) pairedRows[c].push_back(r);
  if (needPairing) {
    int depth = 0;
    for (int c = 0; c < C; ++c) if (chains[c].kind == "protein" && pp[c].rows > 1) {
      if (depth && pp[c].rows != depth)
        throw std::runtime_error("the protein chains' paired MSAs are " + std::to_string(depth) + " and " +
                                 std::to_string(pp[c].rows) + " rows deep: a paired block is row-aligned across the "
                                 "chains (ColabFold's MMseqs2 pairing), each row one organism");
      depth = pp[c].rows;
    }
    const int rows = std::min(std::max(depth, 1), MAXP);
    for (int c = 0; c < C; ++c) {
      pairedRows[c].assign(rows, -1);
      for (int r = 0; r < rows; ++r) if (r < pp[c].rows) pairedRows[c][r] = r;
    }
  }
  auto pairedCell = [&](int c, int i, int k, bool del) {    // row i of chain c's paired block, column k
    const int r = pairedRows[c][i];
    if (r < 0) return del ? 0 : 31;
    return del ? pp[c].del[(size_t)r * pp[c].cols + k] : pp[c].msa[(size_t)r * pp[c].cols + k];
  };
  std::vector<std::vector<int>> unpairedKeep(C);
  for (int c = 0; c < C; ++c) {
    const int L = up[c].cols;
    std::set<std::vector<int>> seen;
    if (needPairing)
      for (size_t i = 0; i < pairedRows[c].size(); ++i) {
        std::vector<int> row(L); for (int k = 0; k < L; ++k) row[k] = pairedCell(c, (int)i, k, false); seen.insert(row);
      }
    for (int r = 0; r < up[c].rows; ++r) {
      std::vector<int> row(up[c].msa.begin() + (size_t)r * L, up[c].msa.begin() + (size_t)(r + 1) * L);
      if (!needPairing || !seen.count(row)) unpairedKeep[c].push_back(r);
    }
  }
  // 3. paired rows all gap over the chains go
  std::vector<int> keepPaired;
  for (size_t i = 0; i < pairedRows[0].size(); ++i) {
    bool gaps = true;
    for (int c = 0; c < C && gaps; ++c) for (int k = 0; k < pp[c].cols && gaps; ++k) gaps = pairedCell(c, (int)i, k, false) == 31;
    if (!gaps) keepPaired.push_back((int)i);
  }
  // 4. the crop and the stack
  int maxP = 0, maxU = 0;
  std::vector<int> us(C);
  const int ps = std::min((int)keepPaired.size(), MAXP);
  for (int c = 0; c < C; ++c) { us[c] = std::max(0, std::min((int)unpairedKeep[c].size(), MAX - ps)); maxU = std::max(maxU, us[c]); }
  maxP = ps;
  const int R = maxP + maxU;
  // each token's chain and column (the batch's polymer chains in order: asym c + 1)
  std::vector<int> chainOf(T, -1), colOf(T, -1);
  for (int t = 0; t < T; ++t) if (b.seqMask[t] > 0 && b.asymId[t] >= 1 && b.asymId[t] <= C && t < (int)b.residueOfToken.size()
                                   && b.residueOfToken[t] >= 0) { chainOf[t] = b.asymId[t] - 1; colOf[t] = b.residueIndex[t] - 1; }
  std::vector<int8_t> query(b.msa.begin(), b.msa.begin() + T);
  std::vector<int8_t> msa((size_t)R * T, MSA_GAP); std::vector<uint8_t> del((size_t)R * T, 0);
  auto readsMsa = [&](int c) { return chains[c].kind == "protein" || chains[c].kind == "rna"; };
  for (int t = 0; t < T; ++t) {
    const int c = chainOf[t], k = colOf[t];
    msa[t] = query[t];
    if (!(c >= 0 && k >= 0 && k < up[c].cols && readsMsa(c))) continue;
    for (int r = 0; r < R; ++r) {
      const size_t at = (size_t)r * T + t;
      int code = 31, d = 0;
      if (r < maxP) { code = pairedCell(c, keepPaired[r], k, false); d = pairedCell(c, keepPaired[r], k, true); }
      else if (r - maxP < us[c]) {
        const int row = unpairedKeep[c][r - maxP];
        code = up[c].msa[(size_t)row * up[c].cols + k]; d = up[c].del[(size_t)row * up[c].cols + k];
      }
      msa[at] = r == 0 ? query[t] : (int8_t)pxToAf3(code); del[at] = (uint8_t)std::min(d, 127);
    }
  }
  // Protenix's patch: a non-protein chain's rows that are all gap in its columns read its query (a ligand's and a DNA
  // chain's every row; an RNA chain's past its alignment)
  std::map<int, std::vector<int>> tokensOfChain;
  for (int t = 0; t < T; ++t) if (b.seqMask[t] > 0) tokensOfChain[b.asymId[t]].push_back(t);
  for (auto& [asym, toks] : tokensOfChain) {
    const int c = asym - 1;
    if (c >= 0 && c < C && chains[c].kind == "protein") continue;
    for (int r = 1; r < R; ++r) {
      bool gaps = true;
      for (int t : toks) if (msa[(size_t)r * T + t] != MSA_GAP) { gaps = false; break; }
      if (gaps) for (int t : toks) msa[(size_t)r * T + t] = query[t];
    }
  }
  b.sequences = R; b.msa = std::move(msa); b.deletionMatrix = std::move(del);
  b.msaMask.assign((size_t)R * T, 1);
  for (int t = 0; t < T; ++t) if (!(b.seqMask[t] > 0)) for (int r = 0; r < R; ++r) b.msaMask[(size_t)r * T + t] = 0;
  b.pairedRows = maxP;
  for (int t = 0; t < T; ++t) {
    const int c = chainOf[t], k = colOf[t];
    if (c < 0 || k < 0 || k >= up[c].cols || !(chains[c].kind == "protein" || chains[c].kind == "rna")) continue;
    std::vector<double> acc(RESTYPES, 0.0);
    for (int j = 0; j < 32; ++j) acc[pxToAf3(j)] += prof[c][(size_t)k * 32 + j];
    for (int j = 0; j < RESTYPES; ++j) b.profile[(size_t)t * RESTYPES + j] = (float)acc[j];
    b.deletionMean[t] = (float)delMean[c][k];
  }
  return true;
}

// Protenix projections read the DNA unknown from the otherwise unused
// MSA alphabet slot 31. Class 30 is the RNA unknown.
inline void protenixMsaDnaUnknown(Batch& b) {
  for (int t = 0; t < b.tokens; ++t) if (b.isDna[t] && b.residueOfToken[t] >= 0)   // (a DNA column: not a free DN ligand, OpenDDE 1.1.0)
    for (int r = 0; r < b.sequences; ++r) {
      auto& code = b.msa[(size_t)r * b.tokens + t];
      if (code == 30) code = 31;
    }
}

}  // namespace lf
