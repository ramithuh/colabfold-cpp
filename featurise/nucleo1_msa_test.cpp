// c++ -std=c++17 featurise/nucleo1_msa_test.cpp -o /tmp/nucleo1_msa_test && /tmp/nucleo1_msa_test
// Unit tests for Nucleo MSA fixes: F5 (jobFromJson msaBaseDir), F7a/F7b (pxSpeciesId + paired dedup + species
// intersection), F8 (Stockholm '.' in parseA3m / trimTrailingInsertions), F10 (a3mQueryMatches + pxPairedFits).
#include "af3_weights.h"
#include "job.h"
#include "msa.h"
#include "protenix_pool.h"
#include <cassert>
#include <filesystem>
#include <fstream>
#include <iostream>

using namespace lf;

int main() {
  // F8: '.' accepted as Stockholm/Infernal insertion gap marker in parseA3m and trimmed at chain boundaries.
  {
    const std::string rna = "GGCGUACU";
    const A3m a = parseA3m(">q\n" + rna + "\n>dot\nGGCG.UACU\n>ins\nGGCGaUACU\n", true);
    assert(a.depth == 3 && a.length == 8);
    assert(a.sequences[1] == rna && a.deletions[1][4] == 0);
    assert(a.sequences[2] == rna && a.deletions[2][4] == 1);
    std::string trailing = "GGCGa..";
    trimTrailingInsertions(trailing);
    assert(trailing == "GGCG");
  }

  // F10: a3mQueryMatches and pxPairedFits distinguish misfit first row from malformed/ragged rows.
  {
    const std::string p = "MKKVLLVAGSTGIGKAAAKL";
    const std::string other = "ACDEFGHIKLMNPQRSTVWY";
    assert(a3mQueryMatches(">q\n" + p + "\n>h1\nAKKVLLVAGSTGIGKAAAKL\n", p, false));
    assert(!a3mQueryMatches(">q\n" + other + "\n>h1\nACDEFGHIKLMNPQRSTVWA\n", p, false));
    assert(pxPairedFits(p, ">q\n" + p + "\n>h1\nAKKVLLVAGSTGIGKAAAKL\n"));
    assert(!pxPairedFits(p, ">q\n" + other + "\n>h1\nACDEFGHIKLMNPQRSTVWA\n"));
    assert(!pxPairedFits(p, ">q\n" + p + "\n>bad\nMKKVLLVAGSTGIGKAAAK\n"));
  }

  // F7a/F7b: pxSpeciesId matches upstream _UNIPROT_REGEX and _UNIREF_REGEX exactly.
  {
    assert(pxSpeciesId("sp|P12345|A_HUMAN") == "HUMAN");
    assert(pxSpeciesId("tr|A0A024RBG1_1|NUD4B_HUMAN desc") == "HUMAN");
    assert(pxSpeciesId("sp|P12345|A_9BACT/1-20") == "9BACT");
    assert(pxSpeciesId("UniRef100_A0A123456_ECOLI/1-50") == "ECOLI");
    assert(pxSpeciesId("sp|P1|A_HUMAN").empty());   // 2-char accession fails [A-Z0-9]{6,10}
    assert(pxSpeciesId("query").empty());
  }

  // F5: jobFromJson resolves alphafold3 *Path strictly relative to msaBaseDir (or absolute),
  // refusing empty baseDir, CWD-only files, parent-dir-only files, alphafoldserver MSA fields, and RNA pairedMsa*.
  {
    namespace fs = std::filesystem;
    const fs::path tmp = fs::temp_directory_path() / "nucleo1_msa_test_f5";
    fs::remove_all(tmp);
    fs::create_directories(tmp / "job_dir" / "nested");
    fs::create_directories(tmp / "cwd_dir");
    const std::string rna = "GGCGUACUGCCGUGGAAACACGGCAGUACGCC";
    const std::string msa = ">q\n" + rna + "\n>h1\nAGCGUACUGCCGUGGAAACACGGCAGUACGCU\n";
    { std::ofstream f(tmp / "job_dir" / "rna.a3m"); f << msa; }
    { std::ofstream f(tmp / "job_dir" / "nested" / "rna.a3m"); f << msa; }
    { std::ofstream f(tmp / "parent_only.a3m"); f << msa; }
    { std::ofstream f(tmp / "cwd_dir" / "cwd_only.a3m"); f << msa; }

    auto af3RnaJob = [&](const std::string& field, const std::string& val) {
      return R"({"name":"t","dialect":"alphafold3","version":1,"sequences":[{"rna":{"id":"A","sequence":")" + rna +
             R"(",")" + field + R"(":")" + val + R"("}}]})";
    };
    auto expectRefused = [](auto fn) {
      bool refused = false;
      try { fn(); } catch (const Refusal&) { refused = true; }
      assert(refused);
    };

    const std::string jobDir = (tmp / "job_dir").string();
    // Empty msaBaseDir is refused both via jobFromJson and direct resolveJobPath.
    expectRefused([&] { (void)jobFromJson(af3RnaJob("unpairedMsaPath", "rna.a3m")); });
    expectRefused([&] { (void)resolveJobPath("rna.a3m", "", "test", "unpairedMsaPath"); });

    // Job-relative ("rna.a3m", "./rna.a3m", "nested/rna.a3m") and absolute paths succeed.
    for (const std::string& rel : {std::string("rna.a3m"), std::string("./rna.a3m"), std::string("nested/rna.a3m"),
                                   (tmp / "job_dir" / "rna.a3m").string()}) {
      const Job j = jobFromJson(af3RnaJob("unpairedMsaPath", rel), nullptr, 4, jobDir);
      assert(j.hasAlignments && j.unpaired.size() == 1 && j.unpaired[0].present && j.unpaired[0].text == msa);
    }

    // Parent-directory-only file is refused (no ancestor walk).
    expectRefused([&] { (void)jobFromJson(af3RnaJob("unpairedMsaPath", "parent_only.a3m"), nullptr, 4, jobDir); });

    // CWD-only file (when cwd != baseDir) is refused (no CWD fallback).
    const fs::path origCwd = fs::current_path();
    fs::current_path(tmp / "cwd_dir");
    expectRefused([&] { (void)jobFromJson(af3RnaJob("unpairedMsaPath", "cwd_only.a3m"), nullptr, 4, jobDir); });
    fs::current_path(origCwd);

    // alphafoldserver schema refuses all MSA fields on proteinChain and rnaSequence.
    for (const char* field : {"unpairedMsa", "unpairedMsaPath", "pairedMsa", "pairedMsaPath"}) {
      const std::string srvRna = R"([{"name":"t","sequences":[{"rnaSequence":{"sequence":")" + rna +
                                 R"(","count":1,")" + field + R"(":"rna.a3m"}}]}])";
      const std::string srvProt = R"([{"name":"t","sequences":[{"proteinChain":{"sequence":"MKKVLLVAGSTGIGKAAAKL","count":1,")" +
                                  std::string(field) + R"(":"rna.a3m"}}]}])";
      expectRefused([&] { (void)jobFromJson(srvRna, nullptr, 4, jobDir); });
      expectRefused([&] { (void)jobFromJson(srvProt, nullptr, 4, jobDir); });
    }

    // alphafold3 RNA refuses pairedMsa and pairedMsaPath.
    expectRefused([&] { (void)jobFromJson(af3RnaJob("pairedMsa", msa), nullptr, 4, jobDir); });
    expectRefused([&] { (void)jobFromJson(af3RnaJob("pairedMsaPath", "rna.a3m"), nullptr, 4, jobDir); });

    fs::remove_all(tmp);
  }

  // Query-only / empty-MSA and ligand-only (C == 0) guards in applyProtenixMsa.
  {
    // C == 0 (ligand-only) must return false without indexing pairedRows[0].
    Batch empty;
    assert(!applyProtenixMsa(empty, {}, true));
    assert(!applyProtenixMsa(empty, {}, false));

    // Single RNA with no MSA: nucleo -> true (2 identical query rows); protenix -> false (untouched).
    FeaturiseOptions o;
    o.chainKinds = {"rna"};
    o.duplicateQueryRow = false;
    o.queryOnce = true;
    o.nativeNonproteinMsa = true;
    Batch bNuc = featuriseProtein("GGCGUACU", o);
    assert(bNuc.sequences == 1);
    const std::vector<float> origProfile = bNuc.profile;
    assert(applyProtenixMsa(bNuc, {{"GGCGUACU", "rna", "", ""}}, true));
    assert(bNuc.sequences == 2 && bNuc.pairedRows == 1);
    assert(bNuc.msaMask.size() == (size_t)2 * bNuc.tokens);
    for (int t = 0; t < bNuc.tokens; ++t) {
      assert(bNuc.msa[t] == bNuc.msa[bNuc.tokens + t]);
      assert(bNuc.msaMask[t] == 1 && bNuc.msaMask[bNuc.tokens + t] == 1);
      assert(bNuc.deletionMean[t] == 0.0f);
    }
    assert(bNuc.profile == origProfile);

    Batch bPx = featuriseProtein("GGCGUACU", o);
    assert(!applyProtenixMsa(bPx, {{"GGCGUACU", "rna", "", ""}}, false));
    assert(bPx.sequences == 1);

    // 2 distinct protein chains with no MSA: nucleo needPairing deduplicates unpaired query -> 1 row.
    FeaturiseOptions op;
    op.chainKinds = {"protein", "protein"};
    op.duplicateQueryRow = false;
    op.queryOnce = true;
    Batch bHet = featuriseProtein("MKKVLLVA:ACDEFGHI", op);
    const std::vector<float> hetProfile = bHet.profile;
    assert(applyProtenixMsa(bHet, {{"MKKVLLVA", "protein", "", ""}, {"ACDEFGHI", "protein", "", ""}}, true));
    assert(bHet.sequences == 1 && bHet.pairedRows == 1);
    assert(bHet.profile == hetProfile);
    for (int t = 0; t < bHet.tokens; ++t) assert(bHet.deletionMean[t] == 0.0f && bHet.msaMask[t] == 1);
  }

  // Dialect invariants: targetDnClass=false (447-wide weights, emitted as 0), protenixDnClass=true (inherited,
  // featuriser-only), entityKey=4 (distinct from helico's 3), dedupeSelfMsa=0, dropTerminalAtoms=0, mseResidue=0.
  {
    const FamilyFlags& nuc = familyFor("nucleo1");
    const FamilyFlags& hel = familyFor("helico");
    assert(!nuc.targetDnClass && nuc.protenixDnClass);
    assert(!hel.targetDnClass && !hel.protenixDnClass);
    assert(nuc.entityKey == 4 && hel.entityKey == 3);
    assert(nuc.dedupeSelfMsa == 0 && nuc.dropTerminalAtoms == 0 && nuc.mseResidue == 0);
    assert(!nuc.ligandResidueRestype && !nuc.templateBoltzOffsets);
    assert(!nuc.noTemplateEmbedder && nuc.rnaTemplateEmbedder && nuc.contactMapModule && nuc.constraintFamily == "nucleo");
    bool sawTargetDnZero = false, sawProtenixDn = false, sawRnaTpl = false, sawContactMap = false;
    for (const auto& [k, v] : dialectWalk(dialectRow("nucleo1"))) {
      if (k == "targetDnClass") { assert(v == "0"); sawTargetDnZero = true; }
      if (k == "protenixDnClass") sawProtenixDn = true;
      if (k == "rnaTemplateEmbedder") { assert(v == "1"); sawRnaTpl = true; }
      if (k == "contactMapModule") { assert(v == "1"); sawContactMap = true; }
    }
    assert(sawTargetDnZero && !sawProtenixDn && sawRnaTpl && sawContactMap);
  }

  std::cout << "nucleo1_msa_test: PASS\n";
  return 0;
}
