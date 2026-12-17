// One port, one command: a job in, a structure out, nothing else to run.
//
//   cf-af3 --job=kras.json --out=kras.pdb [--model=boltz2] [--samples=5 ...]
//   cf-af2 --sequence=<A>:<B> --model=model_1_multimer_v3 --search --out=1brs.pdb
//   cf-ef2 --job=calmodulin.json --out=cam.pdb [--model=ef2-fast-300m]
//
// Each port's main hands a command whose first argument is a flag here (its old first argument, a featurised
// input directory, is still taken as it was - the resident server and the tests use it). This:
//   1. fetches the model's published weights if they are not on disk (fetch.h: the page's own bytes) - into
//      --weights-dir=<dir> when given, else ~/.cache/localfold,
//   2. featurises the input IN THIS PROCESS on a thread - the page's featuriser, byte for byte (the same code as
//      cpp/featurise/<port>-featurise, which tools/check-native-featuriser.py holds to the JavaScript) - into a
//      temporary directory, while the port starts CUDA and puts the weights on the device (--wait-input),
//   3. folds, with the port's own flags, and keeps a searched alignment beside the structure (<out>.a3m).
//
// Input flags (--job, --sequence, --a3m, --search, --template, ...) go to the featuriser and the rest to the fold;
// a flag both read (af2's --recycles) goes to both. A refusal is the page's own sentence, as `Error: <sentence>`.
#pragma once
#include <sys/stat.h>
#include <unistd.h>

#include <atomic>
#include <climits>
#include <sstream>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <set>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include "af2_export.h"
#include "esmfold2_export.h"
#include "bioemu2_export.h"
#include "fetch.h"
#include "rank.h"
#include "species_pairing.h"

namespace lf {

// ---------------------------------------------------------------- each featuriser's output, written to a directory
// (shared with cpp/featurise/featurise.cpp, so the standalone fold and the featuriser binary write the same files)

inline void writeText(const std::string& path, const std::string& text) {
  FILE* f = fopen(path.c_str(), "wb");
  if (!f) throw std::runtime_error("cannot write " + path);
  fwrite(text.data(), 1, text.size(), f);
  fclose(f);
}

// --pair-by=species|taxid with one --a3m a chain: AlphaFold-Multimer's pairing (species_pairing.h) builds each chain's
// paired and unpaired rows, written beside the input as pair.<n>.paired.a3m / pair.<n>.unpaired.a3m, and the featuriser
// reads them as --paired-a3m and --a3m - the same path a caller who paired them by hand takes
inline Args withPairing(const Args& args, const std::string& dir) {
  const std::string key = args.option("pair-by");
  if (key.empty()) return args;
  if (!args.option("paired-a3m").empty()) throw std::runtime_error("--pair-by makes the paired rows: give it no --paired-a3m");
  const auto paths = splitNonEmpty(args.option("a3m"), ',');
  if (paths.size() < 2) throw std::runtime_error("--pair-by pairs one alignment a chain: give --a3m=<a.a3m>,<b.a3m>,...");
  std::vector<std::string> texts;
  for (auto& p : paths) texts.push_back(readFile(trimWs(p)));
  const pairing::Paired paired = pairing::pairBySpecies(texts, key);
  fetch::makeDirs(dir);
  std::string a3m, pairedA3m;
  for (size_t c = 0; c < paths.size(); ++c) {
    const std::string stem = dir + "/pair." + std::to_string(c + 1);
    writeText(stem + ".paired.a3m", paired.paired[c]);
    writeText(stem + ".unpaired.a3m", paired.unpaired[c]);
    a3m += (c ? "," : "") + stem + ".unpaired.a3m";
    pairedA3m += (c ? "," : "") + stem + ".paired.a3m";
  }
  std::vector<std::string> list;
  for (auto& f : args.list)
    if (f.compare(0, 6, "--a3m=") != 0 && f.compare(0, 10, "--pair-by=") != 0) list.push_back(f);
  list.push_back("--a3m=" + a3m);
  list.push_back("--paired-a3m=" + pairedA3m);
  printf("paired by %s: %zu rows across %zu chains (AlphaFold-Multimer's pairing)\n", key.c_str(), paired.pairs, paths.size());
  return Args(list);
}

// chain_ids.txt: the job's chain ids in asym order, which the port's writers name its chains by (structure.h
// loadChainNames). Always written - empty for a --sequence input - so a reused directory does not keep a job's ids.
inline void writeChainIds(const std::string& dir, const std::vector<std::string>& ids) {
  std::string text;
  for (auto& id : ids) text += id + "\n";
  writeText(dir + "/chain_ids.txt", text);
}

inline void featuriseAf3Into(const Args& given, const std::string& dir) {
  const Args args = withPairing(given, dir);
  Af3Export out = exportAf3(args);
  for (auto& line : out.said) printf("%s\n", line.c_str());
  fetch::makeDirs(dir);
  if (!out.pdb.empty()) writeText(dir + "/template.pdb", out.pdb);
  writeText(dir + "/components.txt", out.components);   // (always: a served job's directory is reused)
  writeChainIds(dir, out.chainIds);
  // --affinity (boltz2): what featurising this input again needs, for Boltz-2's affinity pass (featuriseAffinityPass) - the
  // working directory first, then this featurisation's own flags, but for its output directory and its templates (Boltz's
  // pass folds without them). Read by whichever process folds the directory: the command, a resident server, a batch
  if (!args.option("affinity").empty() && args.option("affinity-coords").empty()) {
    char cwd[4096];
    if (!getcwd(cwd, sizeof cwd)) throw std::runtime_error("--affinity: cannot read the working directory");
    std::string text = std::string(cwd) + "\n";
    for (auto& f : args.list) {
      if (f.compare(0, 2, "--") != 0) continue;
      const std::string n = f.substr(2, f.find('=') == std::string::npos ? std::string::npos : f.find('=') - 2);
      if (n == "template" || n == "search-templates" || n == "template-search-chains") continue;
      if (f.find('\n') != std::string::npos) throw std::runtime_error("--affinity: a flag holds a line break: " + n);
      text += f + "\n";
    }
    writeText(dir + "/affinity.args", text);
  } else if (args.option("affinity-coords").empty()) {
    std::remove((dir + "/affinity.args").c_str());       // (a served job's directory is reused)
  }
  if (!out.searchA3m.empty()) writeText(dir + "/search.a3m", out.searchA3m);
  if (out.searchBlocks) {
    if (out.searchHasPaired) writeText(dir + "/search.paired.a3m", out.searchPaired);
    writeText(dir + "/search.unpaired.a3m", out.searchUnpaired);
    writeText(dir + "/search.profile.a3m", out.searchProfile);
  }
  out.entries.write(dir);
  printf("%zu entries, %.0f MiB, tokens %d\n", out.entries.list.size(), out.entries.words() * 4 / 1048576.0, out.tokens);
  fflush(stdout);
}

// Boltz-2's affinity pass (boltz_affinity.h): the input folded in `first` featurised again into first/affinity, cropped
// around `binder` from the first fold's best sample (`coords`), with the flags its featurisation recorded (affinity.args),
// the search it saved in place of a new one, and no templates. Returns the directory; with no `coords`, only checks.
inline std::string featuriseAffinityPass(const std::string& first, const std::string& coords, const std::string& binder) {
  const std::string record = first + "/affinity.args";
  if (!fetch::exists(record))
    throw std::runtime_error("--affinity: " + first + " was featurised without --affinity=" + binder + " (af3-featurise takes "
                             "the flag too: it standardises the binder's SMILES and records how to featurise the input again)");
  auto absolute = [](const std::string& p) {
    char buf[PATH_MAX];
    if (!realpath(p.c_str(), buf)) throw std::runtime_error("--affinity: cannot resolve " + p);
    return std::string(buf);
  };
  const std::string firstAbs = absolute(first), dir = firstAbs + "/affinity";
  std::istringstream in(readFile(record));
  std::string cwd; std::getline(in, cwd);
  const bool searched = fetch::exists(firstAbs + "/search.a3m") || fetch::exists(firstAbs + "/search.unpaired.a3m");
  std::vector<std::string> flags = {dir};
  std::string recorded;
  for (std::string f; std::getline(in, f);) {
    if (f.empty()) continue;
    if (!f.compare(0, 11, "--affinity=")) { recorded = f.substr(11); continue; }
    if (f == "--search" && searched) continue;
    flags.push_back(f);
  }
  if (recorded != binder)
    throw std::runtime_error("--affinity=" + binder + ": " + first + " was featurised for --affinity=" + recorded);
  if (coords.empty()) return "";       // (the check alone)
  const std::string coordsAbs = absolute(coords);
  if (searched) flags.push_back("--searched=" + firstAbs);
  flags.push_back("--affinity-coords=" + coordsAbs);
  flags.push_back("--affinity-binder=" + binder);
  // (its relative paths are the first featurisation's: read from its working directory, and this process's restored)
  char here[4096];
  if (!getcwd(here, sizeof here)) throw std::runtime_error("--affinity: cannot read the working directory");
  const bool move = cwd != here;
  if (move && chdir(cwd.c_str()) != 0) throw std::runtime_error("--affinity: cannot enter " + cwd + ", where " + first + " was featurised");
  struct Back { bool on; const char* to; ~Back() { if (on && chdir(to) != 0) { perror("chdir"); std::abort(); } } } back{move, here};
  featuriseAf3Into(Args(flags), dir);
  return dir;
}

inline void featuriseAf2Into(const Args& given, const std::string& dir) {
  const Args args = withPairing(given, dir);
  Af2Export out = exportAf2(args);
  fetch::makeDirs(dir);
  if (!out.searchA3m.empty()) writeText(dir + "/search.a3m", out.searchA3m);
  writeChainIds(dir, out.chainIds);
  out.entries.write(dir);
  for (auto& line : out.said) printf("%s\n", line.c_str());
  fflush(stdout);
}

inline void featuriseEsmfold2Into(const Args& args, const std::string& dir) {
  Esmfold2Export out = exportEsmfold2(args);
  fetch::makeDirs(dir);
  writeText(dir + "/pdb.template", out.pdb);       // (BEFORE the entries: model.idx is what releases a waiting fold)
  writeText(dir + "/components.txt", out.components);
  writeChainIds(dir, out.chainIds);
  out.entries.write(dir);
  for (auto& line : out.said) printf("%s\n", line.c_str());
  fflush(stdout);
}

inline void featuriseBioemu2Into(const Args& given, const std::string& dir) {
  const Args args = withPairing(given, dir);
  Bioemu2Export out = exportBioemu2(args);
  fetch::makeDirs(dir);
  writeText(dir + "/pdb.template", out.pdb);                     // (BEFORE the entries: model.idx releases a waiting fold)
  writeText(dir + "/confidence.template.json", out.confidence);
  out.entries.write(dir);
  printf("%s\n", out.said.c_str());
  fflush(stdout);
}


namespace standalone {

// the flags only a featuriser reads (cpp/featurise/*_export.h's args.option/has), which a port's own parser refuses
inline const std::set<std::string>& inputFlags() {
  static const std::set<std::string> s = {"job", "sequence", "a3m", "paired-a3m", "pair-by", "search", "search-templates", "template",
                                          "template-search-chains", "kinds", "ligands", "smiles", "modify", "max-msa",
                                          "max-extra", "msa-mask", "template-pad", "no-span-chains", "ccd", "contacts",
                                          "contacts-top", "mfold", "mfold-weights", "mfold-ensemble", "mfold-out", "ss",
                                          "max-template-date", "physicality", "prepared"};
  return s;
}
inline std::string flagName(const std::string& a) {
  if (a.compare(0, 2, "--") != 0) return "";
  size_t eq = a.find('=');
  return a.substr(2, eq == std::string::npos ? std::string::npos : eq - 2);
}

// the process's own settings, read from the command once at startup (no environment): --msa-server=<url> (the MMseqs2
// server, search.h), --ccd-dir=<dir> (the fetched-component cache, ccd.h) and --accept-model-terms=alphafold3 (fetch.h).
// Each takes a value, and one that does not parse is refused. The front end below and each featuriser binary call this.
inline const std::set<std::string>& processFlags() {
  static const std::set<std::string> s = {"msa-server", "ccd-dir", "accept-model-terms"};
  return s;
}
inline void applyProcessFlags(const Args& args) {
  for (auto& a : args.list) {
    const std::string n = flagName(a);
    if (!processFlags().count(n)) continue;
    const size_t eq = a.find('=');
    if (eq == std::string::npos) throw std::runtime_error(a + " takes a value: " + a + "=<...>");
    const std::string v = a.substr(eq + 1);
    if (n == "msa-server") search::setMsaServer(v);
    else if (n == "ccd-dir") setCcdCacheDir(v);
    else fetch::acceptModelTerms(v);
  }
}

// an output's folder, made before any folding starts (colabfold-cuda#6): a --out or --batch line naming a folder that
// did not exist used to fail only when the first sample was written, after a seed's folding, with a crash
inline void outputFolder(const std::string& out) {
  size_t slash = out.find_last_of('/');
  if (slash == std::string::npos || slash == 0) return;          // the working directory, or /
  std::string dir = out.substr(0, slash);
  auto isDir = [&] { struct stat st; return stat(dir.c_str(), &st) == 0 && S_ISDIR(st.st_mode); };
  if (!isDir()) {
    if (!fetch::exists(dir)) try { fetch::makeDirs(dir); } catch (const std::exception&) {}
    if (!isDir()) throw std::runtime_error("cannot create " + dir + ", the folder of " + out);
  }
  if (access(dir.c_str(), W_OK | X_OK) != 0) throw std::runtime_error("cannot write into " + dir + ", the folder of " + out);
}

struct Run {
  std::vector<std::string> list;    // the command's flags
  Args args{std::vector<std::string>{}};
  std::string model, home, out, dir;
  explicit Run(int argc, char** argv, const std::string& defaultModel) : list(argv + 1, argv + argc), args(list) {
    model = args.option("model", defaultModel);
    out = args.option("out", "fold.pdb");
    outputFolder(out);
    home = args.option("weights-dir");          // where the weights are (fetched into it when absent)
    if (home.empty()) home = fetch::home();
    applyProcessFlags(args);                    // (--msa-server, --ccd-dir, --accept-model-terms: before any fetch or search)
  }
  // the flags for the fold: the command's own, minus the featuriser's and this file's (--model, --weights-dir; and the shared
  // ones the caller names)
  std::vector<std::string> foldFlags(const std::set<std::string>& alsoInput = {}) const {
    std::vector<std::string> f;
    for (auto& a : list) {
      std::string n = flagName(a);
      if (n == "model" || n == "weights-dir" || n == "weights" || n == "esmc-weights" || n == "esm-weights" ||   // (weightsFor)
          processFlags().count(n) || (inputFlags().count(n) && !alsoInput.count(n))) continue;
      f.push_back(a);
    }
    return f;
  }
};

// several GPUs on one fold (af3's multigpu.cuh forks a process a GPU before this runs, and sets each one's rank and
// the run's id: rank.h): rank 0 alone featurises - one search, not one a rank - into a directory named by the run, and
// the others fold from it, waiting for it as --wait-input waits for any featuriser
inline int mgRank() { return multiGpu().rank; }
inline std::string tempDir() {
  struct stat st;
  std::string base = stat("/dev/shm", &st) == 0 && access("/dev/shm", W_OK) == 0 ? "/dev/shm" : "/tmp";
  if (mgRank() >= 0 && !multiGpu().id.empty()) return base + "/localfold-in-mg-" + multiGpu().id + "/in";
  std::string tmpl = base + "/localfold-in-XXXXXX";
  std::vector<char> buf(tmpl.begin(), tmpl.end()); buf.push_back(0);
  if (!mkdtemp(buf.data())) throw std::runtime_error("cannot make a temporary directory under " + base);
  return std::string(buf.data()) + "/in";
}

// an input's searched alignment, if it has one, copied beside its structure: <out>.a3m
inline void keepSearched(const std::string& dir, const std::string& out) {
  if (!fetch::exists(dir + "/search.a3m")) return;
  const bool structure = out.size() > 4 && (out.substr(out.size() - 4) == ".pdb" || out.substr(out.size() - 4) == ".cif");
  const std::string to = (structure ? out.substr(0, out.size() - 4) : out) + ".a3m";
  const std::string cp = "cp " + search::shellQuote(dir + "/search.a3m") + " " + search::shellQuote(to);
  if (system(cp.c_str()) == 0) fprintf(stderr, "the searched alignment -> %s\n", to.c_str());
}

// what the exit leaves behind: the searched alignment beside the structure, and no temporary directory
// (an atexit hook, because a port ends with std::exit)
inline std::string CLEAN_DIR, KEEP_BESIDE;
inline std::atomic<bool> FEATURISED{false};
// (abandoned: a featuriser thread is still running and may create it again until this process is gone, so a detached
// shell removes it once this process has ended)
inline void removeInputDir(bool abandoned = false) {
  if (CLEAN_DIR.empty()) return;
  const std::string parent = search::shellQuote(CLEAN_DIR.substr(0, CLEAN_DIR.rfind('/')));
  const std::string rm = abandoned ? "(while kill -0 " + std::to_string(getpid()) + " 2>/dev/null; do sleep 0.05; done; rm -rf " +
                                         parent + ") >/dev/null 2>&1 &"
                                   : "rm -rf " + parent;
  if (system(rm.c_str())) {}
}
// 🔴 A FEATURISER STILL RUNNING AT EXIT IS ABANDONED, NEVER WAITED FOR. The tables it builds on first use (the dialects,
// the conformers) are function statics constructed after this hook was registered, so the exit destroys them BEFORE it
// runs: waiting here left the thread reading destroyed tables - "dialects.inc: preTrunkQuery has 9 cells for 0
// families" after an unknown flag, and once a segfault (exit 139). A fold only ends before its input is ready when it
// failed (a successful one returns through featuriseAndFold, which waits there instead), so: flush, drop the
// directory, and end now, skipping the teardown - every exit from inside a fold is code 1.
inline void cleanUp() {
  if (!FEATURISED) {
    fflush(stdout); fflush(stderr);
    removeInputDir(true);
    _exit(1);
  }
  if (CLEAN_DIR.empty()) return;
  keepSearched(CLEAN_DIR, KEEP_BESIDE);
  removeInputDir();
}

// featurise on a thread into `run.dir`, then fold: `fold` is the port's own main, handed `foldArgs` with the
// input directory first and --wait-input (it starts CUDA and uploads the weights meanwhile)
inline int featuriseAndFold(Run& run, const std::function<void(const std::string&)>& featurise,
                            std::vector<std::string> foldArgs, int (*fold)(int, char**), const char* argv0,
                            const std::function<void(const std::string&)>& postFold = nullptr,
                            const std::string& preDir = "") {
  run.dir = preDir.empty() ? tempDir() : preDir;
  std::string dir = run.dir;
  FEATURISED = false;
  if (mgRank() > 0) {             // (another rank's featuriser: this one only reads what it writes)
    FEATURISED = true;
  } else {
  CLEAN_DIR = run.dir;
  KEEP_BESIDE = run.out;
  std::atexit(cleanUp);
  std::thread([featurise, dir] {
    try {
      featurise(dir);
    } catch (const std::exception& e) {
      fprintf(stderr, "Error: %s\n", e.what()); fflush(stderr);
      try { fetch::makeDirs(dir); writeText(dir + "/model.failed", std::string(e.what()) + "\n"); } catch (...) {}
    }
    FEATURISED = true;
  }).detach();
  }
  std::vector<std::string> a = {argv0, run.dir};
  for (auto& f : foldArgs) a.push_back(f);
  a.push_back("--wait-input=0");       // (no timeout: the featuriser is this process's, and a search may queue for long)
  std::vector<char*> argv;
  for (auto& s : a) argv.push_back(s.data());
  argv.push_back(nullptr);
  int code = fold((int)a.size(), argv.data());
  if (code != 0 && !FEATURISED) {      // (the fold refused - an unknown flag, say - before its input was ready: as cleanUp)
    fflush(stdout); fflush(stderr);
    removeInputDir(true);
    _exit(code);
  }
  // (a fold that read its input is past the featuriser's last write; its thread may not have said so yet - and must
  // before the exit starts destroying what it uses)
  for (int k = 0; !FEATURISED && k < 20000; ++k) usleep(1000);
  if (code == 0 && postFold && mgRank() <= 0) postFold(run.dir);
  return code;
}

// an af2 warm-up shape from the command, as af2/fold guessed it: L,N,E,T from the sequence, the alignment's
// depth and the templates (a wrong guess warms less and never changes the fold; a job's size is unknown: none)
inline std::string af2WarmShape(const Args& args) {
  std::string seq = args.option("sequence"), a3m = args.option("a3m");
  std::string residues;
  for (char c : seq) if (c != ':') residues += c;
  int depth = 1;
  if (!a3m.empty()) {
    std::string text = readFile(a3m.substr(0, a3m.find(',')));
    depth = 0;
    std::string first;
    for (size_t at = 0; at < text.size();) {
      size_t end = text.find('\n', at); if (end == std::string::npos) end = text.size();
      std::string line = text.substr(at, end - at);
      if (!line.empty() && line[0] == '>') ++depth;
      else if (depth == 1 && residues.empty()) for (char c : line) if (c >= 'A' && c <= 'Z') first += c;
      at = end + 1;
    }
    if (residues.empty()) residues = first;
  }
  if (residues.empty()) return "";
  const size_t templates = af2TemplateSpecs(args).size();
  int maxMsa = af2MsaLimit(args, templates || !args.option("template-search-chains").empty());
  int maxExtra = atoi(args.option("max-extra", "1024").c_str());
  if (args.has("search")) depth = maxMsa + maxExtra;          // (a search is usually deep)
  int n = std::min(depth, maxMsa), e = std::max(1, std::min(depth - n, maxExtra));
  return std::to_string(residues.size()) + "," + std::to_string(n) + "," + std::to_string(e) + "," + std::to_string(templates);
}

// an ef2 warm-up shape: T,A - tokens = residues, atoms = their heavy atoms
inline std::string ef2WarmShape(const Args& args) {
  std::string seq = args.option("sequence");
  static const std::string HEAVY = "A5R11N8D8C6Q9E9G4H10I8L8K9M8F11P7S6T7W14Y12V7";
  int tokens = 0, atoms = 1;
  for (char c : seq) {
    if (c == ':') continue;
    ++tokens;
    size_t at = HEAVY.find(c);
    atoms += at == std::string::npos ? 8 : atoi(HEAVY.c_str() + at + 1);
  }
  return tokens ? std::to_string(tokens) + "," + std::to_string(atoms) : "";
}

}  // namespace standalone
}  // namespace lf
