// c++ -std=c++17 featurise/a3m_chain_boundary_test.cpp -o /tmp/a3m_test && /tmp/a3m_test
#include "chai_msa.h"
#include "search.h"
#include <cassert>
using namespace lf;

int main() {
  const std::vector<std::string> chains = {
    ">q\nAC\n>sp|P1|A_HUMAN\nAVde\n>other\nAqCde\n",
    ">q\nFG\n>sp|P2|B_HUMAN\nFH\n>other\nghFI\n>last\nFHij\n"
  };
  const auto merged = mergeRowAlignedChainA3ms(chains);
  const auto b = parseA3m(chaiSplitMerged(merged, {2, 2}, {1, 2})[1]);
  // Only B's own leading insertion counts. Its final suffix matters for deduplication.
  assert(b.deletions.at(1)[0] == 0 && b.deletions.at(2)[0] == 2);
  assert(b.raw.at(3) == "FHij");
  assert(parseA3m(merged).raw.at(2) == "AqCghFI");

  std::string paired;
  const bool ok = pairA3msBySpecies(chains, false, {}, paired);
  assert(ok && parseA3m(paired).raw.at(1) == "AVFH");
  for (auto model : {"monomer", "multimer"}) {
    const auto a = parseA3m(search::mergeFor(model, chains));
    assert(std::find(a.raw.begin(), a.raw.end(), "AV--") != a.raw.end());
    assert(a.raw.back() == "--FHij");
  }

  // Stockholm/Infernal '.' insertion-column pad: skipped without consuming a column or incrementing deletions,
  // and stripped at chain boundaries by trimTrailingInsertions.
  const auto dot = parseA3m(">q\nACDE\n>h\nAC.DE\n>h2\nACa.DE\n");
  assert(dot.length == 4);
  assert(dot.sequences.at(1) == "ACDE" && dot.deletions.at(1) == (std::vector<int>{0, 0, 0, 0}));
  assert(dot.sequences.at(2) == "ACDE" && dot.deletions.at(2) == (std::vector<int>{0, 0, 1, 0}));

  std::string trailing = "ACde.";
  trimTrailingInsertions(trailing);
  assert(trailing == "AC");

  const auto dotMerged = mergeRowAlignedChainA3ms({">q\nAC\n>h\nACde.\n", ">q\nFG\n>h\nFG\n"});
  assert(parseA3m(dotMerged).raw.at(1) == "ACFG");
  const auto dotB = parseA3m(chaiSplitMerged(dotMerged, {2, 2}, {1, 2})[1]);
  assert(dotB.deletions.at(1)[0] == 0);

  const auto dotInterior = mergeRowAlignedChainA3ms({">q\nAC\n>h\nA.C\n", ">q\nFG\n>h\nF.G\n"});
  const auto splitDot = chaiSplitMerged(dotInterior, {2, 2}, {1, 2});
  assert(parseA3m(splitDot[0]).sequences.at(1) == "AC" && parseA3m(splitDot[0]).deletions.at(1) == (std::vector<int>{0, 0}));
  assert(parseA3m(splitDot[1]).sequences.at(1) == "FG" && parseA3m(splitDot[1]).deletions.at(1) == (std::vector<int>{0, 0}));
}
