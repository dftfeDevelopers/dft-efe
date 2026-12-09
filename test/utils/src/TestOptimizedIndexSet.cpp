// What is tested: OptimizedIndexSet built from {3,4,5,10,20,21,22}, three
// contiguous runs separated by gaps.

// Passes if: the runs compress to the flat half open ranges
// {3,6, 10,11, 20,23}; every member reports its ordinal position; every
// gap and anything past the end reports not found; and operator== holds
// against the same indices and fails against a different set. All integer
// comparisons, so no tolerance is involved.

#include <iostream>
#include <fstream>
#include <vector>
#include <memory>
#include <iomanip>
#include <exception>
#include <algorithm>
#include <chrono>
#include <utils/OptimizedIndexSet.h>
#include <utils/TypeConfig.h>
#include <set>
#include <string>
#include <sstream>
#include <utils/Exceptions.h>

int main()
{
  const std::set<dftefe::size_type> indexSet = {3, 4, 5, 10, 20, 21, 22};

  dftefe::utils::OptimizedIndexSet<dftefe::size_type> optimizedSetObj(indexSet);

  const std::vector<dftefe::size_type> &ranges =
    optimizedSetObj.getContiguousRanges();

  // run test
  bool testPass = false;
  {
    const std::vector<dftefe::size_type> rangesExpected =
      {3, 6, 10, 11, 20, 23};
    const std::vector<dftefe::size_type> membersExpected =
      {3, 4, 5, 10, 20, 21, 22};
    const std::vector<dftefe::size_type> nonMembersExpected =
      {0, 2, 6, 9, 11, 19, 23, 100};
    const std::set<dftefe::size_type> sameSetExpected =
      {3, 4, 5, 10, 20, 21, 22};
    const std::set<dftefe::size_type> otherSetExpected =
      {3, 4, 5, 10, 20, 21};

    bool rangesMatch = (ranges.size() == rangesExpected.size());
    for (dftefe::size_type i = 0;
         i < ranges.size() && i < rangesExpected.size(); i++)
    {
      if (ranges[i] != rangesExpected[i])
      {
        std::cout << "range bound " << i << " is " << ranges[i]
                  << " and not " << rangesExpected[i] << "\n";
        rangesMatch = false;
      }
    }

    bool membersFound = true;
    for (dftefe::size_type i = 0; i < membersExpected.size(); i++)
    {
      dftefe::size_type pos   = 0;
      bool              found = false;
      optimizedSetObj.getPosition(membersExpected[i], pos, found);
      if (!found || pos != i)
      {
        std::cout << "index " << membersExpected[i] << " reports found "
                  << found << " at position " << pos << ", expected found "
                  << "1 at position " << i << "\n";
        membersFound = false;
      }
    }

    bool nonMembersAbsent = true;
    for (dftefe::size_type i = 0; i < nonMembersExpected.size(); i++)
    {
      dftefe::size_type pos   = 0;
      bool              found = true;
      optimizedSetObj.getPosition(nonMembersExpected[i], pos, found);
      if (found)
      {
        std::cout << "index " << nonMembersExpected[i]
                  << " is not in the set but was found at position " << pos
                  << "\n";
        nonMembersAbsent = false;
      }
    }

    dftefe::utils::OptimizedIndexSet<dftefe::size_type>
      sameSetObj(sameSetExpected);
    dftefe::utils::OptimizedIndexSet<dftefe::size_type>
      otherSetObj(otherSetExpected);

    const bool equalsSame  = (optimizedSetObj == sameSetObj);
    const bool equalsOther = (optimizedSetObj == otherSetObj);

    std::cout << "ranges match " << rangesMatch << ", members found "
              << membersFound << ", non members absent " << nonMembersAbsent
              << ", equals same set " << equalsSame
              << ", equals different set " << equalsOther << "\n";

    if (rangesMatch && membersFound && nonMembersAbsent &&
        equalsSame && !equalsOther)
      testPass = true;
    else
      testPass = false;
  }

  std::cout << " test status = " << testPass << "\n" << std::flush;

  return testPass ? 0 : 1;
}
