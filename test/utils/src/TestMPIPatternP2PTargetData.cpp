
/******************************************************************************
 * Copyright (c) 2021.                                                        *
 * The Regents of the University of Michigan and DFT-EFE developers.          *
 *                                                                            *
 * This file is part of the DFT-EFE code.                                     *
 *                                                                            *
 * DFT-EFE is free software: you can redistribute it and/or modify            *
 *   it under the terms of the Lesser GNU General Public License as           *
 *   published by the Free Software Foundation, either version 3 of           *
 *   the License, or (at your option) any later version.                      *
 *                                                                            *
 * DFT-EFE is distributed in the hope that it will be useful, but             *
 *   WITHOUT ANY WARRANTY; without even the implied warranty                  *
 *   MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.                     *
 *   See the Lesser GNU General Public License for more details.              *
 *                                                                            *
 * You should have received a copy of the GNU Lesser General Public           *
 *   License at the top level of DFT-EFE distribution.  If not, see           *
 *   <https://www.gnu.org/licenses/>.                                         *
 ******************************************************************************/

/*
 * @author Bikash Kanungo
 */
// What is tested: the target side of MPIPatternP2P, built from the index
// layout in the accompanying data file.

// Passes if: for every processor this rank sends owned data to, the number
// of owned local indices the pattern reports equals the number the layout
// implies, and the indices themselves match it exactly. All integer, so no
// tolerance. Both conditions are checked on every rank and the verdict is
// reduced across ranks, since a pattern can be self consistent on one rank
// and disagree with its neighbour.


#include <utils/TypeConfig.h>
#include <utils/Exceptions.h>
#include <utils/MPITypes.h>
#include <utils/MPIWrapper.h>
#include <utils/MPIPatternP2P.h>

#include <iostream>
#include <fstream>
#include <sstream>
#include <vector>
#include <string>
#include <cstdlib>

using size_type = dftefe::size_type;
using global_size_type = dftefe::global_size_type;

global_size_type getAGhostIndex(const global_size_type numGlobalIndices,
    const global_size_type ownedIndexStart,
    const global_size_type ownedIndexEnd)
{
  global_size_type ghostIndex = std::rand() % numGlobalIndices;
  if(ghostIndex >= ownedIndexStart && ghostIndex < ownedIndexEnd)
    return getAGhostIndex(numGlobalIndices,ownedIndexStart,ownedIndexEnd);
  else 
   return ghostIndex;
}

int main()
{

#ifdef DFTEFE_WITH_MPI

  bool allChecksPass = true;
  
  // initialize the MPI environment
  dftefe::utils::mpi::MPIInit(NULL, NULL);

  // Get the number of processes
  int numProcs;
  dftefe::utils::mpi::MPICommSize(dftefe::utils::mpi::MPICommWorld, &numProcs);

  // Get the rank of the process
  int rank;
  dftefe::utils::mpi::MPICommRank(dftefe::utils::mpi::MPICommWorld, &rank);

  size_type numOwnedIndices = 1000;
  size_type maxNumGhostIndices = 50;
 
  // seeded by the rank alone, so a failing draw reproduces
  std::srand(rank + 1);
  const global_size_type numGlobalIndices = numProcs*numOwnedIndices; 
  const global_size_type ownedIndexStart = rank*numOwnedIndices;
  const global_size_type ownedIndexEnd = ownedIndexStart + numOwnedIndices;
  const size_type numGhostIndices = (numProcs==1)? 0:std::rand()%maxNumGhostIndices;
  std::set<global_size_type> ghostIndicesSet;
  std::map<size_type, std::vector<size_type>> procIdToLocalGhostIndices; 
  for(unsigned int iProc = 0; iProc < numProcs; ++iProc)
    procIdToLocalGhostIndices[iProc] = std::vector<size_type>(0);

  for(unsigned int i = 0; i < numGhostIndices; ++i)
  {
    global_size_type ghostIndex = getAGhostIndex(numGlobalIndices,
	ownedIndexStart, ownedIndexEnd);
    if(ghostIndicesSet.find(ghostIndex) != ghostIndicesSet.end())
    { 
      --i;
      continue;
    }
    else
      ghostIndicesSet.insert(ghostIndex);

  }

  std::pair<global_size_type, global_size_type> 
    locallyOwnedRange(std::make_pair(ownedIndexStart,ownedIndexEnd));
  std::vector<global_size_type> ghostIndices(numGhostIndices);
  std::copy(ghostIndicesSet.begin(), ghostIndicesSet.end(), 
      ghostIndices.begin());

  std::string filename = "GlobalIndices" + std::to_string(rank);
  std::ofstream outfile(filename.c_str());
  for(unsigned int i = 0; i < numOwnedIndices; ++i)
    outfile << ownedIndexStart + i << " ";
  for(unsigned int i = 0; i < numGhostIndices; ++i)
    outfile << ghostIndices[i] << " ";
  
  outfile.close();
  dftefe::utils::mpi::MPIBarrier(dftefe::utils::mpi::MPICommWorld);

  std::map<size_type, std::vector<size_type>> procIdToOwnedLocalIndices;
  for(unsigned int iProc = 0; iProc < numProcs; ++iProc)
  {
    if(iProc != rank)
    {
      std::string readfilename = "GlobalIndices" + std::to_string(iProc);
      std::ifstream readfile;
      std::string line;
      readfile.open(readfilename.c_str());
      dftefe::utils::throwException(readfile.is_open(), "The file " + readfilename + 
	  " does not exist");
      std::vector<global_size_type> globalIndices(0);
      while(std::getline(readfile,line))
      {
	dftefe::utils::throwException(!line.empty(),
	    "Empty or invalid line in file " + readfilename + " Line: " + line);
	std::istringstream lineString(line);
	std::string word;
	while(lineString >> word)
	  globalIndices.push_back(std::stoi(word));
      }

      for(unsigned int i = 0; i < globalIndices.size(); ++i)
      {
	global_size_type globalIndex = globalIndices[i];
	if(globalIndex >= ownedIndexStart && globalIndex < ownedIndexEnd)
	  procIdToOwnedLocalIndices[iProc].push_back(globalIndex-ownedIndexStart);
      }

      readfile.close();
    }
  }

  dftefe::utils::mpi::MPIPatternP2P<dftefe::utils::MemorySpace::HOST> 
    mpiPatternP2P(locallyOwnedRange,
	ghostIndices,
	dftefe::utils::mpi::MPICommWorld);

  auto targetProcIds = mpiPatternP2P.getTargetProcIds();
  for(unsigned int iProc = 0; iProc < numProcs; ++iProc)
  {
    const std::vector<size_type> procOwnedLocalIndices = 
      procIdToOwnedLocalIndices[iProc];
    const size_type numOwnedIndices = procOwnedLocalIndices.size();
    if(numOwnedIndices > 0)
    {
      auto ownedLocalIndicesFromMPIPatternP2P = 
	mpiPatternP2P.getOwnedLocalIndicesForTargetProc(iProc);
      size_type numOwnedIndicesFromMPIPatternP2P = 
	ownedLocalIndicesFromMPIPatternP2P.size();
      std::string msg = "In rank " + std::to_string(rank) + 
	" mismatch in size of ownedLocalIndices corresponding to rank " + 
	std::to_string(iProc) + " The expected size is " + 
	std::to_string(numOwnedIndices) + " and the size returned is " +
	std::to_string(numOwnedIndicesFromMPIPatternP2P);
      if (!(numOwnedIndices==numOwnedIndicesFromMPIPatternP2P))
      {
        std::cout << msg << "\n";
        allChecksPass = false;
      }

      std::vector<size_type> ownedLocalIndicesFromMPIPatternP2PSTL(
	  numOwnedIndices);
      auto it = ownedLocalIndicesFromMPIPatternP2P.begin();
      size_type count = 0;
      for(; it != ownedLocalIndicesFromMPIPatternP2P.end(); ++it)
      {
	ownedLocalIndicesFromMPIPatternP2PSTL[count] = *it;
	++count;
      }

      std::sort(ownedLocalIndicesFromMPIPatternP2PSTL.begin(), 
	  ownedLocalIndicesFromMPIPatternP2PSTL.end());
      std::vector<size_type> expectedOwnedLocalIndices = 
	procOwnedLocalIndices;
      std::sort(expectedOwnedLocalIndices.begin(),
	  expectedOwnedLocalIndices.end());
      std::string msg1 = "";
      std::string msg2 = "";
      for(unsigned int iOwned = 0; iOwned < numOwnedIndices;
	  ++iOwned)
      {
	msg1 += std::to_string(ownedLocalIndicesFromMPIPatternP2PSTL[iOwned]) +
	  " ";
	msg2 += std::to_string(expectedOwnedLocalIndices[iOwned]) + " ";
      }

      msg = "In rank " + std::to_string(rank) + " mismatch of local owned indices"
	" corresponding to rank " + std::to_string(iProc) + ".\n" 
	" Expected local owned indices: " + msg2 + "\n"
	" Received local owned indices: " + msg1;

      if (!(ownedLocalIndicesFromMPIPatternP2PSTL == expectedOwnedLocalIndices))
      {
        std::cout << msg << "\n";
        allChecksPass = false;
      }

    }

  }


  // run test
  bool testPass = false;
  {
    // a rank that fails locally must fail the whole test, so the flag is
    // reduced over every rank before it is used
    int localPass  = allChecksPass ? 1 : 0;
    int globalPass = 0;
    dftefe::utils::mpi::MPIAllreduce<dftefe::utils::MemorySpace::HOST>(
      &localPass,
      &globalPass,
      1,
      dftefe::utils::mpi::MPIInt,
      dftefe::utils::mpi::MPIMin,
      dftefe::utils::mpi::MPICommWorld);

    std::cout << "local checks pass " << allChecksPass
              << ", all ranks pass " << globalPass << "\n";

    if (globalPass == 1)
      testPass = true;
    else
      testPass = false;
  }

  std::cout << " test status = " << testPass << "\n" << std::flush;

  dftefe::utils::mpi::MPIFinalize();
  return testPass ? 0 : 1;
#else
  return 0;
#endif  
}
