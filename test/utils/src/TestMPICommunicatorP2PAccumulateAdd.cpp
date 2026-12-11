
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
 * @author Sambit Das
 */
// What is tested: MPICommunicatorP2P accumulateAddLocallyOwned, for real
// double and for complex double with a block size above one, against the
// values the index layout in the data file implies.

// Passes if: every accumulated entry matches its expected value to 1e-10.
// Each ghost contribution is added once per owning rank, so the expected
// value follows from the layout and is known exactly; the bound is there
// for floating point addition order, not for approximation. The verdict is
// reduced across ranks so one rank's mismatch fails the whole test.


#include <utils/TypeConfig.h>
#include <utils/Exceptions.h>
#include <utils/MPITypes.h>
#include <utils/MPIWrapper.h>
#include <utils/MPIPatternP2P.h>
#include <utils/MPICommunicatorP2P.h>

#include <complex>
#include <iostream>
#include <fstream>
#include <sstream>
#include <vector>
#include <string>
#include <cstdlib>

const dftefe::utils::MemorySpace memorySpace = dftefe::utils::MemorySpace::DEVICE;
using size_type = dftefe::size_type;
using global_size_type = dftefe::global_size_type;

using MemoryStorageDoubleDevice    = dftefe::utils::MemoryStorage<double, memorySpace>;
using MemoryStorageComplexDoubleDevice    = dftefe::utils::MemoryStorage<std::complex<double>, memorySpace>;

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
#  ifdef DFTEFE_WITH_DEVICE
      std::cout << "\nwith GPU support, " << std::flush;
#    ifdef DFTEFE_WITH_DEVICE_LANG_CUDA
      std::cout << "using CUDA, "<< std::flush;
#    elif DFTEFE_WITH_DEVICE_LANG_HIP
      std::cout << "using HIP, "<< std::flush;
#    endif
#    endif
#    ifdef DFTEFE_WITH_DEVICE_AWARE_MPI
      std::cout << "with device-aware MPI support, \n"<< std::flush;
#    endif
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
  for(size_type iProc = 0; iProc < numProcs; ++iProc)
    procIdToLocalGhostIndices[iProc] = std::vector<size_type>(0);

  for(size_type i = 0; i < numGhostIndices; ++i)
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
  for(size_type i = 0; i < numOwnedIndices; ++i)
    outfile << ownedIndexStart + i << " ";
  for(size_type i = 0; i < numGhostIndices; ++i)
    outfile << ghostIndices[i] << " ";
  
  outfile.close();
  dftefe::utils::mpi::MPIBarrier(dftefe::utils::mpi::MPICommWorld);

  std::map<size_type, std::vector<size_type>> procIdToOwnedLocalIndices;
  for(size_type iProc = 0; iProc < numProcs; ++iProc)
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

      for(size_type i = 0; i < globalIndices.size(); ++i)
      {
	global_size_type globalIndex = globalIndices[i];
	if(globalIndex >= ownedIndexStart && globalIndex < ownedIndexEnd)
	  procIdToOwnedLocalIndices[iProc].push_back(globalIndex-ownedIndexStart);
      }

      readfile.close();
    }
  }

  std::shared_ptr<const dftefe::utils::mpi::MPIPatternP2P<memorySpace>>
    mpiPatternP2PPtr= std::make_shared<dftefe::utils::mpi::MPIPatternP2P<memorySpace>>(locallyOwnedRange,
	ghostIndices,
	dftefe::utils::mpi::MPICommWorld);

  // test double and block size=1
  const size_type ownedSize=mpiPatternP2PPtr->localOwnedSize(); 
  const size_type ownedPlusGhostSize=mpiPatternP2PPtr->localOwnedSize()+mpiPatternP2PPtr->localGhostSize();
  std::vector<double> dVecStd1(ownedPlusGhostSize,0.0);
  std::vector<double> dexpectedValuesStd1(ownedSize,0.0);
  for(size_type i = ownedSize; i <  ownedPlusGhostSize; ++i)
    dVecStd1[i] = mpiPatternP2PPtr->localToGlobal(i);
  
  MemoryStorageDoubleDevice memStorage1(ownedPlusGhostSize);
  memStorage1.copyFrom<dftefe::utils::MemorySpace::HOST>(dVecStd1.data());

  dftefe::utils::mpi::MPICommunicatorP2P<double,memorySpace> mpiCommunicatorP2P1(mpiPatternP2PPtr,1,
    []() { return dftefe::utils::defaultStream; });

  mpiCommunicatorP2P1.accumulateAddLocallyOwned(memStorage1); 

  memStorage1.copyTo<dftefe::utils::MemorySpace::HOST>(dVecStd1.data()); 

  auto &ownedLocalIndicesDevice = mpiPatternP2PPtr->getOwnedLocalIndicesForTargetProcs();

  // Allocate host storage
  dftefe::utils::MemoryStorage<size_type, dftefe::utils::MemorySpace::HOST> ownedLocalIndicesHost(
      ownedLocalIndicesDevice.size());

  // Copy device → host
  ownedLocalIndicesHost.copyFrom<memorySpace>(ownedLocalIndicesDevice.data());

  for(size_type i = 0; i < ownedLocalIndicesHost.size(); ++i)
  {
    size_type idx = ownedLocalIndicesHost.data()[i];

    dexpectedValuesStd1[idx] += 
        mpiPatternP2PPtr->localToGlobal(idx);
  }

  for(size_type i = 0; i < ownedSize; ++i)
  {
      const double expectedVal=dexpectedValuesStd1[i];
      std::string msg = "In rank " + std::to_string(rank) + " mismatch of accumulated owned value for double and block size=1 case"
    " Expected owned value: " + std::to_string(expectedVal) + "\n"
    " Received owned value: " + std::to_string(dVecStd1[i]);
      if (!(std::abs(dVecStd1[i]-expectedVal) <=1e-10))
      {
        std::cout << msg << "\n";
        allChecksPass = false;
      }
  }


  // test std::complex<double> and block size=1
  std::vector<std::complex<double>> dVecStd2(ownedPlusGhostSize,0.0);
  std::vector<std::complex<double>> dexpectedValuesStd2(ownedSize,0.0);  
  for(size_type i = ownedSize; i <  ownedPlusGhostSize; ++i)
    dVecStd2[i] = std::complex<double>(mpiPatternP2PPtr->localToGlobal(i),-mpiPatternP2PPtr->localToGlobal(i));
  
  MemoryStorageComplexDoubleDevice memStorage2(ownedPlusGhostSize);
  memStorage2.copyFrom<dftefe::utils::MemorySpace::HOST>(dVecStd2.data());

  dftefe::utils::mpi::MPICommunicatorP2P<std::complex<double>,memorySpace> mpiCommunicatorP2P2(mpiPatternP2PPtr,1,
    []() { return dftefe::utils::defaultStream; });

  mpiCommunicatorP2P2.accumulateAddLocallyOwned(memStorage2); 

  memStorage2.copyTo<dftefe::utils::MemorySpace::HOST>(dVecStd2.data()); 

  for(size_type i = 0; i < ownedLocalIndicesHost.size(); ++i)
  {
    size_type idx = ownedLocalIndicesHost.data()[i];

    dexpectedValuesStd2[idx] += std::complex<double>(mpiPatternP2PPtr->localToGlobal(idx),-mpiPatternP2PPtr->localToGlobal(idx));

  }

  for(size_type i = 0; i < ownedSize; ++i)
  {
      const std::complex<double> expectedVal= dexpectedValuesStd2[i];
      std::string msg = "In rank " + std::to_string(rank) + " mismatch of accumulated owned value for std::complex<double> and block size=1 case"
    " Expected owned real value: " + std::to_string(expectedVal.real()) + "\n"
    " Received owned real value: " + std::to_string(dVecStd2[i].real()) + "\n"
    " Expected owned imag value: " + std::to_string(expectedVal.imag()) + "\n"
    " Received owned imag value: " + std::to_string(dVecStd2[i].imag());    
      if (!(std::abs(dVecStd2[i].real()-expectedVal.real()) <=1e-10 && std::abs(dVecStd2[i].imag()-expectedVal.imag()) <=1e-10))
      {
        std::cout << msg << "\n";
        allChecksPass = false;
      }
  }


  // test double and block size=3
  const size_type blockSize=3;
  const size_type ownedSizeMultivector=(mpiPatternP2PPtr->localOwnedSize())*blockSize; 
  const size_type ownedPlusGhostSizeMultivector=(mpiPatternP2PPtr->localOwnedSize()+mpiPatternP2PPtr->localGhostSize())*blockSize;
  std::vector<double> dVecStd3(ownedPlusGhostSizeMultivector,0.0);
  std::vector<double> dexpectedValuesStd3(ownedSizeMultivector,0.0);  
  for(size_type i = ownedSizeMultivector; i <  ownedPlusGhostSizeMultivector; ++i)
    dVecStd3[i] = mpiPatternP2PPtr->localToGlobal(i/blockSize)*blockSize+i%blockSize;
  
  MemoryStorageDoubleDevice memStorage3(ownedPlusGhostSizeMultivector);
  memStorage3.copyFrom<dftefe::utils::MemorySpace::HOST>(dVecStd3.data());

  dftefe::utils::mpi::MPICommunicatorP2P<double,memorySpace> mpiCommunicatorP2P3(mpiPatternP2PPtr,blockSize,
    []() { return dftefe::utils::defaultStream; });

  mpiCommunicatorP2P3.accumulateAddLocallyOwned(memStorage3); 

  memStorage3.copyTo<dftefe::utils::MemorySpace::HOST>(dVecStd3.data()); 

  for(size_type i = 0; i < ownedLocalIndicesHost.size(); ++i)
  {
    size_type idx = ownedLocalIndicesHost.data()[i];
    for (size_type j = 0; j < blockSize; ++j)
      dexpectedValuesStd3[idx*blockSize + j] += 
        mpiPatternP2PPtr->localToGlobal(idx)*blockSize + j;
  }

  for(size_type i = 0; i < ownedSizeMultivector; ++i)
  {
      const double expectedVal=dexpectedValuesStd3[i];
      std::string msg = "In rank " + std::to_string(rank) + " mismatch of accumulated owned value for double and block size=3 case"
    " Expected owned value: " + std::to_string(expectedVal) + "\n"
    " Received owned value: " + std::to_string(dVecStd3[i]);
      if (!(std::abs(dVecStd3[i]-expectedVal) <=1e-10))
      {
        std::cout << msg << "\n";
        allChecksPass = false;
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
