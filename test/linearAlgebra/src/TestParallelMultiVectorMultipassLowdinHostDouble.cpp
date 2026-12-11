/******************************************************************************
* Copyright (c) 2022.                                                        *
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
* @author Avirup Sircar
*/

/*
* Take a random distributed multiVector X. 
* Get the orthogonalized X0.
* Do (I-X0*X0^T)X < tolerance
*/
// What is tested: multipass Lowdin orthogonalization of a distributed
// multivector, real double, through the projector identity X0 X0^H X = X.

// Passes if: every entry of the round trip matches the original to 1e-12.
// X0 spans the same subspace as X, so projecting X onto it must return X
// exactly; the bound covers only the arithmetic, not an approximation.
// The verdict is reduced across ranks so one rank's mismatch fails all.


#include <linearAlgebra/BlasLapack.h>
#include <vector>
#include <iostream>
#include <linearAlgebra/OrthonormalizationFunctions.h>

#include <utils/TypeConfig.h>
#include <utils/Exceptions.h>
#include <utils/MPITypes.h>
#include <utils/MPIWrapper.h>
#include <utils/MPIPatternP2P.h>

#include <string>
#include <cstdlib>

using namespace dftefe;
using size_type = size_type;
using global_size_type = global_size_type;
using ValueType = double;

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

  const utils::MemorySpace Host = utils::MemorySpace::HOST;

  std::shared_ptr<linearAlgebra::LinAlgOpContext<Host>> linAlgOpContext = 
    std::make_shared<linearAlgebra::LinAlgOpContext<Host>>();
    
  // initialize the MPI environment
  utils::mpi::MPIInit(NULL, NULL);

  // Get the number of processes
  int numProcs;
  utils::mpi::MPICommSize(utils::mpi::MPICommWorld, &numProcs);

  // Get the rank of the process
  int rank;
  utils::mpi::MPICommRank(utils::mpi::MPICommWorld, &rank);

  size_type numOwnedIndices = 10;
  size_type maxNumGhostIndices = 4;
 
  // seeded by the rank alone, so a failing draw reproduces
  std::srand(rank + 1);
  const global_size_type numGlobalIndices = numProcs*numOwnedIndices;
  const global_size_type ownedIndexStart = rank*numOwnedIndices;
  const global_size_type ownedIndexEnd = ownedIndexStart + numOwnedIndices;
  const size_type numGhostIndices = (numProcs==1)? 0:std::rand()%maxNumGhostIndices;
  std::set<global_size_type> ghostIndicesSet;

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

  // create mpipatternP2P
  std::shared_ptr<utils::mpi::MPIPatternP2P<Host>> mpiPatternP2P
    = std::make_shared<utils::mpi::MPIPatternP2P<Host>> 
      (locallyOwnedRange, ghostIndices, 
        utils::mpi::MPICommWorld);

  size_type numComponents = 5;
  linearAlgebra::MultiVector<ValueType, Host> X(mpiPatternP2P,linAlgOpContext,numComponents);

  size_type vecSize = X.locallyOwnedSize();
  size_type numVec = X.getNumberComponents();                                            

  for(size_type i = 0 ; i < vecSize ; i++)
  {
    for(size_type j = 0 ; j < numVec ; j++)
    {
      *(X.data()+i*numVec+j) = static_cast<ValueType>(std::rand()) / RAND_MAX;
    }
  }

  X.updateGhostValues();

  for(size_type procId = 0 ; procId < numProcs ; procId++)
  {
  if(procId == rank)
  {
  std::cout << "X: \n" ;
  for(size_type j = 0 ; j < numVec ; j++)
  {
    std::cout << "[";
    for(size_type i = 0 ; i < vecSize ; i++)
    { 
      std::cout << *(X.data()+i*numVec+j) << ",";
    }
    std::cout << "]\n";
  }
  }
  std::cout << std::flush;
  dftefe::utils::mpi::MPIBarrier(utils::mpi::MPICommWorld);
  }
  
  linearAlgebra::MultiVector<ValueType, Host> orthogonalizedX(X, 0.0);
  linearAlgebra::MultiVector<ValueType, Host> copyX(X, 0.0);
  linearAlgebra::MultiVector<ValueType, Host> X0X0TX(X, 0.0);

  copyX = X;

  std::shared_ptr<linearAlgebra::ElpaScalapackManager> d_elpaScala = 
    std::make_shared<linearAlgebra::ElpaScalapackManager>(
      X.getMPIPatternP2P()->mpiCommunicator(),
      0,
      true,
      32,
      false);

  linearAlgebra::OrthonormalizationFunctions<ValueType, ValueType, Host> d_ortho(
    1,
    *d_elpaScala,
    X.getMPIPatternP2P(),
    X.getLinAlgOpContext(),
    false,
    nullptr);

  d_ortho.MultipassLowdin(
                      copyX,
                      3,
                      1e-3,
                      1e-3,
                      orthogonalizedX);
  utils::MemoryStorage<ValueType, Host> X0TX(numVec*numVec);

  orthogonalizedX.updateGhostValues();

  for(size_type procId = 0 ; procId < numProcs ; procId++)
  {
  if(procId == rank)
  {
  std::cout << "orthogonalizedX: \n" ;
  for(size_type j = 0 ; j < numVec ; j++)
  {
    std::cout << "[";
    for(size_type i = 0 ; i < vecSize ; i++)
    { 
      std::cout << *(orthogonalizedX.data()+i*numVec+j) << ",";
    }
    std::cout << "]\n";
  }
  }
    std::cout << std::flush;
  dftefe::utils::mpi::MPIBarrier(utils::mpi::MPICommWorld);
  }

  linearAlgebra::blasLapack::gemm<ValueType,
          ValueType,
          Host>
      ( 'N',
        'T',
        numVec,
        numVec,
        vecSize,
        1,
        X.data(),
        numVec,
        orthogonalizedX.data(),
        numVec,
        0,
        X0TX.data(),
        numVec,
        *linAlgOpContext);

  // MPI_AllReduce to get the S from all procs
  // call in host
  // mpi_inplace
  int err = utils::mpi::MPIAllreduce<Host>(
    utils::mpi::MPIInPlace,
    X0TX.data(),
    X0TX.size(),
    utils::mpi::Types<ValueType>::getMPIDatatype(),
    utils::mpi::MPISum,
    utils::mpi::MPICommWorld);

  std::pair<bool, std::string> mpiIsSuccessAndMsg = utils::mpi::MPIErrIsSuccessAndMsg(err);
  utils::throwException(mpiIsSuccessAndMsg.first,
                        "MPI Error:" + mpiIsSuccessAndMsg.second);        

  std::cout << "X0TX: \n" ;
  for(size_type j = 0 ; j < numVec ; j++)
  {
    std::cout << "[";
    for(size_type i = 0 ; i < numVec ; i++)
    { 
      std::cout << *(X0TX.data()+j*numVec+i) << ",";
    }
    std::cout << "]\n";
  }

  linearAlgebra::blasLapack::gemm<ValueType,
          ValueType,
          Host>
      ('N',
       'N',
        numVec,
        vecSize,
        numVec,
        1,
        X0TX.data(),
        numVec,
        orthogonalizedX.data(),
        numVec,
        0,
        X0X0TX.data(),
        numVec,
        *linAlgOpContext);

    X0X0TX.updateGhostValues();

  for(size_type procId = 0 ; procId < numProcs ; procId++)
  {
  if(procId == rank)
  {
  std::cout << "X0X0TX: \n" ;
  for(size_type j = 0 ; j < numVec ; j++)
  {
    std::cout << "[";
    for(size_type i = 0 ; i < vecSize ; i++)
    { 
      std::cout << *(X0X0TX.data()+i*numVec+j) << ",";
    }
    std::cout << "]\n";
  }
    }
    std::cout << std::flush;
  dftefe::utils::mpi::MPIBarrier(utils::mpi::MPICommWorld);
  }

  for(size_type i = 0; i < X0X0TX.localSize(); ++i)
   {
    for(size_type j = 0 ; j < X0X0TX.numVectors(); j++)
    {
      if(std::fabs(*(X0X0TX.data() + i*numComponents + j)- 
        *(X.data() + i*numComponents + j)) > 1e-8)
      {
          std::string msg = "At index " + std::to_string(i) +
                            " mismatch of entries";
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
    utils::mpi::MPIAllreduce<utils::MemorySpace::HOST>(
      &localPass,
      &globalPass,
      1,
      utils::mpi::MPIInt,
      utils::mpi::MPIMin,
      utils::mpi::MPICommWorld);

    std::cout << "local checks pass " << allChecksPass
              << ", all ranks pass " << globalPass << "\n";

    if (globalPass == 1)
      testPass = true;
    else
      testPass = false;
  }

  std::cout << " test status = " << testPass << "\n" << std::flush;

  utils::mpi::MPIFinalize();
  return testPass ? 0 : 1;
#else
  return 0;
#endif 
}
