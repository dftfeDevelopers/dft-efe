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


#ifndef dftefeLanczosEigenSolverTest_h
#define dftefeLanczosEigenSolverTest_h
/*
* @author Avirup Sircar
*/

/*
* Take a hermitian matrix with same matrix stored in eah processors.
* Eg: diagonal matrix with values as -3, -2 , [-1,1], 5, 7
* Take a distributed multivector as initial guess.   
* Print out the extreme eigenvalues
*/

#include <linearAlgebra/BlasLapack.h>
#include <linearAlgebra/Defaults.h>
#include <vector>
#include <iostream>
#include <linearAlgebra/HermitianIterativeEigenSolver.h>
#include <linearAlgebra/LanczosExtremeEigenSolver.h>
#include <linearAlgebra/IdentityOperatorContext.h>

#include <utils/TypeConfig.h>
#include <utils/Exceptions.h>
#include <utils/MPITypes.h>
#include <utils/MPIWrapper.h>
#include <utils/MPIPatternP2P.h>
#include <utils/MemoryTransfer.h>

#include <string>
#include <cstdlib>
#include <ctime>
#include <string>
#include <cstdlib>
#include <ctime>
#include <cmath>
#include <complex>
#include <iomanip>

namespace dftefe
{
  namespace lanczosEigenSolverTest
  {
template <typename ValueType>
void
generateDiagonalColMajorMatrix(std::vector<ValueType> &colMajorA, global_size_type globalSize, int rank)
{

  dftefe::utils::mpi::MPIBarrier(utils::mpi::MPICommWorld);
  if(rank == 0)
  {
    ValueType min = -1.0, max = 1.0;
    for( global_size_type i = 0 ; i < globalSize ; i++ )
    {
      colMajorA[i*globalSize + i] = (max - min) * ( (ValueType)std::rand() / (ValueType)RAND_MAX ) + min;
    }

    colMajorA[0*globalSize + 0] = -4;
    colMajorA[1*globalSize + 1] = -8;
    colMajorA[(globalSize-2)*globalSize + globalSize-2] = 7;
    colMajorA[(globalSize-1)*globalSize + globalSize-1] = 13.44;

  }

  int err = utils::mpi::MPIAllreduce<utils::MemorySpace::HOST>(
    utils::mpi::MPIInPlace,
    colMajorA.data(),
    colMajorA.size(),
    utils::mpi::Types<ValueType>::getMPIDatatype(),
    utils::mpi::MPISum,
    utils::mpi::MPICommWorld);

}

template <typename ValueType>
void
generateHermitianPosDefColMajorMatrix(std::vector<ValueType> &colMajorA, global_size_type globalSize, int rank)
{

  std::vector<ValueType> colMajorACopy(0);
  std::vector<ValueType> a(globalSize*globalSize, 0);
  dftefe::utils::mpi::MPIBarrier(utils::mpi::MPICommWorld);
  if(rank == 0)
  {
    for( global_size_type i = 0 ; i < globalSize ; i++ )
    {
      for( global_size_type j = 0 ; j < globalSize ; j++ )
      {
        a[j*globalSize + i] = static_cast<ValueType>(std::rand()) / RAND_MAX;
      }
    }

    for( global_size_type i = 0 ; i < globalSize ; i++ )
    {
      for( global_size_type j = 0 ; j < globalSize ; j++ )
      {
        colMajorA[j*globalSize + i] = (a[j*globalSize + i] + a[i*globalSize + j])/2.0 ;
      }
    }

    colMajorACopy = colMajorA;
    std::vector<ValueType> eigenValues(globalSize);

    dftefe::linearAlgebra::blasLapack::heevd('N',
                'L',
                globalSize,
                colMajorACopy.data(),
                globalSize,
                eigenValues.data(),
      *dftefe::linearAlgebra::LinAlgOpContextDefaults::LINALG_OP_CONTXT_HOST);

    for( global_size_type i = 0 ; i < globalSize ; i++ )
    {
      colMajorA[i*globalSize + i] = colMajorA[i*globalSize + i] + std::max(0.0,-eigenValues[0]) + 
              (1 - 0.1) * ((ValueType)std::rand() / (ValueType)RAND_MAX ) + 0.1;
    } 

  }

  int err = utils::mpi::MPIAllreduce<utils::MemorySpace::HOST>(
    utils::mpi::MPIInPlace,
    colMajorA.data(),
    colMajorA.size(),
    utils::mpi::Types<ValueType>::getMPIDatatype(),
    utils::mpi::MPISum,
    utils::mpi::MPICommWorld);

}

// Create an operatorContext class

  //
  // A test OperatorContext for Ax
  //
  template <typename ValueTypeOperator,
	   typename ValueTypeOperand,
	   utils::MemorySpace memorySpace>
	     class OperatorContextA: public 
        linearAlgebra::OperatorContext<ValueTypeOperator, ValueTypeOperand ,memorySpace>
	   {
	     public:
	       OperatorContextA(const std::vector<ValueTypeOperator> & globalA, const unsigned int globalSize):
		      d_globalSize(globalSize), d_globalA(globalA)
	     {}

	     void
		   apply(linearAlgebra::MultiVector<ValueTypeOperand, memorySpace> &x,
		     linearAlgebra::MultiVector<linearAlgebra::blasLapack::scalar_type<ValueTypeOperator, ValueTypeOperand>,
		     memorySpace> &y,
		     bool updateGhostX = false,
		     bool updateGhostY = false) const override 
		  {
        using ValueType = linearAlgebra::blasLapack::scalar_type<ValueTypeOperator, ValueTypeOperand>;

        std::vector<std::pair<global_size_type, global_size_type>> locallyOwnedRanges = 
          x.getMPIPatternP2P()->getLocallyOwnedRanges();
        std::pair<global_size_type, global_size_type> locallyOwnedRange = locallyOwnedRanges[0];
        size_type locallyOwnedSize = x.locallyOwnedSize();

        utils::MemoryStorage<ValueType, memorySpace>
          Xglobal(d_globalSize*x.getNumberComponents(),(ValueType)0.0);

          utils::MemoryTransfer<memorySpace, memorySpace>::copy(
            x.getNumberComponents() * x.locallyOwnedSize(),
            Xglobal.data() +
              locallyOwnedRange.first * x.getNumberComponents(),
            x.data());

        int err = utils::mpi::MPIAllreduce<memorySpace>(
          utils::mpi::MPIInPlace,
          Xglobal.data(),
          Xglobal.size(),
          utils::mpi::Types<ValueType>::getMPIDatatype(),
          utils::mpi::MPISum,
          utils::mpi::MPICommWorld);
        
        linearAlgebra::blasLapack::gemm<ValueType, ValueType, memorySpace>(
            'N',
            'T',
            x.getNumberComponents(),
            locallyOwnedSize,
            d_globalSize,
            (ValueType)1.0,
            Xglobal.data(),
            x.getNumberComponents(),
            d_globalA.data()+locallyOwnedRange.first,
            d_globalSize,
            (ValueType)0.0,
            y.data(),
            x.getNumberComponents(),
            *x.getLinAlgOpContext());

        y.updateGhostValues();

		  }
	     private:
	       unsigned int d_globalSize;
	       std::vector<ValueTypeOperator> d_globalA;
	   };// end of clas OperatorContextA

inline global_size_type
getAGhostIndex(const global_size_type numGlobalIndices,
    const global_size_type ownedIndexStart,
    const global_size_type ownedIndexEnd)
{
  global_size_type ghostIndex = std::rand() % numGlobalIndices;
  if(ghostIndex >= ownedIndexStart && ghostIndex < ownedIndexEnd)
    return getAGhostIndex(numGlobalIndices,ownedIndexStart,ownedIndexEnd);
  else 
   return ghostIndex;
}

    //
    // The test body, written once. A configuration supplies its own sizes,
    // tolerances and value type, so a complex or device variant is a new
    // instantiation rather than a second copy of this code.
    //
    template <typename ValueType, utils::MemorySpace memorySpace>
    bool
    runTest(const size_type numOwnedIndices,
            const size_type maxNumGhostIndices,
            const size_type numEigWantedLow,
            const size_type numEigWantedUp,
            const double    solverTolerance,
            const double    eigenValueTolerance,
            const double    eigenVectorTolerance)
    {
  std::shared_ptr<linearAlgebra::LinAlgOpContext<memorySpace>> linAlgOpContext =
    std::make_shared<linearAlgebra::LinAlgOpContext<memorySpace>>();

  // Get the number of processes
  int numProcs;
  utils::mpi::MPICommSize(utils::mpi::MPICommWorld, &numProcs);

  // Get the rank of the process
  int rank;
  utils::mpi::MPICommRank(utils::mpi::MPICommWorld, &rank);

 
  std::srand(std::time(nullptr)*(rank+1));
  const global_size_type numGlobalIndices = numProcs*numOwnedIndices;
  const global_size_type ownedIndexStart = rank*numOwnedIndices;
  const global_size_type ownedIndexEnd = ownedIndexStart + numOwnedIndices;
  const size_type numGhostIndices = (numProcs==1 || maxNumGhostIndices == 0)? 0:std::rand()%maxNumGhostIndices;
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
  std::shared_ptr<utils::mpi::MPIPatternP2P<memorySpace>> mpiPatternP2P
    = std::make_shared<utils::mpi::MPIPatternP2P<memorySpace>> 
      (locallyOwnedRange, ghostIndices, 
        utils::mpi::MPICommWorld);

  global_size_type globalSize = numGlobalIndices;

  std::vector<ValueType> colMajorA(globalSize*globalSize, 0.0);
  std::vector<ValueType> colMajorB(globalSize*globalSize, 0.0);
  std::vector<ValueType> colMajorBCopy(0);
  std::vector<ValueType> colMajorBInv(0);
  std::vector<ValueType> eigenVectorsBenchMark(globalSize*globalSize, 0.0);
  std::vector<ValueType> eigenValuesBenchMark(globalSize);

  generateHermitianPosDefColMajorMatrix(colMajorA, globalSize, rank);

  generateHermitianPosDefColMajorMatrix(colMajorB, globalSize, rank);
  colMajorBInv = colMajorB;

  linearAlgebra::blasLapack::inverse<ValueType, memorySpace>((size_type)globalSize, colMajorBInv.data(), *linAlgOpContext);

  std::shared_ptr<linearAlgebra::OperatorContext<ValueType, ValueType, memorySpace>> opContextA
    = std::make_shared<OperatorContextA<ValueType, ValueType, memorySpace>> 
      (colMajorA, globalSize);

  std::shared_ptr<linearAlgebra::OperatorContext<ValueType, ValueType, memorySpace>> opContextB
    = std::make_shared<OperatorContextA<ValueType, ValueType, memorySpace>> 
      (colMajorB, globalSize);

  std::shared_ptr<linearAlgebra::OperatorContext<ValueType, ValueType, memorySpace>> opContextBInv
    = std::make_shared<OperatorContextA<ValueType, ValueType, memorySpace>> 
      (colMajorBInv, globalSize);
  
  std::vector<ValueType> tolerance(numEigWantedLow + numEigWantedUp);
  for(auto &i : tolerance)
    i = solverTolerance;

  std::shared_ptr<linearAlgebra::HermitianIterativeEigenSolver<ValueType, ValueType, memorySpace>> lanczos
    = std::make_shared<linearAlgebra::LanczosExtremeEigenSolver<ValueType, ValueType, memorySpace>> 
        (100,
         numEigWantedLow,
         numEigWantedUp,
         tolerance,
         1e-8,
         mpiPatternP2P,
         linAlgOpContext,
         true,
         1);

  linearAlgebra::MultiVector<ValueType, memorySpace> eigenVectors(mpiPatternP2P,linAlgOpContext,numEigWantedLow+numEigWantedUp);
  linearAlgebra::MultiVector<ValueType, memorySpace> BxEigenVectorsProjectionToBenchmark(eigenVectors, (ValueType)0);
  std::vector<ValueType> eigenValues(numEigWantedLow+numEigWantedUp);
  lanczos->solve(*opContextA,
                  eigenValues,
                  eigenVectors,
                  true,
                  *opContextB,
                  *opContextBInv);

  std::cout << "EigenValues: ";
  for(auto i : eigenValues)
  {
    std::cout << i << ",";
  }
  std::cout << "\n";

  // the print walks entries one by one, so they are brought to the host
  std::vector<ValueType> eigenVectorsPrintHost(
    eigenVectors.locallyOwnedSize() * eigenVectors.getNumberComponents(),
    (ValueType)0.0);
  utils::MemoryTransfer<utils::MemorySpace::HOST, memorySpace>::copy(
    eigenVectorsPrintHost.size(),
    eigenVectorsPrintHost.data(),
    eigenVectors.data());

    for(size_type procId = 0 ; procId < numProcs ; procId++)
    {
    if(procId == rank)
    {
    std::cout << "EigenVectors: \n" ;
    for(size_type j = 0 ; j < eigenVectors.getNumberComponents() ; j++)
    {
      std::cout << "[";
      for(size_type i = 0 ; i < eigenVectors.locallyOwnedSize() ; i++)
      { 
        std::cout << eigenVectorsPrintHost[i*eigenVectors.getNumberComponents()+j] << ",";
      }
      std::cout << "]\n";
    }
    }
    std::cout << std::flush;
    dftefe::utils::mpi::MPIBarrier(utils::mpi::MPICommWorld);
    }

  std::vector<ValueType> eigenVectorsBenchMarkProjection(globalSize*globalSize, (ValueType)0);

  eigenVectorsBenchMark = colMajorA;
  colMajorBCopy = colMajorB;
  dftefe::linearAlgebra::blasLapack::hegv(1, 
              'V', 
              'L', 
              globalSize,
              eigenVectorsBenchMark.data(), 
              globalSize,
              colMajorBCopy.data(), 
              globalSize,
              eigenValuesBenchMark.data(),
    *dftefe::linearAlgebra::LinAlgOpContextDefaults::LINALG_OP_CONTXT_HOST);

  // eigenValuesBenchMark.resize(globalSize);
  // eigenVectorsBenchMark = colMajorA;
  // lapack::heevd('V',
  //             'L',
  //             globalSize,
  //             eigenVectorsBenchMark.data(),
  //             globalSize,
  //             eigenValuesBenchMark.data()); 	

  for(size_type procId = 0 ; procId < numProcs ; procId++)
  {
  if(procId == 0)
  {
  std::cout << "eigenValuesBenchMark: \n" ;
  for(size_type j = 0 ; j < globalSize ; j++)
  {
    std::cout << *(eigenValuesBenchMark.data()+j) << ",";
  }
  std::cout << "\n";
  // std::cout << "eigenVectorsBenchMark: \n" ;
  // for(size_type j = 0 ; j < globalSize ; j++)
  // {
  //   std::cout << "[";
  //   for(size_type i = 0 ; i < globalSize ; i++)
  //   { 
  //     std::cout << *(eigenVectorsBenchMark.data()+i*globalSize+j) << ",";
  //   }
  //   std::cout << "]\n";
  // }
  }
  std::cout << std::flush;
  dftefe::utils::mpi::MPIBarrier(utils::mpi::MPICommWorld);
  }

// check the projection error in the eigenvectors (I-XX^HB)Y < tolerance

  linearAlgebra::blasLapack::gemm<ValueType, ValueType, memorySpace>(
      'N',
      'C',
      globalSize,
      globalSize,
      globalSize,
      (ValueType)1.0,
      eigenVectorsBenchMark.data(),
      globalSize,
      eigenVectorsBenchMark.data(),
      globalSize,
      (ValueType)0.0,
      eigenVectorsBenchMarkProjection.data(),
      globalSize,
      *linAlgOpContext);

  linearAlgebra::MultiVector<ValueType, memorySpace> BxEigenVectors(mpiPatternP2P,linAlgOpContext,numEigWantedLow+numEigWantedUp);
  opContextB->apply(eigenVectors, BxEigenVectors);

      utils::MemoryStorage<ValueType, memorySpace>
        BxEigenVectorsglobal(globalSize*BxEigenVectors.getNumberComponents(),(ValueType)0.0);

        utils::MemoryTransfer<memorySpace, memorySpace>::copy(
          eigenVectors.getNumberComponents() *
            eigenVectors.locallyOwnedSize(),
          BxEigenVectorsglobal.data() +
            locallyOwnedRange.first * eigenVectors.getNumberComponents(),
          BxEigenVectors.data());

        int err = utils::mpi::MPIAllreduce<memorySpace>(
          utils::mpi::MPIInPlace,
          BxEigenVectorsglobal.data(),
          BxEigenVectorsglobal.size(),
          utils::mpi::Types<ValueType>::getMPIDatatype(),
          utils::mpi::MPISum,
          utils::mpi::MPICommWorld);

  linearAlgebra::blasLapack::gemm<ValueType, ValueType, memorySpace>(
      'N',
      'T',
      eigenVectors.getNumberComponents(),
      eigenVectors.locallyOwnedSize(),
      globalSize,
      (ValueType)1.0,
      BxEigenVectorsglobal.data(),
      eigenVectors.getNumberComponents(),
      eigenVectorsBenchMarkProjection.data()+locallyOwnedRange.first,
      globalSize,
      (ValueType)0.0,
      BxEigenVectorsProjectionToBenchmark.data(),
      eigenVectors.getNumberComponents(),
      *eigenVectors.getLinAlgOpContext());

      // for(size_type procId = 0 ; procId < numProcs ; procId++)
      // {
      // if(procId == rank)
      // {
      // std::cout << "BxEigenVectorsProjectionToBenchmark: \n" ;
      // for(size_type j = 0 ; j < eigenVectors.getNumberComponents() ; j++)
      // {
      //   std::cout << "[";
      //   for(size_type i = 0 ; i < eigenVectors.locallyOwnedSize() ; i++)
      //   { 
      //     std::cout << *(BxEigenVectorsProjectionToBenchmark.data()+i*eigenVectors.getNumberComponents()+j) << ",";
      //   }
      //   std::cout << "]\n";
      // }
      // }
      // std::cout << std::flush;
      // dftefe::utils::mpi::MPIBarrier(utils::mpi::MPICommWorld);
      // }

  // the entries are compared one by one on the host, so both multivectors
  // are brought across first; on a host run this is a plain copy
  size_type numComponentsCompared =
    BxEigenVectorsProjectionToBenchmark.getNumberComponents();
  size_type numEntriesCompared =
    BxEigenVectorsProjectionToBenchmark.locallyOwnedSize() *
    numComponentsCompared;

  std::vector<ValueType> projectionHost(numEntriesCompared, (ValueType)0.0);
  std::vector<ValueType> eigenVectorsHost(numEntriesCompared, (ValueType)0.0);

  utils::MemoryTransfer<utils::MemorySpace::HOST, memorySpace>::copy(
    numEntriesCompared,
    projectionHost.data(),
    BxEigenVectorsProjectionToBenchmark.data());

  utils::MemoryTransfer<utils::MemorySpace::HOST, memorySpace>::copy(
    numEntriesCompared,
    eigenVectorsHost.data(),
    eigenVectors.data());

  // the flag starts true and the loop can only clear it, so a mismatch
  // cannot be undone by a later entry that happens to agree
  bool isEigenVectorsSame = true;
  for(size_type i = 0; i < BxEigenVectorsProjectionToBenchmark.locallyOwnedSize(); ++i)
   {
    for(size_type j = 0 ; j < numComponentsCompared; j++)
    {
      if(std::abs(projectionHost[i*numComponentsCompared + j] -
                  eigenVectorsHost[i*numComponentsCompared + j]) >
         eigenVectorTolerance)
      {
          std::cout << "At index " << i << " component " << j
                    << " mismatch of entries\n";
          isEigenVectorsSame = false;
      }
    }
   }

/*

  // Test to see that OperatorContextA is working fine for parallel case

  linearAlgebra::MultiVector<ValueType, memorySpace> X(mpiPatternP2P,linAlgOpContext,numComponents);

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

  linearAlgebra::MultiVector<ValueType, memorySpace> Y(X, (ValueType)0.0);

  opContextA->apply(X,Y);

  for(size_type procId = 0 ; procId < numProcs ; procId++)
  {
  if(procId == rank)
  {
  std::cout << "Y: \n" ;
  for(size_type j = 0 ; j < numVec ; j++)
  {
    std::cout << "[";
    for(size_type i = 0 ; i < vecSize ; i++)
    { 
      std::cout << *(Y.data()+i*numVec+j) << ",";
    }
    std::cout << "]\n";
  }
  }
  std::cout << std::flush;
  dftefe::utils::mpi::MPIBarrier(utils::mpi::MPICommWorld);
  }

  std::vector<ValueType> Xmpireduced(globalSize*numVec,(ValueType)0.0);

  std::vector<ValueType> Ybenchmark(globalSize*numVec,(ValueType)0.0);

  std::copy (X.data(), 
              X.data()+numVec*vecSize, 
              Xmpireduced.data()+locallyOwnedRange.first*numVec);

  err = utils::mpi::MPIAllreduce<memorySpace>(
    utils::mpi::MPIInPlace,
    Xmpireduced.data(),
    Xmpireduced.size(),
    utils::mpi::Types<ValueType>::getMPIDatatype(),
    utils::mpi::MPISum,
    utils::mpi::MPICommWorld);

    linearAlgebra::blasLapack::gemm<ValueType, ValueType, memorySpace>(
        'N',
        'T',
        numVec,
        globalSize,
        globalSize,
        (ValueType)1.0,
        Xmpireduced.data(),
        numVec,
        colMajorA.data(),
        globalSize,
        (ValueType)0.0,
        Ybenchmark.data(),
        numVec,
        *X.getLinAlgOpContext());

      for(size_type procId = 0 ; procId < numProcs ; procId++)
      {
      if(procId == 0)
      {
      std::cout << "Ybenchmark: \n" ;
      for(size_type j = 0 ; j < numVec ; j++)
      {
        std::cout << "[";
        for(size_type i = 0 ; i < globalSize ; i++)
        { 
          std::cout << *(Ybenchmark.data()+i*numVec+j) << ",";
        }
        std::cout << "]\n";
      }
      }
      std::cout << std::flush;
      dftefe::utils::mpi::MPIBarrier(utils::mpi::MPICommWorld);
      }
      */

  // run test
  bool testPass = false;
  {
    // eigenValues holds the numEigWantedLow lowest followed by the
    // numEigWantedUp highest, each ascending; eigenValuesBenchMark is the
    // whole spectrum from lapack, ascending, so the two ends line up
    bool isEigenValuesSame = true;
    for(size_type i = 0 ; i < numEigWantedLow ; i++)
    {
      if(std::abs(eigenValues[i] - eigenValuesBenchMark[i]) >
         eigenValueTolerance)
        isEigenValuesSame = false;
    }
    for(size_type i = 0 ; i < numEigWantedUp ; i++)
    {
      if(std::abs(eigenValues[numEigWantedLow + i] -
                  eigenValuesBenchMark[globalSize - numEigWantedUp + i]) >
         eigenValueTolerance)
        isEigenValuesSame = false;
    }

    // a rank that fails locally must fail the whole test, so the two flags
    // are reduced over every rank before they are combined
    int localPass = (isEigenValuesSame && isEigenVectorsSame) ? 1 : 0;
    int globalPass = 0;
    utils::mpi::MPIAllreduce<utils::MemorySpace::HOST>(
      &localPass,
      &globalPass,
      1,
      utils::mpi::MPIInt,
      utils::mpi::MPIMin,
      utils::mpi::MPICommWorld);

    std::cout << std::setprecision(16)
              << "eigenvalues same " << isEigenValuesSame << " (tolerance "
              << eigenValueTolerance << "), eigenvectors same "
              << isEigenVectorsSame << " (tolerance " << eigenVectorTolerance
              << "), all ranks pass " << globalPass << "\n";

    if (globalPass == 1)
      testPass = true;
    else
      testPass = false;
  }

  if (rank == 0)
    std::cout << " test status = " << testPass << "\n" << std::flush;

  return testPass;

    }

  } // end of namespace lanczosEigenSolverTest
} // end of namespace dftefe
#endif // dftefeLanczosEigenSolverTest_h
