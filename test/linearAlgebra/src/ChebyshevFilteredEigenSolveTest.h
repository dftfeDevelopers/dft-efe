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
* Take few eigenvalues and eigenvectors and form a hermitian matrix
* Choose eigenvalues such that some of them lie in (a,b) and some in (b,c)
* In such cases, test the ChebyshevFilteredEigenSolver class
*/
// What is tested: chebyshev filtered subspace iteration against a dense
// lapack solve of the same pair, real double.

// Passes if: the largest eigenvalue error over the checked band is within
// 1e-5, and every eigenvector entry matches the benchmark projection to
// 1e-12. This is one filter pass from a fixed random start, so it is what a
// single pass delivers rather than a converged solve. The filter degree is
// 30: the amplification ratio across the band grows with degree, and at 100
// it exceeds double precision and leaves the block numerically rank
// deficient. The cut sits in the spectral gap above the wanted band rather
// than at its edge, so band top states keep an amplification advantage.


#include <linearAlgebra/BlasLapack.h>
#include <linearAlgebra/Defaults.h>
#include <vector>
#include <iostream>
#include <linearAlgebra/HermitianIterativeEigenSolver.h>
#include <linearAlgebra/ChebyshevFilteredEigenSolver.h>
#include <linearAlgebra/ElpaScalapackManager.h>
#include <linearAlgebra/LanczosExtremeEigenSolver.h>
#include <linearAlgebra/IdentityOperatorContext.h>
#include <linearAlgebra/OrthonormalizationFunctions.h>
#include <linearAlgebra/MultiVectorProductSpace.h>

#include <utils/TypeConfig.h>
#include <utils/Exceptions.h>
#include <utils/MPITypes.h>
#include <utils/MPIWrapper.h>
#include <utils/MPIPatternP2P.h>

#include <string>
#include <cstdlib>
#include <ctime>
#include <sstream>
#include <iomanip>
#include <cmath>


#ifndef dftefeChebyshevFilteredEigenSolveTest_h
#define dftefeChebyshevFilteredEigenSolveTest_h

#include <utils/RandNumGen.h>
#include <utils/DataTypeOverloads.h>
#include <utils/MemoryTransfer.h>
#include <complex>

namespace dftefe
{
  namespace chebyshevFilteredEigenSolveTest
  {
template <typename ValueType>
void generateHermitianPosDefColMajorMatrix(global_size_type globalSize, 
                                          int rank,
                                          std::vector<ValueType> &colMajorA)
{
  using TypeReal = typename RealType<ValueType>::Type;


  std::vector<ValueType> colMajorACopy(0);
  std::vector<ValueType> a(globalSize*globalSize, 0);
  dftefe::utils::mpi::MPIBarrier(utils::mpi::MPICommWorld);
  if(rank == 0)
  {
    utils::RandNumGen<ValueType> rng(ValueType(0.0), ValueType(1.0));
    for( global_size_type i = 0 ; i < globalSize ; i++ )
    {
      for( global_size_type j = 0 ; j < globalSize ; j++ )
      {
        a[j*globalSize + i] = rng.generate();
      }
    }

    for( global_size_type i = 0 ; i < globalSize ; i++ )
    {
      for( global_size_type j = 0 ; j < globalSize ; j++ )
      {
        colMajorA[j*globalSize + i] =
          (a[j*globalSize + i] +
           utils::conjugate(a[i*globalSize + j]))/2.0 ;
      }
    }

    colMajorACopy = colMajorA;
    std::vector<TypeReal> eigenValues(globalSize);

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
              (1 - 0.1) * ((TypeReal)std::rand() / (TypeReal)RAND_MAX ) + 0.1;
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

template <typename ValueType, utils::MemorySpace memorySpace>
void generateHermitianColMajorMatrix(const std::vector<ValueType> &colMajorB, 
                                    std::vector<typename RealType<ValueType>::Type> &eigenValues, 
                                    int rank, 
                                    std::shared_ptr<linearAlgebra::LinAlgOpContext<memorySpace>> linAlgOpContext,
                                    std::vector<ValueType> &colMajorA)
{
  using TypeReal = typename RealType<ValueType>::Type;

  // A = LQTQ^HL^H where Q consists of orthogonal vectors q_i's Q^HQ = I
  // T consists of diagonal eigenvalues \lambda_i's
  // B = LQQ^HL^H
  // Solution of A * x_i = \lambda_i B x_i
  // So, A = (LX) T (LX)^H 
  // L is the cholesky of B

  size_type globalSize = eigenValues.size();

  linearAlgebra::MultiVector<ValueType, memorySpace> Q(globalSize,
                                                globalSize,
                                                linAlgOpContext);

  linearAlgebra::MultiVector<ValueType, memorySpace> Qortho(globalSize,
                                                    globalSize,
                                                    linAlgOpContext);

  std::vector<ValueType> temp1(globalSize*globalSize, 0), temp2(globalSize*globalSize, 0);
  std::vector<ValueType> T(globalSize*globalSize, 0);
  dftefe::utils::mpi::MPIBarrier(utils::mpi::MPICommWorld);
  if(rank == 0)
  {
    std::vector<ValueType> QHost(globalSize*globalSize, (ValueType)0.0);
    for( global_size_type i = 0 ; i < globalSize ; i++ )
    {
      for( global_size_type j = 0 ; j < globalSize ; j++ )
      {
        QHost[j*globalSize + i] =
          static_cast<TypeReal>(std::rand()) / RAND_MAX;
      }
    }
    utils::MemoryTransfer<memorySpace, utils::MemorySpace::HOST>::copy(
      globalSize*globalSize, Q.data(), QHost.data());
  }

  int err = utils::mpi::MPIAllreduce<memorySpace>(
    utils::mpi::MPIInPlace,
    Q.data(),
    Q.globalSize()*Q.getNumberComponents(),
    utils::mpi::Types<ValueType>::getMPIDatatype(),
    utils::mpi::MPISum,
    utils::mpi::MPICommWorld);

    // orthogonalize the eigenvectors

    linearAlgebra::ElpaScalapackManager elpaScalaOrtho(
        utils::mpi::MPICommWorld, 1, false, 32, false);
    linearAlgebra::OrthonormalizationFunctions<ValueType, ValueType, memorySpace>
      ortho(globalSize,
            elpaScalaOrtho,
            Q.getMPIPatternP2P(),
            linAlgOpContext,
            false,
            nullptr);
    Qortho = Q;
    ortho.CholeskyGramSchmidt(Qortho);

    std::vector<ValueType> L(0);
    L = colMajorB;

    linearAlgebra::blasLapack::potrf<ValueType, memorySpace>('L', 
                                                      globalSize, 
                                                      L.data(), 
                                                      globalSize, 
                                                      *linAlgOpContext);

    for (size_type i = 0; i < globalSize; i++) // column
      {
        for (size_type j = 0; j < globalSize; j++) // row
          {
            if (i < j) // if colid < rowid i.e. upper tri
              {
                *(L.data() + j * globalSize + i) = (ValueType)0.0;
              }
          }
      }     

    // get LQortho = temp1
    linearAlgebra::blasLapack::gemm<ValueType, ValueType, memorySpace>(
      'N',
      'C',
      globalSize,
      globalSize,
      globalSize,
      (ValueType)1.0,
      L.data(),
      globalSize,
      Qortho.data(),
      globalSize,
      (ValueType)0.0,
      temp1.data(),
      globalSize,
      *linAlgOpContext);


    for( global_size_type i = 0 ; i < globalSize ; i++ )
    {
      T[i*globalSize + i] = eigenValues[i];
    }

    // get T (temp1)^H = temp2
    linearAlgebra::blasLapack::gemm<ValueType, ValueType, memorySpace>(
        'N',
        'C',
        globalSize,
        globalSize,
        globalSize,
        (ValueType)1.0,
        T.data(),
        globalSize,
        temp1.data(),
        globalSize,
        (ValueType)0.0,
        temp2.data(),
        globalSize,
        *linAlgOpContext);

    // get temp1 * temp2 = A
    linearAlgebra::blasLapack::gemm<ValueType, ValueType, memorySpace>(
        'N',
        'N',
        globalSize,
        globalSize,
        globalSize,
        (ValueType)1.0,
        temp1.data(),
        globalSize,
        temp2.data(),
        globalSize,
        (ValueType)0.0,
        colMajorA.data(),
        globalSize,
        *linAlgOpContext);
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

//Restriction : a<b<c
template <typename TypeReal>
void  
getEigenValuesInRange(TypeReal a, TypeReal b, TypeReal c, global_size_type globalSize, bool isLowestEigenValueDegenerate, std::vector<TypeReal> &eigenValues)
{
  eigenValues.resize(0);
  global_size_type midIndex = (global_size_type)(globalSize*0.5);
  global_size_type count = 0;
  while(count < midIndex)
  {
    TypeReal val = (b - a) * ((TypeReal)std::rand() / RAND_MAX ) + a;
    if(std::find(std::begin(eigenValues),std::end(eigenValues),val) == std::end(eigenValues)) {
        eigenValues.push_back(val);
        count++;
    }
  }
  count = 0;
  while(count < globalSize-midIndex)
  {
    TypeReal val = (c - b) * ((TypeReal)std::rand() / RAND_MAX ) + b;
    if(std::find(std::begin(eigenValues),std::end(eigenValues),val) == std::end(eigenValues)) {
        eigenValues.push_back(val);
        count++;
    }
  }
  std::sort(eigenValues.begin(), eigenValues.end());
  if(isLowestEigenValueDegenerate)
  {
    eigenValues[1] = eigenValues[0];
  }
}


    //
    // The test body, written once. A configuration supplies its own value
    // type, memory space, filter degree and tolerances.
    //
    template <typename ValueType, utils::MemorySpace memorySpace>
    bool
    runTest(const size_type polynomialDegree,
            const double    maxEigenValueErrorTolerance,
            const double    eigenVectorTolerance)
    {
  using TypeReal = typename RealType<ValueType>::Type;

  std::shared_ptr<linearAlgebra::LinAlgOpContext<memorySpace>> linAlgOpContext =
    std::make_shared<linearAlgebra::LinAlgOpContext<memorySpace>>();

  // Get the number of processes
  int numProcs;
  utils::mpi::MPICommSize(utils::mpi::MPICommWorld, &numProcs);

  // Get the rank of the process
  int rank;
  utils::mpi::MPICommRank(utils::mpi::MPICommWorld, &rank);

  size_type numOwnedIndices = 100;
  size_type maxNumGhostIndices = 50;
  TypeReal a = -10;
  TypeReal b = 10;
  TypeReal c = 100;
  // getEigenValuesInRange puts globalSize/2 eigenvalues below b, and b is the
  // filter's wanted-spectrum bound, so the subspace has to hold that whole
  // band. The lowest 40 are the ones the dense solve is matched against.
  size_type numWantedEigenValues = 50;
  size_type numCheckedEigenValues = 40;
 
  // a fixed seed, so a failure means a regression rather than an unlucky
  // draw. The accuracy floor of this generalized solve goes as cond(B)^2 and
  // a fresh matrix each run moves the error by orders of magnitude.
  std::srand(42*(rank+1));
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

  std::vector<ValueType> colMajorA(globalSize*globalSize, 0.0), colMajorB(globalSize*globalSize, 0.0);
  std::vector<TypeReal> eigenValues(0);

  getEigenValuesInRange(a, b, c, globalSize, false, eigenValues);

  generateHermitianPosDefColMajorMatrix(globalSize, rank, colMajorB);
  generateHermitianColMajorMatrix(colMajorB, eigenValues, rank, linAlgOpContext, colMajorA);

  std::vector<ValueType> colMajorBInv(0);
  colMajorBInv = colMajorB;
  linearAlgebra::blasLapack::inverse<ValueType, memorySpace>((size_type)globalSize, colMajorBInv.data(), *linAlgOpContext);

  std::cout << "eigenValues: ";
  for(auto i : eigenValues)
  {
    std::cout << i << ",";
  }
  std::cout << "\n";
  
  std::shared_ptr<linearAlgebra::OperatorContext<ValueType, ValueType, memorySpace>> opContextA
    = std::make_shared<OperatorContextA<ValueType, ValueType, memorySpace>> 
      (colMajorA, globalSize);

  std::shared_ptr<linearAlgebra::OperatorContext<ValueType, ValueType, memorySpace>> opContextB
    = std::make_shared<OperatorContextA<ValueType, ValueType, memorySpace>> 
      (colMajorB, globalSize);

  std::shared_ptr<linearAlgebra::OperatorContext<ValueType, ValueType, memorySpace>> opContextBInv
    = std::make_shared<OperatorContextA<ValueType, ValueType, memorySpace>> 
      (colMajorBInv, globalSize);

  std::vector<double> tol = {1e-6,1e-6};
  std::shared_ptr<linearAlgebra::LanczosExtremeEigenSolver<ValueType, ValueType, memorySpace>> lanczos
    = std::make_shared<linearAlgebra::LanczosExtremeEigenSolver<ValueType, ValueType, memorySpace>> 
        (100,
         1,
         1,
         tol,
         1e-8,
         mpiPatternP2P,
         linAlgOpContext,
         true,
         1);

  linearAlgebra::MultiVector<ValueType, memorySpace> eigenVectorsLanczos;
  std::vector<TypeReal> eigenValuesLanczos(2);
  lanczos->solve(*opContextA,
                  eigenValuesLanczos,
                  eigenVectorsLanczos,
                  false,
                  *opContextB,
                  *opContextBInv);

  std::vector<TypeReal> diagonal(0), subDiagonal(0);
  lanczos->getTridiagonalMatrix(diagonal, subDiagonal);
  TypeReal residual = subDiagonal[subDiagonal.size()-1];

  for(size_type procId = 0 ; procId < numProcs ; procId++)
  {
  if(procId == 0)
  {
  std::cout << "eigenValuesLanczos: \n" ;
  for(size_type j = 0 ; j < 2 ; j++)
  {
    std::cout << *(eigenValuesLanczos.data()+j) << ",";
  }
  std::cout<<"\n";
  }
  std::cout << std::flush;
  dftefe::utils::mpi::MPIBarrier(utils::mpi::MPICommWorld);
  }      
  std::cout << "residual: \n"<<residual<<"\n" ;        

  // the cut belongs in the gap above the wanted band, not at its edge: a
  // state just below the edge gets almost no amplification over an unwanted
  // one, and that is what limits the top of the checked range
  double wantedSpectrumUpperBound =
    0.5 * (eigenValues[numWantedEigenValues - 1] +
           eigenValues[numWantedEigenValues]);

  std::cout << "wantedSpectrumUpperBound: "<<wantedSpectrumUpperBound<<std::endl;
  // the solver reads numSpaces and numVectorsPerSpace off this object, so a
  // plain MultiVector leaves it reading past the end
  linearAlgebra::MultiVectorProductSpace<ValueType, memorySpace> eigenSubspaceGuess(mpiPatternP2P,linAlgOpContext,1,numWantedEigenValues);

  dftefe::utils::mpi::MPIBarrier(utils::mpi::MPICommWorld);

    // the guess lives in memorySpace, so it is drawn on the host and
    // staged across; on a host run this is a plain copy
    std::vector<ValueType> guessHost(
      eigenSubspaceGuess.locallyOwnedSize() * numWantedEigenValues,
      (ValueType)0.0);
    for( global_size_type i = 0 ; i < eigenSubspaceGuess.locallyOwnedSize() ; i++ )
    {
      for( global_size_type j = 0 ; j < numWantedEigenValues ; j++ )
      {
        guessHost[i*numWantedEigenValues + j] =
          static_cast<TypeReal>(std::rand()) / RAND_MAX;
      }
    }
    utils::MemoryTransfer<memorySpace, utils::MemorySpace::HOST>::copy(
      guessHost.size(), eigenSubspaceGuess.data(), guessHost.data());

  eigenSubspaceGuess.updateGhostValues();

  linearAlgebra::ElpaScalapackManager elpaScala(utils::mpi::MPICommWorld,
      numProcs, false, 32, false);
  // without this the process grid is never built and the block size reaches
  // ScaLAPACK as zero
  elpaScala.processGridELPASetup(numWantedEigenValues);

  std::shared_ptr<linearAlgebra::HermitianIterativeEigenSolver<ValueType, ValueType, memorySpace>> chfsi
    = std::make_shared<linearAlgebra::ChebyshevFilteredEigenSolver<ValueType, ValueType, memorySpace>>
                          (eigenValuesLanczos[0],
                           wantedSpectrumUpperBound,
                           eigenValuesLanczos[1]+residual,
                           // the filter amplifies the band bottom harder than
                           // the band top, and too large a degree pushes that
                           // spread past double precision, which leaves the
                           // block numerically rank deficient
                           polynomialDegree,
                           1e-14,
                           mpiPatternP2P,
                           linAlgOpContext,
                           elpaScala,
                           false,
                           numWantedEigenValues,
                           // the filtered block is orthonormalized before
                           // the Rayleigh Ritz step rather than handed to the
                           // generalized solve
                           false,
                           linearAlgebra::OrthogonalizationType::MULTIPASS_CGS);

  std::vector<TypeReal>             eigenValuesCHFSI(numWantedEigenValues);
  linearAlgebra::MultiVectorProductSpace<ValueType, memorySpace> eigenVectorsCHFSI(eigenSubspaceGuess);

  linearAlgebra::EigenSolverError err = chfsi->solve(*opContextA,
              eigenValuesCHFSI,
              eigenVectorsCHFSI,
              true,
              *opContextB,
              *opContextBInv);

  std::cout << err.msg << "\n";

  std::vector<ValueType> eigenVectorsBenchMark(globalSize*globalSize, (ValueType)0);
  std::vector<TypeReal> eigenValuesBenchMark(globalSize, (TypeReal)0);

  eigenVectorsBenchMark = colMajorA;
  std::vector<ValueType> colMajorBCopy(0);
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

// check the eigenvalues against the dense solve of the same pair

  // the error grows towards the top of the band, so the whole checked range
  // is scanned and the worst one reported. Stopping at the first failure
  // says nothing about how far off the rest are.
  // one filter pass from a fixed random start, so this is what a single
  // pass delivers rather than a converged solve
  bool      isEigenValuesSame = true;
  double    maxEigenValueError = 0.0;
  size_type maxEigenValueErrorId = 0;
  for(size_type j = 0 ; j < numCheckedEigenValues ; j++)
  {
    double err = std::fabs(*(eigenValuesCHFSI.data()+j) -
                           *(eigenValuesBenchMark.data()+j));
    if(err > maxEigenValueError)
    {
      maxEigenValueError = err;
      maxEigenValueErrorId = j;
    }
  }

  std::cout << std::setprecision(16) << "Largest eigenvalue error is "
            << maxEigenValueError << " at index " << maxEigenValueErrorId
            << ", where chfsi gives "
            << *(eigenValuesCHFSI.data()+maxEigenValueErrorId)
            << " and lapack gives "
            << *(eigenValuesBenchMark.data()+maxEigenValueErrorId) << "\n"
            << std::flush;

  // one filter pass from a random start, with no buffer above the wanted
  // band, so this is what a single pass delivers rather than a converged
  // solve. The seed is fixed, so the bound only absorbs BLAS differences.
  if(maxEigenValueError > maxEigenValueErrorTolerance)
  {
    std::ostringstream stream;
    stream << std::setprecision(16) << "Eigenvalue " << maxEigenValueErrorId
           << " is " << *(eigenValuesCHFSI.data()+maxEigenValueErrorId)
           << " from chfsi and "
           << *(eigenValuesBenchMark.data()+maxEigenValueErrorId)
           << " from lapack";
    std::string msg = stream.str();
    std::cout << msg << "\n";
    isEigenValuesSame = false;
  }

  if(isEigenValuesSame)
  {
    std::cout << "Hurray!! EigenValues are same from lapack and chfsi.\n";
  }

  for(size_type procId = 0 ; procId < numProcs ; procId++)
  {
  if(procId == 0)
  {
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

  std::vector<ValueType> eigenVectorsBenchMarkProjection(globalSize*globalSize, (ValueType)0);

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

  linearAlgebra::MultiVector<ValueType, memorySpace> BxEigenVectors(mpiPatternP2P,linAlgOpContext,numWantedEigenValues);
  opContextB->apply(eigenVectorsCHFSI, BxEigenVectors);

      utils::MemoryStorage<ValueType, memorySpace>
        BxEigenVectorsglobal(globalSize*BxEigenVectors.getNumberComponents(),(ValueType)0.0);

        utils::MemoryTransfer<memorySpace, memorySpace>::copy(
          eigenVectorsCHFSI.getNumberComponents() *
            eigenVectorsCHFSI.locallyOwnedSize(),
          BxEigenVectorsglobal.data() +
            locallyOwnedRange.first *
              eigenVectorsCHFSI.getNumberComponents(),
          BxEigenVectors.data());

        int mpierr = utils::mpi::MPIAllreduce<memorySpace>(
          utils::mpi::MPIInPlace,
          BxEigenVectorsglobal.data(),
          BxEigenVectorsglobal.size(),
          utils::mpi::Types<ValueType>::getMPIDatatype(),
          utils::mpi::MPISum,
          utils::mpi::MPICommWorld);

  linearAlgebra::MultiVector<ValueType, memorySpace> BxEigenVectorsProjectionToBenchmark(eigenVectorsCHFSI, (ValueType)0);

  linearAlgebra::blasLapack::gemm<ValueType, ValueType, memorySpace>(
      'N',
      'T',
      eigenVectorsCHFSI.getNumberComponents(),
      eigenVectorsCHFSI.locallyOwnedSize(),
      globalSize,
      (ValueType)1.0,
      BxEigenVectorsglobal.data(),
      eigenVectorsCHFSI.getNumberComponents(),
      eigenVectorsBenchMarkProjection.data()+locallyOwnedRange.first,
      globalSize,
      (ValueType)0.0,
      BxEigenVectorsProjectionToBenchmark.data(),
      eigenVectorsCHFSI.getNumberComponents(),
      *eigenVectorsCHFSI.getLinAlgOpContext());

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

  // the entries are compared one by one on the host, so both blocks are
  // brought across first; on a host run this is a plain copy
  size_type numComponentsCompared =
    BxEigenVectorsProjectionToBenchmark.getNumberComponents();
  size_type numEntriesCompared =
    BxEigenVectorsProjectionToBenchmark.locallyOwnedSize() *
    numComponentsCompared;
  std::vector<ValueType> projectionHost(numEntriesCompared, (ValueType)0.0);
  std::vector<ValueType> eigenVectorsHost(numEntriesCompared,
                                          (ValueType)0.0);
  utils::MemoryTransfer<utils::MemorySpace::HOST, memorySpace>::copy(
    numEntriesCompared,
    projectionHost.data(),
    BxEigenVectorsProjectionToBenchmark.data());
  utils::MemoryTransfer<utils::MemorySpace::HOST, memorySpace>::copy(
    numEntriesCompared,
    eigenVectorsHost.data(),
    eigenVectorsCHFSI.data());

  bool isEigenVectorsSame = true;
  for(size_type i = 0; i < BxEigenVectorsProjectionToBenchmark.locallyOwnedSize(); ++i)
   {
    for(size_type j = 0 ; j < BxEigenVectorsProjectionToBenchmark.getNumberComponents(); j++)
    {
      if(std::abs(projectionHost[i*numComponentsCompared + j] -
                  eigenVectorsHost[i*numComponentsCompared + j]) >
         eigenVectorTolerance)
      {
          std::string msg = "At index " + std::to_string(i) +
                            " mismatch of entries";
          std::cout << msg << "\n";
          isEigenVectorsSame = false;
      }
    }
   }

   if(isEigenVectorsSame)
   {
    std::cout << "Hurray!! EigenVectors are same from lapack and lanczos.\n";
   }

  // run test
  bool testPass = false;
  {
    std::cout << std::setprecision(16)
              << "eigenvalues same " << isEigenValuesSame
              << " (largest error " << maxEigenValueError << ", tolerance "
              << maxEigenValueErrorTolerance << "), eigenvectors same "
              << isEigenVectorsSame << "\n";

    if (isEigenValuesSame && isEigenVectorsSame)
      testPass = true;
    else
      testPass = false;
  }

  std::cout << " test status = " << testPass << "\n" << std::flush;

  return testPass;

    }

  } // end of namespace chebyshevFilteredEigenSolveTest
} // end of namespace dftefe
#endif // dftefeChebyshevFilteredEigenSolveTest_h
