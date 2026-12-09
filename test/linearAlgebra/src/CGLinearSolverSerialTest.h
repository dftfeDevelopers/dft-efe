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

/*
 * @brief This example tests the linear Conjugate Gradient (CG) algorithm for 
 * a real symmetric positive definite matrix on the HOST (CPU). 
 * We create a random symmetric positive definite matrix and constrain its 
 * condition number to a pre-defined value. The size of the matrix and its 
 * pre-defined condition number are hard-coded at the beginning of the main() 
 * function. Further, the various tolerances for the CG solver are also 
 * hard-coded at the beginning of the main() function.
 * The test case is hardcoded for single vector case and NOT FOR MULTIVECTOR.
 */


#include <iomanip>
#include <stdexcept>
#include <cmath>
#include <memory>
#include <algorithm>
#include <linearAlgebra/BlasLapack.h>
#include <linearAlgebra/Vector.h>
#include <linearAlgebra/CGLinearSolver.h>
#include <linearAlgebra/LapackAPIWrapper.h>
#include <linearAlgebra/LinearSolverFunction.h>
#include <utils/MPITypes.h>
#include <utils/RandNumGen.h>

#ifndef dftefeCGLinearSolverSerialTest_h
#define dftefeCGLinearSolverSerialTest_h

#include <utils/MemoryTransfer.h>
#include <cmath>
#include <complex>
#include <iomanip>

namespace dftefe
{
  namespace cgLinearSolverSerialTest
  {

namespace 
{
  template <typename T>
    std::string
    toStringWithPrecision(const T a_value, const int n)
    {
      std::ostringstream out;
      out.precision(n);
      out << std::fixed << a_value;
      return out.str();
    }

  template <typename T>
  void inverse(T* A, int N)
  {
    int *IPIV = new int[N];

    linearAlgebra::blasLapack::lapackWrapper::getrf<T>(N, N, A, N, IPIV);
    linearAlgebra::blasLapack::lapackWrapper::getri<T>(N, A, N, IPIV);

    delete[] IPIV;
  }

  template <typename T>
  void getEigenvalues(T * A, double * eigs, int N)
  {
    linearAlgebra::blasLapack::lapackWrapper::heevd<T>('N', 'U', N, A, N,
                                                            eigs);
  }

  template <typename T>
    inline T
    conjugate(const T &x)
    {
      return std::conj(x);
    }

  template <>
    inline double
    conjugate(const double &x)
    {
      return x;
    }

  template <>
    inline float
    conjugate(const float &x)
    {
      return x;
    }


  template<typename T>
    void
    linearTransformMatrix(std::vector<T> & A, const T a, const T b, int N)
    {
      for(unsigned int i = 0; i < N; ++i)
      {
        for(unsigned int j = 0; j < N; ++j)
	{
	  A[i*N+j] *= a;
	}
	A[i*N+i] += b;
      }
    }

  template <typename T>
    class RandMatHermitianPositiveDefiniteMatGen
    {
      public:
	RandMatHermitianPositiveDefiniteMatGen(const unsigned int N):
	  d_A(N*N, T(0.0))
      {
	std::vector<T> BMat(N*N);
        std::vector<T> BTMat(N*N);
        // random symmetrix matrix
        utils::RandNumGen<T> rng(T(0.0), T(1.0));
        for(unsigned int i = 0; i < N; ++i)
        {
          for(unsigned int j = 0; j < N; ++j)
          {
            const T x = rng.generate(); 
            BMat[i*N + j] = x;
            BTMat[j*N+i] =  conjugate(x);
          }
	}
	
	// Create a positive semi-definite matrix 
        // A = B^* B (i.e., B-adjoint times B)
        // Use dgemms to accelerate this
        for(unsigned int i = 0; i < N; ++i)
        {
          for(unsigned int j = 0; j < N; ++j)
          {
            for (unsigned int k = 0 ; k < N ; ++k)
            {
              d_A[i*N + j] += BTMat[i*N+k] * BMat[k*N+j];
            }
          }
	}
      }
	
	std::vector<T> getA() const 
	{
	  return d_A;
	}

      private:
	std::vector<T> d_A;
    };

  //
  // A test OperatorContext for Ax
  //
  template <typename ValueTypeOperator,
	   typename ValueTypeOperand,
	   utils::MemorySpace memorySpace>
	     class OperatorContextA: public linearAlgebra::OperatorContext<ValueTypeOperator, ValueTypeOperand ,memorySpace>
	   {
	     public:
	       OperatorContextA(const std::vector<ValueTypeOperator> & A, const unsigned int N):
		 d_N(N),
		 d_A(A)
	     {
	     }

	       void
		 apply(linearAlgebra::MultiVector<ValueTypeOperand, memorySpace> &x,
		     linearAlgebra::MultiVector<linearAlgebra::blasLapack::scalar_type<ValueTypeOperator, ValueTypeOperand>,
		     memorySpace> &                        y, bool updateGhostX = false, bool updateGhostY = false) const override 
		 {
		   using ValueType = linearAlgebra::blasLapack::scalar_type<ValueTypeOperator, ValueTypeOperand>;
		   y.setValue(ValueType());

		   // d_A lives on the host, so the product is formed there
		   // and the operands are staged across; on a host run
		   // these are plain copies
		   std::vector<ValueTypeOperand> xHost(d_N,
		                                       ValueTypeOperand(0.0));
		   std::vector<ValueType> yHost(d_N, ValueType(0.0));
		   utils::MemoryTransfer<utils::MemorySpace::HOST,
		                         memorySpace>::copy(d_N,
		                                            xHost.data(),
		                                            x.data());

		   for(unsigned int i = 0; i < d_N; ++i)
		   {
		     for(unsigned int j = 0; j < d_N; ++j)
		       yHost[i] += d_A[i*d_N+j]*xHost[j];
		   }

		   utils::MemoryTransfer<memorySpace,
		                         utils::MemorySpace::HOST>::copy(
		     d_N, y.data(), yHost.data());
		 }

	     private:
	       unsigned int d_N;
	       std::vector<ValueTypeOperator> d_A;
	   };// end of clas OperatorContextA

  //
  // A test OperatorContext for Jacobi preconditioner
  //
  template <typename ValueTypeOperator,
	   typename ValueTypeOperand,
	   utils::MemorySpace memorySpace>
	     class OperatorContextJacobiPC: public linearAlgebra::OperatorContext<ValueTypeOperator, ValueTypeOperand, memorySpace>
	   {
	     public:
	       OperatorContextJacobiPC(const std::vector<ValueTypeOperator> & diag):
		 d_N(diag.size()),
		 d_diag(diag)
	     {}

	       void
		 apply(linearAlgebra::MultiVector<ValueTypeOperand, memorySpace> &x,
		     linearAlgebra::MultiVector<linearAlgebra::blasLapack::scalar_type<ValueTypeOperator, ValueTypeOperand>,
		     memorySpace> &                        y, bool updateGhostX = false, bool updateGhostY = false) const override 
		 {
		   using ValueType = linearAlgebra::blasLapack::scalar_type<ValueTypeOperator, ValueTypeOperand>;
		   y.setValue(ValueType(0.0));

		   // d_diag lives on the host, as in the matvec above
		   std::vector<ValueTypeOperand> xHost(d_N,
		                                       ValueTypeOperand(0.0));
		   std::vector<ValueType> yHost(d_N, ValueType(0.0));
		   utils::MemoryTransfer<utils::MemorySpace::HOST,
		                         memorySpace>::copy(d_N,
		                                            xHost.data(),
		                                            x.data());

		   for(unsigned int i = 0; i < d_N; ++i)
		     yHost[i] = (1.0/d_diag[i])*xHost[i];

		   utils::MemoryTransfer<memorySpace,
		                         utils::MemorySpace::HOST>::copy(
		     d_N, y.data(), yHost.data());
		 }

	     private:
	       unsigned int d_N;
	       std::vector<ValueTypeOperator> d_diag;
	   };// end of clas OperatorContextA

  //
  // A test LinearSovlerFunction
  //
  template <typename ValueTypeOperator,
	   typename ValueTypeOperand,
	   utils::MemorySpace memorySpace>
	     class LinearSolverFunctionTest: public linearAlgebra::LinearSolverFunction<ValueTypeOperator, ValueTypeOperand, memorySpace>
	   {
	     public:
	       using ValueType = linearAlgebra::blasLapack::scalar_type<ValueTypeOperator, ValueTypeOperand>;

	     public:
	       LinearSolverFunctionTest(const std::vector<ValueTypeOperator> & A, const std::vector<ValueType> & b, const unsigned int N, 
		   std::shared_ptr<linearAlgebra::LinAlgOpContext<memorySpace>> laoc ):
		 d_N(N),
		 d_x(static_cast<dftefe::size_type>(N),
		     static_cast<dftefe::size_type>(1),
		     laoc,
		     ValueType(0.0)),
		 d_b(static_cast<dftefe::size_type>(N),
		     static_cast<dftefe::size_type>(1),
		     laoc,
		     ValueType(0.0))
	     {
	       d_AxContext = std::make_shared<OperatorContextA<ValueTypeOperator, ValueTypeOperand, memorySpace>>(A,N);
	       std::vector<ValueTypeOperator> diag(N,ValueTypeOperator(0.0));
	       for(unsigned int i = 0; i < N; ++i)
		 diag[i] = A[i*N+i];
	       d_PCContext = std::make_shared<OperatorContextJacobiPC<ValueTypeOperator, ValueTypeOperand, memorySpace>>(diag);

	       utils::MemoryTransfer<memorySpace,
	                             utils::MemorySpace::HOST>::copy(
		 N, d_b.data(), b.data());
	     }

	       ~LinearSolverFunctionTest() = default;

	       const linearAlgebra::OperatorContext<ValueTypeOperator,
		     ValueTypeOperand,
		     memorySpace> &
		       getAxContext() const override 
		       {
			 return *d_AxContext;

		       }

	       const linearAlgebra::OperatorContext<ValueTypeOperator,
		     ValueTypeOperand,
		     memorySpace> &
		       getPCContext() const override 
		       {
			 return *d_PCContext;
		       }

	       void
		 setSolution(const linearAlgebra::MultiVector<ValueTypeOperand, memorySpace> &x) override 
		 {
		   d_x =x;
		 }

	       void
		 getSolution(linearAlgebra::MultiVector<
                  ValueTypeOperand, memorySpace> &solution) override 
		 {
		   solution = d_x;
		 }


	      const  linearAlgebra::MultiVector<ValueType, memorySpace> &
		 getRhs() const override 
		 {
		   return d_b;
		 }

	      const linearAlgebra::MultiVector<ValueTypeOperand, memorySpace> &
		 getInitialGuess() const override   
		 {
		   //linearAlgebra::MultiVector<ValueTypeOperand, memorySpace> z(d_x, 0.0);
		   return d_x;
		 }

	       const utils::mpi::MPIComm &
		 getMPIComm() const override 
		 {
		   return utils::mpi::MPICommSelf;
		 }

	     private:
	       unsigned int d_N;
	       std::shared_ptr<linearAlgebra::OperatorContext<ValueTypeOperator, ValueTypeOperand, memorySpace>> d_AxContext;
	       std::shared_ptr<linearAlgebra::OperatorContext<ValueTypeOperator, ValueTypeOperand, memorySpace>> d_PCContext;
	       linearAlgebra::MultiVector<ValueTypeOperand, memorySpace> d_x;
	       linearAlgebra::MultiVector<ValueType, memorySpace> d_b;


	   }; // end of clas LinearSolverFunctionTest


}// end of local namespace  


    //
    // The test body, written once. A configuration supplies its own value
    // type, memory space, matrix size, conditioning and tolerances.
    //
    template <typename ValueType, utils::MemorySpace memorySpace>
    bool
    runTest(const unsigned int N,
            const double       conditionNumber,
            const double       eigLow,
            const double       absTol,
            const double       relTol,
            const double       resDivTol,
            const double       diffRelTol,
            const unsigned int maxIter)
    {
  // the highest eigenvalue follows from the lowest and the conditioning
  const double eigHigh = eigLow*conditionNumber;


  std::shared_ptr<dftefe::linearAlgebra::LinAlgOpContext
    <memorySpace>> laoc = 
    std::make_shared<dftefe::linearAlgebra::LinAlgOpContext
    <memorySpace>>();

  //
  // create random symmetric positive definite matrix
  //
  RandMatHermitianPositiveDefiniteMatGen<ValueType> rMatGen(N);
  std::vector<ValueType> A = rMatGen.getA();


  // evaluate the eigenvalues of A
  std::vector<ValueType> ACopy(A);
  std::vector<double> eigs(N);
  getEigenvalues(&ACopy[0], &eigs[0], N);
  std::sort(eigs.begin(), eigs.end());
  double eig1 = eigs[0];
  double eig2 = eigs[N-1];

  // linearly transform A to map the eigenvalues to eigLow and eigHigh
  const ValueType alpha = (ValueType)((eigLow-eigHigh)/(eig1-eig2));
  const ValueType beta =
    (ValueType)((eigHigh*eig1 - eigLow*eig2)/(eig1-eig2));
  linearTransformMatrix(A, alpha, beta, N);
 
  ACopy = A;
  getEigenvalues(&ACopy[0], &eigs[0], N);
  std::sort(eigs.begin(), eigs.end());
  eig1 = eigs[0];
  eig2 = eigs[N-1];
  
  std::vector<ValueType> b(N,0.0);
  utils::RandNumGen<ValueType> rng(0.0, 1.0);
  for(unsigned int i = 0; i < N; ++i)
    b[i] = rng.generate();

  // find the solution to Ax=b by direct inversion 
  std::vector<ValueType> AInv(A);
  inverse(AInv.data(), N);
  std::vector<ValueType> x(N,0.0);
  for(unsigned int i = 0; i < N; ++i)
  {
    for(unsigned int j = 0; j < N; ++j)
      x[i] += AInv[i*N + j]*b[j];
  }

  // find the solution to Ax=b by CG linear solve
  LinearSolverFunctionTest<ValueType, ValueType, memorySpace> lsf(A, b, N, laoc);
  linearAlgebra::CGLinearSolver<ValueType, ValueType, memorySpace> cgls(maxIter, absTol, relTol, resDivTol, linearAlgebra::LinearAlgebraProfiler()); 
  linearAlgebra::LinearSolverError err = cgls.solve(lsf);
  
  linearAlgebra::MultiVector<ValueType, memorySpace> xcg;
  lsf.getSolution(xcg);
  const linearAlgebra::MultiVector<ValueType, memorySpace> & bVec = lsf.getRhs();
  const std::vector<double> bNorm = bVec.l2Norms();
  // the entries are compared on the host, so the solution is brought
  // across first; on a host run this is a plain copy
  std::vector<ValueType> xcgHost(N, (ValueType)0.0);
  utils::MemoryTransfer<utils::MemorySpace::HOST, memorySpace>::copy(
    N, xcgHost.data(), xcg.data());

  double diffRelL2 = 0.0;
  for(unsigned int i = 0; i < N; ++i)
  {
    diffRelL2 += pow(std::abs(x[i] - xcgHost[i]), 2.0);
    std::cout << x[i] << " , " << xcgHost[i] <<"\n";
  }

  diffRelL2 = sqrt(diffRelL2)/bNorm[0];
  // run test
  bool testPass = false;
  {
    std::cout << std::setprecision(16)
              << "relative L2 difference " << diffRelL2 << " tolerance "
              << diffRelTol << "\n";

    if (diffRelL2 < diffRelTol)
      testPass = true;
    else
      testPass = false;
  }

  std::cout << " test status = " << testPass << "\n" << std::flush;

  return testPass;

    }

  } // end of namespace cgLinearSolverSerialTest
} // end of namespace dftefe
#endif // dftefeCGLinearSolverSerialTest_h
