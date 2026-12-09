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

// What is tested: chebyshev filtered subspace iteration against a dense
// lapack solve of the same pair, complex double.

// Passes if: the largest eigenvalue error over the checked band is within
// 1e-5, and every eigenvector entry matches the benchmark projection to
// 1e-12. This is one filter pass from a fixed random start, so it is what a
// single pass delivers rather than a converged solve. The filter degree is
// 30: the amplification ratio across the band grows with degree, and at 100
// it exceeds double precision and leaves the block numerically rank
// deficient. The cut sits in the spectral gap above the wanted band rather
// than at its edge, so band top states keep an amplification advantage.

#include "ChebyshevFilteredEigenSolveTest.h"

int main()
{
#ifdef DFTEFE_WITH_MPI

  dftefe::utils::mpi::MPIInit(NULL, NULL);

  // the inputs and the expected values live here, not in the shared body,
  // so a device variant can differ in both
  const dftefe::size_type polynomialDegree            = 30;
  const double            maxEigenValueErrorTolerance = 1e-5;
  const double            eigenVectorTolerance        = 1e-12;

  bool testPass =
    dftefe::chebyshevFilteredEigenSolveTest::runTest<std::complex<double>,
      dftefe::utils::MemorySpace::HOST>(polynomialDegree,
                                        maxEigenValueErrorTolerance,
                                        eigenVectorTolerance);

  dftefe::utils::mpi::MPIFinalize();

  return testPass ? 0 : 1;
#else
  return 0;
#endif
}
