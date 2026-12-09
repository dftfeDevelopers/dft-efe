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

// What is tested: the Lanczos extreme eigensolver on a generalised
// hermitian problem A x = lambda B x, against a dense lapack solve of the
// same pair, real double on the host.

// Passes if: on every rank, the lowest and highest eigenvalues match the
// corresponding ends of the lapack spectrum, and the eigenvectors match the
// benchmark projection. The solver is asked to converge each wanted
// eigenvalue to 1e-4, so the eigenvalue check allows 1e-3, an order of
// magnitude beyond the solver's own tolerance; a tighter bound would be
// testing luck rather than convergence. The eigenvectors come from a
// projection identity rather than a solve, so they are held to 1e-12.
// The matrix is 50x50 so that the krylov subspace the solver is given is
// smaller than the problem, which is the regime lanczos is meant for.

#include "LanczosEigenSolverTest.h"

int main()
{
#ifdef DFTEFE_WITH_MPI

  dftefe::utils::mpi::MPIInit(NULL, NULL);

  // the inputs and the expected values live here, not in the shared body,
  // so a complex or device variant can differ in both
  const dftefe::size_type numOwnedIndices      = 50;
  const dftefe::size_type maxNumGhostIndices   = 3;
  const dftefe::size_type numEigWantedLow      = 1;
  const dftefe::size_type numEigWantedUp       = 1;
  const double            solverTolerance      = 1e-4;
  const double            eigenValueTolerance  = 1e-3;
  const double            eigenVectorTolerance = 1e-12;

  bool testPass =
    dftefe::lanczosEigenSolverTest::runTest<double,
                                            dftefe::utils::MemorySpace::HOST>(
      numOwnedIndices,
      maxNumGhostIndices,
      numEigWantedLow,
      numEigWantedUp,
      solverTolerance,
      eigenValueTolerance,
      eigenVectorTolerance);

  dftefe::utils::mpi::MPIFinalize();

  return testPass ? 0 : 1;
#else
  return 0;
#endif
}
