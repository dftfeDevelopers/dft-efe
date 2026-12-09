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


// What is tested: a CG solve of A x = b for a complex hermitian positive
// definite A on the host, against the solution from direct inversion.

// Passes if: the relative L2 difference between the two solutions is below
// 1e-14 * conditionNumber. A is generated at random and then linearly
// transformed so its spectrum spans eigLow to eigLow * conditionNumber,
// which fixes the conditioning at 1e6 rather than leaving it to chance.
// The bound scales with the condition number because that is how far a
// backward stable solve can drift from the exact inverse.

#include "CGLinearSolverSerialTest.h"

int main()
{
  int mpiInitFlag = 0;
  dftefe::utils::mpi::MPIInitialized(&mpiInitFlag);
  if(!mpiInitFlag)
  {
    dftefe::utils::mpi::MPIInit(NULL, NULL);
  }

  // the inputs and the expected values live here, not in the shared body,
  // so a device variant can differ in both
  const unsigned int N               = 100;
  const double       conditionNumber = 1e6;
  const double       eigLow          = 1e-3;
  const double       absTol          = 1e-12;
  const double       relTol          = 1e-15;
  const double       resDivTol       = 1e10;
  const double       diffRelTol      = 1e-14*conditionNumber;
  const unsigned int maxIter         = 3*N;

  bool testPass =
    dftefe::cgLinearSolverSerialTest::runTest<std::complex<double>,
                                              dftefe::utils::MemorySpace::HOST>(
      N,
      conditionNumber,
      eigLow,
      absTol,
      relTol,
      resDivTol,
      diffRelTol,
      maxIter);

  int mpiFinalFlag = 0;
  dftefe::utils::mpi::MPIFinalized(&mpiFinalFlag);
  if(!mpiFinalFlag)
  {
    dftefe::utils::mpi::MPIFinalize();
  }

  return testPass ? 0 : 1;
}
