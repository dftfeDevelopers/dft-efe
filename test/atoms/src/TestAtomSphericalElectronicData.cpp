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

// What is tested: the xml reader of AtomSphericalElectronicData, read back
// from TestAtom.xml.

// Passes if: the symbol, atomic number, charge and radial points returned
// match the ones in the file, and the density and orbital fields hold the
// number of entries the file declares.

#include<utils/Exceptions.h>
#include<atoms/AtomSphericalElectronicData.h>
#include<string>
#include<iostream>
#include<sstream>
#include<iomanip>
#include<vector>
#include<cmath>

int main()
{
  std::string atomFileName = "TestAtom.xml";
  dftefe::atoms::AtomSphericalElectronicData atomTest(atomFileName);

  std::vector<double> radialPoints = atomTest.getRadialPoints();

  // run test
  bool testPass = false;
  {
    const std::string         symbolExpected          = "foo";
    const double              atomicNumberExpected    = 10.0;
    const double              chargeExpected          = 0.0;
    const unsigned int        numRadialPointsExpected = 5;
    const std::vector<double> radialPointsExpected    =
      {0.0, 1.1, 2.2, 3.3, 4.4};
    const unsigned int        numDensityExpected      = 1;
    const unsigned int        numOrbitalExpected      = 3;
    const double              tolerance               = 1e-12;

    bool radialPointsMatch =
      (radialPoints.size() == numRadialPointsExpected);
    for (unsigned int i = 0; i < radialPoints.size() &&
                             i < radialPointsExpected.size(); i++)
    {
      if (std::abs(radialPoints[i] - radialPointsExpected[i]) >= tolerance)
        radialPointsMatch = false;
    }

    std::cout << std::setprecision(16)
              << "symbol " << atomTest.getSymbol()
              << " expected " << symbolExpected
              << ", atomic number " << atomTest.getAtomicNumber()
              << " expected " << atomicNumberExpected
              << ", charge " << atomTest.getCharge()
              << " expected " << chargeExpected
              << ", radial points match " << radialPointsMatch
              << ", density entries " << atomTest.getDensityData().size()
              << " expected " << numDensityExpected
              << ", orbital entries " << atomTest.getOrbitalData().size()
              << " expected " << numOrbitalExpected << "\n";

    if (atomTest.getSymbol() == symbolExpected &&
        std::abs(atomTest.getAtomicNumber() - atomicNumberExpected) <
          tolerance &&
        std::abs(atomTest.getCharge() - chargeExpected) < tolerance &&
        radialPointsMatch &&
        atomTest.getDensityData().size() == numDensityExpected &&
        atomTest.getOrbitalData().size() == numOrbitalExpected)
      testPass = true;
    else
      testPass = false;
  }

  std::cout << " test status = " << testPass << "\n" << std::flush;

  return testPass ? 0 : 1;
}
