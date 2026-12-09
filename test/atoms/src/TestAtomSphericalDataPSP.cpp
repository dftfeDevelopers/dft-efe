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
 * @author Avirup Sircar
 */

// What is tested: the vlocal field of Cu.upf, which has z_valence 19 on a
// radial grid reaching 14.91.

// Passes if: r times vlocal is the same at two large radii. Past its cutoff
// the local pseudopotential is the bare coulomb tail of the valence charge,
// so r*vlocal settles to a constant; comparing two radii avoids depending
// on that constant or on whether the reader converts rydberg to hartree.

 #include<utils/Exceptions.h>
 #include<atoms/AtomSphericalDataPSP.h>
 #include<atoms/SphericalHarmonicFunctions.h>
 #include<string>
 #include<iostream>
 #include<cmath>
 #include<iomanip>
 #include<sstream>
 int main()
 {
  const double radiusInner = 10.0;
  const double radiusOuter = 14.0;

  std::string atomFileName = "Cu.upf";
  const dftefe::atoms::SphericalHarmonicFunctions sphericalHarmonicFunctions(false);
  std::vector<std::string> fieldNames{}; // "vlocal", "beta", "pswfc", "nlcc", "rhoatom"
  std::vector<std::string> metadataNames = dftefe::atoms::AtomSphDataPSPDefaults::METADATANAMES;
  dftefe::atoms::AtomSphericalDataPSP atomTest(atomFileName, fieldNames, metadataNames, sphericalHarmonicFunctions);
  atomTest.addFieldName("vlocal");
  for(int i = 0 ; i < 50 ; i++)
   std::cout << i*0.5 << "\t" << atomTest.getSphericalData("vlocal",{0,0,0})->getValue(dftefe::utils::Point({0,0,0}),
     dftefe::utils::Point({i*0.5,0,0}))<<std::endl;

  double vlocalInner = atomTest.getSphericalData("vlocal",{0,0,0})->getValue(
    dftefe::utils::Point({0,0,0}),
    dftefe::utils::Point({radiusInner,0,0}));
  double vlocalOuter = atomTest.getSphericalData("vlocal",{0,0,0})->getValue(
    dftefe::utils::Point({0,0,0}),
    dftefe::utils::Point({radiusOuter,0,0}));

  // run test
  bool testPass = false;
  {
    const double tailTolerance = 1e-4;

    const double tailInner = radiusInner * vlocalInner;
    const double tailOuter = radiusOuter * vlocalOuter;
    const double tailError =
      (std::abs(tailInner) > 1e-30) ?
        std::abs(tailOuter - tailInner) / std::abs(tailInner) : 1.0;

    std::cout << std::setprecision(16)
              << "r times vlocal is " << tailInner << " at r = "
              << radiusInner << " and " << tailOuter << " at r = "
              << radiusOuter << ", relative difference " << tailError
              << ", tolerance " << tailTolerance << "\n";

    if (std::abs(tailInner) > 1e-30 && tailError < tailTolerance)
      testPass = true;
    else
      testPass = false;
  }

  std::cout << " test status = " << testPass << "\n" << std::flush;

  return testPass ? 0 : 1;
}
 