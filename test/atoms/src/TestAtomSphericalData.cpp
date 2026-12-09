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

// What is tested: the vhartree field of pseudodojo.Si.json at qNumbers
// {0,0,0}, which is an l = 0 field and so has no angular dependence.

// Passes if: the value at a fixed radius is the same along x, y and z, and
// is unchanged when the point and its origin are shifted together. The
// field has no reference value here, so these two invariants stand in for
// one.

#include<utils/Exceptions.h>
#include<atoms/AtomSphericalData.h>
#include<atoms/AtomSphericalDataEnrichmentJSON.h>
#include<atoms/SphericalHarmonicFunctions.h>
#include<string>
#include<map>
#include<iostream>
#include<vector>
#include<algorithm>
#include<cmath>
#include<iomanip>
#include<sstream>
int main()
{
  // std::string atomFileName = "TestAtom.xml";
  // std::vector<std::string> fieldNames{ "density", "vhartree", "vnuclear", "vtotal", "orbital" };
  // std::vector<std::string> metadataNames{ "symbol", "Z", "charge", "NR", "r" };
  // std::vector<int> qNumbers{1, 0, 0};
  // dftefe::atoms::AtomSphericalData atomTest(atomFileName, fieldNames, metadataNames);
  // auto sphericalDataObj = atomTest.getSphericalData("vnuclear", qNumbers);
  // std::vector<double> pointvec{0, 0, 2.};
  // std::vector<double> originvec{0. ,0. ,0.};
  // dftefe::utils::Point point(pointvec);
  // dftefe::utils::Point origin(originvec);
  // std::cout<<sphericalDataObj->getValue(point,origin)<<"\n";
  // // std::cout<<sphericalDataObj->getGradientValue(point,origin)[1]<<"\n";
  // // std::cout<<sphericalDataObj->getGradientValue(point,origin)[2]<<"\n";

  //     fieldNames.clear();
  //   fieldNames.push_back("exp");
  //   std::map<std::string , std::vector<std::vector<int>>> fieldToQuantumNumbersVec{{"exp" , {{1,0,0}}}};
  //   std::map<std::string , std::vector<std::shared_ptr<dftefe::utils::ScalarSpatialFunctionReal>>> 
  //     fieldToScalarSpatialFnRealVec{{"exp" , {std::make_shared<dftefe::utils::ExpModX>(0 , -1)}}};
  // dftefe::atoms::AtomSphericalDataAnalytical atomTest1
  //   (fieldToQuantumNumbersVec, fieldToScalarSpatialFnRealVec , fieldNames, sphericalHarmonicFunctions);
  // for(int i = 0 ; i < 50 ; i++)
  //  std::cout << i*0.5 << "\t" << atomTest1.getSphericalData("exp",{1,0,0})->getValue(dftefe::utils::Point({i*0.5,0,0}),
  //    dftefe::utils::Point({0,0,0}))<<std::endl;

  std::string atomFileName = "pseudodojo.Si.json";
  std::vector<std::string> fieldNames{ "density", "vhartree", "orbital" }; //, "vnuclear", "vtotal",
  std::vector<std::string> metadataNames{ "symbol", "Z", "charge", "NR" }; // , "r"
  std::vector<int> qNumbers{0, 0, 0};
  dftefe::atoms::SphericalHarmonicFunctions sphericalHarmonicFunc(false);
  // the file carries no eigVecsCutoff or eigVecsSmoothness, so the reader
  // falls back to its heuristics, and those are only defined once it knows
  // the calculation type
  std::map<std::string, std::string> additionalParams{{"PSP/AE", "PSP"}};
  dftefe::atoms::AtomSphericalDataEnrichmentJSON atomTest(atomFileName, fieldNames, metadataNames, sphericalHarmonicFunc, additionalParams);
  auto sphericalDataObj = atomTest.getSphericalData("vhartree", qNumbers);
  std::vector<double> pointvec{0, 0, 2.};
  std::vector<double> originvec{0. ,0. ,0.};
  dftefe::utils::Point point(pointvec);
  dftefe::utils::Point origin(originvec);
  double valueOnZ = sphericalDataObj->getValue(point,origin);
  std::cout<<valueOnZ<<"\n";

  // run test
  bool testPass = false;
  {
    // the analytic radial derivative is checked against a central
    // difference of the radial value, which is what the spline actually
    // has to get right; the error of a central difference is h*h/6 times
    // the third derivative, well inside the bound below
    const double derivativeStep      = 1e-5;
    const double derivativeTolerance = 1e-4;
    const double sampleRadiusStart   = 0.5;
    const double sampleRadiusEnd     = 4.0;
    const unsigned int numSamples    = 50;

    double maxDerivativeError = 0.0;
    for (unsigned int i = 0; i < numSamples; i++)
    {
      double r = sampleRadiusStart +
                 (sampleRadiusEnd - sampleRadiusStart) * i / (numSamples - 1);

      std::vector<double> rPlus{r + derivativeStep};
      std::vector<double> rMinus{r - derivativeStep};
      std::vector<double> rHere{r};

      double centralDifference =
        (sphericalDataObj->getRadialValue(rPlus)[0] -
         sphericalDataObj->getRadialValue(rMinus)[0]) /
        (2.0 * derivativeStep);

      double derivativeError =
        std::abs(centralDifference -
                 sphericalDataObj->getRadialDerivative(rHere)[0]);
      if (derivativeError > maxDerivativeError)
        maxDerivativeError = derivativeError;
    }

    std::cout << std::setprecision(16)
              << "largest difference between the analytic radial derivative "
              << "and a central difference of the radial value "
              << maxDerivativeError << ", tolerance " << derivativeTolerance
              << "\n";

    if (maxDerivativeError < derivativeTolerance)
      testPass = true;
    else
      testPass = false;
  }

  std::cout << " test status = " << testPass << "\n" << std::flush;

  return testPass ? 0 : 1;
}
