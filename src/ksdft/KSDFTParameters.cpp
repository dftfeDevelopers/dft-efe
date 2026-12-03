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


#include <ksdft/KSDFTParameters.h>
#include <utils/Exceptions.h>

namespace dftefe
{
  namespace ksdft
  {
    namespace
    {
      linearAlgebra::OrthogonalizationType
      orthoTypeFromString(const std::string &name, const std::string &path)
      {
        if (name == "CHOLESKY_GRAMSCHMIDT")
          return linearAlgebra::OrthogonalizationType::CHOLESKY_GRAMSCHMIDT;
        if (name == "MULTIPASS_CGS")
          return linearAlgebra::OrthogonalizationType::MULTIPASS_CGS;
        if (name == "MULTIPASS_LOWDIN")
          return linearAlgebra::OrthogonalizationType::MULTIPASS_LOWDIN;

        utils::throwException(false,
                              "Unknown orthogonalization type \"" + name +
                                "\" at \"" + path +
                                "\". Expected one of "
                                "CHOLESKY_GRAMSCHMIDT, MULTIPASS_CGS, "
                                "MULTIPASS_LOWDIN.");
        return linearAlgebra::OrthogonalizationType::CHOLESKY_GRAMSCHMIDT;
      }
    } // end of anonymous namespace

    void
    readSCFParameters(const utils::JsonReader &json, SCFParameters &paramsOut)
    {
      paramsOut.maxSCFIter = json.getInt("SCF/maxSCFIter");
      paramsOut.scfDensityResidualNormTolerance =
        json.getDouble("SCF/scfDensityResidualNormTolerance");
      paramsOut.mixingHistory   = json.getInt("SCF/mixingHistory");
      paramsOut.mixingParameter = json.getDouble("SCF/mixingParameter");

      paramsOut.isAdaptiveAndersonMixingParameter =
        json.getBool("SCF/isAdaptiveAndersonMixingParameter", false);
      paramsOut.evaluateEnergyEverySCF =
        json.getBool("SCF/evaluateEnergyEverySCF", false);
    }

    void
    readEigenSolverParameters(const utils::JsonReader &json,
                              EigenSolverParameters &  paramsOut)
    {
      paramsOut.numWantedEigenvalues =
        json.getInt("EigenSolver/numWantedEigenvalues");
      paramsOut.eigenSolveResidualTolerance =
        json.getDouble("EigenSolver/eigenSolveResidualTolerance");
      paramsOut.smearingTemperature =
        json.getDouble("EigenSolver/smearingTemperature");

      // the filter pass cap is a safety stop rather than an accuracy
      // setting, so it defaults to the largest value in use
      paramsOut.maxChebyshevFilterPass =
        json.getInt("EigenSolver/maxChebyshevFilterPass", 100);
      paramsOut.chebyshevPolynomialDegree =
        json.getInt("EigenSolver/chebyshevPolynomialDegree", 0);

      paramsOut.fermiEnergyTolerance =
        json.getDouble("EigenSolver/fermiEnergyTolerance", 1e-8);
      paramsOut.fracOccupancyTolerance =
        json.getDouble("EigenSolver/fracOccupancyTolerance", 1e-3);

      paramsOut.isGHEP = json.getBool("EigenSolver/isGHEP", true);
      paramsOut.orthoType =
        orthoTypeFromString(json.getString("EigenSolver/orthoType",
                                           "CHOLESKY_GRAMSCHMIDT"),
                            "EigenSolver/orthoType");

      // consumed only inside the !isGHEP branches of
      // ChebyshevFilteredEigenSolver, so it would otherwise be ignored
      utils::throwException(
        !paramsOut.isGHEP || !json.hasKey("EigenSolver/orthoType"),
        "\"EigenSolver/orthoType\" has no effect when "
        "\"EigenSolver/isGHEP\" is true, because the generalized problem "
        "carries the overlap matrix instead of orthogonalizing. Remove "
        "orthoType, or set isGHEP to false.");
    }

    void
    readXCParameters(const utils::JsonReader &json, XCParameters &paramsOut)
    {
      paramsOut.functional = json.getString("XC/functional", "GGA-PBE");
    }

  } // end of namespace ksdft
} // end of namespace dftefe
