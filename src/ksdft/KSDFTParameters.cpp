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

    SolverMode
    readSolverMode(const utils::JsonReader &json)
    {
      const std::string name = json.getString("Mode/solverMode", "GS");

      if (name == "GS")
        return SolverMode::GS;
      if (name == "FDForceCheck")
        return SolverMode::FDForceCheck;

      utils::throwException(false,
                            "Unknown \"Mode/solverMode\" \"" + name +
                              "\". Expected one of GS, FDForceCheck.");
      return SolverMode::GS;
    }

    void
    readFDForceParameters(const utils::JsonReader &json,
                          FDForceParameters &      paramsOut)
    {
      const std::vector<double> &atomIds =
        json.getDoubleArray("FDCheck/atomIds");
      const std::vector<double> &dims = json.getDoubleArray("FDCheck/dims");

      utils::throwException(!atomIds.empty() && !dims.empty(),
                            "\"FDCheck/atomIds\" and \"FDCheck/dims\" must "
                            "each name at least one entry, since together "
                            "they choose the force components to evaluate.");

      paramsOut.atomIds.resize(atomIds.size());
      for (size_type i = 0; i < atomIds.size(); i++)
        {
          utils::throwException(atomIds[i] >= 0.0,
                                "\"FDCheck/atomIds\" entries must not be "
                                "negative.");
          paramsOut.atomIds[i] = (size_type)atomIds[i];
        }

      paramsOut.dims.resize(dims.size());
      for (size_type i = 0; i < dims.size(); i++)
        {
          utils::throwException(dims[i] >= 0.0 && dims[i] < 3.0,
                                "\"FDCheck/dims\" entries must be 0, 1 or 2.");
          paramsOut.dims[i] = (size_type)dims[i];
        }

      paramsOut.gridSize = json.getDouble("FDCheck/gridSize");
      utils::throwException(paramsOut.gridSize > 0.0,
                            "\"FDCheck/gridSize\" must be positive: it is "
                            "the displacement the energies are differenced "
                            "over.");

      paramsOut.stencil = json.getInt("FDCheck/stencil", 5);
      utils::throwException(paramsOut.stencil == 3 || paramsOut.stencil == 5 ||
                              paramsOut.stencil == 7,
                            "\"FDCheck/stencil\" must be 3, 5 or 7.");

      // the space group is derived from the reference positions, so a
      // displaced configuration is not described by it
      utils::throwException(
        !json.getBool("KPointInfo/useGroupSymmetry", false),
        "\"Mode/solverMode\" FDForceCheck displaces an atom, which breaks "
        "the symmetry \"KPointInfo/useGroupSymmetry\" reduced the k-points "
        "by. Turn useGroupSymmetry off for a finite difference check.");
    }

    void
    readOutputParameters(const utils::JsonReader &json,
                         OutputParameters &       paramsOut)
    {
      paramsOut.computeForces = json.getBool("Output/computeForces", false);
      paramsOut.computeStress = json.getBool("Output/computeStress", false);
      paramsOut.writeSummary = json.getBool("Output/writeSummary", false);

      utils::throwException(!paramsOut.computeForces,
                            "\"Output/computeForces\" is not implemented. "
                            "Use \"Mode/solverMode\" FDForceCheck for a "
                            "finite difference force.");
      utils::throwException(!paramsOut.computeStress,
                            "\"Output/computeStress\" is not implemented.");
    }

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

      paramsOut.startingWaveFunction =
        json.getString("EigenSolver/startingWaveFunction", "RANDOM");
      utils::throwException(paramsOut.startingWaveFunction == "RANDOM" ||
                              paramsOut.startingWaveFunction == "ATOMIC",
                            "\"EigenSolver/startingWaveFunction\" must be "
                            "RANDOM or ATOMIC.");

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
