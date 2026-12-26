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


#include <basis/BasisParameters.h>
#include <utils/Exceptions.h>
#include <algorithm>

namespace dftefe
{
  namespace basis
  {
    const std::vector<std::string> &
    basisDataStorageNames()
    {
      // the optional ones are not here: each exists only on a route the
      // parameter file selects
      static const std::vector<std::string> names{"TotalChargeStiffnessMatrix",
                                                  "NuclearChargeRhs",
                                                  "ElectronicChargeRhs",
                                                  "KineticHamiltonian",
                                                  "ElectrostaticsHamiltonian",
                                                  "EXCHamiltonian"};
      return names;
    }

    void
    defaultQuadratureRule(const BasisType       basisType,
                          const bool            isPseudopotential,
                          const bool            isDeltaRhoPoissonSolve,
                          const bool            isNumericalNuclearSolve,
                          const bool            isTCIPoissonEnabled,
                          const std::string &   storageName,
                          const MeshParameters &meshParams,
                          quadrature::QuadratureRuleParameters &paramsOut)
    {
      // every field is set, since the reader compares two specs field by
      // field and one left over would keep them from sharing a container
      paramsOut.family  = quadrature::QuadratureFamily::GAUSS_SUBDIVIDED;
      paramsOut.order1D = 0;
      paramsOut.copies  = 1;
      paramsOut.functionNames.resize(0);
      paramsOut.baseFamily        = quadrature::QuadratureFamily::GAUSS;
      paramsOut.baseOrder1D       = 0;
      paramsOut.absTolerance      = 0.0;
      paramsOut.relTolerance      = 0.0;
      paramsOut.integralThreshold = 0.0;

      // the numerical nuclear solve integrates the nuclear charge over
      // again, so its two storages take the rules of the ones they repeat
      const std::string name =
        storageName == "NuclChargeStiffnessMatrixNumSol" ?
          "TotalChargeStiffnessMatrix" :
          (storageName == "NuclChargeRhsNumSol" ? "NuclearChargeRhs" :
                                                  storageName);

      // the total potential stiffness matrix sits on a plain Gauss rule
      // whenever the total potential basis is classical, which it is for
      // a classical run and for the delta rho route of an enriched one
      if (name == "TotalChargeStiffnessMatrix" &&
          (basisType == BasisType::CFE || isDeltaRhoPoissonSolve))
        {
          paramsOut.family  = quadrature::QuadratureFamily::GAUSS;
          paramsOut.order1D = meshParams.feOrderElectrostatics + 1;
          return;
        }

      //
      // classical basis, all electron
      //
      if (basisType == BasisType::CFE && !isPseudopotential)
        {
          if (name == "NuclearChargeRhs")
            paramsOut.order1D = 30;
          else if (name == "ElectronicChargeRhs")
            paramsOut.order1D = 10;
          else if (name == "KineticHamiltonian")
            paramsOut.order1D = 10;
          else if (name == "ElectrostaticsHamiltonian")
            paramsOut.order1D = 10;
          else if (name == "EXCHamiltonian")
            paramsOut.order1D = 10;
          else
            utils::throwException(false,
                                  "No default quadrature for the basis data "
                                  "storage \"" +
                                    storageName +
                                    "\" on a classical all electron run.");
          return;
        }

      //
      // classical basis, pseudopotential
      //
      if (basisType == BasisType::CFE && isPseudopotential)
        {
          if (name == "NuclearChargeRhs")
            paramsOut.order1D = 30;
          else if (name == "ElectronicChargeRhs")
            paramsOut.order1D = 10;
          else if (name == "KineticHamiltonian")
            paramsOut.order1D = 10;
          else if (name == "ElectrostaticsHamiltonian")
            paramsOut.order1D = 10;
          else if (name == "EXCHamiltonian")
            paramsOut.order1D = 10;
          else if (name == "AtomCenterNonLocalOperator")
            paramsOut.order1D = 20;
          else
            utils::throwException(false,
                                  "No default quadrature for the basis data "
                                  "storage \"" +
                                    storageName +
                                    "\" on a classical pseudopotential run.");
          return;
        }

      //
      // enriched basis, pseudopotential
      //
      if (basisType == BasisType::ORTHO_EFE && isPseudopotential)
        {
          if (name == "TotalChargeStiffnessMatrix")
            paramsOut.order1D = 16;
          else if (name == "NuclearChargeRhs")
            paramsOut.order1D = 20;
          else if (name == "ElectronicChargeRhs")
            paramsOut.order1D = 12;
          else if (name == "KineticHamiltonian")
            paramsOut.order1D = 16;
          else if (name == "ElectrostaticsHamiltonian")
            paramsOut.order1D = 12;
          else if (name == "EXCHamiltonian")
            paramsOut.order1D = 12;
          else if (name == "AtomCenterNonLocalOperator")
            paramsOut.order1D = 20;
          else
            utils::throwException(false,
                                  "No default quadrature for the basis data "
                                  "storage \"" +
                                    storageName +
                                    "\" on an enriched pseudopotential run.");
          return;
        }

      //
      // enriched basis, all electron: the grid refines around the cusp
      //

      // what the grid refines against is a property of the route rather
      // than of any one storage
      paramsOut.functionNames.resize(
        4 + (isDeltaRhoPoissonSolve ? (isTCIPoissonEnabled ? 0 : 1) : 2) +
        (isNumericalNuclearSolve ? 2 : 0));
      size_type iFunction                  = 0;
      paramsOut.functionNames[iFunction++] = "orbitalSq";
      paramsOut.functionNames[iFunction++] = "gradOrbitalSq";
      paramsOut.functionNames[iFunction++] = "vExtTimesOrbitalSq";
      paramsOut.functionNames[iFunction++] = "bTimesVSmear";

      // with TCI data the products of phi_at with b and rho_at come from
      // the splines, so the grid does not refine for them
      if (isDeltaRhoPoissonSolve && !isTCIPoissonEnabled)
        paramsOut.functionNames[iFunction++] = "bPlusRhoTimesVTotal";
      else if (!isDeltaRhoPoissonSolve)
        {
          paramsOut.functionNames[iFunction++] = "vTotalSq";
          paramsOut.functionNames[iFunction++] = "gradVTotalSq";
        }

      if (isNumericalNuclearSolve)
        {
          paramsOut.functionNames[iFunction++] = "vSmearSq";
          paramsOut.functionNames[iFunction++] = "gradVSmearSq";
        }

      paramsOut.family            = quadrature::QuadratureFamily::ADAPTIVE;
      paramsOut.baseFamily        = quadrature::QuadratureFamily::GAUSS;
      paramsOut.absTolerance      = 1e-4;
      paramsOut.relTolerance      = 1e-4;
      paramsOut.integralThreshold = 1e-4;

      // the total potential stiffness matrix only reaches here on the
      // direct route, where its base order matches the others unless the
      // eigensolve order runs past the electrostatics one
      if (name == "TotalChargeStiffnessMatrix")
        paramsOut.baseOrder1D = meshParams.feOrderElectrostatics + 1;
      else if (name == "NuclearChargeRhs")
        paramsOut.baseOrder1D = std::max(meshParams.feOrderEigenSolve,
                                         meshParams.feOrderElectrostatics + 1);
      else if (name == "ElectronicChargeRhs")
        paramsOut.baseOrder1D = std::max(meshParams.feOrderEigenSolve,
                                         meshParams.feOrderElectrostatics + 1);
      else if (name == "KineticHamiltonian")
        paramsOut.baseOrder1D = std::max(meshParams.feOrderEigenSolve,
                                         meshParams.feOrderElectrostatics + 1);
      else if (name == "ElectrostaticsHamiltonian")
        paramsOut.baseOrder1D = std::max(meshParams.feOrderEigenSolve,
                                         meshParams.feOrderElectrostatics + 1);
      else if (name == "EXCHamiltonian")
        paramsOut.baseOrder1D = std::max(meshParams.feOrderEigenSolve,
                                         meshParams.feOrderElectrostatics + 1);
      else
        utils::throwException(false,
                              "No default quadrature for the basis data "
                              "storage \"" +
                                storageName +
                                "\" on an enriched all electron run.");
    }

    void
    readMeshParameters(const utils::JsonReader &json, MeshParameters &paramsOut)
    {
      paramsOut.feOrderElectrostatics =
        json.getInt("Mesh/feOrderElectrostatics");
      paramsOut.feOrderEigenSolve = json.getInt("Mesh/feOrderEigenSolve");

      paramsOut.radiusAtAtom       = json.getDouble("Mesh/radiusAtAtom");
      paramsOut.meshSizeAtAtom     = json.getDouble("Mesh/meshSizeAtAtom");
      paramsOut.radiusAroundAtom   = json.getDouble("Mesh/radiusAroundAtom");
      paramsOut.meshSizeAroundAtom = json.getDouble("Mesh/meshSizeAroundAtom");
    }

    void
    readBasisParameters(const utils::JsonReader &json,
                        BasisParameters &        paramsOut)
    {
      const std::string basisType = json.getString("Basis/basisType");

      if (basisType == "CFE")
        paramsOut.basisType = BasisType::CFE;
      else if (basisType == "OrthoEFE")
        paramsOut.basisType = BasisType::ORTHO_EFE;
      else
        utils::throwException(false,
                              "Unknown basis type \"" + basisType +
                                "\" at \"Basis/basisType\". Expected CFE or "
                                "OrthoEFE.");
    }

    void
    readQuadratureParameters(
      const utils::JsonReader &json,
      const BasisType          basisType,
      const MeshParameters &   meshParams,
      const bool               isPseudopotential,
      const bool               isDeltaRhoPoissonSolve,
      const bool               isNumericalNuclearSolve,
      const bool               isTCIPoissonEnabled,
      std::map<std::string, quadrature::QuadratureRuleParameters>
        &quadParamsOut)
    {
      quadParamsOut.clear();

      // each optional storage exists only on the route its flag selects,
      // so naming one on another route leaves the entry unused
      const size_type numOptional =
        (isPseudopotential ? 1 : 0) + (isNumericalNuclearSolve ? 2 : 0);

      std::vector<std::string> names(basisDataStorageNames().size() +
                                     numOptional);
      size_type                iName = 0;
      for (const std::string &name : basisDataStorageNames())
        {
          names[iName] = name;
          iName++;
        }
      if (isPseudopotential)
        {
          names[iName] = "AtomCenterNonLocalOperator";
          iName++;
        }
      if (isNumericalNuclearSolve)
        {
          names[iName] = "NuclChargeStiffnessMatrixNumSol";
          iName++;
          names[iName] = "NuclChargeRhsNumSol";
          iName++;
        }

      for (const std::string &name : names)
        {
          quadrature::QuadratureRuleParameters defaults;
          defaultQuadratureRule(basisType,
                                isPseudopotential,
                                isDeltaRhoPoissonSolve,
                                isNumericalNuclearSolve,
                                isTCIPoissonEnabled,
                                name,
                                meshParams,
                                defaults);

          quadrature::readQuadratureRuleParameters(json,
                                                   "Quadrature/" + name,
                                                   defaults,
                                                   quadParamsOut[name]);

          // a rule of n points is exact to degree 2n-1 and the operators
          // reach 2*feOrder, so fewer than feOrder + 1 under-integrates;
          // an adaptive base is exempt, being only where refining starts
          if (quadParamsOut[name].family !=
              quadrature::QuadratureFamily::ADAPTIVE)
            {
              const size_type feOrder =
                (name == "TotalChargeStiffnessMatrix" ||
                 name == "NuclearChargeRhs" || name == "ElectronicChargeRhs" ||
                 name == "NuclChargeStiffnessMatrixNumSol" ||
                 name == "NuclChargeRhsNumSol") ?
                  meshParams.feOrderElectrostatics :
                  meshParams.feOrderEigenSolve;

              utils::throwException(
                quadParamsOut[name].order1D >= feOrder + 1,
                "The quadrature for \"" + name + "\" has order1D = " +
                  std::to_string(quadParamsOut[name].order1D) +
                  ", below the " + std::to_string(feOrder + 1) +
                  " points a finite element order of " +
                  std::to_string(feOrder) +
                  " needs. Set \"Quadrature/" + name +
                  "/order1D\" to at least " + std::to_string(feOrder + 1) +
                  ".");
            }
        }
    }

    void
    readKPointParameters(const utils::JsonReader &json,
                         const size_type          dim,
                         KPointParameters &       paramsOut)
    {
      paramsOut.samplingPoints.resize(dim);
      paramsOut.samplingShift.resize(dim);

      if (json.hasKey("KPointInfo/samplingPoints"))
        {
          const std::vector<double> &points =
            json.getDoubleArray("KPointInfo/samplingPoints");
          utils::throwException(points.size() == dim,
                                "\"KPointInfo/samplingPoints\" must hold " +
                                  std::to_string(dim) +
                                  " entries, one per "
                                  "dimension.");
          for (size_type i = 0; i < dim; i++)
            {
              utils::throwException(points[i] >= 1.0,
                                    "\"KPointInfo/samplingPoints\" entries "
                                    "must be at least 1.");
              paramsOut.samplingPoints[i] = (size_type)points[i];
            }
        }
      else
        {
          for (size_type i = 0; i < dim; i++)
            paramsOut.samplingPoints[i] = 1;
        }

      // booleans come back from getDoubleArray as 0 or 1
      if (json.hasKey("KPointInfo/samplingShift"))
        {
          const std::vector<double> &shift =
            json.getDoubleArray("KPointInfo/samplingShift");
          utils::throwException(shift.size() == dim,
                                "\"KPointInfo/samplingShift\" must hold " +
                                  std::to_string(dim) +
                                  " entries, one per "
                                  "dimension.");
          for (size_type i = 0; i < dim; i++)
            paramsOut.samplingShift[i] = (shift[i] != 0.0);
        }
      else
        {
          for (size_type i = 0; i < dim; i++)
            paramsOut.samplingShift[i] = false;
        }

      paramsOut.useGroupSymmetry =
        json.getBool("KPointInfo/useGroupSymmetry", false);
      paramsOut.useTimeReversalSymmetry =
        json.getBool("KPointInfo/useTimeReversalSymmetry", false);
      paramsOut.kPointRuleFile =
        json.getString("KPointInfo/kPointRuleFile", "");
    }

  } // end of namespace basis
} // end of namespace dftefe
