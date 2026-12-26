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


#include <basis/BasisSetup.h>
#include <basis/CFEBasisDofHandlerDealii.h>
#include <basis/CFEBDSOnTheFlyComputeDealii.h>
#include <basis/CFEBasisDataStorageDealii.h>
#include <basis/EFEBasisDofHandlerDealii.h>
#include <basis/EFEBDSOnTheFlyComputeDealii.h>
#include <basis/EFEBasisDataStorageDealii.h>
#include <basis/TriangulationDealiiParallel.h>
#include <basis/LinearCellMappingDealii.h>
#include <basis/GenerateMesh.h>
#include <basis/SpglibWrapper.h>
#include <basis/ParentToChildCellsManagerDealii.h>
#include <basis/CFEOverlapOperatorContext.h>
#include <basis/CFEOverlapInverseOpContextGLL.h>
#include <basis/OrthoEFEOverlapOperatorContext.h>
#include <basis/OEFEAtomBlockOverlapInvOpContextGLL.h>
#include <atoms/AtomSevereFunction.h>
#include <cmath>
#include <quadrature/QuadratureRuleGauss.h>
#include <quadrature/QuadratureRuleGLL.h>
#include <quadrature/QuadratureRuleGaussIterated.h>
#include <linearAlgebra/Defaults.h>
#include <basis/Defaults.h>
#include <utils/Exceptions.h>
#include <utils/MPIWrapper.h>
#include <utils/Timer.h>
#include <utils/ConditionalOStream.h>
#include <utils/ScalarZeroFunctionReal.h>
#include <iostream>
#include <complex>
#include <type_traits>

namespace dftefe
{
  namespace basis
  {
    template <typename ValueTypeElectrostaticsCoeff,
              typename ValueTypeElectrostaticsBasis,
              typename ValueTypeWaveFunctionCoeff,
              typename ValueTypeWaveFunctionBasis,
              utils::MemorySpace memorySpace,
              size_type          dim>
    const std::vector<std::string> &
    BasisSetup<ValueTypeElectrostaticsCoeff,
               ValueTypeElectrostaticsBasis,
               ValueTypeWaveFunctionCoeff,
               ValueTypeWaveFunctionBasis,
               memorySpace,
               dim>::quadratureNames()
    {
      return basisDataStorageNames();
    }

    template <typename ValueTypeElectrostaticsCoeff,
              typename ValueTypeElectrostaticsBasis,
              typename ValueTypeWaveFunctionCoeff,
              typename ValueTypeWaveFunctionBasis,
              utils::MemorySpace memorySpace,
              size_type          dim>
    std::shared_ptr<const quadrature::QuadratureRuleContainer>
    BasisSetup<ValueTypeElectrostaticsCoeff,
               ValueTypeElectrostaticsBasis,
               ValueTypeWaveFunctionCoeff,
               ValueTypeWaveFunctionBasis,
               memorySpace,
               dim>::getQuadratureRuleContainer(const std::string &storageName)
      const
    {
      const auto iter = d_quadratureRuleContainers.find(storageName);
      utils::throwException(iter != d_quadratureRuleContainers.end(),
                            "No quadrature was built for the basis data "
                            "storage \"" +
                              storageName + "\".");
      return iter->second;
    }

    template <typename ValueTypeElectrostaticsCoeff,
              typename ValueTypeElectrostaticsBasis,
              typename ValueTypeWaveFunctionCoeff,
              typename ValueTypeWaveFunctionBasis,
              utils::MemorySpace memorySpace,
              size_type          dim>
    BasisSetup<ValueTypeElectrostaticsCoeff,
               ValueTypeElectrostaticsBasis,
               ValueTypeWaveFunctionCoeff,
               ValueTypeWaveFunctionBasis,
               memorySpace,
               dim>::
      BasisSetup(
        const MeshParameters & meshParams,
        const BasisParameters &basisParams,
        const std::map<std::string, quadrature::QuadratureRuleParameters>
          &                              quadParams,
        const KPointParameters &         kPointParams,
        const double                     rc,
        const size_type                  maxFieldBlock,
        const bool                       isDeltaRhoPoissonSolve,
        const bool                       isSpinPolarized,
        const atoms::AtomicSystemSetup & atomicSystem,
        const std::vector<utils::Point> &domainVectors,
        const std::vector<bool> &        isPeriodicFlags,
        std::shared_ptr<linearAlgebra::LinAlgOpContext<memorySpace>>
                                   linAlgOpContext,
        const utils::mpi::MPIComm &comm)
      : d_basisType(basisParams.basisType)
      , d_maxFieldBlock(maxFieldBlock)
      , d_isDeltaRhoPoissonSolve(isDeltaRhoPoissonSolve)
      , d_domainVectors(domainVectors)
      , d_isPeriodicFlags(isPeriodicFlags)
      , d_linAlgOpContext(linAlgOpContext)
      , d_comm(comm)
      , d_triangulation(
          std::make_shared<TriangulationDealiiParallel<dim>>(comm))
      , d_cellMapping(std::make_shared<LinearCellMappingDealii<dim>>())
      , d_quadratureRuleContainers()
      , d_cfeElectrostaticsDofHandler()
      , d_cfeEigenSolveDofHandler()
      , d_electrostaticsStorageNames()
      , d_electrostaticsStorageGradient()
      , d_eigenSolveStorageNames()
      , d_eigenSolveStorageGradient()
      , d_cfeElectrostaticsDataStorages()
      , d_cfeEigenSolveDataStorages()
      , d_electrostaticsDofHandler()
      , d_eigenSolveDofHandler()
      , d_basisScratchEigenSolve(
          std::make_shared<
            BasisScratch<ValueTypeWaveFunctionBasis, memorySpace>>())
      , d_eigenSolveDataStorages()
      , d_eigenSolveBasisManager()
      , d_electrostaticsBasisManager(nullptr)
      , d_symImageDataStorages()
      , d_symImageBasisManagers()
      , d_electrostaticsDataStorages()
      , d_imageAtomGenerator(nullptr)
      , d_spaceGroup(nullptr)
      , d_kPoints()
      , d_symImagesOfKPoint()
      , d_referenceAtomCoordinates()
      , d_eciEigenSolve()
      , d_eciElectrostatics(nullptr)
      , d_MContext()
      , d_MContextForInv()
      , d_MInvContext()
    {
      int rank;
      utils::mpi::MPICommRank(d_comm, &rank);
      utils::ConditionalOStream rootCout(std::cout);
      rootCout.setCondition(rank == 0);

      for (const std::string &name : quadratureNames())
        utils::throwException(quadParams.find(name) != quadParams.end(),
                              "BasisSetup needs a quadrature for the basis "
                              "data storage \"" +
                                name + "\".");

      // each of these exists only on one route: the projectors for a
      // pseudopotential, the other two for the numerical nuclear solve
      const std::string optionalNames[] = {"AtomCenterNonLocalOperator",
                                           "NuclChargeStiffnessMatrixNumSol",
                                           "NuclChargeRhsNumSol"};

      size_type numOptionalGiven = 0;
      for (const std::string &name : optionalNames)
        if (quadParams.find(name) != quadParams.end())
          numOptionalGiven++;

      std::vector<std::string> builtNames(quadratureNames().size() +
                                          numOptionalGiven);
      size_type                iBuiltName = 0;
      for (const std::string &name : quadratureNames())
        {
          builtNames[iBuiltName] = name;
          iBuiltName++;
        }
      for (const std::string &name : optionalNames)
        if (quadParams.find(name) != quadParams.end())
          {
            builtNames[iBuiltName] = name;
            iBuiltName++;
          }

      for (const auto &nameAndParams : quadParams)
        {
          bool isKnown = false;
          for (const std::string &name : builtNames)
            if (nameAndParams.first == name)
              isKnown = true;

          utils::throwException(isKnown,
                                "\"" + nameAndParams.first +
                                  "\" is not a basis data storage this run "
                                  "builds, so a quadrature for it would go "
                                  "unused.");
        }

      utils::throwException(domainVectors.size() == dim &&
                              isPeriodicFlags.size() == dim,
                            "BasisSetup needs one domain vector and one "
                            "periodicity flag per dimension.");

      GenerateMesh mesh(atomicSystem.getAtomCoordinates(),
                        domainVectors,
                        meshParams.radiusAtAtom,
                        meshParams.meshSizeAtAtom,
                        meshParams.radiusAroundAtom,
                        meshParams.meshSizeAroundAtom,
                        isPeriodicFlags,
                        *d_cellMapping,
                        comm);
      mesh.createMesh(*d_triangulation);

      // An adaptive grid refines around the atoms, so the image atoms have
      // to exist before the containers are built. reinit rebuilds the
      // generator; the quadrature keeps the geometry it was built from.
      std::vector<utils::Point> extendedAtomCoordinatesVec;
      std::vector<std::string>  extendedAtomSymbolVec;
      std::vector<double>       extendedAtomChargesVec;
      std::vector<utils::Point> extendedAtomCoordinatesTruncVec;
      std::vector<std::string>  extendedAtomSymbolTruncVec;
      std::vector<double>       extendedAtomChargesTruncVec;
      bool                      orbitalFitsTrunc = true;

      bool anyAdaptive = false;
      for (const std::string &name : builtNames)
        if (quadParams.at(name).family ==
            quadrature::QuadratureFamily::ADAPTIVE)
          anyAdaptive = true;

      if (anyAdaptive)
        {
          if (atomicSystem.isAnyDirectionPeriodic())
            d_imageAtomGenerator =
              std::make_shared<const PeriodicImageAtomGenerator>(
                atomicSystem.getAtomCoordinates(),
                atomicSystem.getAtomCharges(),
                d_domainVectors,
                d_isPeriodicFlags,
                imageCutOff(atomicSystem),
                PeriodicImageAtomGeneratorDefaults::CUTOFF_TRUNC);

          extendedAtomCoordinatesVec      = atomicSystem.getAtomCoordinates();
          extendedAtomSymbolVec           = atomicSystem.getAtomSymbols();
          extendedAtomChargesVec          = atomicSystem.getAtomCharges();
          extendedAtomCoordinatesTruncVec = atomicSystem.getAtomCoordinates();
          extendedAtomSymbolTruncVec      = atomicSystem.getAtomSymbols();
          extendedAtomChargesTruncVec     = atomicSystem.getAtomCharges();

          if (d_imageAtomGenerator != nullptr)
            {
              d_imageAtomGenerator->getExtendedAtoms(
                atomicSystem.getAtomCoordinates(),
                extendedAtomCoordinatesVec,
                extendedAtomChargesVec);

              const std::vector<size_type> &imageIds =
                d_imageAtomGenerator->getImageIds();
              extendedAtomSymbolVec.resize(
                atomicSystem.getAtomSymbols().size() + imageIds.size());
              for (size_type j = 0; j < imageIds.size(); j++)
                extendedAtomSymbolVec[atomicSystem.getAtomSymbols().size() +
                                      j] =
                  atomicSystem.getAtomSymbols()[imageIds[j]];

              d_imageAtomGenerator->getExtendedAtomsTrunc(
                atomicSystem.getAtomCoordinates(),
                extendedAtomCoordinatesTruncVec,
                extendedAtomChargesTruncVec);

              const std::vector<size_type> &imageIdsTrunc =
                d_imageAtomGenerator->getImageIdsTrunc();
              extendedAtomSymbolTruncVec.resize(
                atomicSystem.getAtomSymbols().size() + imageIdsTrunc.size());
              for (size_type j = 0; j < imageIdsTrunc.size(); j++)
                extendedAtomSymbolTruncVec
                  [atomicSystem.getAtomSymbols().size() + j] =
                    atomicSystem.getAtomSymbols()[imageIdsTrunc[j]];
            }

          // The criteria only have to reach as far as an orbital, so they
          // take the smaller envelope whenever it still covers that reach.
          double cellCentreToCorner = 0.0;
          for (int sx = -1; sx <= 1; sx += 2)
            for (int sy = -1; sy <= 1; sy += 2)
              for (int sz = -1; sz <= 1; sz += 2)
                {
                  double normSquared = 0.0;
                  for (size_type c = 0; c < dim; c++)
                    {
                      const double v = 0.5 * (sx * d_domainVectors[0][c] +
                                              sy * d_domainVectors[1][c] +
                                              sz * d_domainVectors[2][c]);
                      normSquared += v * v;
                    }
                  cellCentreToCorner =
                    std::max(cellCentreToCorner, std::sqrt(normSquared));
                }

          double orbitalReach = 0.0;
          for (const auto &symbolAndFile :
               atomicSystem.getAtomSymbolToBasisFileName())
            for (const auto &sphericalData :
                 atomicSystem.getEnrichmentDataContainer()->getSphericalData(
                   symbolAndFile.first, "orbital"))
              orbitalReach = std::max(orbitalReach,
                                      sphericalData->getCutoff() +
                                        sphericalData->getCutoff() /
                                          sphericalData->getSmoothness());

          orbitalFitsTrunc = (orbitalReach + cellCentreToCorner) <=
                             PeriodicImageAtomGeneratorDefaults::CUTOFF_TRUNC;
        }

      const std::vector<utils::Point> &extendedAtomCoordinatesCriteriaVec =
        orbitalFitsTrunc ? extendedAtomCoordinatesTruncVec :
                           extendedAtomCoordinatesVec;
      const std::vector<std::string> &extendedAtomSymbolCriteriaVec =
        orbitalFitsTrunc ? extendedAtomSymbolTruncVec : extendedAtomSymbolVec;
      const std::vector<double> &extendedAtomChargesCriteriaVec =
        orbitalFitsTrunc ? extendedAtomChargesTruncVec : extendedAtomChargesVec;

      // One container per distinct spec: two storages written alike share
      // one, which an adaptive rule needs, its points being compared by
      // identity rather than by value.
      for (size_type i = 0; i < builtNames.size(); i++)
        {
          const std::string &                         name = builtNames[i];
          const quadrature::QuadratureRuleParameters &params =
            quadParams.at(name);

          std::string sharedWith;
          for (size_type j = 0; j < i; j++)
            {
              const quadrature::QuadratureRuleParameters &other =
                quadParams.at(builtNames[j]);
              if (other.family == params.family &&
                  other.order1D == params.order1D &&
                  other.copies == params.copies &&
                  other.functionNames == params.functionNames &&
                  other.baseFamily == params.baseFamily &&
                  other.baseOrder1D == params.baseOrder1D &&
                  other.absTolerance == params.absTolerance &&
                  other.relTolerance == params.relTolerance &&
                  other.integralThreshold == params.integralThreshold)
                {
                  sharedWith = builtNames[j];
                  break;
                }
            }

          if (!sharedWith.empty())
            {
              d_quadratureRuleContainers[name] =
                d_quadratureRuleContainers.at(sharedWith);
              continue;
            }

          if (params.family == quadrature::QuadratureFamily::ADAPTIVE)
            {
              const size_type numFunctions = params.functionNames.size();

              std::vector<
                std::shared_ptr<const utils::ScalarSpatialFunctionReal>>
                                  functions(numFunctions);
              std::vector<double> absoluteTolerances(numFunctions,
                                                     params.absTolerance);
              std::vector<double> relativeTolerances(numFunctions,
                                                     params.relTolerance);
              std::vector<double> integralThresholds(numFunctions,
                                                     params.integralThreshold);

              for (size_type f = 0; f < numFunctions; f++)
                {
                  const std::string &functionName = params.functionNames[f];

                  if (functionName == "orbitalSq")
                    functions[f] =
                      std::make_shared<atoms::AtomSevereFunction<memorySpace>>(
                        atomicSystem.getEnrichmentDataContainer(),
                        extendedAtomSymbolCriteriaVec,
                        extendedAtomCoordinatesCriteriaVec,
                        extendedAtomChargesCriteriaVec,
                        rc,
                        atoms::AtomSevereFuncType::Atomic::orbitalSq,
                        1.0,
                        d_linAlgOpContext.get());
                  else if (functionName == "gradOrbitalSq")
                    functions[f] =
                      std::make_shared<atoms::AtomSevereFunction<memorySpace>>(
                        atomicSystem.getEnrichmentDataContainer(),
                        extendedAtomSymbolCriteriaVec,
                        extendedAtomCoordinatesCriteriaVec,
                        extendedAtomChargesCriteriaVec,
                        rc,
                        atoms::AtomSevereFuncType::Atomic::gradOrbitalSq,
                        1.0,
                        d_linAlgOpContext.get());
                  else if (functionName == "vExtTimesOrbitalSq")
                    functions[f] =
                      std::make_shared<atoms::AtomSevereFunction<memorySpace>>(
                        atomicSystem.getEnrichmentDataContainer(),
                        extendedAtomSymbolCriteriaVec,
                        extendedAtomCoordinatesCriteriaVec,
                        extendedAtomChargesCriteriaVec,
                        rc,
                        atoms::AtomSevereFuncType::Atomic::vExtTimesOrbitalSq);
                  else if (functionName == "vTotalSq")
                    functions[f] =
                      std::make_shared<atoms::AtomSevereFunction<memorySpace>>(
                        atomicSystem.getRhoVtotDataContainer(),
                        extendedAtomSymbolCriteriaVec,
                        extendedAtomCoordinatesCriteriaVec,
                        extendedAtomChargesCriteriaVec,
                        0.0,
                        atoms::AtomSevereFuncType::Atomic::vTotalSq,
                        1.0,
                        d_linAlgOpContext.get());
                  else if (functionName == "gradVTotalSq")
                    functions[f] =
                      std::make_shared<atoms::AtomSevereFunction<memorySpace>>(
                        atomicSystem.getRhoVtotDataContainer(),
                        extendedAtomSymbolCriteriaVec,
                        extendedAtomCoordinatesCriteriaVec,
                        extendedAtomChargesCriteriaVec,
                        0.0,
                        atoms::AtomSevereFuncType::Atomic::gradVTotalSq,
                        1.0,
                        d_linAlgOpContext.get());
                  else if (functionName == "bPlusRhoTimesVTotal")
                    functions[f] =
                      std::make_shared<atoms::AtomSevereFunction<memorySpace>>(
                        atomicSystem.getRhoVtotDataContainer(),
                        extendedAtomSymbolCriteriaVec,
                        extendedAtomCoordinatesCriteriaVec,
                        extendedAtomChargesCriteriaVec,
                        rc,
                        atoms::AtomSevereFuncType::Atomic::bPlusRhoTimesVTotal,
                        1.0,
                        d_linAlgOpContext.get());
                  // b is cut off at rc, so this one takes the truncated
                  // envelope whatever the orbitals need
                  else if (functionName == "bTimesVSmear")
                    functions[f] =
                      std::make_shared<atoms::AtomSevereFunction<memorySpace>>(
                        extendedAtomCoordinatesTruncVec,
                        extendedAtomChargesTruncVec,
                        rc,
                        atoms::AtomSevereFuncType::Atomic::bTimesVSmear);
                  else if (functionName == "vSmearSq")
                    functions[f] =
                      std::make_shared<atoms::AtomSevereFunction<memorySpace>>(
                        extendedAtomCoordinatesCriteriaVec,
                        extendedAtomChargesCriteriaVec,
                        rc,
                        atoms::AtomSevereFuncType::Atomic::vSmearSq,
                        1.0,
                        d_linAlgOpContext.get());
                  else if (functionName == "gradVSmearSq")
                    functions[f] =
                      std::make_shared<atoms::AtomSevereFunction<memorySpace>>(
                        extendedAtomCoordinatesCriteriaVec,
                        extendedAtomChargesCriteriaVec,
                        rc,
                        atoms::AtomSevereFuncType::Atomic::gradVSmearSq,
                        1.0,
                        d_linAlgOpContext.get());
                  else
                    utils::throwException(
                      false,
                      "Unknown function \"" + functionName +
                        "\" in \"Quadrature/" + name +
                        "/functions\". Expected one of orbitalSq, "
                        "gradOrbitalSq, "
                        "vExtTimesOrbitalSq, vTotalSq, gradVTotalSq, "
                        "bPlusRhoTimesVTotal, bTimesVSmear, vSmearSq, "
                        "gradVSmearSq.");
                }

              std::shared_ptr<const quadrature::QuadratureRule> baseRule;
              if (params.baseFamily == quadrature::QuadratureFamily::GAUSS)
                baseRule = std::make_shared<quadrature::QuadratureRuleGauss>(
                  dim, params.baseOrder1D);
              else if (params.baseFamily == quadrature::QuadratureFamily::GLL)
                baseRule = std::make_shared<quadrature::QuadratureRuleGLL>(
                  dim, params.baseOrder1D);
              else
                baseRule = std::make_shared<quadrature::QuadratureRuleGaussIterated>(
                    dim, params.baseOrder1D, params.copies);

              ParentToChildCellsManagerDealii<dim> parentToChildCellsManager;

              // an adaptive rule differs cell by cell, so it carries no
              // cartesian tensor structure
              const quadrature::QuadratureRuleAttributes attributes(
                quadrature::QuadratureFamily::ADAPTIVE, false);

              utils::Timer timerAdaptive(comm);
              timerAdaptive.start();
              d_quadratureRuleContainers[name] =
                std::make_shared<const quadrature::QuadratureRuleContainer>(
                  quadrature::FuncEvalTag<memorySpace>{},
                  attributes,
                  baseRule,
                  d_triangulation,
                  *d_cellMapping,
                  parentToChildCellsManager,
                  functions,
                  absoluteTolerances,
                  relativeTolerances,
                  integralThresholds);
              timerAdaptive.stop();
              rootCout << "BasisSetup timing: adaptive quadrature " << name << ":";
              timerAdaptive.printLastLapWallTimeData(rootCout);
              continue;
            }

          std::shared_ptr<const quadrature::QuadratureRule> rule;
          if (params.family == quadrature::QuadratureFamily::GAUSS)
            rule =
              std::make_shared<quadrature::QuadratureRuleGauss>(dim,
                                                                params.order1D);
          else if (params.family == quadrature::QuadratureFamily::GLL)
            rule =
              std::make_shared<quadrature::QuadratureRuleGLL>(dim,
                                                              params.order1D);
          else
            rule = std::make_shared<quadrature::QuadratureRuleGaussIterated>(
              dim, params.order1D, params.copies);

          // GAUSS_SUBDIVIDED carries no point count: only the GAUSS and GLL
          // branches of the data storage read it, and a subdivided rule has
          // no single 1D count
          const quadrature::QuadratureRuleAttributes attributes =
            params.family == quadrature::QuadratureFamily::GAUSS_SUBDIVIDED ?
              quadrature::QuadratureRuleAttributes(params.family, true) :
              quadrature::QuadratureRuleAttributes(params.family,
                                                   true,
                                                   params.order1D);

          d_quadratureRuleContainers[name] =
            std::make_shared<const quadrature::QuadratureRuleContainer>(
              attributes, rule, d_triangulation, *d_cellMapping);
        }


      // one line per container: a spec that differs by a typo stops
      // sharing, and shows up here as a line of its own
      for (size_type i = 0; i < builtNames.size(); i++)
        {
          bool isFirstOfItsContainer = true;
          for (size_type j = 0; j < i; j++)
            if (d_quadratureRuleContainers.at(builtNames[j]) ==
                d_quadratureRuleContainers.at(builtNames[i]))
              isFirstOfItsContainer = false;

          if (!isFirstOfItsContainer)
            continue;

          rootCout << "Quadrature container: " << builtNames[i];
          for (size_type j = i + 1; j < builtNames.size(); j++)
            if (d_quadratureRuleContainers.at(builtNames[j]) ==
                d_quadratureRuleContainers.at(builtNames[i]))
              rootCout << ", " << builtNames[j];
          rootCout << "\n";

          size_type numQuadPoints =
            d_quadratureRuleContainers.at(builtNames[i])->nQuadraturePoints();
          size_type maxQuadPoints = numQuadPoints;
          utils::mpi::MPIAllreduce<utils::MemorySpace::HOST>(
            utils::mpi::MPIInPlace,
            &numQuadPoints,
            1,
            utils::mpi::Types<size_type>::getMPIDatatype(),
            utils::mpi::MPISum,
            comm);
          utils::mpi::MPIAllreduce<utils::MemorySpace::HOST>(
            utils::mpi::MPIInPlace,
            &maxQuadPoints,
            1,
            utils::mpi::Types<size_type>::getMPIDatatype(),
            utils::mpi::MPIMax,
            comm);
          rootCout << "  quadrature points: " << numQuadPoints
                   << " total, " << maxQuadPoints
                   << " maximum in a processor\n";
        }


      d_referenceAtomCoordinates = atomicSystem.getAtomCoordinates();

      if (kPointParams.useGroupSymmetry)
        {
          utils::throwException(
            SpglibWrapper::isAvailable(),
            "KPointInfo/useGroupSymmetry needs spglib, which this build "
            "does not have. Configure with --SPGLIB_DIR, or turn it off.");

          d_spaceGroup = std::make_shared<const SpaceGroup>(
            domainVectors,
            atomicSystem.getAtomCoordinates(),
            atomicSystem.getAtomSymbols(),
            1e-8,
            // an unpolarized run carries no moments into the symmetry
            // search, so atoms differing only by moment stay one class
            isSpinPolarized ? atomicSystem.getAtomMagMoments() :
                              std::vector<double>());
          rootCout << "Space group operations found: "
                   << d_spaceGroup->nSymOps() << "\n";
        }

      ReciprocalLattice(domainVectors).generateMonkhorstPackGrid(
                                   kPointParams.samplingPoints,
                                   isPeriodicFlags,
                                   kPointParams.samplingShift,
                                   kPointParams.useTimeReversalSymmetry,
                                   d_kPoints,
                                   d_spaceGroup.get(),
                                   d_spaceGroup == nullptr ? nullptr :
                                     &d_symImagesOfKPoint);

      // a non-periodic direction has k = 0 only, whatever was asked for
      for (size_type iDim = 0; iDim < dim; iDim++)
        if (!isPeriodicFlags[iDim] && (kPointParams.samplingPoints[iDim] > 1 ||
                                       kPointParams.samplingShift[iDim]))
          rootCout << "Warning: direction " << iDim
                   << " is not periodic, so its k-point sampling is "
                      "ignored.\n";

      rootCout << "Number of k-points: " << d_kPoints.size() << "\n";
      for (const auto &kPoint : d_kPoints)
        rootCout << "k-point " << (size_type)kPoint.first << ": ("
                 << kPoint.second.coord[0] << ", " << kPoint.second.coord[1]
                 << ", " << kPoint.second.coord[2] << "), weight "
                 << kPoint.second.weight << "\n";

      if (d_spaceGroup != nullptr)
        {
          size_type numImagesToUnfold = 0;
          for (const auto &keyAndImages : d_symImagesOfKPoint)
            numImagesToUnfold += keyAndImages.second.size() - 1;
          rootCout << "Symmetry images to unfold: " << numImagesToUnfold
                   << "\n";
        }


      utils::Timer timerCfeDofs(comm);
      timerCfeDofs.start();
      d_cfeElectrostaticsDofHandler =
        std::make_shared<CFEBasisDofHandlerDealii<ValueTypeElectrostaticsCoeff,
                                                  utils::MemorySpace::HOST,
                                                  dim>>(
          d_triangulation, meshParams.feOrderElectrostatics, comm);

      d_cfeEigenSolveDofHandler = std::make_shared<
        CFEBasisDofHandlerDealii<ValueTypeWaveFunctionCoeff, memorySpace, dim>>(
        d_triangulation, meshParams.feOrderEigenSolve, comm);
      timerCfeDofs.stop();
      rootCout << "BasisSetup timing: classical dof handlers:";
      timerCfeDofs.printLastLapWallTimeData(rootCout);

      rootCout << "Degrees of Freedom Classical Electrostatics: "
               << d_cfeElectrostaticsDofHandler->nGlobalNodes() << "\n";
      rootCout << "Degrees of Freedom Classical Eigensolve: "
               << d_cfeEigenSolveDofHandler->nGlobalNodes() << "\n";


      BasisStorageAttributesBoolMap storeValues;
      storeValues[BasisStorageAttributes::StoreValues]       = true;
      storeValues[BasisStorageAttributes::StoreGradient]     = false;
      storeValues[BasisStorageAttributes::StoreHessian]      = false;
      storeValues[BasisStorageAttributes::StoreOverlap]      = false;
      storeValues[BasisStorageAttributes::StoreGradNiGradNj] = false;
      storeValues[BasisStorageAttributes::StoreJxW]          = true;

      BasisStorageAttributesBoolMap storeValuesAndGradient = storeValues;
      storeValuesAndGradient[BasisStorageAttributes::StoreGradient] = true;

      auto linAlgOpContextHost =
        linearAlgebra::LinAlgOpContextDefaults::LINALG_OP_CONTXT_HOST;

      // the overlap matrix uses a GLL rule at feOrder + 1, which no
      // quadrature entry names, so its attributes are made here
      const quadrature::QuadratureRuleAttributes overlapElectrostatics(
        quadrature::QuadratureFamily::GLL,
        true,
        meshParams.feOrderElectrostatics + 1);
      const quadrature::QuadratureRuleAttributes overlapEigenSolve(
        quadrature::QuadratureFamily::GLL,
        true,
        meshParams.feOrderEigenSolve + 1);

      // the two Overlap storages build their own container from the
      // attributes; the rest are given one of ours
      utils::Timer timerOverlap(comm);
      timerOverlap.start();
      auto overlapElectrostaticsStorage = std::make_shared<
        CFEBDSOnTheFlyComputeDealii<ValueTypeElectrostaticsCoeff,
                                    ValueTypeElectrostaticsBasis,
                                    utils::MemorySpace::HOST,
                                    dim>>(
        d_cfeElectrostaticsDofHandler,
        overlapElectrostatics,
        storeValues,
        BasisDataStorageDefaults<utils::MemorySpace::HOST>::CELL_BATCH_SIZE,
        *linAlgOpContextHost);
      overlapElectrostaticsStorage->evaluateBasisData(overlapElectrostatics,
                                                      storeValues);
      d_cfeElectrostaticsDataStorages["Overlap"] = overlapElectrostaticsStorage;

      auto overlapEigenSolveStorage = std::make_shared<
        CFEBDSOnTheFlyComputeDealii<ValueTypeWaveFunctionCoeff,
                                    ValueTypeWaveFunctionBasis,
                                    memorySpace,
                                    dim>>(
        d_cfeEigenSolveDofHandler,
        overlapEigenSolve,
        storeValues,
        BasisDataStorageDefaults<memorySpace>::CELL_BATCH_SIZE,
        *linAlgOpContext);
      overlapEigenSolveStorage->evaluateBasisData(overlapEigenSolve,
                                                  storeValues);
      d_cfeEigenSolveDataStorages["Overlap"] = overlapEigenSolveStorage;
      timerOverlap.stop();
      rootCout << "BasisSetup timing: classical overlap storages:";
      timerOverlap.printLastLapWallTimeData(rootCout);


      // the total potential storages live on the electrostatics dof
      // handler and the rest on the eigensolve one; the gradient is kept
      // only where the operator differentiates the basis
      size_type numElectrostatics = 0;
      for (const std::string &name : builtNames)
        if (name == "TotalChargeStiffnessMatrix" ||
            name == "NuclearChargeRhs" || name == "ElectronicChargeRhs" ||
            name == "NuclChargeStiffnessMatrixNumSol" ||
            name == "NuclChargeRhsNumSol")
          numElectrostatics++;

      d_electrostaticsStorageNames.resize(numElectrostatics);
      d_electrostaticsStorageGradient.resize(numElectrostatics);
      d_eigenSolveStorageNames.resize(builtNames.size() - numElectrostatics);
      d_eigenSolveStorageGradient.resize(builtNames.size() - numElectrostatics);

      size_type iElectrostatics = 0;
      size_type iEigenSolve     = 0;
      for (const std::string &name : builtNames)
        {
          const bool storesGradient =
            name == "TotalChargeStiffnessMatrix" ||
            name == "NuclChargeStiffnessMatrixNumSol" ||
            name == "KineticHamiltonian" ||
            name == "ElectrostaticsHamiltonian" || name == "EXCHamiltonian";

          if (name == "TotalChargeStiffnessMatrix" ||
              name == "NuclearChargeRhs" || name == "ElectronicChargeRhs" ||
              name == "NuclChargeStiffnessMatrixNumSol" ||
              name == "NuclChargeRhsNumSol")
            {
              d_electrostaticsStorageNames[iElectrostatics]    = name;
              d_electrostaticsStorageGradient[iElectrostatics] = storesGradient;
              iElectrostatics++;
            }
          else
            {
              d_eigenSolveStorageNames[iEigenSolve]    = name;
              d_eigenSolveStorageGradient[iEigenSolve] = storesGradient;
              iEigenSolve++;
            }
        }

      // The storages on one container are one object, so if any name on it
      // differentiates the basis they all keep the gradient. The values are
      // the same array either way, and the order of the names decides none
      // of this.
      for (size_type i = 0; i < d_electrostaticsStorageNames.size(); i++)
        for (size_type j = 0; j < d_electrostaticsStorageNames.size(); j++)
          if (d_electrostaticsStorageGradient[j] &&
              d_quadratureRuleContainers.at(d_electrostaticsStorageNames[j]) ==
                d_quadratureRuleContainers.at(d_electrostaticsStorageNames[i]))
            d_electrostaticsStorageGradient[i] = true;

      for (size_type i = 0; i < d_eigenSolveStorageNames.size(); i++)
        for (size_type j = 0; j < d_eigenSolveStorageNames.size(); j++)
          if (d_eigenSolveStorageGradient[j] &&
              d_quadratureRuleContainers.at(d_eigenSolveStorageNames[j]) ==
                d_quadratureRuleContainers.at(d_eigenSolveStorageNames[i]))
            d_eigenSolveStorageGradient[i] = true;

      // Two storages on one container that keep the same quantities are
      // one object under both names. Evaluating it twice would hold the
      // same values twice, and an adaptive container forbids it outright.
      for (size_type i = 0; i < d_electrostaticsStorageNames.size(); i++)
        {
          const std::string &name = d_electrostaticsStorageNames[i];

          std::string sharedWith;
          for (size_type j = 0; j < i; j++)
            if (d_electrostaticsStorageGradient[j] ==
                  d_electrostaticsStorageGradient[i] &&
                d_quadratureRuleContainers.at(
                  d_electrostaticsStorageNames[j]) ==
                  d_quadratureRuleContainers.at(name) &&
                d_cfeElectrostaticsDataStorages
                    .at(d_electrostaticsStorageNames[j])
                    ->getBasisDofHandler() == d_cfeElectrostaticsDofHandler)
              {
                sharedWith = d_electrostaticsStorageNames[j];
                break;
              }

          if (!sharedWith.empty())
            {
              d_cfeElectrostaticsDataStorages[name] =
                d_cfeElectrostaticsDataStorages.at(sharedWith);
              continue;
            }

          const BasisStorageAttributesBoolMap &storageAttributes =
            d_electrostaticsStorageGradient[i] ? storeValuesAndGradient :
                                                 storeValues;

          const quadrature::QuadratureRuleAttributes &attributes =
            d_quadratureRuleContainers.at(name)->getQuadratureRuleAttributes();


          // an adaptive rule differs cell by cell, which only the general
          // storage class handles; a Gauss or GLL rule is uniform, so the
          // on the fly class builds its own container from the attributes
          std::shared_ptr<FEBasisDataStorage<ValueTypeElectrostaticsBasis,
                                             utils::MemorySpace::HOST>>
            storage = nullptr;

          utils::Timer timerCfeElec(comm);
          timerCfeElec.start();
          if (attributes.getQuadratureFamily() ==
              quadrature::QuadratureFamily::ADAPTIVE)
            {
              storage = std::make_shared<
                CFEBasisDataStorageDealii<ValueTypeElectrostaticsCoeff,
                                          ValueTypeElectrostaticsBasis,
                                          utils::MemorySpace::HOST,
                                          dim>>(d_cfeElectrostaticsDofHandler,
                                                attributes,
                                                storageAttributes,
                                                *linAlgOpContextHost);
              storage->evaluateBasisData(attributes,
                                         d_quadratureRuleContainers.at(name),
                                         storageAttributes);
            }
          else
            {
              storage = std::make_shared<
                CFEBDSOnTheFlyComputeDealii<ValueTypeElectrostaticsCoeff,
                                            ValueTypeElectrostaticsBasis,
                                            utils::MemorySpace::HOST,
                                            dim>>(
                d_cfeElectrostaticsDofHandler,
                attributes,
                storageAttributes,
                BasisDataStorageDefaults<
                  utils::MemorySpace::HOST>::CELL_BATCH_SIZE,
                *linAlgOpContextHost);

              // the shared container, so storages written alike hold one
              storage->evaluateBasisData(attributes,
                                         d_quadratureRuleContainers.at(name),
                                         storageAttributes);
            }

          d_cfeElectrostaticsDataStorages[name] = storage;
          timerCfeElec.stop();
          rootCout << "BasisSetup timing: classical storage electrostatics " << name << ":";
          timerCfeElec.printLastLapWallTimeData(rootCout);
        }

      for (size_type i = 0; i < d_eigenSolveStorageNames.size(); i++)
        {
          const std::string &name = d_eigenSolveStorageNames[i];

          std::string sharedWith;
          for (size_type j = 0; j < i; j++)
            if (d_eigenSolveStorageGradient[j] ==
                  d_eigenSolveStorageGradient[i] &&
                d_quadratureRuleContainers.at(d_eigenSolveStorageNames[j]) ==
                  d_quadratureRuleContainers.at(name) &&
                d_cfeEigenSolveDataStorages.at(d_eigenSolveStorageNames[j])
                    ->getBasisDofHandler() == d_cfeEigenSolveDofHandler)
              {
                sharedWith = d_eigenSolveStorageNames[j];
                break;
              }

          if (!sharedWith.empty())
            {
              d_cfeEigenSolveDataStorages[name] =
                d_cfeEigenSolveDataStorages.at(sharedWith);
              continue;
            }

          const BasisStorageAttributesBoolMap &storageAttributes =
            d_eigenSolveStorageGradient[i] ? storeValuesAndGradient :
                                             storeValues;

          const quadrature::QuadratureRuleAttributes &attributes =
            d_quadratureRuleContainers.at(name)->getQuadratureRuleAttributes();


          // an adaptive rule differs cell by cell, which only the general
          // storage class handles; a Gauss or GLL rule is uniform, so the
          // on the fly class builds its own container from the attributes
          std::shared_ptr<
            FEBasisDataStorage<ValueTypeWaveFunctionBasis, memorySpace>>
            storage = nullptr;

          utils::Timer timerCfeEig(comm);
          timerCfeEig.start();
          if (attributes.getQuadratureFamily() ==
              quadrature::QuadratureFamily::ADAPTIVE)
            {
              storage = std::make_shared<
                CFEBasisDataStorageDealii<ValueTypeWaveFunctionCoeff,
                                          ValueTypeWaveFunctionBasis,
                                          memorySpace,
                                          dim>>(d_cfeEigenSolveDofHandler,
                                                attributes,
                                                storageAttributes,
                                                *linAlgOpContext);
              storage->evaluateBasisData(attributes,
                                         d_quadratureRuleContainers.at(name),
                                         storageAttributes);
            }
          else
            {
              storage = std::make_shared<
                CFEBDSOnTheFlyComputeDealii<ValueTypeWaveFunctionCoeff,
                                            ValueTypeWaveFunctionBasis,
                                            memorySpace,
                                            dim>>(
                d_cfeEigenSolveDofHandler,
                attributes,
                storageAttributes,
                BasisDataStorageDefaults<memorySpace>::CELL_BATCH_SIZE,
                *linAlgOpContext);

              // the shared container, so storages written alike hold one
              storage->evaluateBasisData(attributes,
                                         d_quadratureRuleContainers.at(name),
                                         storageAttributes);
            }

          d_cfeEigenSolveDataStorages[name] = storage;
          timerCfeEig.stop();
          rootCout << "BasisSetup timing: classical storage eigensolve " << name << ":";
          timerCfeEig.printLastLapWallTimeData(rootCout);
        }

    }

    template <typename ValueTypeElectrostaticsCoeff,
              typename ValueTypeElectrostaticsBasis,
              typename ValueTypeWaveFunctionCoeff,
              typename ValueTypeWaveFunctionBasis,
              utils::MemorySpace memorySpace,
              size_type          dim>
    std::shared_ptr<const TriangulationBase>
    BasisSetup<ValueTypeElectrostaticsCoeff,
               ValueTypeElectrostaticsBasis,
               ValueTypeWaveFunctionCoeff,
               ValueTypeWaveFunctionBasis,
               memorySpace,
               dim>::getTriangulation() const
    {
      return d_triangulation;
    }

    template <typename ValueTypeElectrostaticsCoeff,
              typename ValueTypeElectrostaticsBasis,
              typename ValueTypeWaveFunctionCoeff,
              typename ValueTypeWaveFunctionBasis,
              utils::MemorySpace memorySpace,
              size_type          dim>
    const CellMappingBase &
    BasisSetup<ValueTypeElectrostaticsCoeff,
               ValueTypeElectrostaticsBasis,
               ValueTypeWaveFunctionCoeff,
               ValueTypeWaveFunctionBasis,
               memorySpace,
               dim>::getCellMapping() const
    {
      return *d_cellMapping;
    }

    template <typename ValueTypeElectrostaticsCoeff,
              typename ValueTypeElectrostaticsBasis,
              typename ValueTypeWaveFunctionCoeff,
              typename ValueTypeWaveFunctionBasis,
              utils::MemorySpace memorySpace,
              size_type          dim>
    std::shared_ptr<const FEBasisDataStorage<ValueTypeElectrostaticsBasis,
                                             utils::MemorySpace::HOST>>
    BasisSetup<ValueTypeElectrostaticsCoeff,
               ValueTypeElectrostaticsBasis,
               ValueTypeWaveFunctionCoeff,
               ValueTypeWaveFunctionBasis,
               memorySpace,
               dim>::getCfeElectrostaticsDataStorage(const std::string &name)
      const
    {
      const auto iter = d_cfeElectrostaticsDataStorages.find(name);
      utils::throwException(iter != d_cfeElectrostaticsDataStorages.end(),
                            "No classical electrostatics data storage "
                            "named \"" +
                              name + "\" was built by BasisSetup.");
      return iter->second;
    }

    template <typename ValueTypeElectrostaticsCoeff,
              typename ValueTypeElectrostaticsBasis,
              typename ValueTypeWaveFunctionCoeff,
              typename ValueTypeWaveFunctionBasis,
              utils::MemorySpace memorySpace,
              size_type          dim>
    std::shared_ptr<
      const FEBasisDataStorage<ValueTypeWaveFunctionBasis, memorySpace>>
    BasisSetup<ValueTypeElectrostaticsCoeff,
               ValueTypeElectrostaticsBasis,
               ValueTypeWaveFunctionCoeff,
               ValueTypeWaveFunctionBasis,
               memorySpace,
               dim>::getCfeEigenSolveDataStorage(const std::string &name) const
    {
      const auto iter = d_cfeEigenSolveDataStorages.find(name);
      utils::throwException(iter != d_cfeEigenSolveDataStorages.end(),
                            "No classical eigensolve data storage "
                            "named \"" +
                              name + "\" was built by BasisSetup.");
      return iter->second;
    }

    template <typename ValueTypeElectrostaticsCoeff,
              typename ValueTypeElectrostaticsBasis,
              typename ValueTypeWaveFunctionCoeff,
              typename ValueTypeWaveFunctionBasis,
              utils::MemorySpace memorySpace,
              size_type          dim>
    double
    BasisSetup<ValueTypeElectrostaticsCoeff,
               ValueTypeElectrostaticsBasis,
               ValueTypeWaveFunctionCoeff,
               ValueTypeWaveFunctionBasis,
               memorySpace,
               dim>::imageCutOff(const atoms::AtomicSystemSetup &atomicSystem)
      const
    {
      // the farthest cell corner from the centre, over the eight sign
      // combinations of the half lattice vectors
      double cellCentreToCorner = 0.0;
      for (int sx = -1; sx <= 1; sx += 2)
        for (int sy = -1; sy <= 1; sy += 2)
          for (int sz = -1; sz <= 1; sz += 2)
            {
              double normSquared = 0.0;
              for (size_type c = 0; c < dim; c++)
                {
                  const double v = 0.5 * (sx * d_domainVectors[0][c] +
                                          sy * d_domainVectors[1][c] +
                                          sz * d_domainVectors[2][c]);
                  normSquared += v * v;
                }
              cellCentreToCorner =
                std::max(cellCentreToCorner, std::sqrt(normSquared));
            }

      const std::vector<std::string> rhoVtotFields{"vtotal", "density"};

      // an enrichment reaches past its cutoff by the smoothing width; the
      // orbitals and the rho_at/phi_at fields are reported apart because
      // only the latter carry charge far out
      double orbitalReach = 0.0;
      double rhoVtotReach = 0.0;
      for (const auto &symbolAndFile :
           atomicSystem.getAtomSymbolToBasisFileName())
        {
          for (const auto &sphericalData :
               atomicSystem.getEnrichmentDataContainer()->getSphericalData(
                 symbolAndFile.first, "orbital"))
            orbitalReach = std::max(orbitalReach,
                                    sphericalData->getCutoff() +
                                      sphericalData->getCutoff() /
                                        sphericalData->getSmoothness());

          for (const std::string &field : rhoVtotFields)
            for (const auto &sphericalData :
                 atomicSystem.getRhoVtotDataContainer()->getSphericalData(
                   symbolAndFile.first, field))
              rhoVtotReach = std::max(rhoVtotReach,
                                      sphericalData->getCutoff() +
                                        sphericalData->getCutoff() /
                                          sphericalData->getSmoothness());
        }

      const double cutOff =
        std::max(PeriodicImageAtomGeneratorDefaults::CUTOFF,
                 std::max(orbitalReach, rhoVtotReach) + cellCentreToCorner);

      int rank;
      utils::mpi::MPICommRank(d_comm, &rank);
      utils::ConditionalOStream rootCout(std::cout);
      rootCout.setCondition(rank == 0);
      rootCout << "Image cutoff: full " << cutOff << " (max field reach "
               << std::max(orbitalReach, rhoVtotReach) << " + corner "
               << cellCentreToCorner << ", floored at "
               << PeriodicImageAtomGeneratorDefaults::CUTOFF
               << " for the PSP fields), truncated "
               << PeriodicImageAtomGeneratorDefaults::CUTOFF_TRUNC
               << "; reaches: orbital " << orbitalReach
               << ", rho_at/phi_at " << rhoVtotReach << "\n";

      return cutOff;
    }

    template <typename ValueTypeElectrostaticsCoeff,
              typename ValueTypeElectrostaticsBasis,
              typename ValueTypeWaveFunctionCoeff,
              typename ValueTypeWaveFunctionBasis,
              utils::MemorySpace memorySpace,
              size_type          dim>
    void
    BasisSetup<ValueTypeElectrostaticsCoeff,
               ValueTypeElectrostaticsBasis,
               ValueTypeWaveFunctionCoeff,
               ValueTypeWaveFunctionBasis,
               memorySpace,
               dim>::reinit(const atoms::AtomicSystemSetup &atomicSystem)
    {
      int rank;
      utils::mpi::MPICommRank(d_comm, &rank);
      utils::ConditionalOStream rootCout(std::cout);
      rootCout.setCondition(rank == 0);

      bool isDisplacedFromReference =
        atomicSystem.getAtomCoordinates().size() !=
        d_referenceAtomCoordinates.size();
      for (size_type i = 0;
           !isDisplacedFromReference && i < d_referenceAtomCoordinates.size();
           i++)
        for (size_type j = 0; j < dim; j++)
          if (std::abs(atomicSystem.getAtomCoordinates()[i][j] -
                       d_referenceAtomCoordinates[i][j]) > 1e-12)
            {
              isDisplacedFromReference = true;
              break;
            }

      // the space group and the irreducible k-points were derived from the
      // reference configuration; displacing an atom breaks them, so reusing
      // them would symmetrize with operations that no longer apply
      utils::throwException(
        !(isDisplacedFromReference && d_spaceGroup != nullptr),
        "BasisSetup::reinit was given coordinates other than the ones "
        "\"KPointInfo/useGroupSymmetry\" built the space group from. A "
        "displaced configuration has a different symmetry, so the reduced "
        "k-points and the symmetry images do not apply to it. Turn "
        "useGroupSymmetry off for a run that moves atoms.");

      d_imageAtomGenerator = nullptr;

      if (atomicSystem.isAnyDirectionPeriodic())
        d_imageAtomGenerator =
          std::make_shared<const PeriodicImageAtomGenerator>(
            atomicSystem.getAtomCoordinates(),
            atomicSystem.getAtomCharges(),
            d_domainVectors,
            d_isPeriodicFlags,
            imageCutOff(atomicSystem),
            PeriodicImageAtomGeneratorDefaults::CUTOFF_TRUNC);

      if (d_imageAtomGenerator != nullptr)
        rootCout << "Extended atoms: full "
                 << atomicSystem.getAtomCoordinates().size() +
                      d_imageAtomGenerator->getImageIds().size()
                 << " (rho_at, phi_at)\n";

      // A classical run has no enrichment, so the classical dof handlers
      // and storages are the whole basis and nothing in them moves with
      // the atoms.
      if (d_basisType == BasisType::CFE)
        {
          d_electrostaticsDofHandler = d_cfeElectrostaticsDofHandler;

          d_eigenSolveDofHandler.clear();
          for (const auto &kPoint : d_kPoints)
            d_eigenSolveDofHandler[kPoint.first] = d_cfeEigenSolveDofHandler;

          d_electrostaticsDataStorages.clear();
          for (const std::string &name : d_electrostaticsStorageNames)
            d_electrostaticsDataStorages[name] =
              d_cfeElectrostaticsDataStorages.at(name);

          makeEigenSolveDataStorages();
          makeBasisManagers();
          makeOverlapOperators();
          makeSymImageBases(atomicSystem);
          return;
        }

      // A classical basis is real even with complex coefficients, so the
      // enriched path exists only where the two types agree, and the guard
      // is compile time so it is never instantiated otherwise.
      if constexpr (!std::is_same<ValueTypeWaveFunctionCoeff,
                                  ValueTypeWaveFunctionBasis>::value)
        {
          utils::throwException(false,
                                "An enriched basis needs the wavefunction "
                                "coefficient and basis types to match.");
        }
      else
        {

          utils::Timer timerEciOrbital(d_comm);
          timerEciOrbital.start();
          d_eciEigenSolve =
            EnrichmentClassicalInterfaceSpherical<ValueTypeWaveFunctionCoeff,
                                                  ValueTypeWaveFunctionBasis,
                                                  memorySpace,
                                                  dim>::
              createECIObjectsForKPoints(
                getCfeEigenSolveDataStorage("Overlap"),
                getCfeEigenSolveDataStorage("ElectrostaticsHamiltonian"),
                atomicSystem.getEnrichmentDataContainer(),
                ECIDefaults::ATOM_PARTITION_TOLERANCE,
                atomicSystem.getAtomSymbols(),
                atomicSystem.getAtomCoordinates(),
                "orbital",
                d_linAlgOpContext,
                d_comm,
                ECIDefaults::ENRICHMENT_BATCH_SIZE,
                BasisDataStorageDefaults<memorySpace>::CELL_BATCH_SIZE,
                d_imageAtomGenerator,
                d_kPoints);
          timerEciOrbital.stop();
          rootCout << "BasisSetup timing: enrichment interface orbital:";
          timerEciOrbital.printLastLapWallTimeData(rootCout);


          // one orbital handler per k-point, since the enrichment carries
          // the phase and the classical half does not
          utils::Timer timerEfeDofs(d_comm);
          timerEfeDofs.start();
          d_eigenSolveDofHandler.clear();
          for (const auto &kPoint : d_kPoints)
            d_eigenSolveDofHandler[kPoint.first] = std::make_shared<
              EFEBasisDofHandlerDealii<ValueTypeWaveFunctionCoeff,
                                       ValueTypeWaveFunctionBasis,
                                       memorySpace,
                                       dim>>(d_eciEigenSolve.at(kPoint.first),
                                             d_comm);
          timerEfeDofs.stop();
          rootCout << "BasisSetup timing: enriched dof handlers eigensolve:";
          timerEfeDofs.printLastLapWallTimeData(rootCout);


          utils::Timer timerEfeStorages(d_comm);
          timerEfeStorages.start();
          makeEigenSolveDataStorages();
          timerEfeStorages.stop();
          rootCout << "BasisSetup timing: enriched storages eigensolve (all):";
          timerEfeStorages.printLastLapWallTimeData(rootCout);

          // The delta-rho route leaves the total potential classical, so
          // the classical storages are the electrostatics ones; the file
          // still chooses their quadratures, one per storage.
          if (d_isDeltaRhoPoissonSolve)
            {
              d_electrostaticsDofHandler = d_cfeElectrostaticsDofHandler;

              rootCout << "Degrees of Freedom Electrostatics: "
                       << d_electrostaticsDofHandler->nGlobalNodes() << "\n";
              rootCout << "Degrees of Freedom Eigensolve: "
                       << d_eigenSolveDofHandler.begin()
                            ->second->nGlobalNodes()
                       << "\n";

              d_electrostaticsDataStorages.clear();
              for (const std::string &name : d_electrostaticsStorageNames)
                d_electrostaticsDataStorages[name] =
                  d_cfeElectrostaticsDataStorages.at(name);

              utils::Timer timerManagers(d_comm);
              timerManagers.start();
              makeBasisManagers();
              timerManagers.stop();
              rootCout << "BasisSetup timing: basis managers:";
              timerManagers.printLastLapWallTimeData(rootCout);
              utils::Timer timerOverlapOps(d_comm);
              timerOverlapOps.start();
              makeOverlapOperators();
              timerOverlapOps.stop();
              rootCout << "BasisSetup timing: overlap operators:";
              timerOverlapOps.printLastLapWallTimeData(rootCout);
              utils::Timer timerSymImages(d_comm);
              timerSymImages.start();
              makeSymImageBases(atomicSystem);
              timerSymImages.stop();
              rootCout << "BasisSetup timing: symmetry image bases:";
              timerSymImages.printLastLapWallTimeData(rootCout);
              return;
            }

          utils::Timer timerEciVtotal(d_comm);
          timerEciVtotal.start();
          d_eciElectrostatics = std::make_shared<
            const EnrichmentClassicalInterfaceSpherical<
              ValueTypeElectrostaticsCoeff,
              ValueTypeElectrostaticsBasis,
              utils::MemorySpace::HOST,
              dim>>(
            getCfeElectrostaticsDataStorage("Overlap"),
            getCfeElectrostaticsDataStorage("NuclearChargeRhs"),
            atomicSystem.getEnrichmentDataContainer(),
            ECIDefaults::ATOM_PARTITION_TOLERANCE,
            atomicSystem.getAtomSymbols(),
            atomicSystem.getAtomCoordinates(),
            "vtotal",
            linearAlgebra::LinAlgOpContextDefaults::LINALG_OP_CONTXT_HOST,
            d_comm,
            ECIDefaults::ENRICHMENT_BATCH_SIZE,
            BasisDataStorageDefaults<utils::MemorySpace::HOST>::CELL_BATCH_SIZE,
            d_imageAtomGenerator);
          timerEciVtotal.stop();
          rootCout << "BasisSetup timing: enrichment interface vtotal:";
          timerEciVtotal.printLastLapWallTimeData(rootCout);

          d_electrostaticsDofHandler = std::make_shared<
            EFEBasisDofHandlerDealii<ValueTypeElectrostaticsCoeff,
                                     ValueTypeElectrostaticsBasis,
                                     utils::MemorySpace::HOST,
                                     dim>>(d_eciElectrostatics, d_comm);

          rootCout << "Degrees of Freedom Electrostatics: "
                   << d_electrostaticsDofHandler->nGlobalNodes() << "\n";
          rootCout << "Degrees of Freedom Eigensolve: "
                   << d_eigenSolveDofHandler.begin()->second->nGlobalNodes()
                   << "\n";

          makeElectrostaticsDataStorages();
          makeBasisManagers();
          makeOverlapOperators();
          makeSymImageBases(atomicSystem);
        }
    }

    template <typename ValueTypeElectrostaticsCoeff,
              typename ValueTypeElectrostaticsBasis,
              typename ValueTypeWaveFunctionCoeff,
              typename ValueTypeWaveFunctionBasis,
              utils::MemorySpace memorySpace,
              size_type          dim>
    void
    BasisSetup<ValueTypeElectrostaticsCoeff,
               ValueTypeElectrostaticsBasis,
               ValueTypeWaveFunctionCoeff,
               ValueTypeWaveFunctionBasis,
               memorySpace,
               dim>::makeElectrostaticsDataStorages()
    {
      int rank;
      utils::mpi::MPICommRank(d_comm, &rank);
      utils::ConditionalOStream rootCout(std::cout);
      rootCout.setCondition(rank == 0);

      BasisStorageAttributesBoolMap storeValues;
      storeValues[BasisStorageAttributes::StoreValues]       = true;
      storeValues[BasisStorageAttributes::StoreGradient]     = false;
      storeValues[BasisStorageAttributes::StoreHessian]      = false;
      storeValues[BasisStorageAttributes::StoreOverlap]      = false;
      storeValues[BasisStorageAttributes::StoreGradNiGradNj] = false;
      storeValues[BasisStorageAttributes::StoreJxW]          = true;

      BasisStorageAttributesBoolMap storeValuesAndGradient = storeValues;
      storeValuesAndGradient[BasisStorageAttributes::StoreGradient] = true;

      auto linAlgOpContextHost =
        linearAlgebra::LinAlgOpContextDefaults::LINALG_OP_CONTXT_HOST;

      d_electrostaticsDataStorages.clear();

      // shared on the same terms as the classical storages: one object
      // whenever the container and the stored quantities agree
      for (size_type i = 0; i < d_electrostaticsStorageNames.size(); i++)
        {
          const std::string &name = d_electrostaticsStorageNames[i];

          std::string sharedWith;
          for (size_type j = 0; j < i; j++)
            if (d_electrostaticsStorageGradient[j] ==
                  d_electrostaticsStorageGradient[i] &&
                d_quadratureRuleContainers.at(
                  d_electrostaticsStorageNames[j]) ==
                  d_quadratureRuleContainers.at(name) &&
                d_electrostaticsDataStorages
                    .at(d_electrostaticsStorageNames[j])
                    ->getBasisDofHandler() == d_electrostaticsDofHandler)
              {
                sharedWith = d_electrostaticsStorageNames[j];
                break;
              }

          if (!sharedWith.empty())
            {
              d_electrostaticsDataStorages[name] =
                d_electrostaticsDataStorages.at(sharedWith);
              continue;
            }

          const BasisStorageAttributesBoolMap &storageAttributes =
            d_electrostaticsStorageGradient[i] ? storeValuesAndGradient :
                                                 storeValues;

          const quadrature::QuadratureRuleAttributes &attributes =
            d_quadratureRuleContainers.at(name)->getQuadratureRuleAttributes();

          // an adaptive rule differs cell by cell, which only the general
          // storage class handles
          std::shared_ptr<FEBasisDataStorage<ValueTypeElectrostaticsBasis,
                                             utils::MemorySpace::HOST>>
            storage = nullptr;

          utils::Timer timerEfeElec(d_comm);
          timerEfeElec.start();
          if (attributes.getQuadratureFamily() ==
              quadrature::QuadratureFamily::ADAPTIVE)
            storage = std::make_shared<
              EFEBasisDataStorageDealii<ValueTypeElectrostaticsCoeff,
                                        ValueTypeElectrostaticsBasis,
                                        utils::MemorySpace::HOST,
                                        dim>>(d_electrostaticsDofHandler,
                                              attributes,
                                              storageAttributes,
                                              *linAlgOpContextHost);
          else
            storage = std::make_shared<
              EFEBDSOnTheFlyComputeDealii<ValueTypeElectrostaticsCoeff,
                                          ValueTypeElectrostaticsBasis,
                                          utils::MemorySpace::HOST,
                                          dim>>(
              d_electrostaticsDofHandler,
              attributes,
              storageAttributes,
              BasisDataStorageDefaults<
                utils::MemorySpace::HOST>::CELL_BATCH_SIZE,
              *linAlgOpContextHost);

          storage->evaluateBasisData(attributes,
                                     d_quadratureRuleContainers.at(name),
                                     storageAttributes);
          d_electrostaticsDataStorages[name] = storage;
          timerEfeElec.stop();
          rootCout << "BasisSetup timing: enriched storage electrostatics " << name << ":";
          timerEfeElec.printLastLapWallTimeData(rootCout);
        }
    }

    template <typename ValueTypeElectrostaticsCoeff,
              typename ValueTypeElectrostaticsBasis,
              typename ValueTypeWaveFunctionCoeff,
              typename ValueTypeWaveFunctionBasis,
              utils::MemorySpace memorySpace,
              size_type          dim>
    void
    BasisSetup<ValueTypeElectrostaticsCoeff,
               ValueTypeElectrostaticsBasis,
               ValueTypeWaveFunctionCoeff,
               ValueTypeWaveFunctionBasis,
               memorySpace,
               dim>::makeEigenSolveDataStorages()
    {
      int rank;
      utils::mpi::MPICommRank(d_comm, &rank);
      utils::ConditionalOStream rootCout(std::cout);
      rootCout.setCondition(rank == 0);

      BasisStorageAttributesBoolMap storeValues;
      storeValues[BasisStorageAttributes::StoreValues]       = true;
      storeValues[BasisStorageAttributes::StoreGradient]     = false;
      storeValues[BasisStorageAttributes::StoreHessian]      = false;
      storeValues[BasisStorageAttributes::StoreOverlap]      = false;
      storeValues[BasisStorageAttributes::StoreGradNiGradNj] = false;
      storeValues[BasisStorageAttributes::StoreJxW]          = true;

      BasisStorageAttributesBoolMap storeValuesAndGradient = storeValues;
      storeValuesAndGradient[BasisStorageAttributes::StoreGradient] = true;

      d_eigenSolveDataStorages.clear();

      // A classical basis is one storage for every k point, since nothing
      // in it carries the phase; the enriched one is built per k point on
      // the classical storage of the same name.
      for (size_type i = 0; i < d_eigenSolveStorageNames.size(); i++)
        {
          const std::string &name = d_eigenSolveStorageNames[i];

          std::string sharedWith;
          for (size_type j = 0; j < i; j++)
            {
              if (d_eigenSolveStorageGradient[j] !=
                    d_eigenSolveStorageGradient[i] ||
                  d_quadratureRuleContainers.at(d_eigenSolveStorageNames[j]) !=
                    d_quadratureRuleContainers.at(name))
                continue;

              // one object per k point on this side, so every one of them
              // has to sit on the handler this name would be built on
              bool isOnSameDofHandlers = true;
              for (const auto &kPoint : d_kPoints)
                if (d_eigenSolveDataStorages.at(d_eigenSolveStorageNames[j])
                      .at(kPoint.first)
                      ->getBasisDofHandler() !=
                    d_eigenSolveDofHandler.at(kPoint.first))
                  isOnSameDofHandlers = false;

              if (isOnSameDofHandlers)
                {
                  sharedWith = d_eigenSolveStorageNames[j];
                  break;
                }
            }

          if (!sharedWith.empty())
            {
              d_eigenSolveDataStorages[name] =
                d_eigenSolveDataStorages.at(sharedWith);
              continue;
            }

          if (d_basisType == BasisType::CFE)
            {
              for (const auto &kPoint : d_kPoints)
                d_eigenSolveDataStorages[name][kPoint.first] =
                  getCfeEigenSolveDataStorage(name);
              continue;
            }

          const BasisStorageAttributesBoolMap &storageAttributes =
            d_eigenSolveStorageGradient[i] ? storeValuesAndGradient :
                                             storeValues;

          const quadrature::QuadratureRuleAttributes &attributes =
            d_quadratureRuleContainers.at(name)->getQuadratureRuleAttributes();

          for (const auto &kPoint : d_kPoints)
            {
              // an adaptive rule differs cell by cell, which only the
              // general storage class handles
              std::shared_ptr<
                FEBasisDataStorage<ValueTypeWaveFunctionBasis, memorySpace>>
                storage = nullptr;

              utils::Timer timerEfeEig(d_comm);
              timerEfeEig.start();
              if (attributes.getQuadratureFamily() ==
                  quadrature::QuadratureFamily::ADAPTIVE)
                storage = std::make_shared<
                  EFEBasisDataStorageDealii<ValueTypeWaveFunctionCoeff,
                                            ValueTypeWaveFunctionBasis,
                                            memorySpace,
                                            dim>>(
                  d_eigenSolveDofHandler.at(kPoint.first),
                  attributes,
                  storageAttributes,
                  *d_linAlgOpContext,
                  getCfeEigenSolveDataStorage(name),
                  d_basisScratchEigenSolve,
                  true);
              else
                storage = std::make_shared<
                  EFEBDSOnTheFlyComputeDealii<ValueTypeWaveFunctionCoeff,
                                              ValueTypeWaveFunctionBasis,
                                              memorySpace,
                                              dim>>(
                  d_eigenSolveDofHandler.at(kPoint.first),
                  attributes,
                  storageAttributes,
                  BasisDataStorageDefaults<memorySpace>::CELL_BATCH_SIZE,
                  *d_linAlgOpContext,
                  getCfeEigenSolveDataStorage(name),
                  true,
                  false,
                  d_basisScratchEigenSolve);

              storage->evaluateBasisData(attributes,
                                         d_quadratureRuleContainers.at(name),
                                         storageAttributes);
              d_eigenSolveDataStorages[name][kPoint.first] = storage;
              timerEfeEig.stop();
              rootCout << "BasisSetup timing: enriched storage eigensolve " << name << ":";
              timerEfeEig.printLastLapWallTimeData(rootCout);
            }
        }
    }

    template <typename ValueTypeElectrostaticsCoeff,
              typename ValueTypeElectrostaticsBasis,
              typename ValueTypeWaveFunctionCoeff,
              typename ValueTypeWaveFunctionBasis,
              utils::MemorySpace memorySpace,
              size_type          dim>
    const std::map<
      kpoint::KPointId,
      std::shared_ptr<
        const FEBasisDataStorage<ValueTypeWaveFunctionBasis, memorySpace>>> &
    BasisSetup<ValueTypeElectrostaticsCoeff,
               ValueTypeElectrostaticsBasis,
               ValueTypeWaveFunctionCoeff,
               ValueTypeWaveFunctionBasis,
               memorySpace,
               dim>::getEigenSolveDataStorages(const std::string &storageName)
      const
    {
      const auto iter = d_eigenSolveDataStorages.find(storageName);
      utils::throwException(iter != d_eigenSolveDataStorages.end(),
                            "No eigensolve data storage named \"" +
                              storageName + "\". Has reinit been called?");
      return iter->second;
    }

    template <typename ValueTypeElectrostaticsCoeff,
              typename ValueTypeElectrostaticsBasis,
              typename ValueTypeWaveFunctionCoeff,
              typename ValueTypeWaveFunctionBasis,
              utils::MemorySpace memorySpace,
              size_type          dim>
    void
    BasisSetup<ValueTypeElectrostaticsCoeff,
               ValueTypeElectrostaticsBasis,
               ValueTypeWaveFunctionCoeff,
               ValueTypeWaveFunctionBasis,
               memorySpace,
               dim>::makeBasisManagers()
    {
      // the orbitals carry no boundary condition, while the Poisson solve
      // is taken to zero on the boundary
      d_eigenSolveBasisManager.clear();
      for (const auto &kPoint : d_kPoints)
        d_eigenSolveBasisManager[kPoint.first] =
          std::make_shared<const FEBasisManager<ValueTypeWaveFunctionCoeff,
                                                ValueTypeWaveFunctionBasis,
                                                memorySpace,
                                                dim>>(
            d_eigenSolveDofHandler.at(kPoint.first));

      d_electrostaticsBasisManager =
        std::make_shared<const FEBasisManager<ValueTypeElectrostaticsCoeff,
                                              ValueTypeElectrostaticsBasis,
                                              utils::MemorySpace::HOST,
                                              dim>>(
          d_electrostaticsDofHandler,
          std::make_shared<const utils::ScalarZeroFunctionReal>());
    }

    template <typename ValueTypeElectrostaticsCoeff,
              typename ValueTypeElectrostaticsBasis,
              typename ValueTypeWaveFunctionCoeff,
              typename ValueTypeWaveFunctionBasis,
              utils::MemorySpace memorySpace,
              size_type          dim>
    const std::map<
      kpoint::KPointId,
      std::shared_ptr<const FEBasisManager<ValueTypeWaveFunctionCoeff,
                                           ValueTypeWaveFunctionBasis,
                                           memorySpace,
                                           dim>>> &
    BasisSetup<ValueTypeElectrostaticsCoeff,
               ValueTypeElectrostaticsBasis,
               ValueTypeWaveFunctionCoeff,
               ValueTypeWaveFunctionBasis,
               memorySpace,
               dim>::getEigenSolveBasisManagers() const
    {
      return d_eigenSolveBasisManager;
    }

    template <typename ValueTypeElectrostaticsCoeff,
              typename ValueTypeElectrostaticsBasis,
              typename ValueTypeWaveFunctionCoeff,
              typename ValueTypeWaveFunctionBasis,
              utils::MemorySpace memorySpace,
              size_type          dim>
    std::shared_ptr<const FEBasisManager<ValueTypeElectrostaticsCoeff,
                                         ValueTypeElectrostaticsBasis,
                                         utils::MemorySpace::HOST,
                                         dim>>
    BasisSetup<ValueTypeElectrostaticsCoeff,
               ValueTypeElectrostaticsBasis,
               ValueTypeWaveFunctionCoeff,
               ValueTypeWaveFunctionBasis,
               memorySpace,
               dim>::getElectrostaticsBasisManager() const
    {
      utils::throwException(d_electrostaticsBasisManager != nullptr,
                            "reinit has not been called.");
      return d_electrostaticsBasisManager;
    }

    template <typename ValueTypeElectrostaticsCoeff,
              typename ValueTypeElectrostaticsBasis,
              typename ValueTypeWaveFunctionCoeff,
              typename ValueTypeWaveFunctionBasis,
              utils::MemorySpace memorySpace,
              size_type          dim>
    void
    BasisSetup<ValueTypeElectrostaticsCoeff,
               ValueTypeElectrostaticsBasis,
               ValueTypeWaveFunctionCoeff,
               ValueTypeWaveFunctionBasis,
               memorySpace,
               dim>::makeOverlapOperators()
    {
      d_MContext.clear();
      d_MContextForInv.clear();
      d_MInvContext.clear();

      const size_type maxCellBlock =
        BasisDataStorageDefaults<memorySpace>::CELL_BATCH_SIZE;

      if (d_basisType == BasisType::CFE)
        {
          // A classical basis is real whatever its coefficients are, so
          // the classical contexts exist only for a real basis type and
          // the guard is compile time.
          if constexpr (!std::is_same<ValueTypeWaveFunctionBasis,
                                      double>::value)
            {
              utils::throwException(false,
                                    "A classical basis is real, so it "
                                    "cannot carry a complex basis type.");
            }
          else
            {
              for (const auto &kPoint : d_kPoints)
                {
                  const auto &basisManager =
                    *d_eigenSolveBasisManager.at(kPoint.first);

                  // the GLL overlap is diagonal, which is what makes the
                  // inverse cheap; the operator itself is taken on the
                  // quadrature the Hamiltonian uses
                  const auto &cfeOverlap =
                    *getCfeEigenSolveDataStorage("Overlap");
                  const auto &cfeHamiltonian =
                    *getCfeEigenSolveDataStorage("ElectrostaticsHamiltonian");

                  d_MContext[kPoint.first] = std::make_shared<
                    const CFEOverlapOperatorContext<ValueTypeWaveFunctionBasis,
                                                    ValueTypeWaveFunctionCoeff,
                                                    memorySpace,
                                                    dim>>(basisManager,
                                                          cfeHamiltonian,
                                                          maxCellBlock,
                                                          d_maxFieldBlock,
                                                          d_linAlgOpContext);

                  d_MContextForInv[kPoint.first] = std::make_shared<
                    const CFEOverlapOperatorContext<ValueTypeWaveFunctionBasis,
                                                    ValueTypeWaveFunctionCoeff,
                                                    memorySpace,
                                                    dim>>(basisManager,
                                                          cfeOverlap,
                                                          d_linAlgOpContext);

                  d_MInvContext[kPoint.first] =
                    std::make_shared<const CFEOverlapInverseOpContextGLL<
                      ValueTypeWaveFunctionBasis,
                      ValueTypeWaveFunctionCoeff,
                      memorySpace,
                      dim>>(basisManager, cfeOverlap, d_linAlgOpContext);
                }
            }
          return;
        }

      // The enriched path exists only where the wavefunction coefficient
      // and basis types agree, since the enrichment carries the phase.
      if constexpr (!std::is_same<ValueTypeWaveFunctionCoeff,
                                  ValueTypeWaveFunctionBasis>::value)
        {
          utils::throwException(false,
                                "An enriched basis needs the wavefunction "
                                "coefficient and basis types to match.");
        }
      else
        {
          for (const auto &kPoint : d_kPoints)
            {
              const auto &basisManager =
                *d_eigenSolveBasisManager.at(kPoint.first);

              const auto &cfeOverlap = *getCfeEigenSolveDataStorage("Overlap");
              const auto &cfeHamiltonian =
                *getCfeEigenSolveDataStorage("ElectrostaticsHamiltonian");

              // an enriched overlap is block structured, so each context
              // takes the classical and the enrichment block separately
              const auto &efeHamiltonian =
                *d_eigenSolveDataStorages.at("ElectrostaticsHamiltonian")
                   .at(kPoint.first);

              d_MContext[kPoint.first] = std::make_shared<
                const OrthoEFEOverlapOperatorContext<ValueTypeWaveFunctionBasis,
                                                     ValueTypeWaveFunctionCoeff,
                                                     memorySpace,
                                                     dim>>(basisManager,
                                                           cfeHamiltonian,
                                                           efeHamiltonian,
                                                           cfeHamiltonian,
                                                           maxCellBlock,
                                                           d_maxFieldBlock,
                                                           d_linAlgOpContext,
                                                           true);

              d_MContextForInv[kPoint.first] = std::make_shared<
                const OrthoEFEOverlapOperatorContext<ValueTypeWaveFunctionBasis,
                                                     ValueTypeWaveFunctionCoeff,
                                                     memorySpace,
                                                     dim>>(basisManager,
                                                           cfeOverlap,
                                                           efeHamiltonian,
                                                           cfeOverlap,
                                                           d_linAlgOpContext,
                                                           true);

              d_MInvContext[kPoint.first] =
                std::make_shared<const OEFEAtomBlockOverlapInvOpContextGLL<
                  ValueTypeWaveFunctionBasis,
                  ValueTypeWaveFunctionCoeff,
                  memorySpace,
                  dim>>(basisManager,
                        cfeOverlap,
                        efeHamiltonian,
                        cfeOverlap,
                        d_linAlgOpContext);
            }
        }
    }

    template <typename ValueTypeElectrostaticsCoeff,
              typename ValueTypeElectrostaticsBasis,
              typename ValueTypeWaveFunctionCoeff,
              typename ValueTypeWaveFunctionBasis,
              utils::MemorySpace memorySpace,
              size_type          dim>
    const std::map<
      kpoint::KPointId,
      std::shared_ptr<const typename BasisSetup<ValueTypeElectrostaticsCoeff,
                                                ValueTypeElectrostaticsBasis,
                                                ValueTypeWaveFunctionCoeff,
                                                ValueTypeWaveFunctionBasis,
                                                memorySpace,
                                                dim>::OpContext>> &
    BasisSetup<ValueTypeElectrostaticsCoeff,
               ValueTypeElectrostaticsBasis,
               ValueTypeWaveFunctionCoeff,
               ValueTypeWaveFunctionBasis,
               memorySpace,
               dim>::getMContext() const
    {
      utils::throwException(!d_MContext.empty(), "reinit has not been called.");
      return d_MContext;
    }

    template <typename ValueTypeElectrostaticsCoeff,
              typename ValueTypeElectrostaticsBasis,
              typename ValueTypeWaveFunctionCoeff,
              typename ValueTypeWaveFunctionBasis,
              utils::MemorySpace memorySpace,
              size_type          dim>
    const std::map<
      kpoint::KPointId,
      std::shared_ptr<const typename BasisSetup<ValueTypeElectrostaticsCoeff,
                                                ValueTypeElectrostaticsBasis,
                                                ValueTypeWaveFunctionCoeff,
                                                ValueTypeWaveFunctionBasis,
                                                memorySpace,
                                                dim>::OpContext>> &
    BasisSetup<ValueTypeElectrostaticsCoeff,
               ValueTypeElectrostaticsBasis,
               ValueTypeWaveFunctionCoeff,
               ValueTypeWaveFunctionBasis,
               memorySpace,
               dim>::getMContextForInv() const
    {
      utils::throwException(!d_MContextForInv.empty(),
                            "reinit has not been called.");
      return d_MContextForInv;
    }

    template <typename ValueTypeElectrostaticsCoeff,
              typename ValueTypeElectrostaticsBasis,
              typename ValueTypeWaveFunctionCoeff,
              typename ValueTypeWaveFunctionBasis,
              utils::MemorySpace memorySpace,
              size_type          dim>
    const std::map<
      kpoint::KPointId,
      std::shared_ptr<const typename BasisSetup<ValueTypeElectrostaticsCoeff,
                                                ValueTypeElectrostaticsBasis,
                                                ValueTypeWaveFunctionCoeff,
                                                ValueTypeWaveFunctionBasis,
                                                memorySpace,
                                                dim>::OpContext>> &
    BasisSetup<ValueTypeElectrostaticsCoeff,
               ValueTypeElectrostaticsBasis,
               ValueTypeWaveFunctionCoeff,
               ValueTypeWaveFunctionBasis,
               memorySpace,
               dim>::getMInvContext() const
    {
      utils::throwException(!d_MInvContext.empty(),
                            "reinit has not been called.");
      return d_MInvContext;
    }

    template <typename ValueTypeElectrostaticsCoeff,
              typename ValueTypeElectrostaticsBasis,
              typename ValueTypeWaveFunctionCoeff,
              typename ValueTypeWaveFunctionBasis,
              utils::MemorySpace memorySpace,
              size_type          dim>
    void
    BasisSetup<ValueTypeElectrostaticsCoeff,
               ValueTypeElectrostaticsBasis,
               ValueTypeWaveFunctionCoeff,
               ValueTypeWaveFunctionBasis,
               memorySpace,
               dim>::makeSymImageBases(const atoms::AtomicSystemSetup
                                         &atomicSystem)
    {
      d_symImageDataStorages.clear();
      d_symImageBasisManagers.clear();

      if (d_spaceGroup == nullptr)
        return;

      // a classical basis carries no phase, so every image k is served by
      // the one basis the irreducible points already use
      if (d_basisType == BasisType::CFE)
        {
          for (const auto &keyAndImages : d_symImagesOfKPoint)
            for (size_type iImage = 1; iImage < keyAndImages.second.size();
                 iImage++)
              {
                const kpoint::KPointId kImage =
                  keyAndImages.second[iImage].kPointId;
                d_symImageDataStorages[kImage] =
                  getCfeEigenSolveDataStorage("ElectrostaticsHamiltonian");
                d_symImageBasisManagers[kImage] =
                  d_eigenSolveBasisManager.at(d_kPoints.begin()->first);
              }
          return;
        }

      if constexpr (!std::is_same<ValueTypeWaveFunctionCoeff,
                                  ValueTypeWaveFunctionBasis>::value)
        {
          utils::throwException(false,
                                "An enriched basis needs the wavefunction "
                                "coefficient and basis types to match.");
        }
      else
        {
          BasisStorageAttributesBoolMap storeValuesAndGradient;
          storeValuesAndGradient[BasisStorageAttributes::StoreValues]   = true;
          storeValuesAndGradient[BasisStorageAttributes::StoreGradient] = true;
          storeValuesAndGradient[BasisStorageAttributes::StoreHessian]  = false;
          storeValuesAndGradient[BasisStorageAttributes::StoreOverlap]  = false;
          storeValuesAndGradient[BasisStorageAttributes::StoreGradNiGradNj] =
            false;
          storeValuesAndGradient[BasisStorageAttributes::StoreJxW] = true;

          // an image basis mirrors the one the Hamiltonian is assembled
          // on, differing only in the k its enrichment carries
          const std::shared_ptr<const quadrature::QuadratureRuleContainer>
            container =
              d_quadratureRuleContainers.at("ElectrostaticsHamiltonian");
          const quadrature::QuadratureRuleAttributes &attributes =
            container->getQuadratureRuleAttributes();

          const auto cfeDofHandler =
            d_eciEigenSolve.begin()->second->getCFEBasisDofHandler();

          for (const auto &keyAndImages : d_symImagesOfKPoint)
            for (size_type iImage = 1; iImage < keyAndImages.second.size();
                 iImage++)
              {
                const kpoint::KPointId kImage =
                  keyAndImages.second[iImage].kPointId;
                if (d_symImageBasisManagers.count(kImage) == 1)
                  continue;

                const utils::Point kImageCoord = d_spaceGroup->getImageKPoint(
                  d_kPoints.at(keyAndImages.first).coord,
                  keyAndImages.second[iImage].symOpIndex);

                auto eciAtImage =
                  std::make_shared<const EnrichmentClassicalInterfaceSpherical<
                    ValueTypeWaveFunctionCoeff,
                    ValueTypeWaveFunctionBasis,
                    memorySpace,
                    dim>>(cfeDofHandler,
                          atomicSystem.getEnrichmentDataContainer(),
                          ECIDefaults::ATOM_PARTITION_TOLERANCE,
                          atomicSystem.getAtomSymbols(),
                          atomicSystem.getAtomCoordinates(),
                          "orbital",
                          d_comm,
                          d_imageAtomGenerator,
                          kImageCoord);

                auto dofHandlerAtImage = std::make_shared<
                  EFEBasisDofHandlerDealii<ValueTypeWaveFunctionCoeff,
                                           ValueTypeWaveFunctionBasis,
                                           memorySpace,
                                           dim>>(eciAtImage, d_comm);

                // an adaptive rule differs cell by cell, which only the
                // general storage class handles
                std::shared_ptr<
                  FEBasisDataStorage<ValueTypeWaveFunctionBasis, memorySpace>>
                  storage = nullptr;

                if (attributes.getQuadratureFamily() ==
                    quadrature::QuadratureFamily::ADAPTIVE)
                  storage = std::make_shared<
                    EFEBasisDataStorageDealii<ValueTypeWaveFunctionCoeff,
                                              ValueTypeWaveFunctionBasis,
                                              memorySpace,
                                              dim>>(
                    dofHandlerAtImage,
                    attributes,
                    storeValuesAndGradient,
                    *d_linAlgOpContext,
                    getCfeEigenSolveDataStorage("ElectrostaticsHamiltonian"),
                    d_basisScratchEigenSolve,
                    true);
                else
                  storage = std::make_shared<
                    EFEBDSOnTheFlyComputeDealii<ValueTypeWaveFunctionCoeff,
                                                ValueTypeWaveFunctionBasis,
                                                memorySpace,
                                                dim>>(
                    dofHandlerAtImage,
                    attributes,
                    storeValuesAndGradient,
                    BasisDataStorageDefaults<memorySpace>::CELL_BATCH_SIZE,
                    *d_linAlgOpContext,
                    getCfeEigenSolveDataStorage("ElectrostaticsHamiltonian"),
                    true,
                    false,
                    d_basisScratchEigenSolve);

                storage->evaluateBasisData(attributes,
                                           container,
                                           storeValuesAndGradient);

                d_symImageDataStorages[kImage]  = storage;
                d_symImageBasisManagers[kImage] = std::make_shared<
                  const FEBasisManager<ValueTypeWaveFunctionCoeff,
                                       ValueTypeWaveFunctionBasis,
                                       memorySpace,
                                       dim>>(dofHandlerAtImage);
              }
        }
    }

    template <typename ValueTypeElectrostaticsCoeff,
              typename ValueTypeElectrostaticsBasis,
              typename ValueTypeWaveFunctionCoeff,
              typename ValueTypeWaveFunctionBasis,
              utils::MemorySpace memorySpace,
              size_type          dim>
    const std::map<
      kpoint::KPointId,
      std::shared_ptr<
        const FEBasisDataStorage<ValueTypeWaveFunctionBasis, memorySpace>>> &
    BasisSetup<ValueTypeElectrostaticsCoeff,
               ValueTypeElectrostaticsBasis,
               ValueTypeWaveFunctionCoeff,
               ValueTypeWaveFunctionBasis,
               memorySpace,
               dim>::getSymImageDataStorages() const
    {
      return d_symImageDataStorages;
    }

    template <typename ValueTypeElectrostaticsCoeff,
              typename ValueTypeElectrostaticsBasis,
              typename ValueTypeWaveFunctionCoeff,
              typename ValueTypeWaveFunctionBasis,
              utils::MemorySpace memorySpace,
              size_type          dim>
    const std::map<
      kpoint::KPointId,
      std::shared_ptr<const FEBasisManager<ValueTypeWaveFunctionCoeff,
                                           ValueTypeWaveFunctionBasis,
                                           memorySpace,
                                           dim>>> &
    BasisSetup<ValueTypeElectrostaticsCoeff,
               ValueTypeElectrostaticsBasis,
               ValueTypeWaveFunctionCoeff,
               ValueTypeWaveFunctionBasis,
               memorySpace,
               dim>::getSymImageBasisManagers() const
    {
      return d_symImageBasisManagers;
    }

    template <typename ValueTypeElectrostaticsCoeff,
              typename ValueTypeElectrostaticsBasis,
              typename ValueTypeWaveFunctionCoeff,
              typename ValueTypeWaveFunctionBasis,
              utils::MemorySpace memorySpace,
              size_type          dim>
    std::shared_ptr<const SpaceGroup>
    BasisSetup<ValueTypeElectrostaticsCoeff,
               ValueTypeElectrostaticsBasis,
               ValueTypeWaveFunctionCoeff,
               ValueTypeWaveFunctionBasis,
               memorySpace,
               dim>::getSpaceGroup() const
    {
      return d_spaceGroup;
    }

    template <typename ValueTypeElectrostaticsCoeff,
              typename ValueTypeElectrostaticsBasis,
              typename ValueTypeWaveFunctionCoeff,
              typename ValueTypeWaveFunctionBasis,
              utils::MemorySpace memorySpace,
              size_type          dim>
    std::shared_ptr<const PeriodicImageAtomGenerator>
    BasisSetup<ValueTypeElectrostaticsCoeff,
               ValueTypeElectrostaticsBasis,
               ValueTypeWaveFunctionCoeff,
               ValueTypeWaveFunctionBasis,
               memorySpace,
               dim>::getImageAtomGenerator() const
    {
      return d_imageAtomGenerator;
    }

    template <typename ValueTypeElectrostaticsCoeff,
              typename ValueTypeElectrostaticsBasis,
              typename ValueTypeWaveFunctionCoeff,
              typename ValueTypeWaveFunctionBasis,
              utils::MemorySpace memorySpace,
              size_type          dim>
    const std::map<kpoint::KPointId, kpoint::KPointData> &
    BasisSetup<ValueTypeElectrostaticsCoeff,
               ValueTypeElectrostaticsBasis,
               ValueTypeWaveFunctionCoeff,
               ValueTypeWaveFunctionBasis,
               memorySpace,
               dim>::getKPoints() const
    {
      return d_kPoints;
    }

    template <typename ValueTypeElectrostaticsCoeff,
              typename ValueTypeElectrostaticsBasis,
              typename ValueTypeWaveFunctionCoeff,
              typename ValueTypeWaveFunctionBasis,
              utils::MemorySpace memorySpace,
              size_type          dim>
    const std::map<kpoint::KPointId, std::vector<kpoint::SymImage>> &
    BasisSetup<ValueTypeElectrostaticsCoeff,
               ValueTypeElectrostaticsBasis,
               ValueTypeWaveFunctionCoeff,
               ValueTypeWaveFunctionBasis,
               memorySpace,
               dim>::getSymImagesOfKPoint() const
    {
      return d_symImagesOfKPoint;
    }

    template <typename ValueTypeElectrostaticsCoeff,
              typename ValueTypeElectrostaticsBasis,
              typename ValueTypeWaveFunctionCoeff,
              typename ValueTypeWaveFunctionBasis,
              utils::MemorySpace memorySpace,
              size_type          dim>
    std::shared_ptr<const FEBasisDofHandler<ValueTypeElectrostaticsCoeff,
                                            utils::MemorySpace::HOST,
                                            dim>>
    BasisSetup<ValueTypeElectrostaticsCoeff,
               ValueTypeElectrostaticsBasis,
               ValueTypeWaveFunctionCoeff,
               ValueTypeWaveFunctionBasis,
               memorySpace,
               dim>::getElectrostaticsDofHandler() const
    {
      utils::throwException(d_electrostaticsDofHandler != nullptr,
                            "reinit has not been called.");
      return d_electrostaticsDofHandler;
    }

    template <typename ValueTypeElectrostaticsCoeff,
              typename ValueTypeElectrostaticsBasis,
              typename ValueTypeWaveFunctionCoeff,
              typename ValueTypeWaveFunctionBasis,
              utils::MemorySpace memorySpace,
              size_type          dim>
    const std::map<
      kpoint::KPointId,
      std::shared_ptr<
        FEBasisDofHandler<ValueTypeWaveFunctionCoeff, memorySpace, dim>>> &
    BasisSetup<ValueTypeElectrostaticsCoeff,
               ValueTypeElectrostaticsBasis,
               ValueTypeWaveFunctionCoeff,
               ValueTypeWaveFunctionBasis,
               memorySpace,
               dim>::getEigenSolveDofHandlers() const
    {
      return d_eigenSolveDofHandler;
    }

    template <typename ValueTypeElectrostaticsCoeff,
              typename ValueTypeElectrostaticsBasis,
              typename ValueTypeWaveFunctionCoeff,
              typename ValueTypeWaveFunctionBasis,
              utils::MemorySpace memorySpace,
              size_type          dim>
    std::shared_ptr<const FEBasisDataStorage<ValueTypeElectrostaticsBasis,
                                             utils::MemorySpace::HOST>>
    BasisSetup<ValueTypeElectrostaticsCoeff,
               ValueTypeElectrostaticsBasis,
               ValueTypeWaveFunctionCoeff,
               ValueTypeWaveFunctionBasis,
               memorySpace,
               dim>::getElectrostaticsDataStorage(const std::string &name) const
    {
      const auto iter = d_electrostaticsDataStorages.find(name);
      utils::throwException(iter != d_electrostaticsDataStorages.end(),
                            "No electrostatics data storage named \"" + name +
                              "\". Has reinit been called?");
      return iter->second;
    }

    // the combinations the drivers span: a classical basis stays real even
    // with complex coefficients, an enriched one follows them
    template class BasisSetup<double,
                              double,
                              double,
                              double,
                              utils::MemorySpace::HOST,
                              3>;

    template class BasisSetup<double,
                              double,
                              std::complex<double>,
                              double,
                              utils::MemorySpace::HOST,
                              3>;

    template class BasisSetup<double,
                              double,
                              std::complex<double>,
                              std::complex<double>,
                              utils::MemorySpace::HOST,
                              3>;

#ifdef DFTEFE_WITH_DEVICE
    template class BasisSetup<double,
                              double,
                              double,
                              double,
                              utils::MemorySpace::DEVICE,
                              3>;

    template class BasisSetup<double,
                              double,
                              std::complex<double>,
                              double,
                              utils::MemorySpace::DEVICE,
                              3>;

    template class BasisSetup<double,
                              double,
                              std::complex<double>,
                              std::complex<double>,
                              utils::MemorySpace::DEVICE,
                              3>;
#endif

  } // end of namespace basis
} // end of namespace dftefe
