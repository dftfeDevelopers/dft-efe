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


#include <ksdft/RunKohnShamDFT.h>
#include <ksdft/KSDFTParameters.h>
#include <ksdft/KSDFTSetup.h>
#include <atoms/AtomicSystemParameters.h>
#include <atoms/AtomicSystemSetup.h>
#include <basis/BasisParameters.h>
#include <basis/BasisSetup.h>
#include <electrostatics/PoissonParameters.h>
#include <linearAlgebra/LinAlgOpContext.h>
#include <quadrature/QuadratureRuleParameters.h>
#include <utils/ConditionalOStream.h>
#include <utils/Exceptions.h>
#include <utils/MPIWrapper.h>
#include <utils/Profiler.h>
#include <algorithm>
#include <fstream>
#include <iomanip>
#include <complex>
#include <iostream>
#include <map>
#include <memory>
#include <string>
#include <type_traits>
#include <vector>

namespace dftefe
{
  namespace ksdft
  {
    template <typename ValueTypeElectrostaticsCoeff,
              typename ValueTypeElectrostaticsBasis,
              typename ValueTypeWaveFunctionCoeff,
              typename ValueTypeWaveFunctionBasis,
              utils::MemorySpace memorySpace,
              size_type          dim>
    void
    runKohnShamDFT(const utils::JsonReader &  json,
                   const std::string &        baseDirectory,
                   const bool                 isPseudopotential,
                   const SpinMode             spinMode,
                   const utils::mpi::MPIComm &comm)
    {
      int rank;
      utils::mpi::MPICommRank(comm, &rank);
      utils::ConditionalOStream rootCout(std::cout);
      rootCout.setCondition(rank == 0);

      utils::Profiler<memorySpace> profiler(comm, "Total Statistics");
      profiler.registerStart("Reading the parameter file");

      atoms::AtomicSystemParameters atomicSystemParams;
      atoms::readAtomicSystemParameters(json,
                                        dim,
                                        baseDirectory,
                                        atomicSystemParams);

      basis::MeshParameters meshParams;
      basis::readMeshParameters(json, meshParams);

      basis::BasisParameters basisParams;
      basis::readBasisParameters(json, basisParams);

      // the Poisson route decides which basis data storages exist, so it
      // is read before the quadratures that name them
      electrostatics::PoissonParameters poissonParams;
      electrostatics::readPoissonParameters(json, baseDirectory, poissonParams);

      std::map<std::string, quadrature::QuadratureRuleParameters> quadParams;
      basis::readQuadratureParameters(json,
                                      basisParams.basisType,
                                      meshParams,
                                      isPseudopotential,
                                      poissonParams.isDeltaRhoPoissonSolve,
                                      poissonParams.isNumericalNuclearSolve,
                                      !poissonParams.tciaParams.folderName
                                         .empty(),
                                      quadParams);

      basis::KPointParameters kPointParams;
      basis::readKPointParameters(json, dim, kPointParams);

      SCFParameters scfParams;
      readSCFParameters(json, scfParams);

      EigenSolverParameters eigenSolverParams;
      readEigenSolverParameters(json, eigenSolverParams);

      XCParameters xcParams;
      readXCParameters(json, xcParams);

      const SolverMode solverMode = readSolverMode(json);

      OutputParameters outputParams;
      readOutputParameters(json, outputParams);

      FDForceParameters fdParams;
      if (solverMode == SolverMode::FDForceCheck)
        readFDForceParameters(json, fdParams);

      json.throwOnUnusedKeys();
      profiler.registerEnd("Reading the parameter file");

      // every parameter the run uses, the ones the file leaves to a
      // default included, so the output records the whole input
      rootCout << "\n---------------- Run parameters ----------------\n";

      rootCout << "[Mode]\n";
      rootCout << "  dataType: "
               << (std::is_same<ValueTypeWaveFunctionCoeff, double>::value ?
                     "real" :
                     "complex")
               << "\n";
      rootCout << "  calculationType: " << (isPseudopotential ? "psp" : "ae")
               << "\n";
      rootCout << "  spinMode: "
               << (spinMode == SpinMode::Unpolarized ?
                     "Unpolarized" :
                     (spinMode == SpinMode::Collinear ? "Collinear" :
                                                        "NonCollinear"))
               << "\n";
      rootCout << "  memorySpace: "
               << (memorySpace == utils::MemorySpace::HOST ? "host" : "device")
               << "\n";
      rootCout << "  solverMode: "
               << (solverMode == SolverMode::GS ? "GS" : "FDForceCheck")
               << "\n";

      rootCout << "[Output]\n";
      rootCout << "  computeForces: "
               << (outputParams.computeForces ? "true" : "false") << "\n";
      rootCout << "  computeStress: "
               << (outputParams.computeStress ? "true" : "false") << "\n";

      if (solverMode == SolverMode::FDForceCheck)
        {
          rootCout << "[FDCheck]\n";
          rootCout << "  atomIds:";
          for (size_type i = 0; i < fdParams.atomIds.size(); i++)
            rootCout << " " << fdParams.atomIds[i];
          rootCout << "\n";
          rootCout << "  dims:";
          for (size_type i = 0; i < fdParams.dims.size(); i++)
            rootCout << " " << fdParams.dims[i];
          rootCout << "\n";
          rootCout << "  gridSize: " << fdParams.gridSize << "\n";
          rootCout << "  stencil: " << fdParams.stencil << "\n";
        }

      rootCout << "[Geometry]\n";
      for (size_type i = 0; i < atomicSystemParams.domainVectors.size(); i++)
        {
          rootCout << "  domainVectors[" << i << "]:";
          for (size_type j = 0; j < atomicSystemParams.domainVectors[i].size();
               j++)
            rootCout << " " << atomicSystemParams.domainVectors[i][j];
          rootCout << "\n";
        }
      rootCout << "  periodic:";
      for (size_type i = 0; i < atomicSystemParams.isPeriodicFlags.size(); i++)
        rootCout << " "
                 << (atomicSystemParams.isPeriodicFlags[i] ? "true" : "false");
      rootCout << "\n";

      rootCout << "[Mesh]\n";
      rootCout << "  feOrderElectrostatics: "
               << meshParams.feOrderElectrostatics << "\n";
      rootCout << "  feOrderEigenSolve: " << meshParams.feOrderEigenSolve
               << "\n";
      rootCout << "  radiusAtAtom: " << meshParams.radiusAtAtom << "\n";
      rootCout << "  meshSizeAtAtom: " << meshParams.meshSizeAtAtom << "\n";
      rootCout << "  radiusAroundAtom: " << meshParams.radiusAroundAtom
               << "\n";
      rootCout << "  meshSizeAroundAtom: " << meshParams.meshSizeAroundAtom
               << "\n";

      rootCout << "[Basis]\n";
      rootCout << "  basisType: "
               << (basisParams.basisType == basis::BasisType::CFE ?
                     "CFE" :
                     "OrthoEFE")
               << "\n";

      rootCout << "[Electrostatics]\n";
      rootCout << "  rc: " << poissonParams.rc << "\n";
      rootCout << "  isNumericalNuclearSolve: "
               << (poissonParams.isNumericalNuclearSolve ? "true" : "false")
               << "\n";
      rootCout << "  isDeltaRhoPoissonSolve: "
               << (poissonParams.isDeltaRhoPoissonSolve ? "true" : "false")
               << "\n";
      rootCout << "  usesTCIAData: "
               << (poissonParams.tciaParams.folderName.empty() ? "false" :
                                                                 "true")
               << "\n";

      rootCout << "[SCF]\n";
      rootCout << "  maxSCFIter: " << scfParams.maxSCFIter << "\n";
      rootCout << "  scfDensityResidualNormTolerance: "
               << scfParams.scfDensityResidualNormTolerance << "\n";
      rootCout << "  mixingHistory: " << scfParams.mixingHistory << "\n";
      rootCout << "  mixingParameter: " << scfParams.mixingParameter << "\n";
      rootCout << "  isAdaptiveAndersonMixingParameter: "
               << (scfParams.isAdaptiveAndersonMixingParameter ? "true" :
                                                                 "false")
               << "\n";
      rootCout << "  evaluateEnergyEverySCF: "
               << (scfParams.evaluateEnergyEverySCF ? "true" : "false")
               << "\n";

      std::string orthoTypeName = "CholeskyGramSchmidt";
      if (eigenSolverParams.orthoType ==
          linearAlgebra::OrthogonalizationType::MULTIPASS_CGS)
        orthoTypeName = "MultipassCGS";
      else if (eigenSolverParams.orthoType ==
               linearAlgebra::OrthogonalizationType::MULTIPASS_LOWDIN)
        orthoTypeName = "MultipassLowdin";

      rootCout << "[EigenSolver]\n";
      rootCout << "  numWantedEigenvalues: "
               << eigenSolverParams.numWantedEigenvalues << "\n";
      rootCout << "  eigenSolveResidualTolerance: "
               << eigenSolverParams.eigenSolveResidualTolerance << "\n";
      rootCout << "  maxChebyshevFilterPass: "
               << eigenSolverParams.maxChebyshevFilterPass << "\n";
      rootCout << "  startingWaveFunction: "
               << eigenSolverParams.startingWaveFunction << "\n";
      rootCout << "  chebyshevPolynomialDegree: "
               << eigenSolverParams.chebyshevPolynomialDegree
               << (eigenSolverParams.chebyshevPolynomialDegree == 0 ?
                     " (taken from the spectrum)" :
                     "")
               << "\n";
      rootCout << "  smearingTemperature: "
               << eigenSolverParams.smearingTemperature << "\n";
      rootCout << "  fermiEnergyTolerance: "
               << eigenSolverParams.fermiEnergyTolerance << "\n";
      rootCout << "  fracOccupancyTolerance: "
               << eigenSolverParams.fracOccupancyTolerance << "\n";
      rootCout << "  isGHEP: "
               << (eigenSolverParams.isGHEP ? "true" : "false") << "\n";
      rootCout << "  orthoType: " << orthoTypeName
               << (eigenSolverParams.isGHEP ? " (unused, isGHEP is true)" : "")
               << "\n";

      rootCout << "[XC]\n";
      rootCout << "  functional: " << xcParams.functional << "\n";

      rootCout << "[KPointInfo]\n";
      rootCout << "  samplingPoints:";
      for (size_type i = 0; i < kPointParams.samplingPoints.size(); i++)
        rootCout << " " << kPointParams.samplingPoints[i];
      rootCout << "\n";
      rootCout << "  samplingShift:";
      for (size_type i = 0; i < kPointParams.samplingShift.size(); i++)
        rootCout << " " << (kPointParams.samplingShift[i] ? "true" : "false");
      rootCout << "\n";
      rootCout << "  useGroupSymmetry: "
               << (kPointParams.useGroupSymmetry ? "true" : "false") << "\n";
      rootCout << "  useTimeReversalSymmetry: "
               << (kPointParams.useTimeReversalSymmetry ? "true" : "false")
               << "\n";
      rootCout << "  kPointsFromFile: "
               << (kPointParams.kPointRuleFile.empty() ? "false" : "true")
               << "\n";

      rootCout << "[Quadrature]\n";
      for (const auto &nameAndParams : quadParams)
        {
          std::string familyName = "Gauss";
          if (nameAndParams.second.family == quadrature::QuadratureFamily::GLL)
            familyName = "GLL";
          else if (nameAndParams.second.family ==
                   quadrature::QuadratureFamily::GAUSS_SUBDIVIDED)
            familyName = "GaussSubdivided";
          else if (nameAndParams.second.family ==
                   quadrature::QuadratureFamily::ADAPTIVE)
            familyName = "Adaptive";

          rootCout << "  " << nameAndParams.first << ":\n";
          rootCout << "    family: " << familyName << "\n";

          if (nameAndParams.second.family ==
              quadrature::QuadratureFamily::ADAPTIVE)
            {
              std::string baseFamilyName = "Gauss";
              if (nameAndParams.second.baseFamily ==
                  quadrature::QuadratureFamily::GLL)
                baseFamilyName = "GLL";
              else if (nameAndParams.second.baseFamily ==
                       quadrature::QuadratureFamily::GAUSS_SUBDIVIDED)
                baseFamilyName = "GaussSubdivided";

              rootCout << "    base/family: " << baseFamilyName << "\n";
              rootCout << "    base/order1D: "
                       << nameAndParams.second.baseOrder1D << "\n";
              if (nameAndParams.second.baseFamily ==
                  quadrature::QuadratureFamily::GAUSS_SUBDIVIDED)
                rootCout << "    base/copies: " << nameAndParams.second.copies
                         << "\n";
              rootCout << "    absTolerance: "
                       << nameAndParams.second.absTolerance << "\n";
              rootCout << "    relTolerance: "
                       << nameAndParams.second.relTolerance << "\n";
              rootCout << "    integralThreshold: "
                       << nameAndParams.second.integralThreshold << "\n";
              rootCout << "    functions:";
              for (size_type i = 0;
                   i < nameAndParams.second.functionNames.size();
                   i++)
                rootCout << " " << nameAndParams.second.functionNames[i];
              rootCout << "\n";
            }
          else
            {
              rootCout << "    order1D: " << nameAndParams.second.order1D
                       << "\n";
              if (nameAndParams.second.family ==
                  quadrature::QuadratureFamily::GAUSS_SUBDIVIDED)
                rootCout << "    copies: " << nameAndParams.second.copies
                         << "\n";
            }
        }

      rootCout << "------------------------------------------------\n\n";

      // Real arithmetic cannot carry the phase of a general k-point, so a
      // real run away from Gamma is wrong rather than merely slow.
      if constexpr (std::is_same<ValueTypeWaveFunctionCoeff, double>::value)
        {
          bool isGammaOnly = kPointParams.kPointRuleFile.empty();
          for (size_type i = 0; i < dim; i++)
            isGammaOnly = isGammaOnly && kPointParams.samplingPoints[i] == 1 &&
                          !kPointParams.samplingShift[i];

          utils::throwException(
            isGammaOnly,
            "\"Mode/dataType\" is real, but \"KPointInfo\" asks for more "
            "than the Gamma point. A general k-point needs complex "
            "wavefunctions, so set the data type to complex.");
        }

      profiler.registerStart("Reading the atomic system");
      atoms::AtomicSystemSetup atomicSystem(atomicSystemParams, comm);
      atomicSystem.readEnrichmentData(poissonParams.rc,
                                      poissonParams.isDeltaRhoPoissonSolve,
                                      isPseudopotential);
      rootCout << "Number of electrons: " << atomicSystem.getNumElectrons()
               << "\n";

      // Half the electrons fill the lowest states, so a count at or below
      // that leaves the smearing nothing to act on; the 20 percent buffer
      // above it is what the per folder drivers use.
      if (eigenSolverParams.numWantedEigenvalues <=
          atomicSystem.getNumElectrons() / 2.0)
        {
          eigenSolverParams.numWantedEigenvalues =
            atomicSystem.getNumElectrons() / 2.0 +
            std::max(0.2 * (atomicSystem.getNumElectrons() / 2.0), 20.0);
          rootCout << "  numWantedEigenvalues raised to "
                   << eigenSolverParams.numWantedEigenvalues
                   << ", the requested value being at or below half the "
                      "number of electrons\n";
        }

      rootCout << "Number of atoms: "
               << atomicSystem.getAtomCoordinates().size() << "\n";

      // one line per species rather than per atom, the coordinates of every
      // atom being printed later alongside the domain they sit in
      for (const auto &symbolAndCharge : atomicSystem.getAtomSymbolToCharge())
        {
          size_type nOfThisSymbol = 0;
          for (size_type i = 0; i < atomicSystem.getAtomSymbols().size(); i++)
            if (atomicSystem.getAtomSymbols()[i] == symbolAndCharge.first)
              nOfThisSymbol++;
          rootCout << symbolAndCharge.first << " : " << nOfThisSymbol
                   << " atoms, charge " << symbolAndCharge.second << "\n";
        }

      for (const auto &symbolAndFile :
           atomicSystem.getAtomSymbolToBasisFileName())
        {
          rootCout << "Cutoff and smoothness for " << symbolAndFile.first
                   << "\n";
          rootCout << " for orbital : ";
          for (const auto &sphericalData :
               atomicSystem.getEnrichmentDataContainer()->getSphericalData(
                 symbolAndFile.first, "orbital"))
            rootCout << sphericalData->getCutoff() << ","
                     << sphericalData->getSmoothness() << "\t";
          rootCout << "\n";

          const std::vector<std::string> rhoVtotFields{"vtotal", "density"};
          if (atomicSystem.getRhoVtotDataContainer() != nullptr)
            for (const std::string &field : rhoVtotFields)
              {
                rootCout << " for " << field << " : ";
                for (const auto &sphericalData :
                     atomicSystem.getRhoVtotDataContainer()->getSphericalData(
                       symbolAndFile.first, field))
                  rootCout << sphericalData->getCutoff() << ","
                           << sphericalData->getSmoothness() << "\t";
                rootCout << "\n";
              }
        }
      profiler.registerEnd("Reading the atomic system");

      profiler.registerStart("Setting LinAlgOpContext");
      std::shared_ptr<linearAlgebra::LinAlgOpContext<memorySpace>>
        linAlgOpContext =
          std::make_shared<linearAlgebra::LinAlgOpContext<memorySpace>>(50);
      profiler.registerEnd("Setting LinAlgOpContext");

      profiler.registerStart("Building the basis");
      basis::BasisSetup<ValueTypeElectrostaticsCoeff,
                        ValueTypeElectrostaticsBasis,
                        ValueTypeWaveFunctionCoeff,
                        ValueTypeWaveFunctionBasis,
                        memorySpace,
                        dim>
        basisSetup(meshParams,
                   basisParams,
                   quadParams,
                   kPointParams,
                   poissonParams.rc,
                   eigenSolverParams.numWantedEigenvalues,
                   poissonParams.isDeltaRhoPoissonSolve,
                   spinMode != SpinMode::Unpolarized,
                   atomicSystem,
                   atomicSystemParams.domainVectors,
                   atomicSystemParams.isPeriodicFlags,
                   linAlgOpContext,
                   comm);

      profiler.registerEnd("Building the basis");

      std::vector<int>    fdOffsets;
      std::vector<double> fdCoefficients;
      if (solverMode == SolverMode::FDForceCheck)
        {
          for (size_type i = 0; i < fdParams.atomIds.size(); i++)
            utils::throwException(
              fdParams.atomIds[i] <
                atomicSystem.getAtomCoordinates().size(),
              "\"FDCheck/atomIds\" names an atom past the end of the "
              "system read from \"Atoms/coordinatesFile\".");

          if (fdParams.stencil == 3)
            {
              fdOffsets      = std::vector<int>{-1, 1};
              fdCoefficients = std::vector<double>{-1.0 / 2.0, 1.0 / 2.0};
            }
          else if (fdParams.stencil == 5)
            {
              fdOffsets      = std::vector<int>{-2, -1, 1, 2};
              fdCoefficients = std::vector<double>{1.0 / 12.0,
                                                   -2.0 / 3.0,
                                                   2.0 / 3.0,
                                                   -1.0 / 12.0};
            }
          else
            {
              fdOffsets      = std::vector<int>{-3, -2, -1, 1, 2, 3};
              fdCoefficients = std::vector<double>{-1.0 / 60.0,
                                                   3.0 / 20.0,
                                                   -3.0 / 4.0,
                                                   3.0 / 4.0,
                                                   -3.0 / 20.0,
                                                   1.0 / 60.0};
            }
        }

      const size_type numComponents =
        solverMode == SolverMode::FDForceCheck ?
          fdParams.atomIds.size() * fdParams.dims.size() :
          0;
      const size_type numEvaluations =
        solverMode == SolverMode::FDForceCheck ?
          numComponents * fdOffsets.size() :
          1;

      std::vector<double> evaluationEnergies(numEvaluations, 0.0);

      std::shared_ptr<KSDFTSetup<ValueTypeElectrostaticsCoeff,
                                 ValueTypeElectrostaticsBasis,
                                 ValueTypeWaveFunctionCoeff,
                                 ValueTypeWaveFunctionBasis,
                                 memorySpace,
                                 dim>>
        ksdftSetup = nullptr;

      for (size_type iEvaluation = 0; iEvaluation < numEvaluations;
           iEvaluation++)
        {
          std::vector<utils::Point> coordinates =
            atomicSystem.getAtomCoordinates();

          if (solverMode == SolverMode::FDForceCheck)
            {
              const size_type iComponent = iEvaluation / fdOffsets.size();
              const size_type iOffset    = iEvaluation % fdOffsets.size();
              const size_type atomId =
                fdParams.atomIds[iComponent / fdParams.dims.size()];
              const size_type dimId =
                fdParams.dims[iComponent % fdParams.dims.size()];

              coordinates[atomId][dimId] +=
                fdOffsets[iOffset] * fdParams.gridSize;

              rootCout << "\nFinite difference evaluation "
                       << iEvaluation + 1 << " of " << numEvaluations
                       << ": atom " << atomId << ", direction " << dimId
                       << ", displacement " << fdOffsets[iOffset] << " x "
                       << fdParams.gridSize << "\n";
            }

          const atoms::AtomicSystemSetup evaluationSystem(atomicSystem,
                                                          coordinates);

          // everything that moves with the atoms is built here, so a
          // displaced system is a second reinit rather than a second
          // BasisSetup
          basisSetup.reinit(evaluationSystem);

          profiler.registerStart("Building the Kohn Sham problem");
          if (ksdftSetup == nullptr)
            ksdftSetup =
              std::make_shared<KSDFTSetup<ValueTypeElectrostaticsCoeff,
                                          ValueTypeElectrostaticsBasis,
                                          ValueTypeWaveFunctionCoeff,
                                          ValueTypeWaveFunctionBasis,
                                          memorySpace,
                                          dim>>(scfParams,
                                                eigenSolverParams,
                                                xcParams,
                                                poissonParams,
                                                isPseudopotential,
                                                spinMode,
                                                evaluationSystem,
                                                basisSetup,
                                                linAlgOpContext);
          else
            ksdftSetup->reinit(evaluationSystem, basisSetup);
          profiler.registerEnd("Building the Kohn Sham problem");

          profiler.registerStart("Kohn Sham DFT Solve");
          ksdftSetup->getKohnShamDFT().solve();
          profiler.registerEnd("Kohn Sham DFT Solve");

          evaluationEnergies[iEvaluation] =
            ksdftSetup->getKohnShamDFT().getGroundStateEnergy();
          ksdftSetup->getKohnShamDFT().printTotalInScopeTimings();
        }

      if (solverMode == SolverMode::FDForceCheck)
        {
          rootCout << "\n------------ Finite difference forces ----------\n";
          rootCout << "stencil " << fdParams.stencil << ", gridSize "
                   << fdParams.gridSize << "\n";

          for (size_type iComponent = 0; iComponent < numComponents;
               iComponent++)
            {
              const size_type atomId =
                fdParams.atomIds[iComponent / fdParams.dims.size()];
              const size_type dimId =
                fdParams.dims[iComponent % fdParams.dims.size()];

              double derivative = 0.0;
              rootCout << "atom " << atomId << ", direction " << dimId
                       << "\n  energies:";
              for (size_type iOffset = 0; iOffset < fdOffsets.size();
                   iOffset++)
                {
                  const double energy =
                    evaluationEnergies[iComponent * fdOffsets.size() + iOffset];
                  rootCout << " " << energy;
                  derivative += fdCoefficients[iOffset] * energy;
                }
              derivative /= fdParams.gridSize;

              rootCout << "\n  force: " << -derivative << "\n";
            }
        }

      // The file a system test's reference is a copy of. Every value is
      // read back through the public interface after the solve, so nothing
      // is carried through the SCF path on the test's behalf. The counts
      // come from the basis rather than the solve, so a reference catches
      // discretisation drift and not only energy drift.
      if (outputParams.writeSummary && solverMode == SolverMode::GS)
        {
          const std::shared_ptr<
            const basis::FEBasisDofHandler<ValueTypeWaveFunctionCoeff,
                                           memorySpace,
                                           dim>>
            waveFnDofHandler =
              basisSetup.getEigenSolveDofHandlers().begin()->second;

          // the quadrature container holds this process's cells, so the
          // point count is a local one until it is reduced
          size_type numQuadPoints = basisSetup
                                      .getQuadratureRuleContainer(
                                        "EXCHamiltonian")
                                      ->nQuadraturePoints();
          utils::mpi::MPIAllreduce<utils::MemorySpace::HOST>(
            utils::mpi::MPIInPlace,
            &numQuadPoints,
            1,
            utils::mpi::Types<size_type>::getMPIDatatype(),
            utils::mpi::MPISum,
            comm);

          if (rank == 0)
            {
              std::ofstream summary("dftefe_summary.json");
              summary << std::scientific << std::setprecision(16);
              summary << "{\n";
              summary << "  \"numberWaveFunctionDofs\": "
                      << waveFnDofHandler->nGlobalNodes() << ",\n";
              summary << "  \"numberElectrostaticsDofs\": "
                      << basisSetup.getElectrostaticsDofHandler()
                           ->nGlobalNodes()
                      << ",\n";
              summary << "  \"numberCells\": "
                      << waveFnDofHandler->nGlobalCells() << ",\n";
              summary << "  \"numberQuadraturePoints\": " << numQuadPoints
                      << ",\n";
              summary << "  \"numberKPoints\": "
                      << basisSetup.getKPoints().size() << ",\n";
              // compare.py checks these first: an SCF stopped by the cap
              // writes energies that look like an answer and are not one
              summary << "  \"numberSCFIterations\": "
                      << ksdftSetup->getKohnShamDFT().getNumSCFIterations()
                      << ",\n";
              summary << "  \"maxSCFIter\": " << scfParams.maxSCFIter
                      << ",\n";
              summary << "  \"scfResidualNorm\": "
                      << ksdftSetup->getKohnShamDFT().getSCFResidualNorm()
                      << ",\n";
              summary << "  \"scfDensityResidualNormTolerance\": "
                      << scfParams.scfDensityResidualNormTolerance << ",\n";
              summary << "  \"groundStateEnergy\": "
                      << ksdftSetup->getKohnShamDFT().getGroundStateEnergy()
                      << ",\n";
              summary << "  \"freeEnergy\": "
                      << ksdftSetup->getKohnShamDFT().getFreeEnergy()
                      << ",\n";
              summary << "  \"kineticEnergy\": "
                      << ksdftSetup->getKohnShamDFT()
                           .getHamitonianKin()
                           ->getEnergy()
                      << ",\n";
              summary << "  \"electrostaticEnergy\": "
                      << ksdftSetup->getKohnShamDFT()
                           .getHamitonianElec()
                           ->getEnergy()
                      << ",\n";
              summary << "  \"xcEnergy\": "
                      << ksdftSetup->getKohnShamDFT()
                           .getHamitonianXC()
                           ->getEnergy()
                      << "\n";
              summary << "}\n";
            }
        }

      profiler.print();
    }

    // the combinations the drivers span, matching basis::BasisSetup
    template void
    runKohnShamDFT<double, double, double, double, utils::MemorySpace::HOST, 3>(
      const utils::JsonReader &,
      const std::string &,
      const bool,
      const SpinMode,
      const utils::mpi::MPIComm &);

    template void
    runKohnShamDFT<double,
                   double,
                   std::complex<double>,
                   double,
                   utils::MemorySpace::HOST,
                   3>(const utils::JsonReader &,
                      const std::string &,
                      const bool,
                      const SpinMode,
                      const utils::mpi::MPIComm &);

    template void
    runKohnShamDFT<double,
                   double,
                   std::complex<double>,
                   std::complex<double>,
                   utils::MemorySpace::HOST,
                   3>(const utils::JsonReader &,
                      const std::string &,
                      const bool,
                      const SpinMode,
                      const utils::mpi::MPIComm &);

#ifdef DFTEFE_WITH_DEVICE
    template void
    runKohnShamDFT<double,
                   double,
                   double,
                   double,
                   utils::MemorySpace::DEVICE,
                   3>(const utils::JsonReader &,
                      const std::string &,
                      const bool,
                      const SpinMode,
                      const utils::mpi::MPIComm &);

    template void
    runKohnShamDFT<double,
                   double,
                   std::complex<double>,
                   double,
                   utils::MemorySpace::DEVICE,
                   3>(const utils::JsonReader &,
                      const std::string &,
                      const bool,
                      const SpinMode,
                      const utils::mpi::MPIComm &);

    template void
    runKohnShamDFT<double,
                   double,
                   std::complex<double>,
                   std::complex<double>,
                   utils::MemorySpace::DEVICE,
                   3>(const utils::JsonReader &,
                      const std::string &,
                      const bool,
                      const SpinMode,
                      const utils::mpi::MPIComm &);
#endif

  } // end of namespace ksdft
} // end of namespace dftefe
