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
                                      quadParams);

      basis::KPointParameters kPointParams;
      basis::readKPointParameters(json, dim, kPointParams);

      SCFParameters scfParams;
      readSCFParameters(json, scfParams);

      EigenSolverParameters eigenSolverParams;
      readEigenSolverParameters(json, eigenSolverParams);

      XCParameters xcParams;
      readXCParameters(json, xcParams);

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

      // the coordinates themselves rather than the file holding them, so
      // the output says what ran without reaching off this machine
      rootCout << "Number of atoms: "
               << atomicSystem.getAtomCoordinates().size() << "\n";
      for (size_type i = 0; i < atomicSystem.getAtomCoordinates().size(); i++)
        {
          rootCout << "atom " << i << ": " << atomicSystem.getAtomSymbols()[i]
                   << " (";
          for (size_type j = 0;
               j < atomicSystem.getAtomCoordinates()[i].size();
               j++)
            rootCout << (j == 0 ? "" : ", ")
                     << atomicSystem.getAtomCoordinates()[i][j];
          rootCout << "), charge " << atomicSystem.getAtomCharges()[i];
          if (!atomicSystem.getAtomMagMoments().empty())
            rootCout << ", magnetic moment "
                     << atomicSystem.getAtomMagMoments()[i];
          rootCout << "\n";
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

      // everything that moves with the atoms is built here, so a displaced
      // system is a second reinit rather than a second BasisSetup
      basisSetup.reinit(atomicSystem);
      profiler.registerEnd("Building the basis");

      profiler.registerStart("Building the Kohn Sham problem");
      KSDFTSetup<ValueTypeElectrostaticsCoeff,
                 ValueTypeElectrostaticsBasis,
                 ValueTypeWaveFunctionCoeff,
                 ValueTypeWaveFunctionBasis,
                 memorySpace,
                 dim>
        ksdftSetup(scfParams,
                   eigenSolverParams,
                   xcParams,
                   poissonParams,
                   isPseudopotential,
                   spinMode,
                   atomicSystem,
                   basisSetup,
                   linAlgOpContext);
      profiler.registerEnd("Building the Kohn Sham problem");

      profiler.registerStart("Kohn Sham DFT Solve");
      ksdftSetup.getKohnShamDFT().solve();
      profiler.registerEnd("Kohn Sham DFT Solve");

      profiler.print();
      ksdftSetup.getKohnShamDFT().printTotalInScopeTimings();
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
