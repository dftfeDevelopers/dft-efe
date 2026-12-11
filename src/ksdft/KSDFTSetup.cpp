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

#include <ksdft/KSDFTSetup.h>
#include <ksdft/Defaults.h>
#include <utils/Exceptions.h>
#include <utils/PointChargePotentialFunction.h>
#include <complex>
#include <type_traits>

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
    KSDFTSetup<ValueTypeElectrostaticsCoeff,
               ValueTypeElectrostaticsBasis,
               ValueTypeWaveFunctionCoeff,
               ValueTypeWaveFunctionBasis,
               memorySpace,
               dim>::
      KSDFTSetup(const SCFParameters &                    scfParams,
                 const EigenSolverParameters &            eigenSolverParams,
                 const XCParameters &                     xcParams,
                 const electrostatics::PoissonParameters &poissonParams,
                 const bool                               isPseudopotential,
                 const SpinMode                           spinMode,
                 const atoms::AtomicSystemSetup &         atomicSystem,
                 const basis::BasisSetup<ValueTypeElectrostaticsCoeff,
                                         ValueTypeElectrostaticsBasis,
                                         ValueTypeWaveFunctionCoeff,
                                         ValueTypeWaveFunctionBasis,
                                         memorySpace,
                                         dim> &           basisSetup,
                 std::shared_ptr<linearAlgebra::LinAlgOpContext<memorySpace>>
                   linAlgOpContext)
      : d_scfParams(scfParams)
      , d_eigenSolverParams(eigenSolverParams)
      , d_xcParams(xcParams)
      , d_poissonParams(poissonParams)
      , d_isPseudopotential(isPseudopotential)
      , d_spinMode(spinMode)
      , d_linAlgOpContext(linAlgOpContext)
      , d_electronicChargeDensityFunction(nullptr)
      , d_totalElectroPotentialFunction(nullptr)
      , d_externalPotentialFunction(nullptr)
      , d_kohnShamDFT(nullptr)
    {
      reinit(atomicSystem, basisSetup);
    }

    template <typename ValueTypeElectrostaticsCoeff,
              typename ValueTypeElectrostaticsBasis,
              typename ValueTypeWaveFunctionCoeff,
              typename ValueTypeWaveFunctionBasis,
              utils::MemorySpace memorySpace,
              size_type          dim>
    void
    KSDFTSetup<ValueTypeElectrostaticsCoeff,
               ValueTypeElectrostaticsBasis,
               ValueTypeWaveFunctionCoeff,
               ValueTypeWaveFunctionBasis,
               memorySpace,
               dim>::
      reinit(const atoms::AtomicSystemSetup &atomicSystem,
             const basis::BasisSetup<ValueTypeElectrostaticsCoeff,
                                     ValueTypeElectrostaticsBasis,
                                     ValueTypeWaveFunctionCoeff,
                                     ValueTypeWaveFunctionBasis,
                                     memorySpace,
                                     dim> &  basisSetup)
    {
      // rho_at and phi_at sum over the images as well, and the
      // electrostatics operator reads the same list via getExtendedAtoms,
      // so both must span one atom set.
      std::vector<utils::Point> extendedAtomCoordinates =
        atomicSystem.getAtomCoordinates();
      std::vector<std::string> extendedAtomSymbols =
        atomicSystem.getAtomSymbols();
      std::vector<double> extendedAtomCharges = atomicSystem.getAtomCharges();
      std::vector<double> extendedAtomMagZFactors =
        atomicSystem.getAtomMagZFactors();

      const std::shared_ptr<const basis::PeriodicImageAtomGenerator>
        imageAtomGenerator = basisSetup.getImageAtomGenerator();

      if (imageAtomGenerator != nullptr)
        {
          imageAtomGenerator->getExtendedAtoms(
            atomicSystem.getAtomCoordinates(),
            extendedAtomCoordinates,
            extendedAtomCharges);

          const std::vector<size_type> &imageIds =
            imageAtomGenerator->getImageIds();
          const size_type numMasterAtoms = atomicSystem.getAtomSymbols().size();

          extendedAtomSymbols.resize(numMasterAtoms + imageIds.size());
          for (size_type i = 0; i < imageIds.size(); i++)
            extendedAtomSymbols[numMasterAtoms + i] =
              atomicSystem.getAtomSymbols()[imageIds[i]];

          // the superposition reads a per-atom weight by the same id it
          // reads the coordinates by, so the moments cover the images too
          if (!extendedAtomMagZFactors.empty())
            {
              const size_type numMasterFactors =
                atomicSystem.getAtomMagZFactors().size();
              extendedAtomMagZFactors.resize(numMasterFactors +
                                             imageIds.size());
              for (size_type i = 0; i < imageIds.size(); i++)
                extendedAtomMagZFactors[numMasterFactors + i] =
                  atomicSystem.getAtomMagZFactors()[imageIds[i]];
            }
        }

      d_electronicChargeDensityFunction =
        std::make_shared<const atoms::AtomSuperpositionFunction<memorySpace>>(
          atomicSystem.getRhoVtotDataContainer(),
          extendedAtomSymbols,
          extendedAtomCoordinates,
          "density",
          d_linAlgOpContext.get());

      if (d_poissonParams.isDeltaRhoPoissonSolve)
        d_totalElectroPotentialFunction =
          std::make_shared<const atoms::AtomSuperpositionFunction<memorySpace>>(
            atomicSystem.getRhoVtotDataContainer(),
            extendedAtomSymbols,
            extendedAtomCoordinates,
            "vtotal",
            d_linAlgOpContext.get());

      // the all-electron routes take the bare nuclear potential; the
      // pseudopotential ones take the PSP files instead
      if (!d_isPseudopotential)
        d_externalPotentialFunction =
          std::make_shared<const utils::PointChargePotentialFunction>(
            extendedAtomCoordinates, extendedAtomCharges);

      // left empty for a RANDOM start; ATOMIC takes each atom's occupied
      // orbitals from the enrichment data of its species
      std::vector<std::vector<std::shared_ptr<atoms::SphericalData>>>
        atomicOrbitalGuess(0);
      if (d_eigenSolverParams.startingWaveFunction == "ATOMIC")
        {
          atomicOrbitalGuess.resize(atomicSystem.getAtomSymbols().size());
          for (size_type iAtom = 0; iAtom < atomicOrbitalGuess.size(); iAtom++)
            atomicOrbitalGuess[iAtom] =
              atomicSystem.getEnrichmentDataContainer()->getSphericalData(
                atomicSystem.getAtomSymbols()[iAtom], "orbital");
        }

      // left empty when the run uses no group symmetry, which makes the
      // solver build an ordinary density matrix over the k-points as given
      KPointSymmetrizationInfo<ValueTypeWaveFunctionCoeff,
                               ValueTypeWaveFunctionBasis,
                               memorySpace,
                               dim>
        kPointSymmetrization;
      if (basisSetup.getSpaceGroup() != nullptr)
        {
          kPointSymmetrization.spaceGroup = basisSetup.getSpaceGroup();
          kPointSymmetrization.symImagesOfKPoint =
            basisSetup.getSymImagesOfKPoint();
          kPointSymmetrization.febdsAtSymImage =
            basisSetup.getSymImageDataStorages();
          kPointSymmetrization.febmAtSymImage =
            basisSetup.getSymImageBasisManagers();
        }

      utils::throwException(
        !(d_poissonParams.isNumericalNuclearSolve &&
          d_poissonParams.isDeltaRhoPoissonSolve),
        "The numerical nuclear solve and the delta rho solve are two routes "
        "to the same self energy cancellation, so only one may be on.");

      utils::throwException(
        !(d_isPseudopotential && d_poissonParams.isNumericalNuclearSolve),
        "A pseudopotential run has no numerical nuclear solve route.");

      if (d_isPseudopotential && !d_poissonParams.isDeltaRhoPoissonSolve)
        {
          d_kohnShamDFT =
            std::make_shared<KohnShamDFT<ValueTypeElectrostaticsCoeff,
                                         ValueTypeElectrostaticsBasis,
                                         ValueTypeWaveFunctionCoeff,
                                         ValueTypeWaveFunctionBasis,
                                         memorySpace,
                                         dim>>(
              atomicSystem.getAtomCoordinates(),
              atomicSystem.getAtomCharges(),
              atomicSystem.getAtomSymbols(),
              d_poissonParams.rc,
              atomicSystem.getNumElectrons(),
              d_eigenSolverParams.numWantedEigenvalues,
              d_eigenSolverParams.smearingTemperature,
              d_eigenSolverParams.fermiEnergyTolerance,
              d_eigenSolverParams.fracOccupancyTolerance,
              d_eigenSolverParams.eigenSolveResidualTolerance,
              d_scfParams.scfDensityResidualNormTolerance,
              d_eigenSolverParams.maxChebyshevFilterPass,
              d_scfParams.maxSCFIter,
              d_scfParams.evaluateEnergyEverySCF,
              d_scfParams.mixingHistory,
              d_scfParams.mixingParameter,
              d_scfParams.isAdaptiveAndersonMixingParameter,
              *d_electronicChargeDensityFunction,
              basisSetup.getElectrostaticsBasisManager(),
              basisSetup.getEigenSolveBasisManagers(),
              basisSetup.getKPoints(),
              basisSetup.getElectrostaticsDataStorage(
                "TotalChargeStiffnessMatrix"),
              basisSetup.getElectrostaticsDataStorage("NuclearChargeRhs"),
              basisSetup.getElectrostaticsDataStorage("ElectronicChargeRhs"),
              basisSetup.getEigenSolveDataStorages("KineticHamiltonian"),
              basisSetup.getEigenSolveDataStorages("ElectrostaticsHamiltonian"),
              basisSetup.getEigenSolveDataStorages("EXCHamiltonian"),
              basisSetup.getEigenSolveDataStorages(
                "AtomCenterNonLocalOperator"),
              atomicSystem.getAtomSymbolToPSPFileName(),
              d_xcParams.functional,
              d_linAlgOpContext,
              basisSetup.getMContextForInv(),
              basisSetup.getMContext(),
              basisSetup.getMInvContext(),
              true,
              extendedAtomMagZFactors,
              d_spinMode,
              d_eigenSolverParams.chebyshevPolynomialDegree,
              MixingDefaults::SPIN_MIXING_ENHANCEMENT_FACTOR,
              imageAtomGenerator,
              kPointSymmetrization,
              atomicOrbitalGuess);
          return;
        }

      if (d_isPseudopotential)
        {
          d_kohnShamDFT =
            std::make_shared<KohnShamDFT<ValueTypeElectrostaticsCoeff,
                                         ValueTypeElectrostaticsBasis,
                                         ValueTypeWaveFunctionCoeff,
                                         ValueTypeWaveFunctionBasis,
                                         memorySpace,
                                         dim>>(
              atomicSystem.getAtomCoordinates(),
              atomicSystem.getAtomCharges(),
              atomicSystem.getAtomSymbols(),
              d_poissonParams.rc,
              atomicSystem.getNumElectrons(),
              d_eigenSolverParams.numWantedEigenvalues,
              d_eigenSolverParams.smearingTemperature,
              d_eigenSolverParams.fermiEnergyTolerance,
              d_eigenSolverParams.fracOccupancyTolerance,
              d_eigenSolverParams.eigenSolveResidualTolerance,
              d_scfParams.scfDensityResidualNormTolerance,
              d_eigenSolverParams.maxChebyshevFilterPass,
              d_scfParams.maxSCFIter,
              d_scfParams.evaluateEnergyEverySCF,
              d_scfParams.mixingHistory,
              d_scfParams.mixingParameter,
              d_scfParams.isAdaptiveAndersonMixingParameter,
              *d_totalElectroPotentialFunction,
              *d_electronicChargeDensityFunction,
              basisSetup.getElectrostaticsBasisManager(),
              basisSetup.getEigenSolveBasisManagers(),
              basisSetup.getKPoints(),
              basisSetup.getElectrostaticsDataStorage(
                "TotalChargeStiffnessMatrix"),
              basisSetup.getElectrostaticsDataStorage("NuclearChargeRhs"),
              basisSetup.getElectrostaticsDataStorage("ElectronicChargeRhs"),
              basisSetup.getEigenSolveDataStorages("KineticHamiltonian"),
              basisSetup.getEigenSolveDataStorages("ElectrostaticsHamiltonian"),
              basisSetup.getEigenSolveDataStorages("EXCHamiltonian"),
              basisSetup.getEigenSolveDataStorages(
                "AtomCenterNonLocalOperator"),
              atomicSystem.getAtomSymbolToPSPFileName(),
              d_xcParams.functional,
              d_linAlgOpContext,
              basisSetup.getMContextForInv(),
              basisSetup.getMContext(),
              basisSetup.getMInvContext(),
              true,
              d_poissonParams.tciaParams,
              extendedAtomMagZFactors,
              d_spinMode,
              d_eigenSolverParams.chebyshevPolynomialDegree,
              MixingDefaults::SPIN_MIXING_ENHANCEMENT_FACTOR,
              imageAtomGenerator,
              kPointSymmetrization,
              atomicOrbitalGuess);
          return;
        }

      if (d_poissonParams.isDeltaRhoPoissonSolve)
        {
          d_kohnShamDFT =
            std::make_shared<KohnShamDFT<ValueTypeElectrostaticsCoeff,
                                         ValueTypeElectrostaticsBasis,
                                         ValueTypeWaveFunctionCoeff,
                                         ValueTypeWaveFunctionBasis,
                                         memorySpace,
                                         dim>>(
              atomicSystem.getAtomCoordinates(),
              atomicSystem.getAtomCharges(),
              atomicSystem.getAtomSymbols(),
              d_poissonParams.rc,
              atomicSystem.getNumElectrons(),
              d_eigenSolverParams.numWantedEigenvalues,
              d_eigenSolverParams.smearingTemperature,
              d_eigenSolverParams.fermiEnergyTolerance,
              d_eigenSolverParams.fracOccupancyTolerance,
              d_eigenSolverParams.eigenSolveResidualTolerance,
              d_scfParams.scfDensityResidualNormTolerance,
              d_eigenSolverParams.maxChebyshevFilterPass,
              d_scfParams.maxSCFIter,
              d_scfParams.evaluateEnergyEverySCF,
              d_scfParams.mixingHistory,
              d_scfParams.mixingParameter,
              d_scfParams.isAdaptiveAndersonMixingParameter,
              *d_totalElectroPotentialFunction,
              *d_electronicChargeDensityFunction,
              basisSetup.getElectrostaticsBasisManager(),
              basisSetup.getEigenSolveBasisManagers(),
              basisSetup.getKPoints(),
              basisSetup.getElectrostaticsDataStorage(
                "TotalChargeStiffnessMatrix"),
              basisSetup.getElectrostaticsDataStorage("NuclearChargeRhs"),
              basisSetup.getElectrostaticsDataStorage("ElectronicChargeRhs"),
              basisSetup.getEigenSolveDataStorages("KineticHamiltonian"),
              basisSetup.getEigenSolveDataStorages("ElectrostaticsHamiltonian"),
              basisSetup.getEigenSolveDataStorages("EXCHamiltonian"),
              *d_externalPotentialFunction,
              d_xcParams.functional,
              d_linAlgOpContext,
              basisSetup.getMContextForInv(),
              basisSetup.getMContext(),
              basisSetup.getMInvContext(),
              true,
              d_poissonParams.tciaParams,
              extendedAtomMagZFactors,
              d_spinMode,
              d_eigenSolverParams.isGHEP,
              d_eigenSolverParams.orthoType,
              d_eigenSolverParams.chebyshevPolynomialDegree,
              MixingDefaults::SPIN_MIXING_ENHANCEMENT_FACTOR,
              imageAtomGenerator,
              kPointSymmetrization,
              atomicOrbitalGuess);
          return;
        }

      if (d_poissonParams.isNumericalNuclearSolve)
        {
          d_kohnShamDFT =
            std::make_shared<KohnShamDFT<ValueTypeElectrostaticsCoeff,
                                         ValueTypeElectrostaticsBasis,
                                         ValueTypeWaveFunctionCoeff,
                                         ValueTypeWaveFunctionBasis,
                                         memorySpace,
                                         dim>>(
              atomicSystem.getAtomCoordinates(),
              atomicSystem.getAtomCharges(),
              d_poissonParams.rc,
              atomicSystem.getNumElectrons(),
              d_eigenSolverParams.numWantedEigenvalues,
              d_eigenSolverParams.smearingTemperature,
              d_eigenSolverParams.fermiEnergyTolerance,
              d_eigenSolverParams.fracOccupancyTolerance,
              d_eigenSolverParams.eigenSolveResidualTolerance,
              d_scfParams.scfDensityResidualNormTolerance,
              d_eigenSolverParams.maxChebyshevFilterPass,
              d_scfParams.maxSCFIter,
              d_scfParams.evaluateEnergyEverySCF,
              d_scfParams.mixingHistory,
              d_scfParams.mixingParameter,
              d_scfParams.isAdaptiveAndersonMixingParameter,
              *d_electronicChargeDensityFunction,
              basisSetup.getElectrostaticsBasisManager(),
              basisSetup.getEigenSolveBasisManagers(),
              basisSetup.getKPoints(),
              basisSetup.getElectrostaticsDataStorage(
                "TotalChargeStiffnessMatrix"),
              basisSetup.getElectrostaticsDataStorage("NuclearChargeRhs"),
              basisSetup.getElectrostaticsDataStorage("ElectronicChargeRhs"),
              basisSetup.getElectrostaticsDataStorage(
                "NuclChargeStiffnessMatrixNumSol"),
              basisSetup.getElectrostaticsDataStorage("NuclChargeRhsNumSol"),
              basisSetup.getEigenSolveDataStorages("KineticHamiltonian"),
              basisSetup.getEigenSolveDataStorages("ElectrostaticsHamiltonian"),
              basisSetup.getEigenSolveDataStorages("EXCHamiltonian"),
              *d_externalPotentialFunction,
              d_xcParams.functional,
              d_linAlgOpContext,
              basisSetup.getMContextForInv(),
              basisSetup.getMContext(),
              basisSetup.getMInvContext(),
              true,
              extendedAtomMagZFactors,
              d_spinMode,
              d_eigenSolverParams.isGHEP,
              d_eigenSolverParams.orthoType,
              d_eigenSolverParams.chebyshevPolynomialDegree,
              MixingDefaults::SPIN_MIXING_ENHANCEMENT_FACTOR,
              imageAtomGenerator,
              kPointSymmetrization,
              atomicOrbitalGuess);
          return;
        }

      d_kohnShamDFT = std::make_shared<KohnShamDFT<ValueTypeElectrostaticsCoeff,
                                                   ValueTypeElectrostaticsBasis,
                                                   ValueTypeWaveFunctionCoeff,
                                                   ValueTypeWaveFunctionBasis,
                                                   memorySpace,
                                                   dim>>(
        atomicSystem.getAtomCoordinates(),
        atomicSystem.getAtomCharges(),
        d_poissonParams.rc,
        atomicSystem.getNumElectrons(),
        d_eigenSolverParams.numWantedEigenvalues,
        d_eigenSolverParams.smearingTemperature,
        d_eigenSolverParams.fermiEnergyTolerance,
        d_eigenSolverParams.fracOccupancyTolerance,
        d_eigenSolverParams.eigenSolveResidualTolerance,
        d_scfParams.scfDensityResidualNormTolerance,
        d_eigenSolverParams.maxChebyshevFilterPass,
        d_scfParams.maxSCFIter,
        d_scfParams.evaluateEnergyEverySCF,
        d_scfParams.mixingHistory,
        d_scfParams.mixingParameter,
        d_scfParams.isAdaptiveAndersonMixingParameter,
        *d_electronicChargeDensityFunction,
        basisSetup.getElectrostaticsBasisManager(),
        basisSetup.getEigenSolveBasisManagers(),
        basisSetup.getKPoints(),
        basisSetup.getElectrostaticsDataStorage("TotalChargeStiffnessMatrix"),
        basisSetup.getElectrostaticsDataStorage("NuclearChargeRhs"),
        basisSetup.getElectrostaticsDataStorage("ElectronicChargeRhs"),
        basisSetup.getEigenSolveDataStorages("KineticHamiltonian"),
        basisSetup.getEigenSolveDataStorages("ElectrostaticsHamiltonian"),
        basisSetup.getEigenSolveDataStorages("EXCHamiltonian"),
        *d_externalPotentialFunction,
        d_xcParams.functional,
        d_linAlgOpContext,
        basisSetup.getMContextForInv(),
        basisSetup.getMContext(),
        basisSetup.getMInvContext(),
        true,
        extendedAtomMagZFactors,
        d_spinMode,
        d_eigenSolverParams.isGHEP,
        d_eigenSolverParams.orthoType,
        d_eigenSolverParams.chebyshevPolynomialDegree,
        MixingDefaults::SPIN_MIXING_ENHANCEMENT_FACTOR,
        imageAtomGenerator,
        kPointSymmetrization,
        atomicOrbitalGuess);
    }

    template <typename ValueTypeElectrostaticsCoeff,
              typename ValueTypeElectrostaticsBasis,
              typename ValueTypeWaveFunctionCoeff,
              typename ValueTypeWaveFunctionBasis,
              utils::MemorySpace memorySpace,
              size_type          dim>
    KohnShamDFT<ValueTypeElectrostaticsCoeff,
                ValueTypeElectrostaticsBasis,
                ValueTypeWaveFunctionCoeff,
                ValueTypeWaveFunctionBasis,
                memorySpace,
                dim> &
    KSDFTSetup<ValueTypeElectrostaticsCoeff,
               ValueTypeElectrostaticsBasis,
               ValueTypeWaveFunctionCoeff,
               ValueTypeWaveFunctionBasis,
               memorySpace,
               dim>::getKohnShamDFT() const
    {
      return *d_kohnShamDFT;
    }

    // the combinations the drivers span, matching basis::BasisSetup
    template class KSDFTSetup<double,
                              double,
                              double,
                              double,
                              utils::MemorySpace::HOST,
                              3>;

    template class KSDFTSetup<double,
                              double,
                              std::complex<double>,
                              double,
                              utils::MemorySpace::HOST,
                              3>;

    template class KSDFTSetup<double,
                              double,
                              std::complex<double>,
                              std::complex<double>,
                              utils::MemorySpace::HOST,
                              3>;

#ifdef DFTEFE_WITH_DEVICE
    template class KSDFTSetup<double,
                              double,
                              double,
                              double,
                              utils::MemorySpace::DEVICE,
                              3>;

    template class KSDFTSetup<double,
                              double,
                              std::complex<double>,
                              double,
                              utils::MemorySpace::DEVICE,
                              3>;

    template class KSDFTSetup<double,
                              double,
                              std::complex<double>,
                              std::complex<double>,
                              utils::MemorySpace::DEVICE,
                              3>;
#endif

  } // end of namespace ksdft
} // end of namespace dftefe
