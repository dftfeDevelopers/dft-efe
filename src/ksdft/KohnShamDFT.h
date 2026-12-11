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

#ifndef dftefeKohnShamDFT_h
#define dftefeKohnShamDFT_h

#include <variant>
#include <basis/PeriodicImageAtomGenerator.h>
#include <atoms/SphericalData.h>
#include <ksdft/ElectrostaticLocalFE.h>
#include <ksdft/ElectrostaticONCVNonLocFE.h>
#include <ksdft/KineticFE.h>
#include <ksdft/ExchangeCorrelationFE.h>
#include <ksdft/KohnShamOperatorContextFE.h>
#include <ksdft/ElectrostaticExcFE.h>
#include <ksdft/KohnShamEigenSolver.h>
#include <ksdft/DensityCalculator.h>
#include <ksdft/RDM1FE.h>
#include <ksdft/RDM1SpectralKPtSymmFE.h>
#include <basis/SpaceGroup.h>
#include <basis/SpglibWrapper.h>
#include <basis/CellMappingBase.h>
#include <basis/LinearCellMappingDealii.h>
#include <utils/ConditionalOStream.h>
#include <ksdft/MixingScheme.h>
#include <ksdft/RDM1Mixing.h>
#include <utils/Profiler.h>
#include <linearAlgebra/ScalapackTemplates.h>
#include <linearAlgebra/MultiVectorProductSpace.h>
#include <linearAlgebra/MultiVectorProductSpaceBlocked.h>

namespace dftefe
{
  namespace ksdft
  {
    /**
     * @brief What a k-point symmetrised run needs beyond the irreducible
     * k-points: the group that folded them, which operation carries each
     * k-point where, and the bases at those images. Left empty, the run is
     * an ordinary one over the k-points as given.
     */
    template <typename ValueTypeWaveFunctionCoeff,
              typename ValueTypeWaveFunctionBasis,
              utils::MemorySpace memorySpace,
              size_type          dim>
    struct KPointSymmetrizationInfo
    {
      std::shared_ptr<const basis::SpaceGroup> spaceGroup;
      std::map<basis::kpoint::KPointId,
               std::vector<basis::kpoint::SymImage>>
        symImagesOfKPoint;
      std::map<basis::kpoint::KPointId,
               std::shared_ptr<const basis::FEBasisDataStorage<
                 ValueTypeWaveFunctionBasis,
                 memorySpace>>>
        febdsAtSymImage;
      std::map<basis::kpoint::KPointId,
               std::shared_ptr<
                 const basis::FEBasisManager<ValueTypeWaveFunctionCoeff,
                                             ValueTypeWaveFunctionBasis,
                                             memorySpace,
                                             dim>>>
        febmAtSymImage;
    };

    template <typename ValueTypeElectrostaticsCoeff,
              typename ValueTypeElectrostaticsBasis,
              typename ValueTypeWaveFunctionCoeff,
              typename ValueTypeWaveFunctionBasis,
              utils::MemorySpace memorySpace,
              size_type          dim>
    class KohnShamDFT
    {
    public:
      // all components act on the same operand, only the operator differs
      using HamiltonianPtrVariant = std::variant<
        std::shared_ptr<
          Hamiltonian<float, ValueTypeWaveFunctionCoeff, memorySpace>>,
        std::shared_ptr<
          Hamiltonian<double, ValueTypeWaveFunctionCoeff, memorySpace>>,
        std::shared_ptr<Hamiltonian<std::complex<float>,
                                    ValueTypeWaveFunctionCoeff,
                                    memorySpace>>,
        std::shared_ptr<Hamiltonian<std::complex<double>,
                                    ValueTypeWaveFunctionCoeff,
                                    memorySpace>>>;

      using ValueTypeOperator =
        linearAlgebra::blasLapack::scalar_type<ValueTypeElectrostaticsBasis,
                                               ValueTypeWaveFunctionBasis>;
      using ValueTypeOperand =
        linearAlgebra::blasLapack::scalar_type<ValueTypeElectrostaticsCoeff,
                                               ValueTypeWaveFunctionCoeff>;
      using ValueType =
        linearAlgebra::blasLapack::scalar_type<ValueTypeOperator,
                                               ValueTypeOperator>;
      using RealType  = linearAlgebra::blasLapack::real_type<ValueType>;
      using OpContext = typename linearAlgebra::HermitianIterativeEigenSolver<
        ValueTypeOperator,
        ValueTypeOperand,
        memorySpace>::OpContext;

    public:
      // used if analytical vself canellation route taken
      KohnShamDFT(
        /* Atom related info */
        const std::vector<utils::Point> &atomCoordinates,
        const std::vector<double> &      atomCharges,
        const double &                   smearedChargeRadius,
        const size_type                  numElectrons,
        /* SCF related info */
        const size_type numWantedEigenvalues,
        const double    smearingTemperature,
        const double    fermiEnergyTolerance,
        const double    fracOccupancyTolerance,
        const double    eigenSolveResidualTolerance,
        const double    scfDensityResidualNormTolerance,
        const size_type maxChebyshevFilterPass,
        const size_type maxSCFIter,
        const bool      evaluateEnergyEverySCF,
        /* Mixing related info */
        const size_type mixingHistory,
        const double    mixingParameter,
        const bool      isAdaptiveAndersonMixingParameter,
        /* Electron density related info */
        const atoms::AtomSuperpositionFunction<memorySpace>
          &atomicElectronicChargeDensityFunction,
        /* Basis related info */
        /* Field boundary */
        std::shared_ptr<
          const basis::FEBasisManager<ValueTypeElectrostaticsCoeff,
                                      ValueTypeElectrostaticsBasis,
                                      memorySpaceHost,
                                      dim>>                  feBMTotalCharge,
        const std::map<basis::kpoint::KPointId,
                       std::shared_ptr<
                         const basis::FEBasisManager<ValueTypeWaveFunctionCoeff,
                                                     ValueTypeWaveFunctionBasis,
                                                     memorySpace,
                                                     dim>>> &feBMWaveFn,
        const std::map<basis::kpoint::KPointId, basis::kpoint::KPointData> & kPoints,
        /* Field data storages poisson solves*/
        std::shared_ptr<
          const basis::FEBasisDataStorage<ValueTypeElectrostaticsBasis,
                                          memorySpaceHost>>
          feBDTotalChargeStiffnessMatrix,
        std::shared_ptr<
          const basis::FEBasisDataStorage<ValueTypeElectrostaticsBasis,
                                          memorySpaceHost>>
          feBDNuclearChargeRhs,
        std::shared_ptr<
          const basis::FEBasisDataStorage<ValueTypeElectrostaticsBasis,
                                          memorySpaceHost>>
          feBDElectronicChargeRhs,
        /* Field data storages eigen solve*/
        const std::map<basis::kpoint::KPointId,
                       std::shared_ptr<const basis::FEBasisDataStorage<
                         ValueTypeWaveFunctionBasis,
                         memorySpace>>> &feBDKineticHamiltonian,
        const std::map<basis::kpoint::KPointId,
                       std::shared_ptr<const basis::FEBasisDataStorage<
                         ValueTypeWaveFunctionBasis,
                         memorySpace>>> &feBDElectrostaticsHamiltonian,
        const std::map<basis::kpoint::KPointId,
                       std::shared_ptr<const basis::FEBasisDataStorage<
                         ValueTypeWaveFunctionBasis,
                         memorySpace>>> &feBDEXCHamiltonian,
        /* PSP/AE related info */
        const utils::ScalarSpatialFunctionReal &externalPotentialFunction,
        /* exc type */
        const std::string &xcType,
        /* linAgOperations Context*/
        std::shared_ptr<linearAlgebra::LinAlgOpContext<memorySpace>>
          linAlgOpContext,
        /* basis overlap related info */
        const std::map<basis::kpoint::KPointId, std::shared_ptr<const OpContext>>
          &MContextForInv,
        const std::map<basis::kpoint::KPointId, std::shared_ptr<const OpContext>>
          &MContext,
        const std::map<basis::kpoint::KPointId, std::shared_ptr<const OpContext>>
          &                                  MInvContext,
        bool                                 isResidualChebyshevFilter = true,
        const std::vector<double> &          atomMagZFactors           = {},
        SpinMode                             spinMode = SpinMode::Unpolarized,
        bool                                 isGHEP   = true,
        linearAlgebra::OrthogonalizationType orthoType =
          linearAlgebra::OrthogonalizationType::CHOLESKY_GRAMSCHMIDT,
        /* If 0 (default), the Chebyshev polynomial degree is computed each
         * SCF iteration from CHEBY_ORDER_LOOKUP (see
         * ksdft::LinearEigenSolverDefaults); if > 0, it is pinned to this
         * value for the whole run. */
        const size_type chebyshevPolynomialDegree = 0,
        const double    spinMixingEnhancementFactor =
          MixingDefaults::SPIN_MIXING_ENHANCEMENT_FACTOR,
        /* Built once by the caller and shared with the enrichment partition,
         * so every consumer agrees on which periodic images exist. Null for a
         * non periodic system. */
        std::shared_ptr<const basis::PeriodicImageAtomGenerator>
          imageAtomGenerator = nullptr,
        const KPointSymmetrizationInfo<ValueTypeWaveFunctionCoeff,
                                       ValueTypeWaveFunctionBasis,
                                       memorySpace,
                                       dim> &kPointSymmetrization = {},
        /* One list of orbitals per atom starts the leading wavefunctions
         * from the atomic orbitals; empty starts them all at random. */
        const std::vector<std::vector<std::shared_ptr<atoms::SphericalData>>>
          &atomicOrbitalGuess = {});


      // used if numerical poisson solve vself canellation route taken
      KohnShamDFT(
        /* Atom related info */
        const std::vector<utils::Point> &atomCoordinates,
        const std::vector<double> &      atomCharges,
        const double &                   smearedChargeRadius,
        const size_type                  numElectrons,
        /* SCF related info */
        const size_type numWantedEigenvalues,
        const double    smearingTemperature,
        const double    fermiEnergyTolerance,
        const double    fracOccupancyTolerance,
        const double    eigenSolveResidualTolerance,
        const double    scfDensityResidualNormTolerance,
        const size_type maxChebyshevFilterPass,
        const size_type maxSCFIter,
        const bool      evaluateEnergyEverySCF,
        /* Mixing related info */
        const size_type mixingHistory,
        const double    mixingParameter,
        const bool      isAdaptiveAndersonMixingParameter,
        /* Electron density related info */
        const atoms::AtomSuperpositionFunction<memorySpace>
          &atomicElectronicChargeDensityFunction,
        /* Basis related info */
        /* Field boundary */
        std::shared_ptr<
          const basis::FEBasisManager<ValueTypeElectrostaticsCoeff,
                                      ValueTypeElectrostaticsBasis,
                                      memorySpaceHost,
                                      dim>>                  feBMTotalCharge,
        const std::map<basis::kpoint::KPointId,
                       std::shared_ptr<
                         const basis::FEBasisManager<ValueTypeWaveFunctionCoeff,
                                                     ValueTypeWaveFunctionBasis,
                                                     memorySpace,
                                                     dim>>> &feBMWaveFn,
        const std::map<basis::kpoint::KPointId, basis::kpoint::KPointData> & kPoints,
        /* Field data storages poisson solves */
        std::shared_ptr<
          const basis::FEBasisDataStorage<ValueTypeElectrostaticsBasis,
                                          memorySpaceHost>>
          feBDTotalChargeStiffnessMatrix,
        std::shared_ptr<
          const basis::FEBasisDataStorage<ValueTypeElectrostaticsBasis,
                                          memorySpaceHost>>
          feBDNuclearChargeRhs,
        std::shared_ptr<
          const basis::FEBasisDataStorage<ValueTypeElectrostaticsBasis,
                                          memorySpaceHost>>
          feBDElectronicChargeRhs,
        std::shared_ptr<
          const basis::FEBasisDataStorage<ValueTypeElectrostaticsBasis,
                                          memorySpaceHost>>
          feBDNuclChargeStiffnessMatrixNumSol,
        std::shared_ptr<
          const basis::FEBasisDataStorage<ValueTypeElectrostaticsBasis,
                                          memorySpaceHost>>
          feBDNuclChargeRhsNumSol,
        /* Field data storages eigen solve*/
        const std::map<basis::kpoint::KPointId,
                       std::shared_ptr<const basis::FEBasisDataStorage<
                         ValueTypeWaveFunctionBasis,
                         memorySpace>>> &feBDKineticHamiltonian,
        const std::map<basis::kpoint::KPointId,
                       std::shared_ptr<const basis::FEBasisDataStorage<
                         ValueTypeWaveFunctionBasis,
                         memorySpace>>> &feBDElectrostaticsHamiltonian,
        const std::map<basis::kpoint::KPointId,
                       std::shared_ptr<const basis::FEBasisDataStorage<
                         ValueTypeWaveFunctionBasis,
                         memorySpace>>> &feBDEXCHamiltonian,
        /* PSP/AE related info */
        const utils::ScalarSpatialFunctionReal &externalPotentialFunction,
        /* exc type */
        const std::string &xcType,
        /* linAgOperations Context*/
        std::shared_ptr<linearAlgebra::LinAlgOpContext<memorySpace>>
          linAlgOpContext,
        /* basis overlap related info */
        const std::map<basis::kpoint::KPointId, std::shared_ptr<const OpContext>>
          &MContextForInv,
        const std::map<basis::kpoint::KPointId, std::shared_ptr<const OpContext>>
          &MContext,
        const std::map<basis::kpoint::KPointId, std::shared_ptr<const OpContext>>
          &                                  MInvContext,
        bool                                 isResidualChebyshevFilter = true,
        const std::vector<double> &          atomMagZFactors           = {},
        SpinMode                             spinMode = SpinMode::Unpolarized,
        bool                                 isGHEP   = true,
        linearAlgebra::OrthogonalizationType orthoType =
          linearAlgebra::OrthogonalizationType::CHOLESKY_GRAMSCHMIDT,
        /* If 0 (default), the Chebyshev polynomial degree is computed each
         * SCF iteration from CHEBY_ORDER_LOOKUP (see
         * ksdft::LinearEigenSolverDefaults); if > 0, it is pinned to this
         * value for the whole run. */
        const size_type chebyshevPolynomialDegree = 0,
        const double    spinMixingEnhancementFactor =
          MixingDefaults::SPIN_MIXING_ENHANCEMENT_FACTOR,
        /* Built once by the caller and shared with the enrichment partition,
         * so every consumer agrees on which periodic images exist. Null for a
         * non periodic system. */
        std::shared_ptr<const basis::PeriodicImageAtomGenerator>
          imageAtomGenerator = nullptr,
        const KPointSymmetrizationInfo<ValueTypeWaveFunctionCoeff,
                                       ValueTypeWaveFunctionBasis,
                                       memorySpace,
                                       dim> &kPointSymmetrization = {},
        /* One list of orbitals per atom starts the leading wavefunctions
         * from the atomic orbitals; empty starts them all at random. */
        const std::vector<std::vector<std::shared_ptr<atoms::SphericalData>>>
          &atomicOrbitalGuess = {});

      // used if delta rho approach is taken with phi total from 1D KS solve
      // with analytical vself energy cancellation
      KohnShamDFT(
        /* Atom related info */
        const std::vector<utils::Point> &atomCoordinates,
        const std::vector<double> &      atomCharges,
        const std::vector<std::string> & atomSymbolVec,
        const double &                   smearedChargeRadius,
        const size_type                  numElectrons,
        /* SCF related info */
        const size_type numWantedEigenvalues,
        const double    smearingTemperature,
        const double    fermiEnergyTolerance,
        const double    fracOccupancyTolerance,
        const double    eigenSolveResidualTolerance,
        const double    scfDensityResidualNormTolerance,
        const size_type maxChebyshevFilterPass,
        const size_type maxSCFIter,
        const bool      evaluateEnergyEverySCF,
        /* Mixing related info */
        const size_type mixingHistory,
        const double    mixingParameter,
        const bool      isAdaptiveAndersonMixingParameter,
        /* Atomic Field for delta rho ; Here vTotal atomic scalar sp fn.*/
        const atoms::AtomSuperpositionFunction<memorySpace>
          &atomicTotalElectroPotentialFunction,
        const atoms::AtomSuperpositionFunction<memorySpace>
          &atomicElectronicChargeDensityFunction,
        /* Field boundary */
        std::shared_ptr<
          const basis::FEBasisManager<ValueTypeElectrostaticsCoeff,
                                      ValueTypeElectrostaticsBasis,
                                      memorySpaceHost,
                                      dim>>                  feBMTotalCharge,
        const std::map<basis::kpoint::KPointId,
                       std::shared_ptr<
                         const basis::FEBasisManager<ValueTypeWaveFunctionCoeff,
                                                     ValueTypeWaveFunctionBasis,
                                                     memorySpace,
                                                     dim>>> &feBMWaveFn,
        const std::map<basis::kpoint::KPointId, basis::kpoint::KPointData> & kPoints,
        /* Field data storages poisson solves*/
        std::shared_ptr<
          const basis::FEBasisDataStorage<ValueTypeElectrostaticsBasis,
                                          memorySpaceHost>>
          feBDTotalChargeStiffnessMatrix,
        std::shared_ptr<
          const basis::FEBasisDataStorage<ValueTypeElectrostaticsBasis,
                                          memorySpaceHost>>
          feBDNuclearChargeRhs,
        std::shared_ptr<
          const basis::FEBasisDataStorage<ValueTypeElectrostaticsBasis,
                                          memorySpaceHost>>
          feBDElectronicChargeRhs,
        /* Field data storages eigen solve*/
        const std::map<basis::kpoint::KPointId,
                       std::shared_ptr<const basis::FEBasisDataStorage<
                         ValueTypeWaveFunctionBasis,
                         memorySpace>>> &feBDKineticHamiltonian,
        const std::map<basis::kpoint::KPointId,
                       std::shared_ptr<const basis::FEBasisDataStorage<
                         ValueTypeWaveFunctionBasis,
                         memorySpace>>> &feBDElectrostaticsHamiltonian,
        const std::map<basis::kpoint::KPointId,
                       std::shared_ptr<const basis::FEBasisDataStorage<
                         ValueTypeWaveFunctionBasis,
                         memorySpace>>> &feBDEXCHamiltonian,
        /* PSP/AE related info */
        const utils::ScalarSpatialFunctionReal &externalPotentialFunction,
        /* exc type */
        const std::string &xcType,
        /* linAgOperations Context*/
        std::shared_ptr<linearAlgebra::LinAlgOpContext<memorySpace>>
          linAlgOpContext,
        /* basis overlap related info */
        const std::map<basis::kpoint::KPointId, std::shared_ptr<const OpContext>>
          &MContextForInv,
        const std::map<basis::kpoint::KPointId, std::shared_ptr<const OpContext>>
          &MContext,
        const std::map<basis::kpoint::KPointId, std::shared_ptr<const OpContext>>
          &  MInvContext,
        bool isResidualChebyshevFilter = true,
        /* TCI related info */
        const atoms::TCIADataParams &params = TCIADataDefaults::TCIA_PARAMS,
        const std::vector<double> &  atomMagZFactors = {},
        SpinMode                     spinMode        = SpinMode::Unpolarized,
        bool                         isGHEP          = true,
        linearAlgebra::OrthogonalizationType orthoType =
          linearAlgebra::OrthogonalizationType::CHOLESKY_GRAMSCHMIDT,
        /* If 0 (default), the Chebyshev polynomial degree is computed each
         * SCF iteration from CHEBY_ORDER_LOOKUP (see
         * ksdft::LinearEigenSolverDefaults); if > 0, it is pinned to this
         * value for the whole run. */
        const size_type chebyshevPolynomialDegree = 0,
        const double    spinMixingEnhancementFactor =
          MixingDefaults::SPIN_MIXING_ENHANCEMENT_FACTOR,
        /* Built once by the caller and shared with the enrichment partition,
         * so every consumer agrees on which periodic images exist. Null for a
         * non periodic system. */
        std::shared_ptr<const basis::PeriodicImageAtomGenerator>
          imageAtomGenerator = nullptr,
        const KPointSymmetrizationInfo<ValueTypeWaveFunctionCoeff,
                                       ValueTypeWaveFunctionBasis,
                                       memorySpace,
                                       dim> &kPointSymmetrization = {},
        /* One list of orbitals per atom starts the leading wavefunctions
         * from the atomic orbitals; empty starts them all at random. */
        const std::vector<std::vector<std::shared_ptr<atoms::SphericalData>>>
          &atomicOrbitalGuess = {});

      //// used if analytical vself canellation route taken with PSP
      KohnShamDFT(
        /* Atom related info */
        const std::vector<utils::Point> &atomCoordinates,
        const std::vector<double> &      atomCharges,
        const std::vector<std::string> & atomSymbolVec,
        const double &                   smearedChargeRadius,
        const size_type                  numElectrons,
        /* SCF related info */
        const size_type numWantedEigenvalues,
        const double    smearingTemperature,
        const double    fermiEnergyTolerance,
        const double    fracOccupancyTolerance,
        const double    eigenSolveResidualTolerance,
        const double    scfDensityResidualNormTolerance,
        const size_type maxChebyshevFilterPass,
        const size_type maxSCFIter,
        const bool      evaluateEnergyEverySCF,
        /* Mixing related info */
        const size_type mixingHistory,
        const double    mixingParameter,
        const bool      isAdaptiveAndersonMixingParameter,
        /* Electron density related info */
        const atoms::AtomSuperpositionFunction<memorySpace>
          &atomicElectronicChargeDensityFunction,
        /* Basis related info */
        /* Field boundary */
        std::shared_ptr<
          const basis::FEBasisManager<ValueTypeElectrostaticsCoeff,
                                      ValueTypeElectrostaticsBasis,
                                      memorySpaceHost,
                                      dim>>                  feBMTotalCharge,
        const std::map<basis::kpoint::KPointId,
                       std::shared_ptr<
                         const basis::FEBasisManager<ValueTypeWaveFunctionCoeff,
                                                     ValueTypeWaveFunctionBasis,
                                                     memorySpace,
                                                     dim>>> &feBMWaveFn,
        const std::map<basis::kpoint::KPointId, basis::kpoint::KPointData> & kPoints,
        /* Field data storages poisson solves*/
        std::shared_ptr<
          const basis::FEBasisDataStorage<ValueTypeElectrostaticsBasis,
                                          memorySpaceHost>>
          feBDTotalChargeStiffnessMatrix,
        std::shared_ptr<
          const basis::FEBasisDataStorage<ValueTypeElectrostaticsBasis,
                                          memorySpaceHost>>
          feBDNuclearChargeRhs,
        std::shared_ptr<
          const basis::FEBasisDataStorage<ValueTypeElectrostaticsBasis,
                                          memorySpaceHost>>
          feBDElectronicChargeRhs,
        /* Field data storages eigen solve*/
        const std::map<basis::kpoint::KPointId,
                       std::shared_ptr<const basis::FEBasisDataStorage<
                         ValueTypeWaveFunctionBasis,
                         memorySpace>>> &feBDKineticHamiltonian,
        const std::map<basis::kpoint::KPointId,
                       std::shared_ptr<const basis::FEBasisDataStorage<
                         ValueTypeWaveFunctionBasis,
                         memorySpace>>> &feBDElectrostaticsHamiltonian,
        const std::map<basis::kpoint::KPointId,
                       std::shared_ptr<const basis::FEBasisDataStorage<
                         ValueTypeWaveFunctionBasis,
                         memorySpace>>> &feBDEXCHamiltonian,
        /* PSP related info */
        const std::map<basis::kpoint::KPointId,
                       std::shared_ptr<const basis::FEBasisDataStorage<
                         ValueTypeWaveFunctionBasis,
                         memorySpace>>> &feBDAtomCenterNonLocalOperator,
        const std::map<std::string, std::string> &atomSymbolToPSPFilename,
        /* exc type */
        const std::string &xcType,
        /* linAgOperations Context*/
        std::shared_ptr<linearAlgebra::LinAlgOpContext<memorySpace>>
          linAlgOpContext,
        /* basis overlap related info */
        const std::map<basis::kpoint::KPointId, std::shared_ptr<const OpContext>>
          &MContextForInv,
        const std::map<basis::kpoint::KPointId, std::shared_ptr<const OpContext>>
          &MContext,
        const std::map<basis::kpoint::KPointId, std::shared_ptr<const OpContext>>
          &                        MInvContext,
        bool                       isResidualChebyshevFilter = true,
        const std::vector<double> &atomMagZFactors           = {},
        SpinMode                   spinMode = SpinMode::Unpolarized,
        /* If 0 (default), the Chebyshev polynomial degree is computed each
         * SCF iteration from CHEBY_ORDER_LOOKUP (see
         * ksdft::LinearEigenSolverDefaults); if > 0, it is pinned to this
         * value for the whole run. */
        const size_type chebyshevPolynomialDegree = 0,
        const double    spinMixingEnhancementFactor =
          MixingDefaults::SPIN_MIXING_ENHANCEMENT_FACTOR,
        /* Built once by the caller and shared with the enrichment partition,
         * so every consumer agrees on which periodic images exist. Null for a
         * non periodic system. */
        std::shared_ptr<const basis::PeriodicImageAtomGenerator>
          imageAtomGenerator = nullptr,
        const KPointSymmetrizationInfo<ValueTypeWaveFunctionCoeff,
                                       ValueTypeWaveFunctionBasis,
                                       memorySpace,
                                       dim> &kPointSymmetrization = {},
        /* One list of orbitals per atom starts the leading wavefunctions
         * from the atomic orbitals; empty starts them all at random. */
        const std::vector<std::vector<std::shared_ptr<atoms::SphericalData>>>
          &atomicOrbitalGuess = {});


      // used if delta rho with PSP approach is taken with phi total from 1D KS
      // solve with analytical vself energy cancellation
      KohnShamDFT(
        /* Atom related info */
        const std::vector<utils::Point> &atomCoordinates,
        const std::vector<double> &      atomCharges,
        const std::vector<std::string> & atomSymbolVec,
        const double &                   smearedChargeRadius,
        const size_type                  numElectrons,
        /* SCF related info */
        const size_type numWantedEigenvalues,
        const double    smearingTemperature,
        const double    fermiEnergyTolerance,
        const double    fracOccupancyTolerance,
        const double    eigenSolveResidualTolerance,
        const double    scfDensityResidualNormTolerance,
        const size_type maxChebyshevFilterPass,
        const size_type maxSCFIter,
        const bool      evaluateEnergyEverySCF,
        /* Mixing related info */
        const size_type mixingHistory,
        const double    mixingParameter,
        const bool      isAdaptiveAndersonMixingParameter,
        /* Atomic Field for delta rho ; Here vTotal atomic scalar sp fn.*/
        const atoms::AtomSuperpositionFunction<memorySpace>
          &atomicTotalElectroPotentialFunction,
        const atoms::AtomSuperpositionFunction<memorySpace>
          &atomicElectronicChargeDensityFunction,
        /* Field boundary */
        std::shared_ptr<
          const basis::FEBasisManager<ValueTypeElectrostaticsCoeff,
                                      ValueTypeElectrostaticsBasis,
                                      memorySpaceHost,
                                      dim>>                  feBMTotalCharge,
        const std::map<basis::kpoint::KPointId,
                       std::shared_ptr<
                         const basis::FEBasisManager<ValueTypeWaveFunctionCoeff,
                                                     ValueTypeWaveFunctionBasis,
                                                     memorySpace,
                                                     dim>>> &feBMWaveFn,
        const std::map<basis::kpoint::KPointId, basis::kpoint::KPointData> & kPoints,
        /* Field data storages poisson solves*/
        std::shared_ptr<
          const basis::FEBasisDataStorage<ValueTypeElectrostaticsBasis,
                                          memorySpaceHost>>
          feBDTotalChargeStiffnessMatrix,
        std::shared_ptr<
          const basis::FEBasisDataStorage<ValueTypeElectrostaticsBasis,
                                          memorySpaceHost>>
          feBDNuclearChargeRhs,
        std::shared_ptr<
          const basis::FEBasisDataStorage<ValueTypeElectrostaticsBasis,
                                          memorySpaceHost>>
          feBDElectronicChargeRhs,
        /* Field data storages eigen solve*/
        const std::map<basis::kpoint::KPointId,
                       std::shared_ptr<const basis::FEBasisDataStorage<
                         ValueTypeWaveFunctionBasis,
                         memorySpace>>> &feBDKineticHamiltonian,
        const std::map<basis::kpoint::KPointId,
                       std::shared_ptr<const basis::FEBasisDataStorage<
                         ValueTypeWaveFunctionBasis,
                         memorySpace>>> &feBDElectrostaticsHamiltonian,
        const std::map<basis::kpoint::KPointId,
                       std::shared_ptr<const basis::FEBasisDataStorage<
                         ValueTypeWaveFunctionBasis,
                         memorySpace>>> &feBDEXCHamiltonian,
        /* PSP related info */
        const std::map<basis::kpoint::KPointId,
                       std::shared_ptr<const basis::FEBasisDataStorage<
                         ValueTypeWaveFunctionBasis,
                         memorySpace>>> &feBDAtomCenterNonLocalOperator,
        const std::map<std::string, std::string> &atomSymbolToPSPFilename,
        /* exc type */
        const std::string &xcType,
        /* linAgOperations Context*/
        std::shared_ptr<linearAlgebra::LinAlgOpContext<memorySpace>>
          linAlgOpContext,
        /* basis overlap related info */
        const std::map<basis::kpoint::KPointId, std::shared_ptr<const OpContext>>
          &MContextForInv,
        const std::map<basis::kpoint::KPointId, std::shared_ptr<const OpContext>>
          &MContext,
        const std::map<basis::kpoint::KPointId, std::shared_ptr<const OpContext>>
          &  MInvContext,
        bool isResidualChebyshevFilter = false,
        /* TCI related info */
        const atoms::TCIADataParams &params = TCIADataDefaults::TCIA_PARAMS,
        const std::vector<double> &  atomMagZFactors = {},
        SpinMode                     spinMode        = SpinMode::Unpolarized,
        /* If 0 (default), the Chebyshev polynomial degree is computed each
         * SCF iteration from CHEBY_ORDER_LOOKUP (see
         * ksdft::LinearEigenSolverDefaults); if > 0, it is pinned to this
         * value for the whole run. */
        const size_type chebyshevPolynomialDegree = 0,
        const double    spinMixingEnhancementFactor =
          MixingDefaults::SPIN_MIXING_ENHANCEMENT_FACTOR,
        /* Built once by the caller and shared with the enrichment partition,
         * so every consumer agrees on which periodic images exist. Null for a
         * non periodic system. */
        std::shared_ptr<const basis::PeriodicImageAtomGenerator>
          imageAtomGenerator = nullptr,
        const KPointSymmetrizationInfo<ValueTypeWaveFunctionCoeff,
                                       ValueTypeWaveFunctionBasis,
                                       memorySpace,
                                       dim> &kPointSymmetrization = {},
        /* One list of orbitals per atom starts the leading wavefunctions
         * from the atomic orbitals; empty starts them all at random. */
        const std::vector<std::vector<std::shared_ptr<atoms::SphericalData>>>
          &atomicOrbitalGuess = {});

      ~KohnShamDFT();

      void
      solve();

      double
      getGroundStateEnergy();

      double
      getFreeEnergy();

      // the SCF iterations run and the density residual norm they ended on,
      // so a caller can tell a converged solve from one stopped by the cap
      size_type
      getNumSCFIterations() const
      {
        return d_numSCFIter;
      }

      double
      getSCFResidualNorm() const
      {
        return d_SCFResidualNorm;
      }

      void
      printTotalInScopeTimings();

      const std::shared_ptr<
        KohnShamOperatorContextFE<ValueTypeElectrostaticsCoeff,
                                  ValueTypeElectrostaticsBasis,
                                  ValueTypeWaveFunctionCoeff,
                                  ValueTypeWaveFunctionBasis,
                                  memorySpace,
                                  dim>> &
      getHamiltonianOperator() const
      {
        return d_hamitonianOperator;
      }

      const std::shared_ptr<KineticFE<ValueTypeWaveFunctionBasis,
                                      ValueTypeWaveFunctionCoeff,
                                      memorySpace,
                                      dim>> &
      getHamitonianKin() const
      {
        return d_hamitonianKin;
      }

      const std::shared_ptr<ElectrostaticFE<ValueTypeElectrostaticsBasis,
                                            ValueTypeElectrostaticsCoeff,
                                            ValueTypeWaveFunctionBasis,
                                            ValueTypeWaveFunctionCoeff,
                                            memorySpace,
                                            dim>> &
      getHamitonianElec() const
      {
        return d_hamitonianElec;
      }

      const std::shared_ptr<ExchangeCorrelationFE<ValueTypeWaveFunctionBasis,
                                                  ValueTypeWaveFunctionCoeff,
                                                  memorySpace,
                                                  dim>> &
      getHamitonianXC() const
      {
        return d_hamitonianXC;
      }

    private:
      SpinMode              d_spinMode;
      /* Received from the caller, not built here: one generator is shared by
       * the enrichment partition, the projector partition and the
       * electrostatics, so they cannot disagree about which images exist. */
      std::shared_ptr<const basis::PeriodicImageAtomGenerator>
        d_imageAtomGenerator;
      const size_type       d_numWantedEigenvalues;
      const double          d_SCFTol;
      std::vector<RealType> d_jxwDataHost;
      std::shared_ptr<
        KohnShamEigenSolver<ValueTypeOperator, ValueTypeOperand, memorySpace>>
        d_ksEigSolve;
      std::shared_ptr<RDM1Spectral<
        linearAlgebra::blasLapack::scalar_type<ValueTypeWaveFunctionBasis,
                                               ValueTypeWaveFunctionCoeff>,
        memorySpace>>
        d_rdm1Spectral;
      std::shared_ptr<RDM1Mixing<
        linearAlgebra::blasLapack::scalar_type<ValueTypeWaveFunctionBasis,
                                               ValueTypeWaveFunctionCoeff>,
        memorySpace>>
        d_rdm1Mix;
      std::shared_ptr<KohnShamOperatorContextFE<ValueTypeElectrostaticsCoeff,
                                                ValueTypeElectrostaticsBasis,
                                                ValueTypeWaveFunctionCoeff,
                                                ValueTypeWaveFunctionBasis,
                                                memorySpace,
                                                dim>>
        d_hamitonianOperator;
      std::shared_ptr<ExchangeCorrelationFE<ValueTypeWaveFunctionBasis,
                                            ValueTypeWaveFunctionCoeff,
                                            memorySpace,
                                            dim>>
        d_hamitonianXC;
      std::shared_ptr<ElectrostaticFE<ValueTypeElectrostaticsBasis,
                                      ValueTypeElectrostaticsCoeff,
                                      ValueTypeWaveFunctionBasis,
                                      ValueTypeWaveFunctionCoeff,
                                      memorySpace,
                                      dim>>
        d_hamitonianElec;
      std::shared_ptr<KineticFE<ValueTypeWaveFunctionBasis,
                                ValueTypeWaveFunctionCoeff,
                                memorySpace,
                                dim>>
        d_hamitonianKin;

      std::map<
        basis::kpoint::KPointId,
        std::shared_ptr<const basis::FEBasisManager<ValueTypeWaveFunctionCoeff,
                                                    ValueTypeWaveFunctionBasis,
                                                    memorySpace,
                                                    dim>>>
                                                       d_feBMWaveFn;
      std::map<basis::kpoint::KPointId, std::vector<RealType>> d_kohnShamEnergies;
      utils::ConditionalOStream                        d_rootCout;
      bool                                             d_evaluateEnergyEverySCF;
      size_type                                        d_numMaxSCFIter;
      size_type                                        d_numSCFIter;
      double                                           d_SCFResidualNorm;
      std::map<basis::kpoint::KPointId, std::shared_ptr<const OpContext>> d_MContext,
        d_MInvContext;
      const utils::mpi::MPIComm &      d_mpiCommDomain;
      MixingScheme<RealType, RealType> d_mixingScheme;
      std::shared_ptr<linearAlgebra::LinAlgOpContext<memorySpace>>
                      d_linAlgOpContext;
      const size_type d_numElectrons;

      std::map<basis::kpoint::KPointId,
               std::shared_ptr<
                 const basis::FEBasisDataStorage<ValueTypeWaveFunctionBasis,
                                                 memorySpace>>>
        d_feBDEXCHamiltonian;

      RealType                     d_groundStateEnergy;
      bool                         d_isSolved;
      utils::Profiler<memorySpace> d_p, d_pTotal;
      CalculationType              d_calculationType;

      std::shared_ptr<ElectrostaticExcFE<ValueTypeElectrostaticsCoeff,
                                         ValueTypeElectrostaticsBasis,
                                         ValueTypeWaveFunctionCoeff,
                                         ValueTypeWaveFunctionBasis,
                                         memorySpace,
                                         dim>>
           d_hamiltonianElectroExc;
      bool d_isResidualChebyshevFilter;
      bool d_isOEFEBasis;

      std::shared_ptr<atoms::AtomSphericalDataContainer>
        d_atomSphericalDataContainerPSP;

      bool d_isONCVNonLocPSP, d_isNlcc;

      std::shared_ptr<linearAlgebra::ElpaScalapackManager> d_elpaScala;
      std::shared_ptr<linearAlgebra::LinAlgOpContext<memorySpaceHost>>
                  d_linAlgOpContextHost;
      double      d_smearingTemperature, d_freeEnergy;
      double      d_fermiEnergyTolerance, d_fracOccupancyTolerance;
      double      d_eigenSolveResidualTolerance;
      size_type   d_maxChebyshevFilterPass;
      std::string d_xcType;

    }; // end of KohnShamDFT
  }    // end of namespace ksdft
} // end of namespace dftefe
#include "KohnShamDFT.t.cpp"
#endif // dftefeKohnShamDFT_h
