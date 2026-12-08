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

#include <ksdft/Defaults.h>
#include <basis/FEBasisDofHandler.h>
#include <utils/ConditionalOStream.h>
#include <linearAlgebra/MultiVectorProductSpace.h>
#include <linearAlgebra/MultiVectorOps.h>
#include <algorithm>
namespace dftefe
{
  namespace ksdft
  {
    namespace ElectrostaticONCVNonLocFEInternal
    {
      // vLocal is differenced against the smeared potential in
      // ElectrostaticLocalFE, which spans images, so it must span them too.
      inline void
      buildExtendedAtomData(
        const std::shared_ptr<const basis::PeriodicImageAtomGenerator>
          &                              imageAtomGenerator,
        const std::vector<utils::Point> &atomCoordinates,
        const std::vector<std::string> & atomSymbolVec,
        const std::vector<double> &      atomCharges,
        std::vector<utils::Point> &      extendedCoordinates,
        std::vector<std::string> &       extendedSymbolVec,
        std::vector<double> &            extendedCharges)
      {
        extendedCoordinates = atomCoordinates;
        extendedSymbolVec   = atomSymbolVec;
        extendedCharges     = atomCharges;
        if (imageAtomGenerator == nullptr)
          return;

        imageAtomGenerator->getExtendedAtoms(atomCoordinates,
                                             extendedCoordinates,
                                             extendedCharges);

        const std::vector<size_type> &imageIds =
          imageAtomGenerator->getImageIds();
        extendedSymbolVec.resize(atomSymbolVec.size() + imageIds.size());
        for (size_type i = 0; i < imageIds.size(); ++i)
          extendedSymbolVec[atomSymbolVec.size() + i] =
            atomSymbolVec[imageIds[i]];
      }
    } // namespace ElectrostaticONCVNonLocFEInternal

    template <typename ValueTypeBasisData,
              typename ValueTypeBasisCoeff,
              typename ValueTypeWaveFnBasis,
              typename ValueTypeWaveFnCoeff,
              utils::MemorySpace memorySpace,
              size_type          dim>
    ElectrostaticONCVNonLocFE<ValueTypeBasisData,
                              ValueTypeBasisCoeff,
                              ValueTypeWaveFnBasis,
                              ValueTypeWaveFnCoeff,
                              memorySpace,
                              dim>::
      ElectrostaticONCVNonLocFE(
        const std::vector<utils::Point> &atomCoordinates,
        const std::vector<double> &      atomCharges,
        const std::vector<std::string> & atomSymbolVec,
        const std::shared_ptr<atoms::AtomSphericalDataContainer>
                      atomSphericalDataContainerPSP,
        const double &smearedChargeRadius,
        const quadrature::QuadratureValuesContainer<RealType, memorySpaceHost>
          &                                               electronChargeDensity,
        std::shared_ptr<const basis::FEBasisManager<ValueTypeBasisCoeff,
                                                    ValueTypeBasisData,
                                                    memorySpaceHost,
                                                    dim>> feBMTotalCharge,
        const std::map<
          basis::kpoint::KPointId,
          std::shared_ptr<const basis::FEBasisManager<ValueTypeWaveFnCoeff,
                                                      ValueTypeWaveFnBasis,
                                                      memorySpace,
                                                      dim>>> &feBMWaveFn,
        std::shared_ptr<
          const basis::FEBasisDataStorage<ValueTypeBasisData, memorySpaceHost>>
          feBDTotalChargeStiffnessMatrix,
        std::shared_ptr<
          const basis::FEBasisDataStorage<ValueTypeBasisData, memorySpaceHost>>
          feBDNuclearChargeRhs,
        std::shared_ptr<
          const basis::FEBasisDataStorage<ValueTypeBasisData, memorySpaceHost>>
          feBDElectronicChargeRhs,
        const std::map<
          basis::kpoint::KPointId,
          std::shared_ptr<
            const basis::FEBasisDataStorage<ValueTypeWaveFnBasis, memorySpace>>>
          &feBDHamiltonian,
        const std::map<
          basis::kpoint::KPointId,
          std::shared_ptr<
            const basis::FEBasisDataStorage<ValueTypeWaveFnBasis, memorySpace>>>
          &feBDAtomCenterNonLocalOperator,
        const std::map<basis::kpoint::KPointId, basis::kpoint::KPointData> &kPoints,
        std::shared_ptr<linearAlgebra::LinAlgOpContext<memorySpace>>
                        linAlgOpContext,
        const size_type maxCellBlock,
        const size_type maxWaveFnBlock,
        const bool      useDealiiMatrixFreePoissonSolve,
        SpinMode        spinMode,
        std::shared_ptr<const basis::PeriodicImageAtomGenerator>
          imageAtomGenerator)
      : d_linAlgOpContext(linAlgOpContext)
      , d_numComponents(1)
      , d_rootCout(std::cout)
      , d_mpiComm(feBMTotalCharge->getMPIPatternP2P()->mpiCommunicator())
      , d_atomSymbolVec(atomSymbolVec)
      , d_maxCellBlock(maxCellBlock)
      , d_maxWaveFnBlock(maxWaveFnBlock)
      , d_energy((RealType)0)
      , d_atomSphericalDataContainerPSP(atomSphericalDataContainerPSP)
      , d_spinMode(spinMode)
      , d_smearedChargeRadius(smearedChargeRadius)
      , d_atomCharges(atomCharges)
      , d_currentKPointIndex(0)
    {
      int rank;
      utils::mpi::MPICommRank(d_mpiComm, &rank);

      d_rootCout.setCondition(rank == 0);

      d_isNonLocPSP = false;
      for (auto i : d_atomSphericalDataContainerPSP->getFieldNames())
        {
          if (i == "beta")
            {
              d_isNonLocPSP = true;
              break;
            }
        }

      d_imageAtomGenerator = imageAtomGenerator;

      // ascending key order makes the local index order deterministic; every
      // per-k map must carry exactly the k-point map's keys
      utils::throwException<utils::InvalidArgument>(
        !kPoints.empty() && feBMWaveFn.size() == kPoints.size() &&
          feBDHamiltonian.size() == kPoints.size() &&
          feBDAtomCenterNonLocalOperator.size() == kPoints.size(),
        "ElectrostaticONCVNonLocFE: the k-point map is empty, or the per-k "
        "maps do not have the same key set.");
      d_kPointIds.resize(kPoints.size(), (basis::kpoint::KPointId)0);
      d_kPointWeights.resize(kPoints.size(), 0.0);
      // one context per k, never shared: the projector integrals carry the
      // Bloch phase even when the FE basis is the same for every k (CFE)
      d_atomNonLocOpContext.resize(kPoints.size(), nullptr);
      size_type iKPtLocal = 0;
      for (const auto &kv : kPoints)
        {
          utils::throwException<utils::InvalidArgument>(
            feBMWaveFn.count(kv.first) == 1 &&
              feBDHamiltonian.count(kv.first) == 1 &&
              feBDAtomCenterNonLocalOperator.count(kv.first) == 1,
            "ElectrostaticONCVNonLocFE: the per-k maps do not have the same "
            "key set as the k-point map.");
          d_kPointIds[iKPtLocal]     = kv.first;
          d_kPointWeights[iKPtLocal] = kv.second.weight;
          if (d_isNonLocPSP)
            d_atomNonLocOpContext[iKPtLocal] = std::make_shared<
              const basis::AtomCenterNonLocalOpContextFE<ValueTypeWaveFnBasis,
                                                         ValueTypeWaveFnCoeff,
                                                         memorySpace,
                                                         dim>>(
              *feBMWaveFn.at(kv.first),
              *feBDAtomCenterNonLocalOperator.at(kv.first),
              d_atomSphericalDataContainerPSP,
              ElectroHamiltonianDefaults::ATOM_PARTITION_TOL_BETA,
              atomSymbolVec,
              atomCoordinates,
              maxCellBlock,
              maxWaveFnBlock,
              linAlgOpContext,
              d_mpiComm,
              d_imageAtomGenerator,
              kv.second.coord);
          iKPtLocal++;
        }

      std::vector<utils::Point> vLocCoordinates;
      std::vector<std::string>  vLocSymbolVec;
      std::vector<double>       vLocCharges;
      ElectrostaticONCVNonLocFEInternal::buildExtendedAtomData(
        d_imageAtomGenerator, atomCoordinates, atomSymbolVec, atomCharges,
        vLocCoordinates, vLocSymbolVec, vLocCharges);

      d_atomVLocFunction =
        std::make_shared<const atoms::AtomSevereFunction<memorySpace>>(
          d_atomSphericalDataContainerPSP,
          vLocSymbolVec,
          vLocCoordinates,
          vLocCharges,
          smearedChargeRadius,
          atoms::AtomSevereFuncType::PSP::vLocal,
          1.0,
          d_linAlgOpContext.get());

      d_electrostaticLocal =
        std::make_shared<ElectrostaticLocalFE<ValueTypeBasisData,
                                              ValueTypeBasisCoeff,
                                              ValueTypeWaveFnBasis,
                                              ValueTypeWaveFnCoeff,
                                              memorySpace,
                                              dim>>(
          atomCoordinates,
          atomCharges,
          smearedChargeRadius,
          electronChargeDensity,
          feBMTotalCharge,
          feBDTotalChargeStiffnessMatrix,
          feBDNuclearChargeRhs,
          feBDElectronicChargeRhs,
          feBDHamiltonian,
          *d_atomVLocFunction,
          linAlgOpContext,
          maxCellBlock,
          useDealiiMatrixFreePoissonSolve,
          spinMode,
          d_imageAtomGenerator);
    }

    template <typename ValueTypeBasisData,
              typename ValueTypeBasisCoeff,
              typename ValueTypeWaveFnBasis,
              typename ValueTypeWaveFnCoeff,
              utils::MemorySpace memorySpace,
              size_type          dim>
    ElectrostaticONCVNonLocFE<ValueTypeBasisData,
                              ValueTypeBasisCoeff,
                              ValueTypeWaveFnBasis,
                              ValueTypeWaveFnCoeff,
                              memorySpace,
                              dim>::
      ElectrostaticONCVNonLocFE(
        const std::vector<utils::Point> &atomCoordinates,
        const std::vector<double> &      atomCharges,
        const std::vector<std::string> & atomSymbolVec,
        const std::shared_ptr<atoms::AtomSphericalDataContainer>
                      atomSphericalDataContainerPSP,
        const double &smearedChargeRadius,
        const atoms::AtomSuperpositionFunction<memorySpace>
          &atomicTotalElectroPotentialFunction,
        const atoms::AtomSuperpositionFunction<memorySpace>
          &atomicElectronicChargeDensityFunction,
        std::shared_ptr<const basis::FEBasisManager<ValueTypeBasisCoeff,
                                                    ValueTypeBasisData,
                                                    memorySpaceHost,
                                                    dim>>
          feBMTotalCharge, // will be same as bc of totalCharge -
                           // atomicTotalCharge
        const std::map<
          basis::kpoint::KPointId,
          std::shared_ptr<const basis::FEBasisManager<ValueTypeWaveFnCoeff,
                                                      ValueTypeWaveFnBasis,
                                                      memorySpace,
                                                      dim>>> &feBMWaveFn,
        std::shared_ptr<
          const basis::FEBasisDataStorage<ValueTypeBasisData, memorySpaceHost>>
          feBDTotalChargeStiffnessMatrix,
        std::shared_ptr<
          const basis::FEBasisDataStorage<ValueTypeBasisData, memorySpaceHost>>
          feBDNuclearChargeRhs,
        std::shared_ptr<
          const basis::FEBasisDataStorage<ValueTypeBasisData, memorySpaceHost>>
          feBDElectronicChargeRhs,
        const std::map<
          basis::kpoint::KPointId,
          std::shared_ptr<
            const basis::FEBasisDataStorage<ValueTypeWaveFnBasis, memorySpace>>>
          &feBDHamiltonian,
        const std::map<
          basis::kpoint::KPointId,
          std::shared_ptr<
            const basis::FEBasisDataStorage<ValueTypeWaveFnBasis, memorySpace>>>
          &feBDAtomCenterNonLocalOperator,
        const std::map<basis::kpoint::KPointId, basis::kpoint::KPointData> &kPoints,
        std::shared_ptr<linearAlgebra::LinAlgOpContext<memorySpace>>
                        linAlgOpContext,
        const size_type maxCellBlock,
        const size_type maxWaveFnBlock,
        const std::unordered_map<std::string,
                                 std::shared_ptr<atoms::AtomTCIASpline>>
                   fieldToTCIASplineMap,
        const bool useDealiiMatrixFreePoissonSolve,
        SpinMode   spinMode,
        std::shared_ptr<const basis::PeriodicImageAtomGenerator>
          imageAtomGenerator)
      : d_linAlgOpContext(linAlgOpContext)
      , d_numComponents(1)
      , d_rootCout(std::cout)
      , d_mpiComm(feBMTotalCharge->getMPIPatternP2P()->mpiCommunicator())
      , d_atomSymbolVec(atomSymbolVec)
      , d_maxCellBlock(maxCellBlock)
      , d_maxWaveFnBlock(maxWaveFnBlock)
      , d_energy((RealType)0)
      , d_atomSphericalDataContainerPSP(atomSphericalDataContainerPSP)
      , d_spinMode(spinMode)
      , d_smearedChargeRadius(smearedChargeRadius)
      , d_atomCharges(atomCharges)
      , d_currentKPointIndex(0)
    {
      int rank;
      utils::mpi::MPICommRank(d_mpiComm, &rank);

      d_rootCout.setCondition(rank == 0);

      d_isNonLocPSP = false;
      for (auto i : d_atomSphericalDataContainerPSP->getFieldNames())
        {
          if (i == "beta")
            {
              d_isNonLocPSP = true;
              break;
            }
        }

      d_imageAtomGenerator = imageAtomGenerator;

      // ascending key order makes the local index order deterministic; every
      // per-k map must carry exactly the k-point map's keys
      utils::throwException<utils::InvalidArgument>(
        !kPoints.empty() && feBMWaveFn.size() == kPoints.size() &&
          feBDHamiltonian.size() == kPoints.size() &&
          feBDAtomCenterNonLocalOperator.size() == kPoints.size(),
        "ElectrostaticONCVNonLocFE: the k-point map is empty, or the per-k "
        "maps do not have the same key set.");
      d_kPointIds.resize(kPoints.size(), (basis::kpoint::KPointId)0);
      d_kPointWeights.resize(kPoints.size(), 0.0);
      // one context per k, never shared: the projector integrals carry the
      // Bloch phase even when the FE basis is the same for every k (CFE)
      d_atomNonLocOpContext.resize(kPoints.size(), nullptr);
      size_type iKPtLocal = 0;
      for (const auto &kv : kPoints)
        {
          utils::throwException<utils::InvalidArgument>(
            feBMWaveFn.count(kv.first) == 1 &&
              feBDHamiltonian.count(kv.first) == 1 &&
              feBDAtomCenterNonLocalOperator.count(kv.first) == 1,
            "ElectrostaticONCVNonLocFE: the per-k maps do not have the same "
            "key set as the k-point map.");
          d_kPointIds[iKPtLocal]     = kv.first;
          d_kPointWeights[iKPtLocal] = kv.second.weight;
          if (d_isNonLocPSP)
            d_atomNonLocOpContext[iKPtLocal] = std::make_shared<
              const basis::AtomCenterNonLocalOpContextFE<ValueTypeWaveFnBasis,
                                                         ValueTypeWaveFnCoeff,
                                                         memorySpace,
                                                         dim>>(
              *feBMWaveFn.at(kv.first),
              *feBDAtomCenterNonLocalOperator.at(kv.first),
              d_atomSphericalDataContainerPSP,
              ElectroHamiltonianDefaults::ATOM_PARTITION_TOL_BETA,
              atomSymbolVec,
              atomCoordinates,
              maxCellBlock,
              maxWaveFnBlock,
              linAlgOpContext,
              d_mpiComm,
              d_imageAtomGenerator,
              kv.second.coord);
          iKPtLocal++;
        }

      std::vector<utils::Point> vLocCoordinates;
      std::vector<std::string>  vLocSymbolVec;
      std::vector<double>       vLocCharges;
      ElectrostaticONCVNonLocFEInternal::buildExtendedAtomData(
        d_imageAtomGenerator, atomCoordinates, atomSymbolVec, atomCharges,
        vLocCoordinates, vLocSymbolVec, vLocCharges);

      d_atomVLocFunction =
        std::make_shared<const atoms::AtomSevereFunction<memorySpace>>(
          d_atomSphericalDataContainerPSP,
          vLocSymbolVec,
          vLocCoordinates,
          vLocCharges,
          smearedChargeRadius,
          atoms::AtomSevereFuncType::PSP::vLocal,
          1.0,
          d_linAlgOpContext.get());

      ////-------DEBUG V_Local print---------------------
      // for(int i = 0 ; i < 2000 ; i++)
      //   d_rootCout << i*0.01 << "\t" <<
      //   (*d_atomVLocFunction)(dftefe::utils::Point({i*0.01,0,0}))<<std::endl;
      ////-------DEBUG V_Local print---------------------

      d_electrostaticLocal =
        std::make_shared<ElectrostaticLocalFE<ValueTypeBasisData,
                                              ValueTypeBasisCoeff,
                                              ValueTypeWaveFnBasis,
                                              ValueTypeWaveFnCoeff,
                                              memorySpace,
                                              dim>>(
          atomCoordinates,
          atomSymbolVec,
          atomCharges,
          smearedChargeRadius,
          // atomicElectronChargeDensity,
          // atomicTotalElecPotNuclearQuad,
          // atomicTotalElecPotElectronicQuad,
          atomicTotalElectroPotentialFunction,
          atomicElectronicChargeDensityFunction,
          feBMTotalCharge, // will be same as bc of totalCharge -
                           // atomicTotalCharge
          feBDTotalChargeStiffnessMatrix,
          feBDNuclearChargeRhs,
          feBDElectronicChargeRhs,
          feBDHamiltonian,
          *d_atomVLocFunction,
          linAlgOpContext,
          maxCellBlock,
          fieldToTCIASplineMap,
          useDealiiMatrixFreePoissonSolve,
          false,
          spinMode,
          d_imageAtomGenerator);
    }

    template <typename ValueTypeBasisData,
              typename ValueTypeBasisCoeff,
              typename ValueTypeWaveFnBasis,
              typename ValueTypeWaveFnCoeff,
              utils::MemorySpace memorySpace,
              size_type          dim>
    void
    ElectrostaticONCVNonLocFE<ValueTypeBasisData,
                              ValueTypeBasisCoeff,
                              ValueTypeWaveFnBasis,
                              ValueTypeWaveFnCoeff,
                              memorySpace,
                              dim>::
      reinitBasis(
        const std::vector<utils::Point> &                 atomCoordinates,
        std::shared_ptr<const basis::FEBasisManager<ValueTypeBasisCoeff,
                                                    ValueTypeBasisData,
                                                    memorySpaceHost,
                                                    dim>> feBMTotalCharge,
        const std::map<
          basis::kpoint::KPointId,
          std::shared_ptr<const basis::FEBasisManager<ValueTypeWaveFnCoeff,
                                                      ValueTypeWaveFnBasis,
                                                      memorySpace,
                                                      dim>>> &feBMWaveFn,
        std::shared_ptr<
          const basis::FEBasisDataStorage<ValueTypeBasisData, memorySpaceHost>>
          feBDTotalChargeStiffnessMatrix,
        std::shared_ptr<
          const basis::FEBasisDataStorage<ValueTypeBasisData, memorySpaceHost>>
          feBDNuclearChargeRhs,
        std::shared_ptr<
          const basis::FEBasisDataStorage<ValueTypeBasisData, memorySpaceHost>>
          feBDElectronicChargeRhs,
        const std::map<
          basis::kpoint::KPointId,
          std::shared_ptr<
            const basis::FEBasisDataStorage<ValueTypeWaveFnBasis, memorySpace>>>
          &feBDHamiltonian,
        const std::map<
          basis::kpoint::KPointId,
          std::shared_ptr<
            const basis::FEBasisDataStorage<ValueTypeWaveFnBasis, memorySpace>>>
          &feBDAtomCenterNonLocalOperator,
        const std::map<basis::kpoint::KPointId, basis::kpoint::KPointData> &kPoints,
        std::shared_ptr<const basis::PeriodicImageAtomGenerator>
          imageAtomGenerator)
    {
      d_imageAtomGenerator = imageAtomGenerator;

      // ascending key order makes the local index order deterministic; every
      // per-k map must carry exactly the k-point map's keys
      utils::throwException<utils::InvalidArgument>(
        !kPoints.empty() && feBMWaveFn.size() == kPoints.size() &&
          feBDHamiltonian.size() == kPoints.size() &&
          feBDAtomCenterNonLocalOperator.size() == kPoints.size(),
        "ElectrostaticONCVNonLocFE: the k-point map is empty, or the per-k "
        "maps do not have the same key set.");
      d_kPointIds.resize(kPoints.size(), (basis::kpoint::KPointId)0);
      d_kPointWeights.resize(kPoints.size(), 0.0);
      // one context per k, never shared: the projector integrals carry the
      // Bloch phase even when the FE basis is the same for every k (CFE)
      d_atomNonLocOpContext.resize(kPoints.size(), nullptr);
      size_type iKPtLocal = 0;
      for (const auto &kv : kPoints)
        {
          utils::throwException<utils::InvalidArgument>(
            feBMWaveFn.count(kv.first) == 1 &&
              feBDHamiltonian.count(kv.first) == 1 &&
              feBDAtomCenterNonLocalOperator.count(kv.first) == 1,
            "ElectrostaticONCVNonLocFE: the per-k maps do not have the same "
            "key set as the k-point map.");
          d_kPointIds[iKPtLocal]     = kv.first;
          d_kPointWeights[iKPtLocal] = kv.second.weight;
          if (d_isNonLocPSP)
            d_atomNonLocOpContext[iKPtLocal] = std::make_shared<
              const basis::AtomCenterNonLocalOpContextFE<ValueTypeWaveFnBasis,
                                                         ValueTypeWaveFnCoeff,
                                                         memorySpace,
                                                         dim>>(
              *feBMWaveFn.at(kv.first),
              *feBDAtomCenterNonLocalOperator.at(kv.first),
              d_atomSphericalDataContainerPSP,
              ElectroHamiltonianDefaults::ATOM_PARTITION_TOL_BETA,
              d_atomSymbolVec,
              atomCoordinates,
              d_maxCellBlock,
              d_maxWaveFnBlock,
              d_linAlgOpContext,
              d_mpiComm,
              d_imageAtomGenerator,
              kv.second.coord);
          iKPtLocal++;
        }

      std::vector<utils::Point> vLocCoordinates;
      std::vector<std::string>  vLocSymbolVec;
      std::vector<double>       vLocCharges;
      ElectrostaticONCVNonLocFEInternal::buildExtendedAtomData(
        d_imageAtomGenerator, atomCoordinates, d_atomSymbolVec, d_atomCharges,
        vLocCoordinates, vLocSymbolVec, vLocCharges);

      d_atomVLocFunction =
        std::make_shared<const atoms::AtomSevereFunction<memorySpace>>(
          d_atomSphericalDataContainerPSP,
          vLocSymbolVec,
          vLocCoordinates,
          vLocCharges,
          d_smearedChargeRadius,
          atoms::AtomSevereFuncType::PSP::vLocal,
          1.0,
          d_linAlgOpContext.get());

      d_electrostaticLocal->reinitBasis(atomCoordinates,
                                        feBMTotalCharge,
                                        feBDTotalChargeStiffnessMatrix,
                                        feBDNuclearChargeRhs,
                                        feBDElectronicChargeRhs,
                                        feBDHamiltonian,
                                        *d_atomVLocFunction,
                                        d_imageAtomGenerator);
    }


    template <typename ValueTypeBasisData,
              typename ValueTypeBasisCoeff,
              typename ValueTypeWaveFnBasis,
              typename ValueTypeWaveFnCoeff,
              utils::MemorySpace memorySpace,
              size_type          dim>
    void
    ElectrostaticONCVNonLocFE<ValueTypeBasisData,
                              ValueTypeBasisCoeff,
                              ValueTypeWaveFnBasis,
                              ValueTypeWaveFnCoeff,
                              memorySpace,
                              dim>::
      reinitBasis(
        const std::vector<utils::Point> &atomCoordinates,
        const atoms::AtomSuperpositionFunction<memorySpace>
          &atomicTotalElectroPotentialFunction,
        const atoms::AtomSuperpositionFunction<memorySpace>
          &atomicElectronicChargeDensityFunction,
        std::shared_ptr<const basis::FEBasisManager<ValueTypeBasisCoeff,
                                                    ValueTypeBasisData,
                                                    memorySpaceHost,
                                                    dim>> feBMTotalCharge,
        const std::map<
          basis::kpoint::KPointId,
          std::shared_ptr<const basis::FEBasisManager<ValueTypeWaveFnCoeff,
                                                      ValueTypeWaveFnBasis,
                                                      memorySpace,
                                                      dim>>> &feBMWaveFn,
        std::shared_ptr<
          const basis::FEBasisDataStorage<ValueTypeBasisData, memorySpaceHost>>
          feBDTotalChargeStiffnessMatrix,
        std::shared_ptr<
          const basis::FEBasisDataStorage<ValueTypeBasisData, memorySpaceHost>>
          feBDNuclearChargeRhs,
        std::shared_ptr<
          const basis::FEBasisDataStorage<ValueTypeBasisData, memorySpaceHost>>
          feBDElectronicChargeRhs,
        const std::map<
          basis::kpoint::KPointId,
          std::shared_ptr<
            const basis::FEBasisDataStorage<ValueTypeWaveFnBasis, memorySpace>>>
          &feBDHamiltonian,
        const std::map<
          basis::kpoint::KPointId,
          std::shared_ptr<
            const basis::FEBasisDataStorage<ValueTypeWaveFnBasis, memorySpace>>>
          &feBDAtomCenterNonLocalOperator,
        const std::map<basis::kpoint::KPointId, basis::kpoint::KPointData> &kPoints,
        std::shared_ptr<const basis::PeriodicImageAtomGenerator>
          imageAtomGenerator)
    {
      d_imageAtomGenerator = imageAtomGenerator;

      // ascending key order makes the local index order deterministic; every
      // per-k map must carry exactly the k-point map's keys
      utils::throwException<utils::InvalidArgument>(
        !kPoints.empty() && feBMWaveFn.size() == kPoints.size() &&
          feBDHamiltonian.size() == kPoints.size() &&
          feBDAtomCenterNonLocalOperator.size() == kPoints.size(),
        "ElectrostaticONCVNonLocFE: the k-point map is empty, or the per-k "
        "maps do not have the same key set.");
      d_kPointIds.resize(kPoints.size(), (basis::kpoint::KPointId)0);
      d_kPointWeights.resize(kPoints.size(), 0.0);
      // one context per k, never shared: the projector integrals carry the
      // Bloch phase even when the FE basis is the same for every k (CFE)
      d_atomNonLocOpContext.resize(kPoints.size(), nullptr);
      size_type iKPtLocal = 0;
      for (const auto &kv : kPoints)
        {
          utils::throwException<utils::InvalidArgument>(
            feBMWaveFn.count(kv.first) == 1 &&
              feBDHamiltonian.count(kv.first) == 1 &&
              feBDAtomCenterNonLocalOperator.count(kv.first) == 1,
            "ElectrostaticONCVNonLocFE: the per-k maps do not have the same "
            "key set as the k-point map.");
          d_kPointIds[iKPtLocal]     = kv.first;
          d_kPointWeights[iKPtLocal] = kv.second.weight;
          if (d_isNonLocPSP)
            d_atomNonLocOpContext[iKPtLocal] = std::make_shared<
              const basis::AtomCenterNonLocalOpContextFE<ValueTypeWaveFnBasis,
                                                         ValueTypeWaveFnCoeff,
                                                         memorySpace,
                                                         dim>>(
              *feBMWaveFn.at(kv.first),
              *feBDAtomCenterNonLocalOperator.at(kv.first),
              d_atomSphericalDataContainerPSP,
              ElectroHamiltonianDefaults::ATOM_PARTITION_TOL_BETA,
              d_atomSymbolVec,
              atomCoordinates,
              d_maxCellBlock,
              d_maxWaveFnBlock,
              d_linAlgOpContext,
              d_mpiComm,
              d_imageAtomGenerator,
              kv.second.coord);
          iKPtLocal++;
        }

      std::vector<utils::Point> vLocCoordinates;
      std::vector<std::string>  vLocSymbolVec;
      std::vector<double>       vLocCharges;
      ElectrostaticONCVNonLocFEInternal::buildExtendedAtomData(
        d_imageAtomGenerator, atomCoordinates, d_atomSymbolVec, d_atomCharges,
        vLocCoordinates, vLocSymbolVec, vLocCharges);

      d_atomVLocFunction =
        std::make_shared<const atoms::AtomSevereFunction<memorySpace>>(
          d_atomSphericalDataContainerPSP,
          vLocSymbolVec,
          vLocCoordinates,
          vLocCharges,
          d_smearedChargeRadius,
          atoms::AtomSevereFuncType::PSP::vLocal,
          1.0,
          d_linAlgOpContext.get());

      d_electrostaticLocal->reinitBasis(atomCoordinates,
                                        // atomicElectronChargeDensity,
                                        // atomicTotalElecPotNuclearQuad,
                                        // atomicTotalElecPotElectronicQuad,
                                        atomicTotalElectroPotentialFunction,
                                        atomicElectronicChargeDensityFunction,
                                        feBMTotalCharge,
                                        feBDTotalChargeStiffnessMatrix,
                                        feBDNuclearChargeRhs,
                                        feBDElectronicChargeRhs,
                                        feBDHamiltonian,
                                        *d_atomVLocFunction,
                                        d_imageAtomGenerator);
    }

    template <typename ValueTypeBasisData,
              typename ValueTypeBasisCoeff,
              typename ValueTypeWaveFnBasis,
              typename ValueTypeWaveFnCoeff,
              utils::MemorySpace memorySpace,
              size_type          dim>
    void
    ElectrostaticONCVNonLocFE<ValueTypeBasisData,
                              ValueTypeBasisCoeff,
                              ValueTypeWaveFnBasis,
                              ValueTypeWaveFnCoeff,
                              memorySpace,
                              dim>::
      reinitField(
        const quadrature::QuadratureValuesContainer<RealType, memorySpaceHost>
          &electronChargeDensity)
    {
      d_electrostaticLocal->reinitField(electronChargeDensity);
    }

    template <typename ValueTypeBasisData,
              typename ValueTypeBasisCoeff,
              typename ValueTypeWaveFnBasis,
              typename ValueTypeWaveFnCoeff,
              utils::MemorySpace memorySpace,
              size_type          dim>
    void
    ElectrostaticONCVNonLocFE<ValueTypeBasisData,
                              ValueTypeBasisCoeff,
                              ValueTypeWaveFnBasis,
                              ValueTypeWaveFnCoeff,
                              memorySpace,
                              dim>::activateKpt(const basis::kpoint::KPointId kPointId)
    {
      const std::vector<basis::kpoint::KPointId>::const_iterator itKPointId =
        std::lower_bound(d_kPointIds.begin(), d_kPointIds.end(), kPointId);
      utils::throwException<utils::InvalidArgument>(
        itKPointId != d_kPointIds.end() && *itKPointId == kPointId,
        "ElectrostaticONCVNonLocFE::activateKpt: this object does not hold that k-point.");
      d_currentKPointIndex = itKPointId - d_kPointIds.begin();
      d_electrostaticLocal->activateKpt(kPointId);
    }

    template <typename ValueTypeBasisData,
              typename ValueTypeBasisCoeff,
              typename ValueTypeWaveFnBasis,
              typename ValueTypeWaveFnCoeff,
              utils::MemorySpace memorySpace,
              size_type          dim>
    void
    ElectrostaticONCVNonLocFE<ValueTypeBasisData,
                              ValueTypeBasisCoeff,
                              ValueTypeWaveFnBasis,
                              ValueTypeWaveFnCoeff,
                              memorySpace,
                              dim>::getLocal(Storage &cellWiseStorage) const
    {
      d_electrostaticLocal->getLocal(cellWiseStorage);
    }

    template <typename ValueTypeBasisData,
              typename ValueTypeBasisCoeff,
              typename ValueTypeWaveFnBasis,
              typename ValueTypeWaveFnCoeff,
              utils::MemorySpace memorySpace,
              size_type          dim>
    void
    ElectrostaticONCVNonLocFE<ValueTypeBasisData,
                              ValueTypeBasisCoeff,
                              ValueTypeWaveFnBasis,
                              ValueTypeWaveFnCoeff,
                              memorySpace,
                              dim>::
      applyNonLocal(
        linearAlgebra::MultiVector<ValueTypeWaveFnCoeff, memorySpace> &X,
        linearAlgebra::MultiVector<ValueTypeWaveFnCoeff, memorySpace> &Y,
        bool updateGhostX,
        bool updateGhostY) const
    {
      if (d_isNonLocPSP)
        d_atomNonLocOpContext[d_currentKPointIndex]->apply(X,
                                                           Y,
                                                           updateGhostX,
                                                           updateGhostY);
      else
        utils::throwException(
          false,
          "applyNonLocal cannot be called as number of Projectors in UPF is = 0");
    }


    template <typename ValueTypeBasisData,
              typename ValueTypeBasisCoeff,
              typename ValueTypeWaveFnBasis,
              typename ValueTypeWaveFnCoeff,
              utils::MemorySpace memorySpace,
              size_type          dim>
    bool
    ElectrostaticONCVNonLocFE<ValueTypeBasisData,
                              ValueTypeBasisCoeff,
                              ValueTypeWaveFnBasis,
                              ValueTypeWaveFnCoeff,
                              memorySpace,
                              dim>::hasLocalComponent() const
    {
      return true;
    }

    template <typename ValueTypeBasisData,
              typename ValueTypeBasisCoeff,
              typename ValueTypeWaveFnBasis,
              typename ValueTypeWaveFnCoeff,
              utils::MemorySpace memorySpace,
              size_type          dim>
    bool
    ElectrostaticONCVNonLocFE<ValueTypeBasisData,
                              ValueTypeBasisCoeff,
                              ValueTypeWaveFnBasis,
                              ValueTypeWaveFnCoeff,
                              memorySpace,
                              dim>::hasNonLocalComponent() const
    {
      return d_isNonLocPSP ? true : false;
    }


    template <typename ValueTypeBasisData,
              typename ValueTypeBasisCoeff,
              typename ValueTypeWaveFnBasis,
              typename ValueTypeWaveFnCoeff,
              utils::MemorySpace memorySpace,
              size_type          dim>
    void
    ElectrostaticONCVNonLocFE<ValueTypeBasisData,
                              ValueTypeBasisCoeff,
                              ValueTypeWaveFnBasis,
                              ValueTypeWaveFnCoeff,
                              memorySpace,
                              dim>::
      evalEnergy(
        RDM1<linearAlgebra::blasLapack::scalar_type<ValueTypeWaveFnBasis,
                                                    ValueTypeWaveFnCoeff>,
             memorySpace> &rdm1)
    {
      d_energy = (RealType)0;
      d_electrostaticLocal->evalEnergy();
      d_energy = d_electrostaticLocal->getEnergy();

      RealType       nonLocEnergy = (RealType)0;
      const RealType spinFactor =
        (d_spinMode == SpinMode::Unpolarized) ? (RealType)2 : (RealType)1;
      const size_type nKLocal = d_kPointIds.size();
      if (d_isNonLocPSP)
        {
          const RDM1Spectral<
            linearAlgebra::blasLapack::scalar_type<ValueTypeWaveFnBasis,
                                                   ValueTypeWaveFnCoeff>,
            memorySpace> *rdm1SpectralPtr =
            dynamic_cast<const RDM1Spectral<
              linearAlgebra::blasLapack::scalar_type<ValueTypeWaveFnBasis,
                                                     ValueTypeWaveFnCoeff>,
              memorySpace> *>(&rdm1);
          utils::throwException(
            rdm1SpectralPtr != nullptr,
            "ElectrostaticONCVNonLocFE::evalEnergy: pass the spectral RDM1, which holds the "
            "orbitals and occupancies.");
          const SpectralRep<
            linearAlgebra::blasLapack::scalar_type<ValueTypeWaveFnBasis,
                                                   ValueTypeWaveFnCoeff>,
            memorySpace> &spectral = rdm1SpectralPtr->getSpectral();

          // sum_k w_k sum_n f_nk <psi|V_nl(k)|psi>
          for (size_type iKPtLocal = 0; iKPtLocal < nKLocal; ++iKPtLocal)
            {
              const std::vector<double> &occupationK =
                spectral.occupancies.at(d_kPointIds[iKPtLocal]);
              const linearAlgebra::MultiVector<ValueTypeWaveFnCoeff,
                                               memorySpace> &waveFuncK =
                *spectral.ksOrbs.at(d_kPointIds[iKPtLocal]);
              const RealType kWeight = (RealType)d_kPointWeights[iKPtLocal];

              // the orbitals are declared a MultiVector, so a caller may hand
              // over one with no product-space structure. That is the S=1
              // case, and the whole component count is the single space.
              const linearAlgebra::MultiVectorProductSpace<ValueTypeWaveFnCoeff,
                                                           memorySpace> *Xps =
                dynamic_cast<const linearAlgebra::MultiVectorProductSpace<
                  ValueTypeWaveFnCoeff,
                  memorySpace> *>(&waveFuncK);

              const size_type numSpaces =
                (Xps != nullptr) ? Xps->numSpaces() : 1;
              const size_type numVecPerSpace =
                (Xps != nullptr) ? Xps->numVectorsPerSpace() :
                                   waveFuncK.getNumberComponents();
              const size_type batchPerSpin   = d_maxWaveFnBlock / numSpaces;

              if (d_mpiPatternP2P == nullptr ||
                  !d_mpiPatternP2P->isCompatible(*waveFuncK.getMPIPatternP2P()))
                {
                  d_mpiPatternP2P = waveFuncK.getMPIPatternP2P();
                  d_psiBatch      = std::make_shared<
                    linearAlgebra::MultiVector<ValueTypeWaveFnCoeff,
                                               memorySpace>>(
                    d_mpiPatternP2P,
                    waveFuncK.getLinAlgOpContext(),
                    d_maxWaveFnBlock,
                    ValueTypeWaveFnCoeff());
                  d_YBatch = std::make_shared<
                    linearAlgebra::MultiVector<ValueTypeWaveFnCoeff,
                                               memorySpace>>(
                    d_mpiPatternP2P,
                    waveFuncK.getLinAlgOpContext(),
                    d_maxWaveFnBlock,
                    ValueTypeWaveFnCoeff());
                }

              const size_type smallSpin  = numVecPerSpace % batchPerSpin;
              const size_type smallTotal = numSpaces * smallSpin;
              if (numVecPerSpace > batchPerSpin && smallSpin != 0)
                {
                  if (d_psiBatchSmall == nullptr ||
                      d_psiBatchSmall->getNumberComponents() != smallTotal)
                    {
                      d_psiBatchSmall = std::make_shared<
                        linearAlgebra::MultiVector<ValueTypeWaveFnCoeff,
                                                   memorySpace>>(
                        d_mpiPatternP2P,
                        waveFuncK.getLinAlgOpContext(),
                        smallTotal,
                        ValueTypeWaveFnCoeff());
                      d_YBatchSmall = std::make_shared<
                        linearAlgebra::MultiVector<ValueTypeWaveFnCoeff,
                                                   memorySpace>>(
                        d_mpiPatternP2P,
                        waveFuncK.getLinAlgOpContext(),
                        smallTotal,
                        ValueTypeWaveFnCoeff());
                    }
                }

              for (size_type psiStartId = 0; psiStartId < numVecPerSpace;
                   psiStartId += batchPerSpin)
                {
                  const size_type numPsiInBatch =
                    std::min(psiStartId + batchPerSpin, numVecPerSpace) -
                    psiStartId;
                  const size_type numPsiInBatchTotal =
                    numSpaces * numPsiInBatch;

                  std::vector<RealType> occupationInBatch(numPsiInBatchTotal,
                                                          (RealType)0);
                  for (size_type s = 0; s < numSpaces; ++s)
                    std::copy(occupationK.begin() + s * numVecPerSpace +
                                psiStartId,
                              occupationK.begin() + s * numVecPerSpace +
                                psiStartId + numPsiInBatch,
                              occupationInBatch.begin() + s * numPsiInBatch);

                  std::vector<linearAlgebra::blasLapack::scalar_type<
                    ValueTypeWaveFnCoeff,
                    ValueTypeWaveFnCoeff>>
                    dotProds(numPsiInBatchTotal);

                  if (numPsiInBatch < batchPerSpin)
                    {
                      linearAlgebra::MultiVectorOps::copyToBatch(
                        waveFuncK,
                        psiStartId,
                        numPsiInBatch,
                        *d_psiBatchSmall,
                        *waveFuncK.getLinAlgOpContext());

                      d_atomNonLocOpContext[iKPtLocal]->apply(*d_psiBatchSmall,
                                                              *d_YBatchSmall,
                                                              true,
                                                              true);
                      linearAlgebra::dot(
                        *d_psiBatchSmall,
                        *d_YBatchSmall,
                        dotProds,
                        linearAlgebra::blasLapack::ScalarOp::Conj,
                        linearAlgebra::blasLapack::ScalarOp::Identity);
                    }
                  else
                    {
                      linearAlgebra::MultiVectorOps::copyToBatch(
                        waveFuncK,
                        psiStartId,
                        numPsiInBatch,
                        *d_psiBatch,
                        *waveFuncK.getLinAlgOpContext());

                      d_atomNonLocOpContext[iKPtLocal]->apply(*d_psiBatch,
                                                              *d_YBatch,
                                                              true,
                                                              true);
                      linearAlgebra::dot(
                        *d_psiBatch,
                        *d_YBatch,
                        dotProds,
                        linearAlgebra::blasLapack::ScalarOp::Conj,
                        linearAlgebra::blasLapack::ScalarOp::Identity);
                    }

                  for (size_type i = 0; i < numPsiInBatchTotal; ++i)
                    nonLocEnergy += kWeight * utils::realPart(dotProds[i]) *
                                    spinFactor * occupationInBatch[i];
                }
            } // k loop
        }
      d_rootCout << "\nNonLocal PSP Energy: " << nonLocEnergy << "\n\n";
      d_energy += nonLocEnergy;
    }

    template <typename ValueTypeBasisData,
              typename ValueTypeBasisCoeff,
              typename ValueTypeWaveFnBasis,
              typename ValueTypeWaveFnCoeff,
              utils::MemorySpace memorySpace,
              size_type          dim>
    typename ElectrostaticFE<ValueTypeBasisData,
                             ValueTypeBasisCoeff,
                             ValueTypeWaveFnBasis,
                             ValueTypeWaveFnCoeff,
                             memorySpace,
                             dim>::RealType
    ElectrostaticONCVNonLocFE<ValueTypeBasisData,
                              ValueTypeBasisCoeff,
                              ValueTypeWaveFnBasis,
                              ValueTypeWaveFnCoeff,
                              memorySpace,
                              dim>::getEnergy() const
    {
      return d_energy;
    }

    template <typename ValueTypeBasisData,
              typename ValueTypeBasisCoeff,
              typename ValueTypeWaveFnBasis,
              typename ValueTypeWaveFnCoeff,
              utils::MemorySpace memorySpace,
              size_type          dim>
    std::vector<quadrature::QuadratureValuesContainer<
      typename ElectrostaticFE<ValueTypeBasisData,
                               ValueTypeBasisCoeff,
                               ValueTypeWaveFnBasis,
                               ValueTypeWaveFnCoeff,
                               memorySpace,
                               dim>::ValueType,
      memorySpace>>
    ElectrostaticONCVNonLocFE<ValueTypeBasisData,
                              ValueTypeBasisCoeff,
                              ValueTypeWaveFnBasis,
                              ValueTypeWaveFnCoeff,
                              memorySpace,
                              dim>::getFunctionalDerivative() const
    {
      return d_electrostaticLocal->getFunctionalDerivative();
    }

    template <typename ValueTypeBasisData,
              typename ValueTypeBasisCoeff,
              typename ValueTypeWaveFnBasis,
              typename ValueTypeWaveFnCoeff,
              utils::MemorySpace memorySpace,
              size_type          dim>
    std::shared_ptr<
      const basis::AtomCenterNonLocalOpContextFE<ValueTypeWaveFnBasis,
                                                 ValueTypeWaveFnCoeff,
                                                 memorySpace,
                                                 dim>>
    ElectrostaticONCVNonLocFE<ValueTypeBasisData,
                              ValueTypeBasisCoeff,
                              ValueTypeWaveFnBasis,
                              ValueTypeWaveFnCoeff,
                              memorySpace,
                              dim>::getAtomCenterNonLocalOpContextFE() const
    {
      return d_atomNonLocOpContext[d_currentKPointIndex];
    }

  } // end of namespace ksdft
} // end of namespace dftefe
