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


#ifndef dftefeBasisSetup_h
#define dftefeBasisSetup_h

#include <basis/BasisParameters.h>
#include <basis/PeriodicImageAtomGenerator.h>
#include <basis/SpaceGroup.h>
#include <basis/EnrichmentClassicalInterfaceSpherical.h>
#include <basis/ReciprocalLattice.h>
#include <atoms/AtomicSystemSetup.h>
#include <basis/FEBasisDofHandler.h>
#include <basis/FEBasisDataStorage.h>
#include <basis/BasisScratch.h>
#include <basis/FEBasisManager.h>
#include <basis/TriangulationBase.h>
#include <basis/CellMappingBase.h>
#include <quadrature/QuadratureRuleParameters.h>
#include <quadrature/QuadratureRuleContainer.h>
#include <linearAlgebra/LinAlgOpContext.h>
#include <linearAlgebra/OperatorContext.h>
#include <utils/MPITypes.h>
#include <utils/Point.h>
#include <map>
#include <memory>
#include <string>
#include <vector>

namespace dftefe
{
  namespace basis
  {
    /**
     * @brief The whole finite element basis: quadrature containers, dof
     * handlers, data storages, basis managers and the overlap operator.
     * Defined in BasisSetup.cpp, so deal.II stays out of this header.
     */
    template <typename ValueTypeElectrostaticsCoeff,
              typename ValueTypeElectrostaticsBasis,
              typename ValueTypeWaveFunctionCoeff,
              typename ValueTypeWaveFunctionBasis,
              utils::MemorySpace memorySpace,
              size_type          dim>
    class BasisSetup
    {
    public:
      using OpContext =
        linearAlgebra::OperatorContext<ValueTypeWaveFunctionBasis,
                                       ValueTypeWaveFunctionCoeff,
                                       memorySpace>;

      /**
       * @brief @p quadParams is keyed by basis data storage name; two
       * entries written alike share one container. @p rc is the smeared
       * nuclear charge radius, which an adaptive grid refines against.
       * @p maxFieldBlock is how many columns the overlap operator sizes
       * its work buffers for. @p isSpinPolarized keeps the magnetic
       * moments out of the symmetry search when the run is unpolarized.
       */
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
        const utils::mpi::MPIComm &comm);

      ~BasisSetup() = default;

      /**
       * @brief Rebuild for displaced atoms. The quadrature containers, the
       * classical dof handlers and the classical data storages are left
       * alone, which is what makes a finite difference meaningful.
       */
      void
      reinit(const atoms::AtomicSystemSetup &atomicSystem);

      /**
       * @brief The storage names @p quadParams must carry. The optional
       * ones are AtomCenterNonLocalOperator, for a pseudopotential run,
       * and the two NumSol entries, for the numerical nuclear solve.
       */
      static const std::vector<std::string> &
      quadratureNames();

      /**
       * @brief The container @p storageName integrates on. Two storages
       * sharing a rule share one container, so two calls may return the
       * same object.
       */
      std::shared_ptr<const quadrature::QuadratureRuleContainer>
      getQuadratureRuleContainer(const std::string &storageName) const;

      /**
       * @brief The k-point set, reduced by symmetry when asked for, and the
       * symmetry images of each irreducible point.
       */
      const std::map<kpoint::KPointId, kpoint::KPointData> &
      getKPoints() const;

      const std::map<kpoint::KPointId, std::vector<kpoint::SymImage>> &
      getSymImagesOfKPoint() const;

      /**
       * @brief The electrostatics dof handler, which carries the total
       * potential: classical on the delta-rho route, enriched otherwise.
       */
      std::shared_ptr<const FEBasisDofHandler<ValueTypeElectrostaticsCoeff,
                                              utils::MemorySpace::HOST,
                                              dim>>
      getElectrostaticsDofHandler() const;

      /**
       * @brief The eigensolve dof handler for each k-point.
       */
      const std::map<
        kpoint::KPointId,
        std::shared_ptr<
          FEBasisDofHandler<ValueTypeWaveFunctionCoeff, memorySpace, dim>>> &
      getEigenSolveDofHandlers() const;

      /**
       * @brief An electrostatics data storage by storage name:
       * "TotalChargeStiffnessMatrix", "NuclearChargeRhs",
       * "ElectronicChargeRhs" or either NumSol entry.
       */
      std::shared_ptr<const FEBasisDataStorage<ValueTypeElectrostaticsBasis,
                                               utils::MemorySpace::HOST>>
      getElectrostaticsDataStorage(const std::string &name) const;

      /**
       * @brief An eigensolve data storage by storage name, one entry per
       * k-point. Storage names that share a quadrature and keep the same
       * quantities return the same objects.
       */
      const std::map<
        kpoint::KPointId,
        std::shared_ptr<
          const FEBasisDataStorage<ValueTypeWaveFunctionBasis, memorySpace>>> &
      getEigenSolveDataStorages(const std::string &storageName) const;

      /**
       * @brief The basis manager for each k-point. It carries no Dirichlet
       * condition, since the orbitals are not constrained on the boundary.
       */
      const std::map<
        kpoint::KPointId,
        std::shared_ptr<const FEBasisManager<ValueTypeWaveFunctionCoeff,
                                             ValueTypeWaveFunctionBasis,
                                             memorySpace,
                                             dim>>> &
      getEigenSolveBasisManagers() const;

      /**
       * @brief The electrostatics basis manager, which holds the zero
       * Dirichlet condition the Poisson solve needs.
       */
      std::shared_ptr<const FEBasisManager<ValueTypeElectrostaticsCoeff,
                                           ValueTypeElectrostaticsBasis,
                                           utils::MemorySpace::HOST,
                                           dim>>
      getElectrostaticsBasisManager() const;

      /**
       * @brief The data storage and the basis manager at each symmetry
       * image k-point, which the density matrix is symmetrized with. Empty
       * when the run uses no group symmetry.
       */
      const std::map<
        kpoint::KPointId,
        std::shared_ptr<
          const FEBasisDataStorage<ValueTypeWaveFunctionBasis, memorySpace>>> &
      getSymImageDataStorages() const;

      const std::map<
        kpoint::KPointId,
        std::shared_ptr<const FEBasisManager<ValueTypeWaveFunctionCoeff,
                                             ValueTypeWaveFunctionBasis,
                                             memorySpace,
                                             dim>>> &
      getSymImageBasisManagers() const;

      /**
       * @brief Null when the run uses no group symmetry.
       */
      std::shared_ptr<const SpaceGroup>
      getSpaceGroup() const;

      /**
       * @brief Null when nothing is periodic, which every consumer reads
       * as master atoms only.
       */
      std::shared_ptr<const PeriodicImageAtomGenerator>
      getImageAtomGenerator() const;

      std::shared_ptr<const TriangulationBase>
      getTriangulation() const;

      const CellMappingBase &
      getCellMapping() const;

      /**
       * @brief The overlap operator, one per k-point, blocked for as many
       * columns as the eigensolver asks for.
       */
      const std::map<kpoint::KPointId, std::shared_ptr<const OpContext>> &
      getMContext() const;

      /**
       * @brief The overlap on the GLL quadrature, which the inverse is
       * built from and which is not the same object as the one above.
       */
      const std::map<kpoint::KPointId, std::shared_ptr<const OpContext>> &
      getMContextForInv() const;

      const std::map<kpoint::KPointId, std::shared_ptr<const OpContext>> &
      getMInvContext() const;

    private:
      /**
       * @brief The classical storages are scaffolding for the enriched
       * ones, which is all anything outside basis consumes, so they are
       * reached only from here.
       */
      std::shared_ptr<const FEBasisDataStorage<ValueTypeElectrostaticsBasis,
                                               utils::MemorySpace::HOST>>
      getCfeElectrostaticsDataStorage(const std::string &name) const;

      std::shared_ptr<
        const FEBasisDataStorage<ValueTypeWaveFunctionBasis, memorySpace>>
      getCfeEigenSolveDataStorage(const std::string &name) const;

      /**
       * @brief How far an image atom must reach to cover every enrichment
       * that overlaps the cell, from the enrichment cutoffs and the cell
       * corner distance.
       */
      double
      imageCutOff(const atoms::AtomicSystemSetup &atomicSystem) const;

      void
      makeElectrostaticsDataStorages();

      void
      makeEigenSolveDataStorages();

      void
      makeBasisManagers();

      void
      makeSymImageBases(const atoms::AtomicSystemSetup &atomicSystem);

      void
      makeOverlapOperators();

      BasisType d_basisType;

      // how many columns the overlap operator blocks its buffers for
      size_type d_maxFieldBlock;

      // vtotal is enriched only off the delta-rho route; it is an
      // electrostatics choice, passed rather than read here
      bool d_isDeltaRhoPoissonSolve;

      // kept for reinit, which rebuilds the image atoms and the enrichment
      std::vector<utils::Point> d_domainVectors;
      std::vector<bool>         d_isPeriodicFlags;
      std::shared_ptr<linearAlgebra::LinAlgOpContext<memorySpace>>
                          d_linAlgOpContext;
      utils::mpi::MPIComm d_comm;

      // the mesh is built here; nothing downstream outlives this object
      std::shared_ptr<TriangulationBase> d_triangulation;
      std::shared_ptr<CellMappingBase>   d_cellMapping;

      // not rebuilt by reinit. Keyed by storage name, so two storages on
      // one rule hold the same container: an adaptive container's points
      // are compared by identity, so sharing is required, not an economy.
      std::map<std::string,
               std::shared_ptr<const quadrature::QuadratureRuleContainer>>
        d_quadratureRuleContainers;

      std::shared_ptr<FEBasisDofHandler<ValueTypeElectrostaticsCoeff,
                                        utils::MemorySpace::HOST,
                                        dim>>
        d_cfeElectrostaticsDofHandler;
      std::shared_ptr<
        FEBasisDofHandler<ValueTypeWaveFunctionCoeff, memorySpace, dim>>
        d_cfeEigenSolveDofHandler;

      // which storages each dof handler carries, and which of them keep a
      // gradient, raised so that every storage on one container agrees.
      // Fixed by the parameters, so reinit reuses them.
      std::vector<std::string> d_electrostaticsStorageNames;
      std::vector<bool>        d_electrostaticsStorageGradient;
      std::vector<std::string> d_eigenSolveStorageNames;
      std::vector<bool>        d_eigenSolveStorageGradient;

      // keyed by storage name plus "Overlap". Storages that agree on dof
      // handler, container and stored quantities are one object under
      // several keys.
      std::map<std::string,
               std::shared_ptr<FEBasisDataStorage<ValueTypeElectrostaticsBasis,
                                                  utils::MemorySpace::HOST>>>
        d_cfeElectrostaticsDataStorages;
      std::map<std::string,
               std::shared_ptr<
                 FEBasisDataStorage<ValueTypeWaveFunctionBasis, memorySpace>>>
        d_cfeEigenSolveDataStorages;

      // rebuilt by reinit. The electrostatics side is one handler; the
      // eigensolve side is one per k-point, since the enrichment carries
      // the phase.
      std::shared_ptr<FEBasisDofHandler<ValueTypeElectrostaticsCoeff,
                                        utils::MemorySpace::HOST,
                                        dim>>
        d_electrostaticsDofHandler;
      std::map<
        kpoint::KPointId,
        std::shared_ptr<
          FEBasisDofHandler<ValueTypeWaveFunctionCoeff, memorySpace, dim>>>
        d_eigenSolveDofHandler;

      // one set of cell-block work buffers for every per k-point storage,
      // which the storages may share because no two of them run at once
      std::shared_ptr<BasisScratch<ValueTypeWaveFunctionBasis, memorySpace>>
        d_basisScratchEigenSolve;

      // keyed by storage name and then k-point
      std::map<
        std::string,
        std::map<
          kpoint::KPointId,
          std::shared_ptr<
            const FEBasisDataStorage<ValueTypeWaveFunctionBasis, memorySpace>>>>
        d_eigenSolveDataStorages;

      std::map<kpoint::KPointId,
               std::shared_ptr<const FEBasisManager<ValueTypeWaveFunctionCoeff,
                                                    ValueTypeWaveFunctionBasis,
                                                    memorySpace,
                                                    dim>>>
        d_eigenSolveBasisManager;

      std::shared_ptr<const FEBasisManager<ValueTypeElectrostaticsCoeff,
                                           ValueTypeElectrostaticsBasis,
                                           utils::MemorySpace::HOST,
                                           dim>>
        d_electrostaticsBasisManager;

      // one entry per symmetry image k-point, which is a k of its own and
      // not one of the irreducible set
      std::map<
        kpoint::KPointId,
        std::shared_ptr<
          const FEBasisDataStorage<ValueTypeWaveFunctionBasis, memorySpace>>>
        d_symImageDataStorages;
      std::map<kpoint::KPointId,
               std::shared_ptr<const FEBasisManager<ValueTypeWaveFunctionCoeff,
                                                    ValueTypeWaveFunctionBasis,
                                                    memorySpace,
                                                    dim>>>
        d_symImageBasisManagers;

      // keyed by storage name, and shared the same way as the classical
      // ones above
      std::map<std::string,
               std::shared_ptr<FEBasisDataStorage<ValueTypeElectrostaticsBasis,
                                                  utils::MemorySpace::HOST>>>
        d_electrostaticsDataStorages;

      // null when nothing is periodic, which every consumer reads as
      // master atoms only
      std::shared_ptr<const PeriodicImageAtomGenerator> d_imageAtomGenerator;

      // built from the reference configuration: symmetry depends on where
      // the atoms are, so reinit does not touch these
      std::shared_ptr<const SpaceGroup>              d_spaceGroup;
      std::map<kpoint::KPointId, kpoint::KPointData> d_kPoints;
      std::map<kpoint::KPointId, std::vector<kpoint::SymImage>>
        d_symImagesOfKPoint;

      // the configuration this object was built on, which reinit compares
      // against to tell a displaced system from the reference one
      std::vector<utils::Point> d_referenceAtomCoordinates;

      std::map<kpoint::KPointId,
               std::shared_ptr<const EnrichmentClassicalInterfaceSpherical<
                 ValueTypeWaveFunctionCoeff,
                 ValueTypeWaveFunctionBasis,
                 memorySpace,
                 dim>>>
        d_eciEigenSolve;

      std::shared_ptr<const EnrichmentClassicalInterfaceSpherical<
        ValueTypeElectrostaticsCoeff,
        ValueTypeElectrostaticsBasis,
        utils::MemorySpace::HOST,
        dim>>
        d_eciElectrostatics;

      // rebuilt by reinit, since they are built on the basis managers and
      // the per k-point storages
      std::map<kpoint::KPointId, std::shared_ptr<const OpContext>> d_MContext;
      std::map<kpoint::KPointId, std::shared_ptr<const OpContext>>
        d_MContextForInv;
      std::map<kpoint::KPointId, std::shared_ptr<const OpContext>>
        d_MInvContext;
    };

  } // end of namespace basis
} // end of namespace dftefe

#endif // dftefeBasisSetup_h
