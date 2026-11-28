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

#ifndef dftefeRDM1SpectralKPtSymmFE_h
#define dftefeRDM1SpectralKPtSymmFE_h

#include <ksdft/RDM1FE.h>
#include <linearAlgebra/MultiVectorProductSpace.h>
#include <linearAlgebra/MultiVectorProductSpaceBlocked.h>
#include <basis/SpaceGroup.h>
#include <basis/SpglibWrapper.h>
#include <basis/FEBasisDofHandler.h>
#include <ksdft/DensityCalculator.h>
#include <basis/KPtSymmFieldRotator.h>
#include <basis/KPtSymmFieldRotatorFE.h>
#include <basis/CellMappingBase.h>
#include <basis/FEBasisOperations.h>
#include <basis/FEBasisDataStorage.h>
#include <basis/FEBasisManager.h>
#include <map>
#include <memory>
#include <vector>

namespace dftefe
{
  namespace ksdft
  {
    /**
     * @brief The FE realisation: the irreducible k-points are evaluated by
     * an ordinary DensityCalculator, and every other k of the grid is
     * reached by rotating the orbitals and evaluating them against the
     * basis registered at that k.
     */
    template <typename ValueTypeBasisData,
              typename ValueTypeBasisCoeff,
              utils::MemorySpace memorySpace,
              size_type          dim>
    class RDM1SpectralKPtSymmFE
      : public RDM1FE<ValueTypeBasisData, ValueTypeBasisCoeff, memorySpace, dim>
    {
    public:
      using ValueType =
        linearAlgebra::blasLapack::scalar_type<ValueTypeBasisData,
                                               ValueTypeBasisCoeff>;
      using RealType    = linearAlgebra::blasLapack::real_type<ValueType>;
      using AttrStorage = typename RDM1<ValueType, memorySpace>::AttrStorage;

      /**
       * @brief The first block of inputs is what RDM1FE takes, over the
       * irreducible k-points. The second is the symmetry side: the group,
       * the image lists, the basis at the image k-points, and one field
       * transfer per symmetry operation.
       *
       * The orbitals are given as solved, on the basis at their own
       * k-point; whatever the rotation needs them to be expressed in it
       * arranges itself.
       *
       * @param[in] kPointsIBZ weights as the fold reported them; each
       * irreducible k shares that weight with all of its symmetry
       * images, so it is divided by their number internally rather than
       * by the caller
       */
      RDM1SpectralKPtSymmFE(
        const std::map<
          basis::kpoint::KPointId,
          std::shared_ptr<
            const basis::FEBasisDataStorage<ValueTypeBasisData, memorySpace>>>
          &febdsAtKIBZ,
        const std::map<
          basis::kpoint::KPointId,
          std::shared_ptr<const basis::FEBasisManager<ValueTypeBasisCoeff,
                                                      ValueTypeBasisData,
                                                      memorySpace,
                                                      dim>>> &febmAtKIBZ,
        const std::map<basis::kpoint::KPointId, basis::kpoint::KPointData>
          &kPointsIBZ,
        std::shared_ptr<linearAlgebra::LinAlgOpContext<memorySpace>>
                                                              linAlgOpContext,
        const utils::mpi::MPIComm &                           mpiCommDomain,
        const size_type                                       cellBlockSize,
        const size_type                                       waveFuncBatchSize,
        std::shared_ptr<const basis::SpaceGroup>              spaceGroup,
        const std::map<basis::kpoint::KPointId,
                       std::vector<basis::kpoint::SymImage>> &symImagesOfKPoint,
        const std::map<
          basis::kpoint::KPointId,
          std::shared_ptr<
            const basis::FEBasisDataStorage<ValueTypeBasisData, memorySpace>>>
          &febdsAtSymImage,
        const std::map<
          basis::kpoint::KPointId,
          std::shared_ptr<const basis::FEBasisManager<ValueTypeBasisCoeff,
                                                      ValueTypeBasisData,
                                                      memorySpace,
                                                      dim>>> &febmAtSymImage,
        std::shared_ptr<const basis::CellMappingBase>         cellMapping,
        const double                                          paramCoordsTol,
        const SpinMode spinMode = SpinMode::Unpolarized,
        const bool     isSOC    = false);

      ~RDM1SpectralKPtSymmFE() = default;

      void
      setEvalDescrFlag(const bool evalFlag) override;

      void
      getDescriptors(
        const std::set<DensityDescrAttr> &                 densityAttrs,
        const std::set<WfcDescrAttr> &                     wfcAttrs,
        std::unordered_map<DensityDescrAttr, AttrStorage> &densityAttrVals,
        std::unordered_map<WfcDescrAttr, AttrStorage> &wfcAttrVals) override;

      void
      setDescriptors(const std::unordered_map<DensityDescrAttr, AttrStorage>
                       &densityAttrVals,
                     const std::unordered_map<WfcDescrAttr, AttrStorage>
                       &wfcAttrVals) override;

      void
      getDensityObs(
        const std::set<DensityObsAttr> &densityObsAttrs,
        std::unordered_map<DensityObsAttr, std::vector<std::vector<double>>>
          &densityObsAttrVals) override;

      SpinMode
      spinMode() const override;

      bool
      isSOC() const override;

      size_type
      getnKSOrbs() const override;

      const std::map<basis::kpoint::KPointId, basis::kpoint::KPointData> &
      getKPoints() const override;

      std::unique_ptr<RDM1<ValueType, memorySpace>>
      clone() const override;

      const basis::SpaceGroup &
      getSpaceGroup() const;

      /**
       * @brief The images of @p kIBZ, identity first, so the size is the
       * count of them all, which is the divisor each one's weight carries.
       */
      const std::vector<basis::kpoint::SymImage> &
      getSymImages(const basis::kpoint::KPointId kIBZ) const;


    private:
      // the symmetrisation state, which the intermediate class used to hold
      std::shared_ptr<const basis::SpaceGroup> d_spaceGroup;
      std::map<basis::kpoint::KPointId, std::vector<basis::kpoint::SymImage>>
        d_symImagesOfKPoint;

      // The bases the irreducible orbitals are given in. Finite element
      // specific, so it belongs here and not in the basis agnostic base.
      std::map<basis::kpoint::KPointId,
               std::shared_ptr<
                 const basis::
                   FEBasisDofHandler<ValueTypeBasisCoeff, memorySpace, dim>>>
        d_feDofHandlerAtKIBZ;

      // The image side, one image at a time. Its basis is swapped per image
      // through reinit, so a single object serves the whole grid and only
      // one image's rotated orbitals are ever resident.
      std::shared_ptr<DensityCalculator<ValueTypeBasisData,
                                        ValueTypeBasisCoeff,
                                        memorySpace,
                                        dim>>
        d_densCalcAtImages;
      // reinit demands the map keys equal the k list bound at construction,
      // so every image is presented under this one key. The weight carried
      // there is 1, the real one being applied when the density is added.
      basis::kpoint::KPointId d_imageSlotKPointId;
      // scratch, because computeRho overwrites its output
      AttrStorage d_rhoAtImage;
      AttrStorage d_gradRhoAtImage;

      // Orbital scratch, reused across k-points, images and SCF steps.
      // Every irreducible basis shares one dof layout and so does every
      // image basis, so one buffer each serves them all.
      mutable std::unique_ptr<
        linearAlgebra::MultiVector<ValueTypeBasisCoeff, memorySpace>>
                        d_psiAtImage;
      mutable size_type d_orbitalScratchComponents;
      // The rotation runs on a block of bands at a time so its own scratch
      // does not grow with the band count, while the density still sees the
      // whole set. A shorter final block gets the second of each pair, as
      // KineticFE keeps d_psiBatchSmall beside d_psiBatch.
      mutable std::unique_ptr<
        linearAlgebra::MultiVector<ValueTypeBasisCoeff, memorySpace>>
        d_batchSource, d_batchSourceSmall, d_batchImage, d_batchImageSmall;

      std::map<basis::kpoint::KPointId,
               std::shared_ptr<const basis::FEBasisManager<ValueTypeBasisCoeff,
                                                           ValueTypeBasisData,
                                                           memorySpace,
                                                           dim>>>
        d_febmAtSymImage;
      // the rotation itself, which is where the basis's own vocabulary
      // belongs; this class only says which operation and which k-points
      std::shared_ptr<const basis::KPtSymmFieldRotator<ValueTypeBasisCoeff,
                                                       ValueTypeBasisData,
                                                       memorySpace>>
        d_fieldRotator;
      // kept only so clone() can rebuild the rotator
      // owned, since clone() rebuilds the rotator from it
      std::shared_ptr<const basis::CellMappingBase> d_cellMapping;
      double                                        d_paramCoordsTol;

      // kept because clone() rebuilds from the constructor arguments
      std::map<
        basis::kpoint::KPointId,
        std::shared_ptr<
          const basis::FEBasisDataStorage<ValueTypeBasisData, memorySpace>>>
        d_febdsAtKIBZ;
      std::map<basis::kpoint::KPointId,
               std::shared_ptr<const basis::FEBasisManager<ValueTypeBasisCoeff,
                                                           ValueTypeBasisData,
                                                           memorySpace,
                                                           dim>>>
        d_febmAtKIBZ;
      std::map<
        basis::kpoint::KPointId,
        std::shared_ptr<
          const basis::FEBasisDataStorage<ValueTypeBasisData, memorySpace>>>
        d_febdsAtSymImage;
      // every basis involved must quadrature the density the same way, or
      // the two loops could not be added together
      std::shared_ptr<const quadrature::QuadratureRuleContainer>
        d_quadRuleContainer;

      std::map<basis::kpoint::KPointId, basis::kpoint::KPointData> d_kPoints;
      std::shared_ptr<linearAlgebra::LinAlgOpContext<memorySpace>>
        d_linAlgOpContext;
      // the densities are on the host whatever the operating space is, so
      // adding them together needs a context there; it is the shared
      // default rather than something the caller has to supply
      std::shared_ptr<linearAlgebra::LinAlgOpContext<utils::MemorySpace::HOST>>
                          d_linAlgOpContextHost;
      utils::mpi::MPIComm d_mpiCommDomain;
      size_type           d_cellBlockSize;
      size_type           d_waveFuncBatchSize;
      SpinMode            d_spinMode;
      bool                d_isSOC;

      std::unordered_map<DensityDescrAttr, AttrStorage> d_densityAttrVals;
      std::unordered_map<WfcDescrAttr, AttrStorage>     d_wfcAttrVals;

    }; // end of class RDM1SpectralKPtSymmFE
  }    // end of namespace ksdft
} // end of namespace dftefe
#include <ksdft/RDM1SpectralKPtSymmFE.t.cpp>
#endif // dftefeRDM1SpectralKPtSymmFE_h
