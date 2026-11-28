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

#ifndef dftefeKPtSymmFieldRotatorFE_h
#define dftefeKPtSymmFieldRotatorFE_h

#include <basis/KPtSymmFieldRotator.h>
#include <basis/FieldTransferCFE.h>
#include <basis/FEBasisDofHandler.h>
#include <basis/CellMappingBase.h>
#include <basis/SpaceGroup.h>
#include <atoms/WignerT.h>
#include <utils/MPIPatternP2P.h>
#include <utils/MPICommunicatorP2P.h>
#include <utils/MemoryStorage.h>
#include <utils/DiscontiguousDataOperations.h>
#include <map>
#include <vector>

namespace dftefe
{
  namespace basis
  {
    /**
     * @brief Rotates a finite element field, classical or enriched. The
     * classical coefficients are the field read at the pre-images of the
     * destination's own nodes; the enriched ones permute with the atoms and
     * mix within each shell by a Wigner rotation.
     */
    /**
     * @brief One (n,l) shell of one atom, as the rotation needs it: where
     * its 2l+1 coefficients are read from and where they are written to.
     */
    template <utils::MemorySpace memorySpace>
    struct EnrichmentShellRotation
    {
      size_type l;
      // local indices in the operating memory space, so gathering and
      // scattering one shell is a single indexed copy each
      utils::MemoryStorage<size_type, memorySpace> srcLocalInField;
      utils::MemoryStorage<size_type, memorySpace> dstLocalInBuffer;
    };

    template <typename ValueTypeBasisCoeff,
              typename ValueTypeBasisData,
              utils::MemorySpace memorySpace,
              size_type          dim>
    class KPtSymmFieldRotatorFE
      : public KPtSymmFieldRotator<ValueTypeBasisCoeff,
                                   ValueTypeBasisData,
                                   memorySpace>
    {
    public:
      /**
       * @param[in] feBasisDofHandlerAtSource  the basis each source field is
       * in; its classical part is found through the enrichment interface
       * when the basis is enriched
       * @param[in] feBasisDofHandlerAtImage   the basis each rotated field
       * lands in
       * @param[in] symImagesOfKPoint  which operations carry which k-point
       * to which, so only the transfers actually needed are built
       * @param[in] spaceGroup       supplies the pre-images, the atom
       * permutations and the Wigner matrices
       * @param[in] cellMapping      real to parametric map for the cells
       * @param[in] linAlgOpContext  context for the scratch it allocates
       * @param[in] maxCellBlockSize cells per interpolate block
       * @param[in] paramCoordsTol   tolerance of the inside test
       */
      KPtSymmFieldRotatorFE(
        const std::map<
          kpoint::KPointId,
          std::shared_ptr<
            const FEBasisDofHandler<ValueTypeBasisCoeff, memorySpace, dim>>>
          &feBasisDofHandlerAtSource,
        const std::map<
          kpoint::KPointId,
          std::shared_ptr<
            const FEBasisDofHandler<ValueTypeBasisCoeff, memorySpace, dim>>>
          &feBasisDofHandlerAtImage,
        const std::map<kpoint::KPointId, std::vector<kpoint::SymImage>>
          &                    symImagesOfKPoint,
        const SpaceGroup &     spaceGroup,
        const CellMappingBase &cellMapping,
        std::shared_ptr<linearAlgebra::LinAlgOpContext<memorySpace>>
                        linAlgOpContext,
        const size_type maxCellBlockSize,
        const double    paramCoordsTol = 1e-7);

      ~KPtSymmFieldRotatorFE() = default;

      void
      setSourceField(
        const kpoint::KPointId kSource,
        const linearAlgebra::MultiVector<ValueTypeBasisCoeff, memorySpace>
          &inField) const override;

      void
      rotateToImage(const size_type        symOpIndex,
                    const kpoint::KPointId kImage,
                    linearAlgebra::MultiVector<ValueTypeBasisCoeff, memorySpace>
                      &outField) const override;

    private:
      std::map<
        kpoint::KPointId,
        std::shared_ptr<
          const FEBasisDofHandler<ValueTypeBasisCoeff, memorySpace, dim>>>
        d_feBasisDofHandlerAtSource;
      std::map<
        kpoint::KPointId,
        std::shared_ptr<
          const FEBasisDofHandler<ValueTypeBasisCoeff, memorySpace, dim>>>
        d_feBasisDofHandlerAtImage;
      std::map<size_type,
               std::shared_ptr<FieldTransferCFE<ValueTypeBasisCoeff,
                                                ValueTypeBasisData,
                                                memorySpace,
                                                dim>>>
                        d_cfeFieldTransfer;
      const SpaceGroup &d_spaceGroup;
      std::shared_ptr<linearAlgebra::LinAlgOpContext<memorySpace>>
        d_linAlgOpContext;

      // The classical dofs of each source basis, as local indices into it,
      // ordered as the classical basis itself holds them. Built by matching
      // global ids, the two layouts not having to agree.
      // kept so rotateToImage can check the image belongs to the k-point
      // whose field was handed over
      std::map<kpoint::KPointId, std::vector<kpoint::SymImage>>
        d_symImagesOfKPoint;

      // in the operating memory space, so the gather and scatter below
      // are one indexed copy each rather than a copy per dof
      std::map<kpoint::KPointId, utils::MemoryStorage<size_type, memorySpace>>
        d_mapCFELocalToSourceLocal;
      // and the owned classical dofs of each image basis, where the
      // transferred values land
      // in the operating memory space, so the gather and scatter below
      // are one indexed copy each rather than a copy per dof
      std::map<kpoint::KPointId, utils::MemoryStorage<size_type, memorySpace>>
        d_mapOwnedCFELocalToImageLocal;

      // false for a purely classical basis, in which case none of the state
      // below is built or read
      bool d_hasEnrichment;
      // enrichment ids count from zero, so this is what turns one into the
      // global dof id the basis knows it by
      global_size_type                              d_enrichmentDofIdOffset;
      std::pair<global_size_type, global_size_type> d_ownedEnrichmentIds;
      // the owned enrichment dofs of each image basis, as local indices
      // in the operating memory space, so the gather and scatter below
      // are one indexed copy each rather than a copy per dof
      std::map<kpoint::KPointId, utils::MemoryStorage<size_type, memorySpace>>
        d_mapOwnedEnrichmentToImageLocal;
      // per operation: the shells this rank rotates, the partitioner that
      // carries each result to the rank owning its destination, and the
      // Wigner matrices already widened to the coefficient type
      std::map<size_type, std::vector<EnrichmentShellRotation<memorySpace>>>
        d_enrichmentShellRotation;
      std::map<size_type,
               std::shared_ptr<const utils::mpi::MPIPatternP2P<memorySpace>>>
        d_enrichmentPattern;
      std::map<
        size_type,
        std::vector<utils::MemoryStorage<ValueTypeBasisCoeff, memorySpace>>>
        d_twigUInv;
      // Scratch, reused across calls: a rotation runs once per (k, image)
      // every SCF step, and allocating on a device is not cheap. Sized on
      // first use, since the number of components arrives with the field,
      // and grown but never shrunk thereafter.
      // A MultiVector's component count is structural, so a shorter final
      // band batch cannot share a wider buffer's memory. A second buffer
      // holds that width, the way DensityCalculator keeps d_psiBatchSmall
      // beside d_psiBatch. With the band count a multiple of the batch
      // size the second is never allocated.
      mutable linearAlgebra::MultiVector<ValueTypeBasisCoeff, memorySpace>
        d_cfeFieldAtSourceScratch, d_cfeFieldAtSourceScratchSmall;
      mutable utils::MemoryStorage<ValueTypeBasisCoeff, memorySpace>
        d_valuesAtTargetPointsScratch;
      mutable utils::MemoryStorage<ValueTypeBasisCoeff, memorySpace>
        d_enrichmentBufferScratch;
      mutable utils::MemoryStorage<ValueTypeBasisCoeff, memorySpace>
        d_shellInScratch;
      mutable utils::MemoryStorage<ValueTypeBasisCoeff, memorySpace>
                        d_shellOutScratch;
      mutable size_type d_scratchComponents;
      // The source field in the primitive representation, which is the one
      // the rotation reads. Converted once per source k-point and reused by
      // every image of it, so the caller is not asked to know about
      // representations at all.
      mutable linearAlgebra::MultiVector<ValueTypeBasisCoeff, memorySpace>
        d_primitiveSourceField, d_primitiveSourceFieldSmall;
      // the shorter batch's width, as d_batchSizeSmall is in
      // DensityCalculator; the width of the field being rotated says which
      // of the two holds it, so nothing else has to be remembered
      mutable size_type        d_scratchComponentsSmall;
      mutable kpoint::KPointId d_sourceKPointId;
      mutable bool             d_sourceFieldIsSet;
      // the largest any operation needs, so one buffer serves them all
      size_type d_maxEnrichmentLocal;
      size_type d_maxTargetPoints;
      size_type d_maxShellSize;

      // Built on first use, since the number of components is not known
      // until a field arrives, and keyed by operation. The first width seen
      // keeps the first map and a shorter final batch the second, so a
      // caller batching over components rebuilds nothing.
      mutable std::map<
        size_type,
        std::shared_ptr<
          utils::mpi::MPICommunicatorP2P<ValueTypeBasisCoeff, memorySpace>>>
                        d_enrichmentCommunicator, d_enrichmentCommunicatorSmall;
      mutable size_type d_enrichmentCommunicatorBlock,
        d_enrichmentCommunicatorBlockSmall;

    }; // end of class KPtSymmFieldRotatorFE
  }    // end of namespace basis
} // end of namespace dftefe
#include <basis/KPtSymmFieldRotatorFE.t.cpp>
#endif // dftefeKPtSymmFieldRotatorFE_h
