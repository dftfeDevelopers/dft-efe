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

#ifndef dftefeFieldTransferCFE_h
#define dftefeFieldTransferCFE_h

#include <basis/FieldTransfer.h>
#include <basis/CFEBasisDataStorageDealii.h>
#include <basis/FEBasisManager.h>
#include <basis/FEBasisOperations.h>
#include <basis/CellMappingBase.h>
#include <quadrature/QuadratureRuleContainer.h>
#include <utils/MPIPatternP2P.h>
#include <utils/DiscontiguousDataOperations.h>
#include <utils/MPICommunicatorP2P.h>
#include <memory>
#include <vector>

namespace dftefe
{
  namespace basis
  {
    /**
     * @brief Evaluates a classical FE field at arbitrary points, by building
     * a per-cell quadrature rule whose points are the targets and running the
     * ordinary stored-shape-value stack on it.
     */
    template <typename ValueTypeBasisCoeff,
              typename ValueTypeBasisData,
              utils::MemorySpace memorySpace,
              size_type          dim>
    class FieldTransferCFE : public FieldTransfer<ValueTypeBasisCoeff,
                                                  ValueTypeBasisData,
                                                  memorySpace>
    {
    public:
      using ValueType =
        linearAlgebra::blasLapack::scalar_type<ValueTypeBasisCoeff,
                                               ValueTypeBasisData>;

      /**
       * @brief Finds which cell each target point lies in and builds the
       * shape value tables there. All of the cost is here, not in
       * interpolateAtTargetPoints.
       *
       * @param[in] cfeBasisDofHandler  the field's DoF handler
       * @param[in] cellMapping         real to parametric map for its cells
       * @param[in] targetPoints        where the field is wanted; this rank
       * owns these, and may be asked for others' points in exchange
       * @param[in] linAlgOpContext     context for the stored basis data
       * @param[in] mpiComm             communicator the points are spread on
       * @param[in] maxCellBlockSize    cells per interpolate block
       * @param[in] paramCoordsTol      tolerance of the inside test
       */
      FieldTransferCFE(
        std::shared_ptr<const BasisDofHandler> cfeBasisDofHandler,
        const CellMappingBase &                cellMapping,
        const std::vector<utils::Point> &      targetPoints,
        std::shared_ptr<linearAlgebra::LinAlgOpContext<memorySpace>>
                                   linAlgOpContext,
        const utils::mpi::MPIComm &mpiComm,
        const size_type            maxCellBlockSize,
        const double               paramCoordsTol = 1e-7);

      ~FieldTransferCFE() = default;

      void
      interpolateAtTargetPoints(
        const linearAlgebra::MultiVector<ValueTypeBasisCoeff, memorySpace>
          &                                           nodalField,
        utils::MemoryStorage<ValueType, memorySpace> &valuesAtTargetPoints)
        const override;

      size_type
      nLocallyOwnedTargetPoints() const override;

      size_type
      nGhostTargetPoints() const override;

      /**
       * @brief The partitioner the nodalField argument must be built on,
       * which is the classical basis's own and not the geometry-based one
       * the target points are spread over.
       */
      std::shared_ptr<const utils::mpi::MPIPatternP2P<memorySpace>>
      getNodalFieldMPIPatternP2P() const;

    private:
      size_type d_numLocallyOwnedTargetPoints;
      size_type d_numGhostTargetPoints;
      size_type d_maxCellBlockSize;

      // where each cell's target points sit in this rank's own numbering,
      // below d_numLocallyOwnedTargetPoints if owned here and above if not
      std::vector<std::vector<size_type>> d_mapCellLocalToProcLocal;
      // The same map flattened in cell order and held in the operating
      // memory space, so placing the interpolated values is one indexed
      // copy. A cell with no target points still occupies one slot in the
      // cell wise data, and that slot is sent to the bin at the end of the
      // destination rather than to a point.
      utils::MemoryStorage<size_type, memorySpace> d_mapCellWiseToProcLocal;
      // total target points over all cells, i.e. the length of one
      // component of the cell ordered scratch
      size_type d_numCellWiseTargetPoints;

      std::shared_ptr<const quadrature::QuadratureRuleContainer>
        d_quadratureRuleContainer;
      std::shared_ptr<CFEBasisDataStorageDealii<ValueTypeBasisCoeff,
                                                ValueTypeBasisData,
                                                memorySpace,
                                                dim>>
        d_cfeBasisDataStorage;
      std::shared_ptr<FEBasisManager<ValueTypeBasisCoeff,
                                     ValueTypeBasisData,
                                     memorySpace,
                                     dim>>
        d_cfeBasisManager;
      std::shared_ptr<FEBasisOperations<ValueTypeBasisCoeff,
                                        ValueTypeBasisData,
                                        memorySpace,
                                        dim>>
        d_cfeBasisOperations;

      std::shared_ptr<linearAlgebra::LinAlgOpContext<memorySpace>>
        d_linAlgOpContext;
      std::shared_ptr<const utils::mpi::MPIPatternP2P<memorySpace>>
        d_mpiPatternP2P;
      // A communicator's buffers are sized by the number of components, so
      // the first width seen keeps the first of these and a shorter final
      // batch the second. The second is built only if such a batch arrives,
      // so neither is rebuilt once established.
      mutable std::shared_ptr<
        utils::mpi::MPICommunicatorP2P<ValueType, memorySpace>>
                        d_mpiCommunicatorP2P, d_mpiCommunicatorP2PSmall;
      mutable size_type d_communicatorBlock, d_communicatorBlockSmall;
      mutable utils::MemoryStorage<ValueType, memorySpace> d_cellWiseScratch;

    }; // end of class FieldTransferCFE
  }    // end of namespace basis
} // end of namespace dftefe
#include <basis/FieldTransferCFE.t.cpp>
#endif // dftefeFieldTransferCFE_h
