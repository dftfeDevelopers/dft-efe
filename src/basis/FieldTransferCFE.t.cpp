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

#include <basis/FEBasisDofHandler.h>
// kept out of the header: it reaches boost::geometry, which clashes
// with the copy dealii bundles when both land in one unit
#include <basis/MapPointsToCells.h>
#include <quadrature/QuadratureRule.h>
#include <algorithm>
#include <quadrature/QuadratureAttributes.h>
#include <utils/Exceptions.h>
#include <utils/MemoryTransfer.h>

namespace dftefe
{
  namespace basis
  {
    template <typename ValueTypeBasisCoeff,
              typename ValueTypeBasisData,
              utils::MemorySpace memorySpace,
              size_type          dim>
    FieldTransferCFE<ValueTypeBasisCoeff,
                     ValueTypeBasisData,
                     memorySpace,
                     dim>::
      FieldTransferCFE(
        std::shared_ptr<const BasisDofHandler> cfeBasisDofHandler,
        const CellMappingBase &                cellMapping,
        const std::vector<utils::Point> &      targetPoints,
        std::shared_ptr<linearAlgebra::LinAlgOpContext<memorySpace>>
                                   linAlgOpContext,
        const utils::mpi::MPIComm &mpiComm,
        const size_type            maxCellBlockSize,
        const double               paramCoordsTol)
      : d_numLocallyOwnedTargetPoints(targetPoints.size())
      , d_numGhostTargetPoints(0)
      , d_maxCellBlockSize(maxCellBlockSize)
      , d_mapCellLocalToProcLocal(0)
      , d_numCellWiseTargetPoints(0)
      , d_quadratureRuleContainer(nullptr)
      , d_cfeBasisDataStorage(nullptr)
      , d_cfeBasisManager(nullptr)
      , d_cfeBasisOperations(nullptr)
      , d_linAlgOpContext(linAlgOpContext)
      , d_mpiPatternP2P(nullptr)
      , d_mpiCommunicatorP2P(nullptr)
      , d_mpiCommunicatorP2PSmall(nullptr)
      , d_communicatorBlock(0)
      , d_communicatorBlockSmall(0)
      , d_cellWiseScratch(0)
    {
      std::shared_ptr<
        const FEBasisDofHandler<ValueTypeBasisCoeff, memorySpace, dim>>
        feBasisDofHandler = std::dynamic_pointer_cast<
          const FEBasisDofHandler<ValueTypeBasisCoeff, memorySpace, dim>>(
          cfeBasisDofHandler);
      utils::throwException(
        feBasisDofHandler != nullptr,
        "FieldTransferCFE could not cast its DoF handler to an "
        "FEBasisDofHandler.");

      // the cells are taken from the triangulation rather than from the DoF
      // handler, because the inside test routes through the cell mapping,
      // which accepts a TriangulationCellDealii and not an FECellDealii
      std::shared_ptr<const TriangulationBase> triangulation =
        feBasisDofHandler->getTriangulation();
      const size_type numLocallyOwnedCells =
        triangulation->nLocallyOwnedCells();
      std::vector<std::shared_ptr<const TriangulationCellBase>> srcCells(
        numLocallyOwnedCells);
      size_type iCell = 0;
      for (auto cellIter = triangulation->beginLocal();
           cellIter != triangulation->endLocal();
           cellIter++)
        {
          srcCells[iCell] = *cellIter;
          iCell++;
        }

      // (i) which cell holds which target point, and who owns each point
      std::vector<std::vector<utils::Point>>        realCoordsInCell(0);
      std::pair<global_size_type, global_size_type> locallyOwnedRange;
      std::vector<global_size_type>                 ghostGlobalIds(0);
      MapPointsToCells<8> mapPointsToCells(0, mpiComm);
      mapPointsToCells.init(srcCells,
                            cellMapping,
                            targetPoints,
                            realCoordsInCell,
                            d_mapCellLocalToProcLocal,
                            locallyOwnedRange,
                            ghostGlobalIds,
                            paramCoordsTol);
      d_numGhostTargetPoints = ghostGlobalIds.size();

      // (ii) a rule per cell whose points are that cell's targets, in
      // parametric coordinates. Weights are never used, only the points.
      std::vector<std::shared_ptr<const quadrature::QuadratureRule>>
        quadratureRuleVec(numLocallyOwnedCells);
      for (size_type jCell = 0; jCell < numLocallyOwnedCells; jCell++)
        {
          const size_type numPointsInCell = realCoordsInCell[jCell].size();

          // Most cells hold none of the target points, and a quadrature
          // rule cannot be built with no points at all, so such a cell is
          // given one at its centre. Nothing reads the value there; it only
          // keeps the per cell rules and the scatter below in step, which
          // is why every count here is at least one.
          const size_type numRulePointsInCell =
            std::max(numPointsInCell, (size_type)1);
          d_numCellWiseTargetPoints += numRulePointsInCell;

          std::vector<utils::Point> parametricPoints(numRulePointsInCell,
                                                     utils::Point(dim, 0.5));
          std::vector<bool>         arePointsInside(numPointsInCell, false);
          if (numPointsInCell > 0)
            cellMapping.getParametricPoints(realCoordsInCell[jCell],
                                            *srcCells[jCell],
                                            parametricPoints,
                                            arePointsInside);
          const std::vector<double> dummyWeights(numRulePointsInCell, 1.0);
          quadratureRuleVec[jCell] =
            std::make_shared<const quadrature::QuadratureRule>(dim,
                                                               parametricPoints,
                                                               dummyWeights);
        }

      // Flattened in cell order to match the cell wise data, with the
      // placeholder slot of a point free cell aimed at the bin that sits
      // one past the target points.
      {
        std::vector<size_type> flat(d_numCellWiseTargetPoints,
                                    d_numLocallyOwnedTargetPoints +
                                      d_numGhostTargetPoints);
        size_type              cumulative = 0;
        for (size_type jCell = 0; jCell < numLocallyOwnedCells; jCell++)
          {
            const std::vector<size_type> &ids =
              d_mapCellLocalToProcLocal[jCell];
            for (size_type iPoint = 0; iPoint < ids.size(); iPoint++)
              flat[cumulative + iPoint] = ids[iPoint];
            cumulative += std::max(ids.size(), (std::size_t)1);
          }
        d_mapCellWiseToProcLocal.resize(flat.size());
        d_mapCellWiseToProcLocal.template copyFrom<utils::MemorySpace::HOST>(
          flat.data());
      }

      // (iii) the ordinary stored stack on those rules. ADAPTIVE would
      // claim the container derived them itself; one rule per cell handed
      // in is GAUSS_VARIABLE.
      const quadrature::QuadratureRuleAttributes quadratureRuleAttributes(
        quadrature::QuadratureFamily::GAUSS_VARIABLE, false);
      d_quadratureRuleContainer =
        std::make_shared<const quadrature::QuadratureRuleContainer>(
          quadratureRuleAttributes,
          quadratureRuleVec,
          triangulation,
          cellMapping);

      BasisStorageAttributesBoolMap basisStorageAttributesBoolMap;
      basisStorageAttributesBoolMap[BasisStorageAttributes::StoreValues] = true;
      basisStorageAttributesBoolMap[BasisStorageAttributes::StoreGradient] =
        false;
      basisStorageAttributesBoolMap[BasisStorageAttributes::StoreHessian] =
        false;
      basisStorageAttributesBoolMap[BasisStorageAttributes::StoreOverlap] =
        false;
      basisStorageAttributesBoolMap[BasisStorageAttributes::StoreGradNiGradNj] =
        false;
      basisStorageAttributesBoolMap[BasisStorageAttributes::StoreJxW] = false;

      d_cfeBasisDataStorage =
        std::make_shared<CFEBasisDataStorageDealii<ValueTypeBasisCoeff,
                                                   ValueTypeBasisData,
                                                   memorySpace,
                                                   dim>>(
          cfeBasisDofHandler,
          quadratureRuleAttributes,
          basisStorageAttributesBoolMap,
          *linAlgOpContext);
      d_cfeBasisDataStorage->evaluateBasisData(quadratureRuleAttributes,
                                               d_quadratureRuleContainer,
                                               basisStorageAttributesBoolMap);

      d_cfeBasisManager =
        std::make_shared<FEBasisManager<ValueTypeBasisCoeff,
                                        ValueTypeBasisData,
                                        memorySpace,
                                        dim>>(cfeBasisDofHandler);
      d_cfeBasisOperations =
        std::make_shared<FEBasisOperations<ValueTypeBasisCoeff,
                                           ValueTypeBasisData,
                                           memorySpace,
                                           dim>>(d_cfeBasisDataStorage,
                                                 maxCellBlockSize);

      // (iv) one contributor per owned target point, so the exchange is an
      // insert rather than an add
      d_mpiPatternP2P =
        std::make_shared<const utils::mpi::MPIPatternP2P<memorySpace>>(
          locallyOwnedRange, ghostGlobalIds, mpiComm);
    }

    template <typename ValueTypeBasisCoeff,
              typename ValueTypeBasisData,
              utils::MemorySpace memorySpace,
              size_type          dim>
    void
    FieldTransferCFE<ValueTypeBasisCoeff,
                     ValueTypeBasisData,
                     memorySpace,
                     dim>::
      interpolateAtTargetPoints(
        const linearAlgebra::MultiVector<ValueTypeBasisCoeff, memorySpace>
          &                                           nodalField,
        utils::MemoryStorage<ValueType, memorySpace> &valuesAtTargetPoints)
        const
    {
      const size_type numComponents = nodalField.getNumberComponents();
      const size_type numTargetPoints =
        d_numLocallyOwnedTargetPoints + d_numGhostTargetPoints;

      // compatibility rather than the same object, so one buffer can serve
      // several transfers built on one classical basis; identity would
      // reject a field laid out identically by a sibling's manager
      utils::throwException(
        nodalField.getMPIPatternP2P()->isCompatible(
          *d_cfeBasisManager->getMPIPatternP2P()),
        "FieldTransferCFE::interpolateAtTargetPoints was given a field whose "
        "dof layout differs from the basis this object was built with.");

      // grown, never shrunk, so a caller reusing one buffer across
      // transfers of differing target counts is not made to reallocate
      // one slot past the points, for the placeholders to land in
      if (valuesAtTargetPoints.size() < (numTargetPoints + 1) * numComponents)
        valuesAtTargetPoints.resize((numTargetPoints + 1) * numComponents,
                                    (ValueType)0);
      if (d_cellWiseScratch.size() < d_numCellWiseTargetPoints * numComponents)
        d_cellWiseScratch.resize(d_numCellWiseTargetPoints * numComponents,
                                 (ValueType)0);

      // interpolate writes cell by cell, with the component fastest inside a
      // cell, so the values then have to be placed at their points
      const size_type numCells = d_mapCellLocalToProcLocal.size();
      d_cfeBasisOperations->interpolate(nodalField,
                                        *d_cfeBasisManager,
                                        std::make_pair(0, numCells),
                                        d_cellWiseScratch.data());

      utils::DiscontiguousDataOperations<ValueType, memorySpace>::
        copyToDiscontiguousMemory(d_cellWiseScratch.data(),
                                  valuesAtTargetPoints.data(),
                                  d_mapCellWiseToProcLocal.data(),
                                  d_numCellWiseTargetPoints,
                                  numComponents,
                                  d_linAlgOpContext->getBlasStream());

      // a point found here but owned elsewhere travels to its owner
      if (d_mpiCommunicatorP2P == nullptr)
        {
          d_mpiCommunicatorP2P = std::make_shared<
            utils::mpi::MPICommunicatorP2P<ValueType, memorySpace>>(
            d_mpiPatternP2P, numComponents, [this]() {
              return d_linAlgOpContext->getBlasStream();
            });
          d_communicatorBlock = numComponents;
        }
      else if (numComponents != d_communicatorBlock &&
               numComponents != d_communicatorBlockSmall)
        {
          d_mpiCommunicatorP2PSmall = std::make_shared<
            utils::mpi::MPICommunicatorP2P<ValueType, memorySpace>>(
            d_mpiPatternP2P, numComponents, [this]() {
              return d_linAlgOpContext->getBlasStream();
            });
          d_communicatorBlockSmall = numComponents;
        }
      ((numComponents == d_communicatorBlock) ? d_mpiCommunicatorP2P :
                                                d_mpiCommunicatorP2PSmall)
        ->accumulateInsertLocallyOwned(valuesAtTargetPoints);
    }

    template <typename ValueTypeBasisCoeff,
              typename ValueTypeBasisData,
              utils::MemorySpace memorySpace,
              size_type          dim>
    size_type
    FieldTransferCFE<ValueTypeBasisCoeff,
                     ValueTypeBasisData,
                     memorySpace,
                     dim>::nLocallyOwnedTargetPoints() const
    {
      return d_numLocallyOwnedTargetPoints;
    }

    template <typename ValueTypeBasisCoeff,
              typename ValueTypeBasisData,
              utils::MemorySpace memorySpace,
              size_type          dim>
    size_type
    FieldTransferCFE<ValueTypeBasisCoeff,
                     ValueTypeBasisData,
                     memorySpace,
                     dim>::nGhostTargetPoints() const
    {
      return d_numGhostTargetPoints;
    }


    template <typename ValueTypeBasisCoeff,
              typename ValueTypeBasisData,
              utils::MemorySpace memorySpace,
              size_type          dim>
    std::shared_ptr<const utils::mpi::MPIPatternP2P<memorySpace>>
    FieldTransferCFE<ValueTypeBasisCoeff,
                     ValueTypeBasisData,
                     memorySpace,
                     dim>::getNodalFieldMPIPatternP2P() const
    {
      return d_cfeBasisManager->getMPIPatternP2P();
    }

  } // end of namespace basis
} // end of namespace dftefe
