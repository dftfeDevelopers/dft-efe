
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

#include <utils/Exceptions.h>
#include <utils/MathFunctions.h>
#include "DealiiConversions.h"
#include <basis/TriangulationCellDealii.h>
#include <deal.II/base/quadrature.h>
#include <deal.II/base/quadrature_lib.h>
#include <deal.II/fe/fe_values.h>
#include <linearAlgebra/Defaults.h>
#include <quadrature/QuadratureAttributes.h>
#include <basis/ParentToChildCellsManagerDealii.h>
#include <basis/CFEBDSOnTheFlyComputeDealii.h>
namespace dftefe
{
  namespace basis
  {
    namespace EFEBDSOnTheFlyComputeDealiiInternal
    {
      template <typename ValueTypeBasisData,
                utils::MemorySpace memorySpace,
                size_type          dim>
      void
      computeJacobianInvTimesGradPara(
        std::pair<size_type, size_type> cellRange,
        const size_type                 classicalDofsInCell,
        const std::vector<size_type> &  dofsInCell,
        const std::vector<size_type> &  nQuadPointsInCell,
        // const std::shared_ptr<
        //   typename BasisDataStorage<ValueTypeBasisData,
        //   memorySpace>::Storage>
        //   &
        const ValueTypeBasisData *    basisJacobianInvQuadStorage,
        const std::vector<size_type> &cellStartIdsBasisJacobianInvQuadStorage,
        // typename BasisDataStorage<ValueTypeBasisData, memorySpace>::Storage
        //   &
        const ValueTypeBasisData *                   tmpGradientBlock,
        linearAlgebra::LinAlgOpContext<memorySpace> &linAlgOpContext,
        // typename BasisDataStorage<ValueTypeBasisData, memorySpace>::Storage
        //   &
        ValueTypeBasisData *basisGradientData)
      {
        size_type numMats = 0;
        for (size_type iCell = cellRange.first; iCell < cellRange.second;
             ++iCell)
          {
            for (size_type iQuad = 0; iQuad < nQuadPointsInCell[iCell]; ++iQuad)
              {
                numMats += 1;
              }
          }

        std::vector<char>      transA(numMats, 'N');
        std::vector<char>      transB(numMats, 'N');
        std::vector<size_type> mSizes(numMats, 0);
        std::vector<size_type> nSizes(numMats, 0);
        std::vector<size_type> kSizes(numMats, 0);
        std::vector<size_type> ldaSizes(numMats, 0);
        std::vector<size_type> ldbSizes(numMats, 0);
        std::vector<size_type> ldcSizes(numMats, 0);
        std::vector<size_type> strideA(numMats, 0);
        std::vector<size_type> strideB(numMats, 0);
        std::vector<size_type> strideC(numMats, 0);

        for (size_type iCell = cellRange.first; iCell < cellRange.second;
             ++iCell)
          {
            for (size_type iQuad = 0; iQuad < nQuadPointsInCell[iCell]; ++iQuad)
              {
                size_type index =
                  (iCell - cellRange.first) * nQuadPointsInCell[iCell] + iQuad;
                mSizes[index]   = classicalDofsInCell;
                nSizes[index]   = dim;
                kSizes[index]   = dim;
                ldaSizes[index] = mSizes[index];
                ldbSizes[index] = kSizes[index];
                ldcSizes[index] = dofsInCell[iCell];
                strideA[index]  = mSizes[index] * kSizes[index];
                strideB[index]  = kSizes[index] * nSizes[index];
                strideC[index]  = dofsInCell[iCell] * nSizes[index];
              }
          }

        ValueTypeBasisData alpha = 1.0;
        ValueTypeBasisData beta  = 0.0;

        const ValueTypeBasisData *B =
          basisJacobianInvQuadStorage /*->data()*/ +
          cellStartIdsBasisJacobianInvQuadStorage[cellRange.first];
        linearAlgebra::blasLapack::gemmStridedVarBatched<ValueTypeBasisData,
                                                         ValueTypeBasisData,
                                                         memorySpace>(
          numMats,
          transA.data(),
          transB.data(),
          strideA.data(),
          strideB.data(),
          strideC.data(),
          mSizes.data(),
          nSizes.data(),
          kSizes.data(),
          alpha,
          tmpGradientBlock /*.data()*/,
          ldaSizes.data(),
          B,
          ldbSizes.data(),
          beta,
          basisGradientData /*.data()*/,
          ldcSizes.data(),
          linAlgOpContext);
      }

      template <typename ValueTypeBasisCoeff,
                typename ValueTypeBasisData,
                utils::MemorySpace memorySpace,
                size_type          dim>
      void
      getClassicalComponentBasisValuesInCellAtQuadOEFE(
        const size_type                                      cellIndex,
        const size_type                                      nQuadPointInCell,
        std::vector<ValueTypeBasisData>                      coeffsInCell,
        std::shared_ptr<const EFEBasisDofHandlerDealii<ValueTypeBasisCoeff,
                                                       ValueTypeBasisData,
                                                       memorySpace,
                                                       dim>> efeBDH,
        dftefe::utils::MemoryStorage<ValueTypeBasisData,
                                     utils::MemorySpace::HOST> &basisValInCell,
        dftefe::utils::MemoryStorage<ValueTypeBasisData,
                                     utils::MemorySpace::HOST>
          &classicalComponentInQuadValues)
      {
        size_type classicalDofsPerCell =
          utils::mathFunctions::sizeTypePow((efeBDH->getFEOrder(cellIndex) + 1),
                                            dim);
        size_type numEnrichmentIdsInCell =
          efeBDH->nCellDofs(cellIndex) - classicalDofsPerCell;

        ValueTypeBasisData *B = basisValInCell.data();
        // Do a gemm (\Sigma c_i N_i^classical)
        // and get the quad values in std::vector

        linearAlgebra::blasLapack::gemm<ValueTypeBasisData,
                                        ValueTypeBasisData,
                                        utils::MemorySpace::HOST>(
          'N',
          'N',
          numEnrichmentIdsInCell,
          nQuadPointInCell,
          classicalDofsPerCell,
          (ValueTypeBasisData)1.0,
          coeffsInCell.data(),
          numEnrichmentIdsInCell,
          B,
          classicalDofsPerCell,
          (ValueTypeBasisData)0.0,
          classicalComponentInQuadValues.data(),
          numEnrichmentIdsInCell,
          *linearAlgebra::LinAlgOpContextDefaults::LINALG_OP_CONTXT_HOST);
      }

      template <typename ValueTypeBasisCoeff,
                typename ValueTypeBasisData,
                utils::MemorySpace memorySpace,
                size_type          dim>
      void
      getClassicalComponentBasisGradInCellAtQuadOEFE(
        const size_type                                      cellIndex,
        const size_type                                      nQuadPointInCell,
        std::vector<ValueTypeBasisData> &                    coeffsInCell,
        std::shared_ptr<const EFEBasisDofHandlerDealii<ValueTypeBasisCoeff,
                                                       ValueTypeBasisData,
                                                       memorySpace,
                                                       dim>> efeBDH,
        dftefe::utils::MemoryStorage<ValueTypeBasisData,
                                     utils::MemorySpace::HOST> &basisGradInCell,
        dftefe::utils::MemoryStorage<ValueTypeBasisData,
                                     utils::MemorySpace::HOST>
          &classicalComponentInQuadGradients)
      {
        size_type classicalDofsPerCell =
          utils::mathFunctions::sizeTypePow((efeBDH->getFEOrder(cellIndex) + 1),
                                            dim);
        size_type numEnrichmentIdsInCell =
          efeBDH->nCellDofs(cellIndex) - classicalDofsPerCell;

        // Do a gemm (\Sigma c_i N_i^classical)
        // and get the quad values in std::vector

        ValueTypeBasisData *B = basisGradInCell.data();

        linearAlgebra::blasLapack::gemm<ValueTypeBasisData,
                                        ValueTypeBasisData,
                                        utils::MemorySpace::HOST>(
          'N',
          'N',
          numEnrichmentIdsInCell,
          nQuadPointInCell * dim,
          classicalDofsPerCell,
          (ValueTypeBasisData)1.0,
          coeffsInCell.data(),
          numEnrichmentIdsInCell,
          B,
          classicalDofsPerCell,
          (ValueTypeBasisData)0.0,
          classicalComponentInQuadGradients
            .data(), // saved as cell->quad->dim->enrichid
          numEnrichmentIdsInCell,
          *linearAlgebra::LinAlgOpContextDefaults::LINALG_OP_CONTXT_HOST);
      }

      //
      // stores the classical FE basis data for a h-refined FE mesh
      // (i.e., uniform p in all elements) and for a uniform quadrature
      // Gauss or Gauss-Legendre-Lobatto (GLL) quadrature
      // rule across all the cells in the mesh.
      //
      template <typename ValueTypeBasisCoeff,
                typename ValueTypeBasisData,
                utils::MemorySpace memorySpace,
                size_type          dim>
      void
      storeValuesHRefinedSameQuadEveryCell(
        std::shared_ptr<const EFEBasisDofHandlerDealii<ValueTypeBasisCoeff,
                                                       ValueTypeBasisData,
                                                       memorySpace,
                                                       dim>> efeBDH,
        std::shared_ptr<
          typename BasisDataStorage<ValueTypeBasisData, memorySpace>::Storage>
          &basisParaCellClassQuadStorage,
        std::shared_ptr<
          typename BasisDataStorage<ValueTypeBasisData, memorySpace>::Storage>
          &basisEnrichQuadStorage,
        std::shared_ptr<
          typename BasisDataStorage<ValueTypeBasisData, memorySpace>::Storage>
          &basisGradientParaCellClassQuadStorage,
        std::shared_ptr<
          typename BasisDataStorage<ValueTypeBasisData, memorySpace>::Storage>
          &basisGradientEnrichQuadStorage,
        std::shared_ptr<
          typename BasisDataStorage<ValueTypeBasisData, memorySpace>::Storage>
          &basisJacobianInvQuadStorage,
        std::shared_ptr<
          typename BasisDataStorage<ValueTypeBasisData, memorySpace>::Storage>
          &                                         basisHessianQuadStorage,
        const quadrature::QuadratureRuleAttributes &quadratureRuleAttributes,
        std::shared_ptr<const quadrature::QuadratureRuleContainer>
                                quadratureRuleContainer,
        std::vector<size_type> &nQuadPointsInCell,
        std::vector<size_type> &cellStartIdsBasisJacobianInvQuadStorage,
        std::vector<size_type> &cellStartIdsBasisHessianQuadStorage,
        const BasisStorageAttributesBoolMap basisStorageAttributesBoolMap,
        linearAlgebra::LinAlgOpContext<memorySpace> &linAlgOpContext)
      {
        // for processors where there are no cells
        bool numCellsZero = efeBDH->nLocallyOwnedCells() == 0 ? true : false;
        const quadrature::QuadratureFamily quadratureFamily =
          quadratureRuleAttributes.getQuadratureFamily();
        const size_type num1DQuadPoints =
          quadratureRuleAttributes.getNum1DPoints();
        dealii::Quadrature<dim> dealiiQuadratureRule;
        if (quadratureFamily == quadrature::QuadratureFamily::GAUSS)
          {
            dealiiQuadratureRule = dealii::QGauss<dim>(num1DQuadPoints);
          }
        else if (quadratureFamily == quadrature::QuadratureFamily::GLL)
          {
            dealiiQuadratureRule = dealii::QGaussLobatto<dim>(num1DQuadPoints);
          }
        else if (quadratureFamily ==
                 quadrature::QuadratureFamily::GAUSS_SUBDIVIDED)
          {
            if (!numCellsZero)
              {
                // get the parametric points and jxw in each cell according to
                // the attribute.
                size_type                        cellIndex = 0;
                const std::vector<utils::Point> &cellParametricQuadPoints =
                  quadratureRuleContainer->getCellParametricPoints(cellIndex);
                std::vector<dealii::Point<dim, double>>
                  dealiiParametricQuadPoints(0);

                // get the quad weights in each cell
                const std::vector<double> &quadWeights =
                  quadratureRuleContainer->getCellQuadratureWeights(cellIndex);
                convertToDealiiPoint<dim>(cellParametricQuadPoints,
                                          dealiiParametricQuadPoints);

                // Ask dealii to create quad rule in each cell
                dealiiQuadratureRule =
                  dealii::Quadrature<dim>(dealiiParametricQuadPoints,
                                          quadWeights);
              }
          }

        else
          {
            utils::throwException(
              false,
              "In the case of a h-refined finite "
              "element mesh with a uniform quadrature rule, support is provided "
              "only for Gauss and Gauss-Legendre-Lobatto quadrature rule.");
          }

        bool isQuadCartesianTensorStructured =
          quadratureRuleAttributes.isCartesianTensorStructured();
        utils::throwException(
          isQuadCartesianTensorStructured,
          "In the case of a h-refined finite element mesh with a uniform quadrature "
          "rule, storing the classical finite element basis data is only supported "
          " for a Cartesian tensor structured quadrature grid.");

        dealii::UpdateFlags dealiiUpdateFlags;
        if (basisStorageAttributesBoolMap
              .find(BasisStorageAttributes::StoreValues)
              ->second ||
            basisStorageAttributesBoolMap
              .find(BasisStorageAttributes::StoreOverlap)
              ->second)
          dealiiUpdateFlags |= dealii::update_values;
        if (basisStorageAttributesBoolMap
              .find(BasisStorageAttributes::StoreJxW)
              ->second)
          dealiiUpdateFlags |= dealii::update_JxW_values;
        if (basisStorageAttributesBoolMap
              .find(BasisStorageAttributes::StoreGradient)
              ->second)
          {
            dealiiUpdateFlags |= dealii::update_inverse_jacobians;
            // if (efeBDH->isOrthogonalized())
            //   {
            //     dealiiUpdateFlags |= dealii::update_gradients;
            //   }
          }
        if (basisStorageAttributesBoolMap
              .find(BasisStorageAttributes::StoreHessian)
              ->second)
          dealiiUpdateFlags |= dealii::update_hessians;

        size_type classicalDofsPerCell =
          utils::mathFunctions::sizeTypePow((efeBDH->getFEOrder(0) + 1), dim);

        // NOTE: cellId 0 passed as we assume h-refine finite element mesh in
        // this function
        const size_type cellId = 0;
        // get real cell feValues
        dealii::FEValues<dim> dealiiFEValues(efeBDH->getReferenceFE(cellId),
                                             dealiiQuadratureRule,
                                             dealiiUpdateFlags); // takes time

        dealii::UpdateFlags dealiiUpdateFlagsPara;
        if (basisStorageAttributesBoolMap
              .find(BasisStorageAttributes::StoreGradient)
              ->second)
          dealiiUpdateFlagsPara = dealii::update_gradients;
        // This is for getting the gradient in parametric cell
        std::shared_ptr<dealii::FEValues<dim>> dealiiFEValuesPara = nullptr;

        if (basisStorageAttributesBoolMap
              .find(BasisStorageAttributes::StoreGradient)
              ->second)
          {
            dealiiFEValuesPara = std::make_shared<dealii::FEValues<dim>>(
              efeBDH->getReferenceFE(cellId),
              dealiiQuadratureRule,
              dealiiUpdateFlagsPara); // takes time
            dealii::Triangulation<dim> referenceCell;
            dealii::GridGenerator::hyper_cube(referenceCell, 0., 1.);
            dealiiFEValuesPara->reinit(referenceCell.begin()); // takes time
          }

        const size_type numLocallyOwnedCells = efeBDH->nLocallyOwnedCells();
        // NOTE: cellId 0 passed as we assume only H refined in this function
        size_type       dofsPerCell = efeBDH->nCellDofs(cellId);
        const size_type nQuadPointInCell =
          numCellsZero ? 0 :
                         quadratureRuleContainer->nCellQuadraturePoints(cellId);

        const size_type nDimSqxNumQuad = dim * dim * nQuadPointInCell;

        nQuadPointsInCell.assign(numLocallyOwnedCells, nQuadPointInCell);
        const std::vector<size_type> classDofsInCell(numLocallyOwnedCells,
                                                     classicalDofsPerCell);
        utils::MemoryStorage<ValueTypeBasisData, utils::MemorySpace::HOST>
          basisParaCellClassQuadStorageTmp(0),
          basisJacobianInvQuadStorageTmp(0),
          basisGradientParaCellClassQuadStorageTmp(0), tmpGradientInCell(0);
        utils::MemoryStorage<ValueTypeBasisData, utils::MemorySpace::HOST>
          basisHessianQuadStorageTmp(0);

        utils::MemoryStorage<ValueTypeBasisData, utils::MemorySpace::HOST>
          basisEnrichQuadStorageTmp(0), basisGradientEnrichQuadStorageTmp(0);

        size_type cellIndex                = 0;
        size_type basisValuesSize          = 0;
        size_type enrichQuadValStorageSize = 0;

        auto locallyOwnedCellIter = efeBDH->beginLocallyOwnedCells();

        for (; locallyOwnedCellIter != efeBDH->endLocallyOwnedCells();
             ++locallyOwnedCellIter)
          {
            dofsPerCell = efeBDH->nCellDofs(cellIndex);
            basisValuesSize += nQuadPointInCell * dofsPerCell;
            enrichQuadValStorageSize +=
              (dofsPerCell - classicalDofsPerCell) * nQuadPointInCell;
            cellIndex++;
          }

        if (basisStorageAttributesBoolMap
              .find(BasisStorageAttributes::StoreValues)
              ->second)
          {
            basisParaCellClassQuadStorage =
              std::make_shared<typename BasisDataStorage<ValueTypeBasisData,
                                                         memorySpace>::Storage>(
                classicalDofsPerCell * nQuadPointInCell);
            basisParaCellClassQuadStorageTmp.resize(classicalDofsPerCell *
                                                      nQuadPointInCell,
                                                    ValueTypeBasisData(0));
            basisEnrichQuadStorage =
              std::make_shared<typename BasisDataStorage<ValueTypeBasisData,
                                                         memorySpace>::Storage>(
                enrichQuadValStorageSize);
            basisEnrichQuadStorageTmp.resize(enrichQuadValStorageSize,
                                             ValueTypeBasisData(0));
          }

        if (basisStorageAttributesBoolMap
              .find(BasisStorageAttributes::StoreGradient)
              ->second)
          {
            basisJacobianInvQuadStorage =
              std::make_shared<typename BasisDataStorage<ValueTypeBasisData,
                                                         memorySpace>::Storage>(
                numLocallyOwnedCells * nDimSqxNumQuad);
            basisJacobianInvQuadStorageTmp.resize(numLocallyOwnedCells *
                                                  nDimSqxNumQuad);
            basisGradientParaCellClassQuadStorage =
              std::make_shared<typename BasisDataStorage<ValueTypeBasisData,
                                                         memorySpace>::Storage>(
                classicalDofsPerCell * nQuadPointInCell * dim);
            basisGradientParaCellClassQuadStorageTmp.resize(
              classicalDofsPerCell * nQuadPointInCell * dim);
            if (efeBDH->isOrthogonalized())
              {
                tmpGradientInCell.resize(classicalDofsPerCell *
                                         nQuadPointInCell * dim);
              }
            cellStartIdsBasisJacobianInvQuadStorage.resize(numLocallyOwnedCells,
                                                           0);
            basisGradientEnrichQuadStorage =
              std::make_shared<typename BasisDataStorage<ValueTypeBasisData,
                                                         memorySpace>::Storage>(
                enrichQuadValStorageSize * dim);
            basisGradientEnrichQuadStorageTmp.resize(enrichQuadValStorageSize *
                                                       dim,
                                                     ValueTypeBasisData(0));
          }
        if (basisStorageAttributesBoolMap
              .find(BasisStorageAttributes::StoreHessian)
              ->second)
          {
            std::cout
              << "Store Hessian is not memory optimized in CFEOnTheFlyComputeDealii.h. Contact developers for making it optimal.";
            basisHessianQuadStorage =
              std::make_shared<typename BasisDataStorage<ValueTypeBasisData,
                                                         memorySpace>::Storage>(
                basisValuesSize * dim * dim);
            basisHessianQuadStorageTmp.resize(basisValuesSize * dim * dim,
                                              ValueTypeBasisData(0));
            cellStartIdsBasisHessianQuadStorage.resize(numLocallyOwnedCells, 0);
          }

        locallyOwnedCellIter = efeBDH->beginLocallyOwnedCells();
        // Do dynamic cast if there is a dof in the processor
        std::shared_ptr<FECellDealii<dim>> feCellDealii = nullptr;
        if (numLocallyOwnedCells != 0)
          {
            feCellDealii = std::dynamic_pointer_cast<FECellDealii<dim>>(
              *locallyOwnedCellIter);
            utils::throwException(
              feCellDealii != nullptr,
              "Dynamic casting of FECellBase to FECellDealii not successful");
          }

        cellIndex                            = 0;
        size_type cumulativeQuadPointsxnDofs = 0;

        // classical storage for quad and gradients , class + enriched for
        // hessian
        for (; locallyOwnedCellIter != efeBDH->endLocallyOwnedCells();
             ++locallyOwnedCellIter)
          {
            dofsPerCell = efeBDH->nCellDofs(cellIndex);
            // Get classical dof numbers

            feCellDealii = std::dynamic_pointer_cast<FECellDealii<dim>>(
              *locallyOwnedCellIter);
            dealiiFEValues.reinit(feCellDealii->getDealiiFECellIter());

            std::vector<utils::Point> quadRealPointsVec =
              quadratureRuleContainer->getCellRealPoints(cellIndex);

            //
            // NOTE: For a h-refined (i.e., uniform FE order) mesh with the same
            // quadraure rule in all elements, the classical FE basis values
            // remain the same across as in the reference cell (unit
            // n-dimensional cell). Thus, to optimize on memory we only store
            // the classical FE basis values on the first cell
            //
            if (basisStorageAttributesBoolMap
                  .find(BasisStorageAttributes::StoreValues)
                  ->second)
              {
                if (locallyOwnedCellIter == efeBDH->beginLocallyOwnedCells())
                  {
                    for (size_type iNode = 0; iNode < classicalDofsPerCell;
                         iNode++)
                      {
                        for (size_type qPoint = 0; qPoint < nQuadPointInCell;
                             qPoint++)
                          {
                            auto it = basisParaCellClassQuadStorageTmp.begin() +
                                      qPoint * classicalDofsPerCell + iNode;
                            *it = dealiiFEValues.shape_value(iNode, qPoint);
                          }
                      }
                  }
              }

            if (basisStorageAttributesBoolMap
                  .find(BasisStorageAttributes::StoreGradient)
                  ->second)
              {
                cellStartIdsBasisJacobianInvQuadStorage[cellIndex] =
                  cellIndex * nDimSqxNumQuad;
                if (locallyOwnedCellIter == efeBDH->beginLocallyOwnedCells())
                  {
                    for (size_type iNode = 0; iNode < classicalDofsPerCell;
                         iNode++)
                      {
                        for (size_type qPoint = 0; qPoint < nQuadPointInCell;
                             qPoint++)
                          {
                            auto shapeGrad =
                              dealiiFEValuesPara->shape_grad(iNode, qPoint);
                            for (size_type iDim = 0; iDim < dim; iDim++)
                              {
                                auto it =
                                  basisGradientParaCellClassQuadStorageTmp
                                    .begin() +
                                  qPoint * dim * classicalDofsPerCell +
                                  iDim * classicalDofsPerCell + iNode;
                                *it = shapeGrad[iDim];
                              }
                          }
                      }
                  }
                auto &mappingJacInv = dealiiFEValues.get_inverse_jacobians();
                size_type numJacobiansPerCell = nQuadPointInCell;
                for (size_type iQuad = 0; iQuad < numJacobiansPerCell; ++iQuad)
                  {
                    for (size_type iDim = 0; iDim < dim; iDim++)
                      {
                        for (size_type jDim = 0; jDim < dim; jDim++)
                          {
                            auto it = basisJacobianInvQuadStorageTmp.begin() +
                                      cellIndex * nDimSqxNumQuad +
                                      iQuad * dim * dim + jDim * dim + iDim;
                            *it = mappingJacInv[iQuad][iDim][jDim];
                          }
                      }
                  }
              }

            if (basisStorageAttributesBoolMap
                  .find(BasisStorageAttributes::StoreHessian)
                  ->second)
              {
                cellStartIdsBasisHessianQuadStorage[cellIndex] =
                  cumulativeQuadPointsxnDofs * dim * dim;
                const std::vector<ValueTypeBasisData> &enrichHessAtQuadPts =
                  efeBDH->getEnrichmentHessian(cellIndex, quadRealPointsVec);
                for (size_type iNode = 0; iNode < dofsPerCell; iNode++)
                  {
                    if (iNode < classicalDofsPerCell)
                      {
                        for (size_type qPoint = 0; qPoint < nQuadPointInCell;
                             qPoint++)
                          {
                            auto shapeHessian =
                              dealiiFEValues.shape_hessian(iNode, qPoint);
                            for (size_type iDim = 0; iDim < dim; iDim++)
                              {
                                for (size_type jDim = 0; jDim < dim; jDim++)
                                  {
                                    auto it =
                                      basisHessianQuadStorageTmp.begin() +
                                      cumulativeQuadPointsxnDofs * dim * dim +
                                      qPoint * dim * dim * dofsPerCell +
                                      iDim * dim * dofsPerCell +
                                      jDim * dofsPerCell + iNode;
                                    *it = shapeHessian[iDim][jDim];
                                  }
                              }
                          }
                      }
                    else
                      {
                        for (size_type qPoint = 0; qPoint < nQuadPointInCell;
                             qPoint++)
                          {
                            if (efeBDH->isOrthogonalized())
                              {
                                utils::throwException(
                                  false,
                                  "The hessian values are not calculated for OEFE. Contact developers for this.");
                              }
                            // enriched hessian function
                            for (size_type iDim = 0; iDim < dim; iDim++)
                              {
                                for (size_type jDim = 0; jDim < dim; jDim++)
                                  {
                                    auto it =
                                      basisHessianQuadStorageTmp.begin() +
                                      cumulativeQuadPointsxnDofs * dim * dim +
                                      qPoint * dim * dim * dofsPerCell +
                                      iDim * dim * dofsPerCell +
                                      jDim * dofsPerCell + iNode;
                                    *it =
                                      *(enrichHessAtQuadPts.data() +
                                        nQuadPointInCell * iNode * dim +
                                        qPoint * dim * dim + iDim * dim + jDim);
                                  }
                              }
                          }
                      }
                  }
              }

            cellIndex++;
            cumulativeQuadPointsxnDofs += nQuadPointInCell * dofsPerCell;
          }

        if (basisStorageAttributesBoolMap
              .find(BasisStorageAttributes::StoreValues)
              ->second)
          {
            utils::MemoryTransfer<memorySpace, utils::MemorySpace::HOST>::copy(
              basisParaCellClassQuadStorageTmp.size(),
              basisParaCellClassQuadStorage->data(),
              basisParaCellClassQuadStorageTmp.data());
          }

        if (basisStorageAttributesBoolMap
              .find(BasisStorageAttributes::StoreGradient)
              ->second)
          {
            utils::MemoryTransfer<memorySpace, utils::MemorySpace::HOST>::copy(
              basisGradientParaCellClassQuadStorageTmp.size(),
              basisGradientParaCellClassQuadStorage->data(),
              basisGradientParaCellClassQuadStorageTmp.data());

            utils::MemoryTransfer<memorySpace, utils::MemorySpace::HOST>::copy(
              basisJacobianInvQuadStorageTmp.size(),
              basisJacobianInvQuadStorage->data(),
              basisJacobianInvQuadStorageTmp.data());
          }
        if (basisStorageAttributesBoolMap
              .find(BasisStorageAttributes::StoreHessian)
              ->second)
          {
            utils::MemoryTransfer<memorySpace, utils::MemorySpace::HOST>::copy(
              basisHessianQuadStorageTmp.size(),
              basisHessianQuadStorage->data(),
              basisHessianQuadStorageTmp.data());
          }

        // enriched storage for quad and gradients

        bool storeEnrichValues = false, storeEnrichGrad = false;
        if (basisStorageAttributesBoolMap
              .find(BasisStorageAttributes::StoreValues)
              ->second)
          storeEnrichValues = true;

        if (basisStorageAttributesBoolMap
              .find(BasisStorageAttributes::StoreGradient)
              ->second)
          storeEnrichGrad = true;
        if (storeEnrichValues)
          {
            efeBDH->getEnrichmentClassicalInterface()
              ->getEnrichmentValuesInCellRangeAtQuadPts(
                *quadratureRuleContainer,
                basisEnrichQuadStorage->data(),
                linAlgOpContext,
                std::make_pair((size_type)0, numLocallyOwnedCells));
            utils::MemoryTransfer<utils::MemorySpace::HOST, memorySpace>::copy(
              enrichQuadValStorageSize,
              basisEnrichQuadStorageTmp.data(),
              basisEnrichQuadStorage->data());
          }
        if (storeEnrichGrad)
          {
            efeBDH->getEnrichmentClassicalInterface()
              ->getEnrichmentGradientsInCellRangeAtQuadPts(
                *quadratureRuleContainer,
                basisGradientEnrichQuadStorage->data(),
                linAlgOpContext,
                std::make_pair((size_type)0, numLocallyOwnedCells));
            utils::MemoryTransfer<utils::MemorySpace::HOST, memorySpace>::copy(
              enrichQuadValStorageSize * dim,
              basisGradientEnrichQuadStorageTmp.data(),
              basisGradientEnrichQuadStorage->data());
          }

        cellIndex                          = 0;
        size_type cumulativeEnrichQuadxDof = 0;
        locallyOwnedCellIter               = efeBDH->beginLocallyOwnedCells();
        for (; locallyOwnedCellIter != efeBDH->endLocallyOwnedCells();
             ++locallyOwnedCellIter)
          {
            dofsPerCell = efeBDH->nCellDofs(cellIndex);
            // Get classical dof numbers

            size_type numEnrichmentIdsInCell =
              dofsPerCell - classicalDofsPerCell;

            utils::MemoryStorage<ValueTypeBasisData, utils::MemorySpace::HOST>
              classicalComponentInQuadValues(0);

            utils::MemoryStorage<ValueTypeBasisData, utils::MemorySpace::HOST>
              classicalComponentInQuadGradients(0);

            if (basisStorageAttributesBoolMap
                  .find(BasisStorageAttributes::StoreValues)
                  ->second)
              classicalComponentInQuadValues.resize(nQuadPointInCell *
                                                      numEnrichmentIdsInCell,
                                                    (ValueTypeBasisData)0);

            if (basisStorageAttributesBoolMap
                  .find(BasisStorageAttributes::StoreGradient)
                  ->second)
              classicalComponentInQuadGradients.resize(
                nQuadPointInCell * numEnrichmentIdsInCell * dim,
                (ValueTypeBasisData)0);

            std::vector<ValueTypeBasisData> coeffsInCell(0);
            if (efeBDH->isOrthogonalized() && numEnrichmentIdsInCell > 0)
              {
                coeffsInCell =
                  efeBDH->getEnrichmentClassicalInterface()
                    ->getClassicalComponentCoeffsInCellOEFE(cellIndex);
              }

            //
            // NOTE: For a h-refined (i.e., uniform FE order) mesh with the same
            // quadraure rule in all elements, the classical FE basis values
            // remain the same across as in the reference cell (unit
            // n-dimensional cell). Thus, to optimize on memory we only store
            // the classical FE basis values on the first cell
            //
            if (basisStorageAttributesBoolMap
                  .find(BasisStorageAttributes::StoreValues)
                  ->second)
              {
                if (numEnrichmentIdsInCell > 0)
                  {
                    if (efeBDH->isOrthogonalized())
                      {
                        getClassicalComponentBasisValuesInCellAtQuadOEFE<
                          ValueTypeBasisCoeff,
                          ValueTypeBasisData,
                          memorySpace,
                          dim>(cellIndex,
                               nQuadPointInCell,
                               coeffsInCell,
                               efeBDH,
                               basisParaCellClassQuadStorageTmp,
                               classicalComponentInQuadValues);
                      }
                    ValueTypeBasisData *iter =
                      classicalComponentInQuadValues.data();
                    // const std::vector<double> &enrichValAtQuadPts =
                    //   efeBDH->getEnrichmentValue(cellIndex,
                    //   quadRealPointsVec);
                    for (size_type iNode = 0; iNode < numEnrichmentIdsInCell;
                         iNode++)
                      {
                        // const std::vector<double> &enrichValAtQuadPts =
                        //   efeBDH->getEnrichmentValue(cellIndex,
                        //                              iNode,
                        //                              quadRealPointsVec);
                        for (size_type qPoint = 0; qPoint < nQuadPointInCell;
                             qPoint++)
                          {
                            // std::cout << efeBDH->getEnrichmentValue(
                            //     cellIndex,
                            //     iNode,
                            //     quadRealPointsVec[qPoint]) << " " <<
                            //     classicalComponentInQuadValues
                            //     [numEnrichmentIdsInCell * qPoint + iNode] <<
                            //     "\n";
                            *(basisEnrichQuadStorageTmp.data() +
                              cumulativeEnrichQuadxDof +
                              qPoint * numEnrichmentIdsInCell + iNode) -=
                              *(iter + numEnrichmentIdsInCell * qPoint + iNode);
                          }
                      }
                  }
              }

            if (basisStorageAttributesBoolMap
                  .find(BasisStorageAttributes::StoreGradient)
                  ->second)
              {
                cellStartIdsBasisJacobianInvQuadStorage[cellIndex] =
                  cellIndex * nDimSqxNumQuad;

                if (numEnrichmentIdsInCell > 0)
                  {
                    if (efeBDH->isOrthogonalized())
                      {
                        computeJacobianInvTimesGradPara<
                          ValueTypeBasisData,
                          utils::MemorySpace::HOST,
                          dim>(std::make_pair(cellIndex, cellIndex + 1),
                               classicalDofsPerCell,
                               classDofsInCell,
                               nQuadPointsInCell,
                               basisJacobianInvQuadStorageTmp.data(),
                               cellStartIdsBasisJacobianInvQuadStorage,
                               basisGradientParaCellClassQuadStorageTmp.data(),
                               *linearAlgebra::LinAlgOpContextDefaults::
                                 LINALG_OP_CONTXT_HOST,
                               tmpGradientInCell.begin());

                        getClassicalComponentBasisGradInCellAtQuadOEFE<
                          ValueTypeBasisCoeff,
                          ValueTypeBasisData,
                          memorySpace,
                          dim>(cellIndex,
                               nQuadPointInCell,
                               coeffsInCell,
                               efeBDH,
                               tmpGradientInCell,
                               classicalComponentInQuadGradients);
                      }
                    ValueTypeBasisData *iter =
                      classicalComponentInQuadGradients.data();
                    // const std::vector<double> &enrichGradAtQuadPts =
                    //   efeBDH->getEnrichmentDerivative(cellIndex,
                    //                                   quadRealPointsVec);
                    for (size_type iNode = 0; iNode < numEnrichmentIdsInCell;
                         iNode++)
                      {
                        for (size_type qPoint = 0; qPoint < nQuadPointInCell;
                             qPoint++)
                          {
                            // auto shapeGrad = efeBDH->getEnrichmentDerivative(
                            //   cellIndex,
                            //   iNode,
                            //   quadRealPointsVec[qPoint]);
                            // enriched gradient function call
                            for (size_type iDim = 0; iDim < dim; iDim++)
                              {
                                auto it =
                                  basisGradientEnrichQuadStorageTmp.data() +
                                  cumulativeEnrichQuadxDof * dim +
                                  qPoint * dim * numEnrichmentIdsInCell +
                                  iDim * numEnrichmentIdsInCell + iNode;
                                *it -= *(iter +
                                         numEnrichmentIdsInCell * dim * qPoint +
                                         iDim * numEnrichmentIdsInCell + iNode);
                              }
                          }
                      }
                  }
              }
            cellIndex++;
            cumulativeEnrichQuadxDof +=
              numEnrichmentIdsInCell * nQuadPointInCell;
          }

        if (basisStorageAttributesBoolMap
              .find(BasisStorageAttributes::StoreValues)
              ->second)
          {
            utils::MemoryTransfer<memorySpace, utils::MemorySpace::HOST>::copy(
              basisEnrichQuadStorageTmp.size(),
              basisEnrichQuadStorage->data(),
              basisEnrichQuadStorageTmp.data());
          }

        if (basisStorageAttributesBoolMap
              .find(BasisStorageAttributes::StoreGradient)
              ->second)
          {
            utils::MemoryTransfer<memorySpace, utils::MemorySpace::HOST>::copy(
              basisGradientEnrichQuadStorageTmp.size(),
              basisGradientEnrichQuadStorage->data(),
              basisGradientEnrichQuadStorageTmp.data());
          }
      }

      //
      // stores the classical FE basis data for a h-refined FE mesh
      // (i.e., uniform p in all elements) and for a uniform quadrature
      // Gauss or Gauss-Legendre-Lobatto (GLL) quadrature
      // rule across all the cells in the mesh.
      //
      template <typename ValueTypeBasisCoeff,
                typename ValueTypeBasisData,
                utils::MemorySpace memorySpace,
                size_type          dim>
      void
      storeValuesHRefinedSameQuadEveryCellBlocked(
        std::shared_ptr<const EFEBasisDofHandlerDealii<ValueTypeBasisCoeff,
                                                       ValueTypeBasisData,
                                                       memorySpace,
                                                       dim>> efeBDH,
        std::shared_ptr<
          typename BasisDataStorage<ValueTypeBasisData, memorySpace>::Storage>
          &basisParaCellClassQuadStorage,
        std::shared_ptr<
          typename BasisDataStorage<ValueTypeBasisData, memorySpace>::Storage>
          &basisEnrichQuadStorage,
        std::shared_ptr<
          typename BasisDataStorage<ValueTypeBasisData, memorySpace>::Storage>
          &basisGradientParaCellClassQuadStorage,
        std::shared_ptr<
          typename BasisDataStorage<ValueTypeBasisData, memorySpace>::Storage>
          &basisGradientEnrichQuadStorage,
        std::shared_ptr<
          typename BasisDataStorage<ValueTypeBasisData, memorySpace>::Storage>
          &basisJacobianInvQuadStorage,
        std::shared_ptr<
          typename BasisDataStorage<ValueTypeBasisData, memorySpace>::Storage>
          &                                         basisHessianQuadStorage,
        const quadrature::QuadratureRuleAttributes &quadratureRuleAttributes,
        std::shared_ptr<const quadrature::QuadratureRuleContainer>
                                quadratureRuleContainer,
        std::vector<size_type> &nQuadPointsInCell,
        std::vector<size_type> &cellStartIdsBasisJacobianInvQuadStorage,
        std::vector<size_type> &cellStartIdsBasisHessianQuadStorage,
        const BasisStorageAttributesBoolMap basisStorageAttributesBoolMap,
        const size_type                     cellBlockSize,
        linearAlgebra::LinAlgOpContext<memorySpace> &linAlgOpContext,
        const bool storeClassicalLocally,
        const bool calculateEnrichmentDataOnTheFly = false)
      {
        // for processors where there are no cells
        bool numCellsZero = efeBDH->nLocallyOwnedCells() == 0 ? true : false;
        const quadrature::QuadratureFamily quadratureFamily =
          quadratureRuleAttributes.getQuadratureFamily();
        const size_type num1DQuadPoints =
          quadratureRuleAttributes.getNum1DPoints();
        dealii::Quadrature<dim> dealiiQuadratureRule;
        if (quadratureFamily == quadrature::QuadratureFamily::GAUSS)
          {
            dealiiQuadratureRule = dealii::QGauss<dim>(num1DQuadPoints);
          }
        else if (quadratureFamily == quadrature::QuadratureFamily::GLL)
          {
            dealiiQuadratureRule = dealii::QGaussLobatto<dim>(num1DQuadPoints);
          }
        else if (quadratureFamily ==
                 quadrature::QuadratureFamily::GAUSS_SUBDIVIDED)
          {
            if (!numCellsZero)
              {
                // get the parametric points and jxw in each cell according to
                // the attribute.
                size_type                        cellIndex = 0;
                const std::vector<utils::Point> &cellParametricQuadPoints =
                  quadratureRuleContainer->getCellParametricPoints(cellIndex);
                std::vector<dealii::Point<dim, double>>
                  dealiiParametricQuadPoints(0);

                // get the quad weights in each cell
                const std::vector<double> &quadWeights =
                  quadratureRuleContainer->getCellQuadratureWeights(cellIndex);
                convertToDealiiPoint<dim>(cellParametricQuadPoints,
                                          dealiiParametricQuadPoints);

                // Ask dealii to create quad rule in each cell
                dealiiQuadratureRule =
                  dealii::Quadrature<dim>(dealiiParametricQuadPoints,
                                          quadWeights);
              }
          }

        else
          {
            utils::throwException(
              false,
              "In the case of a h-refined finite "
              "element mesh with a uniform quadrature rule, support is provided "
              "only for Gauss and Gauss-Legendre-Lobatto quadrature rule.");
          }

        bool isQuadCartesianTensorStructured =
          quadratureRuleAttributes.isCartesianTensorStructured();
        utils::throwException(
          isQuadCartesianTensorStructured,
          "In the case of a h-refined finite element mesh with a uniform quadrature "
          "rule, storing the classical finite element basis data is only supported "
          " for a Cartesian tensor structured quadrature grid.");

        dealii::UpdateFlags dealiiUpdateFlags;
        if (basisStorageAttributesBoolMap
              .find(BasisStorageAttributes::StoreValues)
              ->second ||
            basisStorageAttributesBoolMap
              .find(BasisStorageAttributes::StoreOverlap)
              ->second)
          dealiiUpdateFlags |= dealii::update_values;
        if (basisStorageAttributesBoolMap
              .find(BasisStorageAttributes::StoreJxW)
              ->second)
          dealiiUpdateFlags |= dealii::update_JxW_values;
        if (basisStorageAttributesBoolMap
              .find(BasisStorageAttributes::StoreGradient)
              ->second)
          {
            dealiiUpdateFlags |= dealii::update_inverse_jacobians;
          }
        if (basisStorageAttributesBoolMap
              .find(BasisStorageAttributes::StoreHessian)
              ->second)
          dealiiUpdateFlags |= dealii::update_hessians;

        size_type classicalDofsPerCell =
          utils::mathFunctions::sizeTypePow((efeBDH->getFEOrder(0) + 1), dim);

        // NOTE: cellId 0 passed as we assume h-refine finite element mesh in
        // this function
        const size_type cellId = 0;
        // get real cell feValues
        dealii::FEValues<dim> dealiiFEValues(efeBDH->getReferenceFE(cellId),
                                             dealiiQuadratureRule,
                                             dealiiUpdateFlags); // takes time

        dealii::UpdateFlags dealiiUpdateFlagsPara;
        if (basisStorageAttributesBoolMap
              .find(BasisStorageAttributes::StoreGradient)
              ->second)
          dealiiUpdateFlagsPara = dealii::update_gradients;
        // This is for getting the gradient in parametric cell
        std::shared_ptr<dealii::FEValues<dim>> dealiiFEValuesPara = nullptr;

        if (basisStorageAttributesBoolMap
              .find(BasisStorageAttributes::StoreGradient)
              ->second)
          {
            dealiiFEValuesPara = std::make_shared<dealii::FEValues<dim>>(
              efeBDH->getReferenceFE(cellId),
              dealiiQuadratureRule,
              dealiiUpdateFlagsPara); // takes time
            dealii::Triangulation<dim> referenceCell;
            dealii::GridGenerator::hyper_cube(referenceCell, 0., 1.);
            dealiiFEValuesPara->reinit(referenceCell.begin()); // takes time
          }

        const size_type numLocallyOwnedCells = efeBDH->nLocallyOwnedCells();
        // NOTE: cellId 0 passed as we assume only H refined in this function
        size_type       dofsPerCell = efeBDH->nCellDofs(cellId);
        const size_type nQuadPointInCell =
          numCellsZero ? 0 :
                         quadratureRuleContainer->nCellQuadraturePoints(cellId);

        const size_type nDimSqxNumQuad = dim * dim * nQuadPointInCell;

        nQuadPointsInCell.assign(numLocallyOwnedCells, nQuadPointInCell);
        const std::vector<size_type> classDofsInCell(numLocallyOwnedCells,
                                                     classicalDofsPerCell);
        utils::MemoryStorage<ValueTypeBasisData, utils::MemorySpace::HOST>
          basisParaCellClassQuadStorageTmp(0),
          basisJacobianInvQuadStorageTmp(0),
          basisGradientParaCellClassQuadStorageTmp(0), tmpGradientInCell(0);
        utils::MemoryStorage<ValueTypeBasisData, utils::MemorySpace::HOST>
          basisHessianQuadStorageTmp(0);

        size_type cellIndex                = 0;
        size_type basisValuesSize          = 0;
        size_type enrichQuadValStorageSize = 0;

        auto locallyOwnedCellIter = efeBDH->beginLocallyOwnedCells();

        for (; locallyOwnedCellIter != efeBDH->endLocallyOwnedCells();
             ++locallyOwnedCellIter)
          {
            dofsPerCell = efeBDH->nCellDofs(cellIndex);
            basisValuesSize += nQuadPointInCell * dofsPerCell;
            enrichQuadValStorageSize +=
              (dofsPerCell - classicalDofsPerCell) * nQuadPointInCell;
            cellIndex++;
          }

        if (basisStorageAttributesBoolMap
              .find(BasisStorageAttributes::StoreValues)
              ->second)
          {
            basisParaCellClassQuadStorage =
              std::make_shared<typename BasisDataStorage<ValueTypeBasisData,
                                                         memorySpace>::Storage>(
                classicalDofsPerCell * nQuadPointInCell);
            basisParaCellClassQuadStorageTmp.resize(classicalDofsPerCell *
                                                      nQuadPointInCell,
                                                    ValueTypeBasisData(0));
            if (!calculateEnrichmentDataOnTheFly)
              basisEnrichQuadStorage = std::make_shared<
                typename BasisDataStorage<ValueTypeBasisData,
                                          memorySpace>::Storage>(
                enrichQuadValStorageSize);
          }

        if (basisStorageAttributesBoolMap
              .find(BasisStorageAttributes::StoreGradient)
              ->second)
          {
            basisJacobianInvQuadStorage =
              std::make_shared<typename BasisDataStorage<ValueTypeBasisData,
                                                         memorySpace>::Storage>(
                storeClassicalLocally ? numLocallyOwnedCells * nDimSqxNumQuad :
                                        0);
            basisJacobianInvQuadStorageTmp.resize(numLocallyOwnedCells *
                                                  nDimSqxNumQuad);
            basisGradientParaCellClassQuadStorage =
              std::make_shared<typename BasisDataStorage<ValueTypeBasisData,
                                                         memorySpace>::Storage>(
                classicalDofsPerCell * nQuadPointInCell * dim);
            basisGradientParaCellClassQuadStorageTmp.resize(
              classicalDofsPerCell * nQuadPointInCell * dim);
            if (efeBDH->isOrthogonalized())
              {
                tmpGradientInCell.resize(classicalDofsPerCell *
                                         nQuadPointInCell * dim);
              }
            cellStartIdsBasisJacobianInvQuadStorage.resize(numLocallyOwnedCells,
                                                           0);
            if (!calculateEnrichmentDataOnTheFly)
              basisGradientEnrichQuadStorage = std::make_shared<
                typename BasisDataStorage<ValueTypeBasisData,
                                          memorySpace>::Storage>(
                enrichQuadValStorageSize * dim);
          }
        if (basisStorageAttributesBoolMap
              .find(BasisStorageAttributes::StoreHessian)
              ->second)
          {
            std::cout
              << "Store Hessian is not memory optimized in CFEOnTheFlyComputeDealii.h. Contact developers for making it optimal.";
            basisHessianQuadStorage =
              std::make_shared<typename BasisDataStorage<ValueTypeBasisData,
                                                         memorySpace>::Storage>(
                basisValuesSize * dim * dim);
            basisHessianQuadStorageTmp.resize(basisValuesSize * dim * dim,
                                              ValueTypeBasisData(0));
            cellStartIdsBasisHessianQuadStorage.resize(numLocallyOwnedCells, 0);
          }

        locallyOwnedCellIter = efeBDH->beginLocallyOwnedCells();
        // Do dynamic cast if there is a dof in the processor
        std::shared_ptr<FECellDealii<dim>> feCellDealii = nullptr;
        if (numLocallyOwnedCells != 0)
          {
            feCellDealii = std::dynamic_pointer_cast<FECellDealii<dim>>(
              *locallyOwnedCellIter);
            utils::throwException(
              feCellDealii != nullptr,
              "Dynamic casting of FECellBase to FECellDealii not successful");
          }

        cellIndex                            = 0;
        size_type cumulativeQuadPointsxnDofs = 0;

        // classical storage for quad and gradients , class + enriched for
        // hessian
        for (; locallyOwnedCellIter != efeBDH->endLocallyOwnedCells();
             ++locallyOwnedCellIter)
          {
            dofsPerCell = efeBDH->nCellDofs(cellIndex);
            // Get classical dof numbers

            feCellDealii = std::dynamic_pointer_cast<FECellDealii<dim>>(
              *locallyOwnedCellIter);
            dealiiFEValues.reinit(feCellDealii->getDealiiFECellIter());

            std::vector<utils::Point> quadRealPointsVec =
              quadratureRuleContainer->getCellRealPoints(cellIndex);

            //
            // NOTE: For a h-refined (i.e., uniform FE order) mesh with the same
            // quadraure rule in all elements, the classical FE basis values
            // remain the same across as in the reference cell (unit
            // n-dimensional cell). Thus, to optimize on memory we only store
            // the classical FE basis values on the first cell
            //
            if (basisStorageAttributesBoolMap
                  .find(BasisStorageAttributes::StoreValues)
                  ->second)
              {
                if (locallyOwnedCellIter == efeBDH->beginLocallyOwnedCells())
                  {
                    for (size_type iNode = 0; iNode < classicalDofsPerCell;
                         iNode++)
                      {
                        for (size_type qPoint = 0; qPoint < nQuadPointInCell;
                             qPoint++)
                          {
                            auto it = basisParaCellClassQuadStorageTmp.begin() +
                                      qPoint * classicalDofsPerCell + iNode;
                            *it = dealiiFEValues.shape_value(iNode, qPoint);
                          }
                      }
                  }
              }

            if (basisStorageAttributesBoolMap
                  .find(BasisStorageAttributes::StoreGradient)
                  ->second)
              {
                cellStartIdsBasisJacobianInvQuadStorage[cellIndex] =
                  cellIndex * nDimSqxNumQuad;
                if (locallyOwnedCellIter == efeBDH->beginLocallyOwnedCells())
                  {
                    for (size_type iNode = 0; iNode < classicalDofsPerCell;
                         iNode++)
                      {
                        for (size_type qPoint = 0; qPoint < nQuadPointInCell;
                             qPoint++)
                          {
                            auto shapeGrad =
                              dealiiFEValuesPara->shape_grad(iNode, qPoint);
                            for (size_type iDim = 0; iDim < dim; iDim++)
                              {
                                auto it =
                                  basisGradientParaCellClassQuadStorageTmp
                                    .begin() +
                                  qPoint * dim * classicalDofsPerCell +
                                  iDim * classicalDofsPerCell + iNode;
                                *it = shapeGrad[iDim];
                              }
                          }
                      }
                  }
                auto &mappingJacInv = dealiiFEValues.get_inverse_jacobians();
                size_type numJacobiansPerCell = nQuadPointInCell;
                for (size_type iQuad = 0; iQuad < numJacobiansPerCell; ++iQuad)
                  {
                    for (size_type iDim = 0; iDim < dim; iDim++)
                      {
                        for (size_type jDim = 0; jDim < dim; jDim++)
                          {
                            auto it = basisJacobianInvQuadStorageTmp.begin() +
                                      cellIndex * nDimSqxNumQuad +
                                      iQuad * dim * dim + jDim * dim + iDim;
                            *it = mappingJacInv[iQuad][iDim][jDim];
                          }
                      }
                  }
              }

            if (basisStorageAttributesBoolMap
                  .find(BasisStorageAttributes::StoreHessian)
                  ->second)
              {
                cellStartIdsBasisHessianQuadStorage[cellIndex] =
                  cumulativeQuadPointsxnDofs * dim * dim;
                const std::vector<ValueTypeBasisData> &enrichHessAtQuadPts =
                  efeBDH->getEnrichmentHessian(cellIndex, quadRealPointsVec);
                for (size_type iNode = 0; iNode < dofsPerCell; iNode++)
                  {
                    if (iNode < classicalDofsPerCell)
                      {
                        for (size_type qPoint = 0; qPoint < nQuadPointInCell;
                             qPoint++)
                          {
                            auto shapeHessian =
                              dealiiFEValues.shape_hessian(iNode, qPoint);
                            for (size_type iDim = 0; iDim < dim; iDim++)
                              {
                                for (size_type jDim = 0; jDim < dim; jDim++)
                                  {
                                    auto it =
                                      basisHessianQuadStorageTmp.begin() +
                                      cumulativeQuadPointsxnDofs * dim * dim +
                                      qPoint * dim * dim * dofsPerCell +
                                      iDim * dim * dofsPerCell +
                                      jDim * dofsPerCell + iNode;
                                    *it = shapeHessian[iDim][jDim];
                                  }
                              }
                          }
                      }
                    else
                      {
                        for (size_type qPoint = 0; qPoint < nQuadPointInCell;
                             qPoint++)
                          {
                            if (efeBDH->isOrthogonalized())
                              {
                                utils::throwException(
                                  false,
                                  "The hessian values are not calculated for OEFE. Contact developers for this.");
                              }
                            // enriched hessian function
                            for (size_type iDim = 0; iDim < dim; iDim++)
                              {
                                for (size_type jDim = 0; jDim < dim; jDim++)
                                  {
                                    auto it =
                                      basisHessianQuadStorageTmp.begin() +
                                      cumulativeQuadPointsxnDofs * dim * dim +
                                      qPoint * dim * dim * dofsPerCell +
                                      iDim * dim * dofsPerCell +
                                      jDim * dofsPerCell + iNode;
                                    *it =
                                      *(enrichHessAtQuadPts.data() +
                                        nQuadPointInCell * iNode * dim +
                                        qPoint * dim * dim + iDim * dim + jDim);
                                  }
                              }
                          }
                      }
                  }
              }

            cellIndex++;
            cumulativeQuadPointsxnDofs += nQuadPointInCell * dofsPerCell;
          }

        if (basisStorageAttributesBoolMap
              .find(BasisStorageAttributes::StoreValues)
              ->second)
          {
            utils::MemoryTransfer<memorySpace, utils::MemorySpace::HOST>::copy(
              basisParaCellClassQuadStorageTmp.size(),
              basisParaCellClassQuadStorage->data(),
              basisParaCellClassQuadStorageTmp.data());
          }

        if (basisStorageAttributesBoolMap
              .find(BasisStorageAttributes::StoreGradient)
              ->second)
          {
            utils::MemoryTransfer<memorySpace, utils::MemorySpace::HOST>::copy(
              basisGradientParaCellClassQuadStorageTmp.size(),
              basisGradientParaCellClassQuadStorage->data(),
              basisGradientParaCellClassQuadStorageTmp.data());

            if (storeClassicalLocally)
              utils::MemoryTransfer<memorySpace, utils::MemorySpace::HOST>::copy(
              basisJacobianInvQuadStorageTmp.size(),
              basisJacobianInvQuadStorage->data(),
              basisJacobianInvQuadStorageTmp.data());
          }
        if (basisStorageAttributesBoolMap
              .find(BasisStorageAttributes::StoreHessian)
              ->second)
          {
            utils::MemoryTransfer<memorySpace, utils::MemorySpace::HOST>::copy(
              basisHessianQuadStorageTmp.size(),
              basisHessianQuadStorage->data(),
              basisHessianQuadStorageTmp.data());
          }

        // enriched storage for quad and gradients and remove the classical
        // projected components
        if (!calculateEnrichmentDataOnTheFly)
          {
            utils::MemoryStorage<ValueTypeBasisData, memorySpace>
              coeffsInAllCells(0);
            if (efeBDH->isOrthogonalized())
              {
                auto coeffsInAllCellsHost =
                  efeBDH->getEnrichmentClassicalInterface()
                    ->getClassicalComponentCoeffsInAllCellsOEFE();
                coeffsInAllCells.resize(coeffsInAllCellsHost.size());
                utils::MemoryTransfer<memorySpace, utils::MemorySpace::HOST>::
                  copy(coeffsInAllCellsHost.size(),
                       coeffsInAllCells.data(),
                       coeffsInAllCellsHost.data());
              }

            utils::MemoryStorage<ValueTypeBasisData, memorySpace>
              tmpGradientInCellBlock(0);
            utils::MemoryStorage<ValueTypeBasisData, memorySpace>
              tmpGradientBlock(0);
            if (efeBDH->isOrthogonalized() &&
                basisStorageAttributesBoolMap
                  .find(BasisStorageAttributes::StoreGradient)
                  ->second)
              {
                tmpGradientInCellBlock.resize(classicalDofsPerCell *
                                              nQuadPointInCell * dim *
                                              cellBlockSize);
                tmpGradientBlock.resize(classicalDofsPerCell *
                                        nQuadPointInCell * dim * cellBlockSize);
              }

            size_type cumulativeCoeffsInCellRange    = 0;
            size_type cumulativeDofsxQuadInCellRange = 0;
            for (size_type cellStartId = 0; cellStartId < numLocallyOwnedCells;
                 cellStartId += cellBlockSize)
              {
                const size_type cellEndId =
                  std::min(cellStartId + cellBlockSize, numLocallyOwnedCells);
                const size_type numCellsInBlock = cellEndId - cellStartId;

                std::vector<size_type> mSizes(numCellsInBlock, 0);
                std::vector<size_type> nSizes(numCellsInBlock, 0);
                std::vector<size_type> kSizes(numCellsInBlock, 0);
                std::vector<size_type> ldaSizes(numCellsInBlock, 0);
                std::vector<size_type> ldbSizes(numCellsInBlock, 0);
                std::vector<size_type> ldcSizes(numCellsInBlock, 0);
                std::vector<size_type> strideA(numCellsInBlock, 0);
                std::vector<size_type> strideB(numCellsInBlock, 0);
                std::vector<size_type> strideC(numCellsInBlock, 0);
                std::vector<size_type> dofsPerCellInCellBlock(numCellsInBlock,
                                                              0);
                std::vector<size_type> numEnrichmentIdsInCellBlock(
                  numCellsInBlock, 0);
                std::vector<size_type> nQuadPointInCellBlock(numCellsInBlock,
                                                             0);

                for (size_type iCell = 0; iCell < numCellsInBlock; iCell++)
                  {
                    cellIndex                   = iCell + cellStartId;
                    const size_type dofsPerCell = efeBDH->nCellDofs(cellIndex);
                    dofsPerCellInCellBlock[iCell] = dofsPerCell;
                    numEnrichmentIdsInCellBlock[iCell] =
                      dofsPerCellInCellBlock[iCell] - classicalDofsPerCell;
                    nQuadPointInCellBlock[iCell] =
                      quadratureRuleContainer->nCellQuadraturePoints(cellIndex);
                  }

                if (basisStorageAttributesBoolMap
                      .find(BasisStorageAttributes::StoreValues)
                      ->second)
                  {
                    efeBDH->getEnrichmentClassicalInterface()
                      ->getEnrichmentValuesInCellRangeAtQuadPts(
                        *quadratureRuleContainer,
                        basisEnrichQuadStorage->data() +
                          cumulativeDofsxQuadInCellRange,
                        linAlgOpContext,
                        std::make_pair(cellStartId, cellEndId));

                    if (efeBDH->isOrthogonalized())
                      {
                        std::vector<char> transA(numCellsInBlock, 'N');
                        std::vector<char> transB(numCellsInBlock, 'N');
                        for (size_type iCell = 0; iCell < numCellsInBlock;
                             ++iCell)
                          {
                            mSizes[iCell] = numEnrichmentIdsInCellBlock[iCell];
                            nSizes[iCell] = nQuadPointInCellBlock[iCell];
                            kSizes[iCell] = classicalDofsPerCell;
                            ldaSizes[iCell] = mSizes[iCell];
                            ldbSizes[iCell] = kSizes[iCell];
                            ldcSizes[iCell] = mSizes[iCell];
                            strideA[iCell]  = mSizes[iCell] * kSizes[iCell];
                            strideB[iCell]  = 0;
                            strideC[iCell]  = mSizes[iCell] * nSizes[iCell];
                          }

                        linearAlgebra::blasLapack::gemmStridedVarBatched<
                          ValueTypeBasisData,
                          ValueTypeBasisData,
                          memorySpace>(numCellsInBlock,
                                       transA.data(),
                                       transB.data(),
                                       strideA.data(),
                                       strideB.data(),
                                       strideC.data(),
                                       mSizes.data(),
                                       nSizes.data(),
                                       kSizes.data(),
                                       (ValueTypeBasisData)-1.0,
                                       coeffsInAllCells.data() +
                                         cumulativeCoeffsInCellRange,
                                       ldaSizes.data(),
                                       basisParaCellClassQuadStorage->data(),
                                       ldbSizes.data(),
                                       (ValueTypeBasisData)1.0,
                                       basisEnrichQuadStorage->data() +
                                         cumulativeDofsxQuadInCellRange,
                                       ldcSizes.data(),
                                       linAlgOpContext);
                      }
                  }

                if (basisStorageAttributesBoolMap
                      .find(BasisStorageAttributes::StoreGradient)
                      ->second)
                  {
                    efeBDH->getEnrichmentClassicalInterface()
                      ->getEnrichmentGradientsInCellRangeAtQuadPts(
                        *quadratureRuleContainer,
                        basisGradientEnrichQuadStorage->data() +
                          cumulativeDofsxQuadInCellRange * dim,
                        linAlgOpContext,
                        std::make_pair(cellStartId, cellEndId));

                    if (efeBDH->isOrthogonalized())
                      {
                        size_type cumulativeOffset = 0;
                        for (size_type cellId = 0; cellId < numCellsInBlock;
                             cellId++)
                          {
                            const size_type nQuad =
                              nQuadPointInCellBlock[cellId];
                            linearAlgebra::blasLapack::stridedBlockCopy(
                              nQuad * dim,
                              classicalDofsPerCell,
                              classicalDofsPerCell,
                              0,
                              classicalDofsPerCell,
                              0,
                              basisGradientParaCellClassQuadStorage->data(),
                              tmpGradientBlock.data() + cumulativeOffset,
                              linAlgOpContext);
                            cumulativeOffset +=
                              classicalDofsPerCell * nQuad * dim;
                          }

                        computeJacobianInvTimesGradPara<ValueTypeBasisData,
                                                        memorySpace,
                                                        dim>(
                          std::make_pair(cellStartId, cellEndId),
                          classicalDofsPerCell,
                          classDofsInCell,
                          nQuadPointsInCell,
                          basisJacobianInvQuadStorageTmp.data(),
                          cellStartIdsBasisJacobianInvQuadStorage,
                          tmpGradientBlock.data(),
                          linAlgOpContext,
                          tmpGradientInCellBlock.begin());


                        std::vector<char> transA(numCellsInBlock, 'N');
                        std::vector<char> transB(numCellsInBlock, 'N');
                        for (size_type iCell = 0; iCell < numCellsInBlock;
                             ++iCell)
                          {
                            mSizes[iCell] = numEnrichmentIdsInCellBlock[iCell];
                            nSizes[iCell] = nQuadPointInCellBlock[iCell] * dim;
                            kSizes[iCell] = classicalDofsPerCell;
                            ldaSizes[iCell] = mSizes[iCell];
                            ldbSizes[iCell] = kSizes[iCell];
                            ldcSizes[iCell] = mSizes[iCell];
                            strideA[iCell]  = mSizes[iCell] * kSizes[iCell];
                            strideB[iCell]  = kSizes[iCell] * nSizes[iCell];
                            strideC[iCell]  = mSizes[iCell] * nSizes[iCell];
                          }

                        linearAlgebra::blasLapack::gemmStridedVarBatched<
                          ValueTypeBasisData,
                          ValueTypeBasisData,
                          memorySpace>(numCellsInBlock,
                                       transA.data(),
                                       transB.data(),
                                       strideA.data(),
                                       strideB.data(),
                                       strideC.data(),
                                       mSizes.data(),
                                       nSizes.data(),
                                       kSizes.data(),
                                       (ValueTypeBasisData)-1.0,
                                       coeffsInAllCells.data() +
                                         cumulativeCoeffsInCellRange,
                                       ldaSizes.data(),
                                       tmpGradientInCellBlock.data(),
                                       ldbSizes.data(),
                                       (ValueTypeBasisData)1.0,
                                       basisGradientEnrichQuadStorage->data() +
                                         cumulativeDofsxQuadInCellRange * dim,
                                       ldcSizes.data(),
                                       linAlgOpContext);
                      }
                  }

                for (size_type iCell = 0; iCell < numCellsInBlock; iCell++)
                  {
                    cumulativeCoeffsInCellRange +=
                      classicalDofsPerCell * numEnrichmentIdsInCellBlock[iCell];
                    cumulativeDofsxQuadInCellRange +=
                      numEnrichmentIdsInCellBlock[iCell] *
                      nQuadPointInCellBlock[iCell];
                  }
              }
          }
      }
    } // namespace EFEBDSOnTheFlyComputeDealiiInternal

    template <typename ValueTypeBasisCoeff,
              typename ValueTypeBasisData,
              dftefe::utils::MemorySpace memorySpace,
              size_type                  dim>
    EFEBDSOnTheFlyComputeDealii<ValueTypeBasisCoeff,
                                ValueTypeBasisData,
                                memorySpace,
                                dim>::
      EFEBDSOnTheFlyComputeDealii(
        std::shared_ptr<const BasisDofHandler>      efeBDH,
        const quadrature::QuadratureRuleAttributes &quadratureRuleAttributes,
        const BasisStorageAttributesBoolMap basisStorageAttributesBoolMap,
        const size_type                     maxCellBlock,
        linearAlgebra::LinAlgOpContext<memorySpace> &linAlgOpContext,
        const bool calculateEnrichmentDataOnTheFly,
        const bool useMemOptGradScratchSpace)
      : d_dofsInCell(0)
      , d_quadratureRuleAttributes(quadratureRuleAttributes)
      , d_basisStorageAttributesBoolMap(basisStorageAttributesBoolMap)
      , d_maxCellBlock(maxCellBlock)
      , d_linAlgOpContext(linAlgOpContext)
      , d_useMemOptGradScratchSpace(useMemOptGradScratchSpace)
      , d_calculateEnrichmentDataOnTheFly(calculateEnrichmentDataOnTheFly)
      , d_scratch(nullptr)
    {
      d_evaluateBasisData = false;
      d_efeBDH            = std::dynamic_pointer_cast<
        const EFEBasisDofHandlerDealii<ValueTypeBasisCoeff,
                                       ValueTypeBasisData,
                                       memorySpace,
                                       dim>>(efeBDH);
      utils::throwException(
        d_efeBDH != nullptr,
        " Could not cast the FEBasisDofHandler to EFEBasisDofHandlerDealii in EFEBDSOnTheFlyComputeDealii");
      //      const size_type numConstraints  = constraintsVec.size();
      // const size_type numQuadRuleType = quadratureRuleAttributesVec.size();
      std::shared_ptr<const dealii::DoFHandler<dim>> dofHandler =
        d_efeBDH->getDoFHandler();
      const size_type numLocallyOwnedCells = d_efeBDH->nLocallyOwnedCells();
      d_dofsInCell.resize(numLocallyOwnedCells, 0);
      for (size_type iCell = 0; iCell < numLocallyOwnedCells; ++iCell)
        {
          d_dofsInCell[iCell] = d_efeBDH->nCellDofs(iCell);
        }
      d_tmpGradientBlock           = nullptr;
      d_basisGradientDataClass     = nullptr;
      d_basisEnrichScratch         = nullptr;
      d_basisGradientEnrichScratch = nullptr;
      d_classialDofsInCell =
        utils::mathFunctions::sizeTypePow((d_efeBDH->getFEOrder(0) + 1), dim);
    }

    template <typename ValueTypeBasisCoeff,
              typename ValueTypeBasisData,
              dftefe::utils::MemorySpace memorySpace,
              size_type                  dim>
    EFEBDSOnTheFlyComputeDealii<ValueTypeBasisCoeff,
                                ValueTypeBasisData,
                                memorySpace,
                                dim>::
      EFEBDSOnTheFlyComputeDealii(
        std::shared_ptr<const BasisDofHandler>      efeBDH,
        const quadrature::QuadratureRuleAttributes &quadratureRuleAttributes,
        const BasisStorageAttributesBoolMap basisStorageAttributesBoolMap,
        const size_type                     maxCellBlock,
        linearAlgebra::LinAlgOpContext<memorySpace> &linAlgOpContext,
        std::shared_ptr<
          const FEBasisDataStorage<ValueTypeBasisData, memorySpace>>
                   cfeBasisDataStorage,
        const bool calculateEnrichmentDataOnTheFly,
        const bool useMemOptGradScratchSpace,
        std::shared_ptr<BasisScratch<ValueTypeBasisData, memorySpace>> scratch)
      : EFEBDSOnTheFlyComputeDealii(efeBDH,
                                    quadratureRuleAttributes,
                                    basisStorageAttributesBoolMap,
                                    maxCellBlock,
                                    linAlgOpContext,
                                    calculateEnrichmentDataOnTheFly,
                                    useMemOptGradScratchSpace)
    {
      utils::throwException(
        cfeBasisDataStorage != nullptr,
        "A null cfeBasisDataStorage was given to EFEBDSOnTheFlyComputeDealii. Use the constructor without it to build the classical part here.");

      // both must describe the same discretization
      auto cfeBDH = std::dynamic_pointer_cast<
        const FEBasisDofHandler<ValueTypeBasisCoeff, memorySpace, dim>>(
        cfeBasisDataStorage->getBasisDofHandler());
      utils::throwException(
        cfeBDH != nullptr,
        "The cfeBasisDataStorage given to EFEBDSOnTheFlyComputeDealii is not built on an FEBasisDofHandler.");
      utils::throwException(
        cfeBDH->getTriangulation() == d_efeBDH->getTriangulation(),
        "The cfeBasisDataStorage given to EFEBDSOnTheFlyComputeDealii is built on a different triangulation.");
      utils::throwException(
        cfeBDH->nLocallyOwnedCells() == d_efeBDH->nLocallyOwnedCells(),
        "The cfeBasisDataStorage given to EFEBDSOnTheFlyComputeDealii owns a different number of cells.");
      utils::throwException(
        cfeBDH->getFEOrder(0) == d_efeBDH->getFEOrder(0),
        "The cfeBasisDataStorage given to EFEBDSOnTheFlyComputeDealii has a different FE order, so its classical dofs per cell do not match.");

      d_cfeBasisDataStorage = cfeBasisDataStorage;
      d_scratch             = scratch;
    }

    template <typename ValueTypeBasisCoeff,
              typename ValueTypeBasisData,
              dftefe::utils::MemorySpace memorySpace,
              size_type                  dim>
    void
    EFEBDSOnTheFlyComputeDealii<ValueTypeBasisCoeff,
                                ValueTypeBasisData,
                                memorySpace,
                                dim>::
      evaluateBasisData(
        const quadrature::QuadratureRuleAttributes &quadratureRuleAttributes,
        const BasisStorageAttributesBoolMap basisStorageAttributesBoolMap)
    {
      d_evaluateBasisData = true;
      utils::throwException<utils::InvalidArgument>(
        d_quadratureRuleAttributes == quadratureRuleAttributes,
        "Incorrect quadratureRuleAttributes given.");
      /**
       * @note We assume a linear mapping from the reference cell
       * to the real cell.
       */
      LinearCellMappingDealii<dim> linearCellMappingDealii;

      size_type num1DQuadPoints = quadratureRuleAttributes.getNum1DPoints();
      quadrature::QuadratureFamily quadFamily =
        quadratureRuleAttributes.getQuadratureFamily();

      if (quadFamily == quadrature::QuadratureFamily::GAUSS)
        {
          std::shared_ptr<quadrature::QuadratureRuleGauss> quadratureRule =
            std::make_shared<quadrature::QuadratureRuleGauss>(dim,
                                                              num1DQuadPoints);
          d_quadratureRuleContainer =
            std::make_shared<quadrature::QuadratureRuleContainer>(
              quadratureRuleAttributes,
              quadratureRule,
              d_efeBDH->getTriangulation(),
              linearCellMappingDealii);

      // checked once here, not in the getBasis*DataInCellRange hot loop
      utils::throwException(
        d_cfeBasisDataStorage == nullptr ||
          d_cfeBasisDataStorage->getQuadratureRuleContainer() ==
            d_quadratureRuleContainer,
        "The cfeBasisDataStorage given to EFEBDSOnTheFlyComputeDealii was evaluated on a different QuadratureRuleContainer.");
        }
      else if (quadFamily == quadrature::QuadratureFamily::GLL)
        {
          std::shared_ptr<quadrature::QuadratureRuleGLL> quadratureRule =
            std::make_shared<quadrature::QuadratureRuleGLL>(dim,
                                                            num1DQuadPoints);
          d_quadratureRuleContainer =
            std::make_shared<quadrature::QuadratureRuleContainer>(
              quadratureRuleAttributes,
              quadratureRule,
              d_efeBDH->getTriangulation(),
              linearCellMappingDealii);

      // checked once here, not in the getBasis*DataInCellRange hot loop
      utils::throwException(
        d_cfeBasisDataStorage == nullptr ||
          d_cfeBasisDataStorage->getQuadratureRuleContainer() ==
            d_quadratureRuleContainer,
        "The cfeBasisDataStorage given to EFEBDSOnTheFlyComputeDealii was evaluated on a different QuadratureRuleContainer.");
        }
      else
        utils::throwException<utils::InvalidArgument>(
          false, "Incorrect arguments given for this Quadrature family.");

      std::shared_ptr<
        typename BasisDataStorage<ValueTypeBasisData, memorySpace>::Storage>
        basisParaCellClassQuadStorage;
      std::shared_ptr<
        typename BasisDataStorage<ValueTypeBasisData, memorySpace>::Storage>
        basisGradientParaCellClassQuadStorage;
      std::shared_ptr<
        typename BasisDataStorage<ValueTypeBasisData, memorySpace>::Storage>
        basisJacobianInvQuadStorage;
      std::shared_ptr<
        typename BasisDataStorage<ValueTypeBasisData, memorySpace>::Storage>
        basisHessianQuadStorage;
      std::shared_ptr<
        typename BasisDataStorage<ValueTypeBasisData, memorySpace>::Storage>
        basisGradientEnrichQuadStorage;
      std::shared_ptr<
        typename BasisDataStorage<ValueTypeBasisData, memorySpace>::Storage>
        basisEnrichQuadStorage;

      size_type nTotalEnrichmentIds =
        d_efeBDH->getEnrichmentIdsPartition()->nTotalEnrichmentIds();

      // std::shared_ptr<FEBasisDataStorage<ValueTypeBasisData, memorySpace>>
      //   cfeBasisDataStorage = nullptr;
      /*
            if (d_efeBDH->isOrthogonalized())
              {
                if (!(basisStorageAttributesBoolMap
                        .find(BasisStorageAttributes::StoreGradient)
                        ->second ||
                      basisStorageAttributesBoolMap
                        .find(BasisStorageAttributes::StoreGradNiGradNj)
                        ->second))
                  {
                    BasisStorageAttributesBoolMap basisAttrMap;
                    basisAttrMap[BasisStorageAttributes::StoreValues]       =
         true; basisAttrMap[BasisStorageAttributes::StoreGradient]     = false;
                    basisAttrMap[BasisStorageAttributes::StoreHessian]      =
         false; basisAttrMap[BasisStorageAttributes::StoreOverlap]      = false;
                    basisAttrMap[BasisStorageAttributes::StoreGradNiGradNj] =
         false; basisAttrMap[BasisStorageAttributes::StoreJxW]          = false;


                    // Set up the FE Basis Data Storage
                    // In HOST !!
                    cfeBasisDataStorage =
                      std::make_shared<CFEBDSOnTheFlyComputeDealii<ValueTypeBasisData,
                                                                   ValueTypeBasisData,
                                                                   memorySpace,
                                                                   dim>>(
                        d_efeBDH->getEnrichmentClassicalInterface()
                          ->getCFEBasisDofHandler(),
                        quadratureRuleAttributes,
                        basisAttrMap,
                        d_maxCellBlock,
                        d_linAlgOpContext);

                    cfeBasisDataStorage->evaluateBasisData(quadratureRuleAttributes,
                                                           basisAttrMap);
                  }
                else if (!(basisStorageAttributesBoolMap
                             .find(BasisStorageAttributes::StoreValues)
                             ->second ||
                           basisStorageAttributesBoolMap
                             .find(BasisStorageAttributes::StoreOverlap)
                             ->second))
                  {
                    BasisStorageAttributesBoolMap basisAttrMap;
                    basisAttrMap[BasisStorageAttributes::StoreValues]       =
         false; basisAttrMap[BasisStorageAttributes::StoreGradient]     = true;
                    basisAttrMap[BasisStorageAttributes::StoreHessian]      =
         false; basisAttrMap[BasisStorageAttributes::StoreOverlap]      = false;
                    basisAttrMap[BasisStorageAttributes::StoreGradNiGradNj] =
         false; basisAttrMap[BasisStorageAttributes::StoreJxW]          = false;


                    // Set up the FE Basis Data Storage
                    cfeBasisDataStorage =
                      std::make_shared<CFEBDSOnTheFlyComputeDealii<ValueTypeBasisData,
                                                                   ValueTypeBasisData,
                                                                   memorySpace,
                                                                   dim>>(
                        d_efeBDH->getEnrichmentClassicalInterface()
                          ->getCFEBasisDofHandler(),
                        quadratureRuleAttributes,
                        basisAttrMap,
                        d_maxCellBlock,
                        d_linAlgOpContext);

                    cfeBasisDataStorage->evaluateBasisData(quadratureRuleAttributes,
                                                           basisAttrMap);
                  }
                else
                  {
                    BasisStorageAttributesBoolMap basisAttrMap;
                    basisAttrMap[BasisStorageAttributes::StoreValues]       =
         true; basisAttrMap[BasisStorageAttributes::StoreGradient]     = true;
                    basisAttrMap[BasisStorageAttributes::StoreHessian]      =
         false; basisAttrMap[BasisStorageAttributes::StoreOverlap]      = false;
                    basisAttrMap[BasisStorageAttributes::StoreGradNiGradNj] =
         false; basisAttrMap[BasisStorageAttributes::StoreJxW]          = false;


                    // Set up the FE Basis Data Storage
                    cfeBasisDataStorage =
                      std::make_shared<CFEBDSOnTheFlyComputeDealii<ValueTypeBasisData,
                                                                   ValueTypeBasisData,
                                                                   memorySpace,
                                                                   dim>>(
                        d_efeBDH->getEnrichmentClassicalInterface()
                          ->getCFEBasisDofHandler(),
                        quadratureRuleAttributes,
                        basisAttrMap,
                        d_maxCellBlock,
                        d_linAlgOpContext);

                    cfeBasisDataStorage->evaluateBasisData(quadratureRuleAttributes,
                                                           basisAttrMap);
                  }
              }
      */
      std::vector<size_type> nQuadPointsInCell(0);
      std::vector<size_type> cellStartIdsBasisJacobianInvQuadStorage(0);
      std::vector<size_type> cellStartIdsBasisHessianQuadStorage(0);
      EFEBDSOnTheFlyComputeDealiiInternal::
        storeValuesHRefinedSameQuadEveryCellBlocked<ValueTypeBasisCoeff,
                                                    ValueTypeBasisData,
                                                    memorySpace,
                                                    dim>(
          d_efeBDH,
          basisParaCellClassQuadStorage,
          basisEnrichQuadStorage,
          basisGradientParaCellClassQuadStorage,
          basisGradientEnrichQuadStorage,
          basisJacobianInvQuadStorage,
          basisHessianQuadStorage,
          quadratureRuleAttributes,
          d_quadratureRuleContainer,
          nQuadPointsInCell,
          cellStartIdsBasisJacobianInvQuadStorage,
          cellStartIdsBasisHessianQuadStorage,
          basisStorageAttributesBoolMap,
          BasisDataStorageDefaults<memorySpace>::CELL_BATCH_SIZE,
          d_linAlgOpContext,
          d_cfeBasisDataStorage == nullptr,
          d_calculateEnrichmentDataOnTheFly);

      if (basisStorageAttributesBoolMap
            .find(BasisStorageAttributes::StoreValues)
            ->second)
        {
          d_basisParaCellClassQuadStorage =
            std::move(basisParaCellClassQuadStorage);
          // refilled from the CFE storage before every use, so it can be the
          // shared buffer
          if (d_scratch != nullptr)
            d_basisParaCellClassQuadStorage = d_scratch->getClassValues();
          if (!d_calculateEnrichmentDataOnTheFly)
            d_basisEnrichQuadStorage = std::move(basisEnrichQuadStorage);
        }

      if (basisStorageAttributesBoolMap
            .find(BasisStorageAttributes::StoreGradient)
            ->second)
        {
          d_basisGradientParaCellClassQuadStorage =
            std::move(basisGradientParaCellClassQuadStorage);
          d_basisJacobianInvQuadStorage =
            std::move(basisJacobianInvQuadStorage);
          d_cellStartIdsBasisJacobianInvQuadStorage =
            cellStartIdsBasisJacobianInvQuadStorage;
          // the classical gradient comes from the CFE storage when there is
          // one, which never reads this block
          if (d_cfeBasisDataStorage == nullptr &&
              (d_maxCellBlock != 1 || d_calculateEnrichmentDataOnTheFly))
            {
              d_tmpGradientBlock = std::make_shared<Storage>(
                d_classialDofsInCell * nQuadPointsInCell[0] * dim *
                d_maxCellBlock);

              size_type       cumulativeOffset = 0;
              const size_type numCopies =
                (d_maxCellBlock != 1) ? d_maxCellBlock : 1;
              for (size_type iCell = 0; iCell < numCopies; ++iCell)
                {
                  const size_type nQuad = nQuadPointsInCell[0];
                  const size_type nDofs = d_classialDofsInCell;
                  linearAlgebra::blasLapack::stridedBlockCopy(
                    nQuad * dim,
                    d_classialDofsInCell,
                    d_classialDofsInCell,
                    0,
                    d_classialDofsInCell,
                    0,
                    d_basisGradientParaCellClassQuadStorage->data(),
                    d_tmpGradientBlock->data() + cumulativeOffset,
                    d_linAlgOpContext);

                  cumulativeOffset += nDofs * nQuad * dim;
                }
            }
          if (!d_useMemOptGradScratchSpace || d_calculateEnrichmentDataOnTheFly)
            {
              if (d_scratch != nullptr)
                {
                  d_basisGradientDataClass = d_scratch->getClassGradients();
                  if (d_basisGradientDataClass->size() <
                      d_classialDofsInCell * nQuadPointsInCell[0] * dim *
                        d_maxCellBlock)
                    d_basisGradientDataClass->resize(d_classialDofsInCell *
                                                     nQuadPointsInCell[0] *
                                                     dim * d_maxCellBlock);
                }
              else
                d_basisGradientDataClass = std::make_shared<Storage>(
                  d_classialDofsInCell * nQuadPointsInCell[0] * dim *
                  d_maxCellBlock);
            }
          if (!d_calculateEnrichmentDataOnTheFly)
            d_basisGradientEnrichQuadStorage =
              std::move(basisGradientEnrichQuadStorage);
        }
      if (basisStorageAttributesBoolMap
            .find(BasisStorageAttributes::StoreHessian)
            ->second)
        {
          d_basisHessianQuadStorage = std::move(basisHessianQuadStorage);
          d_cellStartIdsBasisHessianQuadStorage =
            cellStartIdsBasisHessianQuadStorage;
        }

      if (basisStorageAttributesBoolMap
            .find(BasisStorageAttributes::StoreOverlap)
            ->second)
        {
          utils::throwException<utils::InvalidArgument>(
            false,
            "Basis Overlap not implemented in EFEBDSOnTheFlyComputeDealii");
        }
      d_nQuadPointsIncell = nQuadPointsInCell;

      if (d_calculateEnrichmentDataOnTheFly && !d_nQuadPointsIncell.empty())
        {
          size_type maxEnrich = 0;
          for (auto nDofs : d_dofsInCell)
            maxEnrich = std::max(maxEnrich, nDofs - d_classialDofsInCell);

          if (basisStorageAttributesBoolMap
                .find(BasisStorageAttributes::StoreValues)
                ->second)
            {
              if (d_scratch != nullptr)
                {
                  d_basisEnrichScratch = d_scratch->getEnrichValues();
                  if (d_basisEnrichScratch->size() <
                      maxEnrich * d_nQuadPointsIncell[0] * d_maxCellBlock)
                    d_basisEnrichScratch->resize(
                      maxEnrich * d_nQuadPointsIncell[0] * d_maxCellBlock);
                }
              else
                d_basisEnrichScratch = std::make_shared<Storage>(
                  maxEnrich * d_nQuadPointsIncell[0] * d_maxCellBlock);
            }

          if (basisStorageAttributesBoolMap
                .find(BasisStorageAttributes::StoreGradient)
                ->second)
            {
              if (d_scratch != nullptr)
                {
                  d_basisGradientEnrichScratch =
                    d_scratch->getEnrichGradients();
                  if (d_basisGradientEnrichScratch->size() <
                      maxEnrich * d_nQuadPointsIncell[0] * dim * d_maxCellBlock)
                    d_basisGradientEnrichScratch->resize(
                      maxEnrich * d_nQuadPointsIncell[0] * dim *
                      d_maxCellBlock);
                }
              else
                d_basisGradientEnrichScratch = std::make_shared<Storage>(
                  maxEnrich * d_nQuadPointsIncell[0] * dim * d_maxCellBlock);
            }

          if (d_efeBDH->isOrthogonalized())
            {
              auto coeffsHost = d_efeBDH->getEnrichmentClassicalInterface()
                                  ->getClassicalComponentCoeffsInAllCellsOEFE();
              d_coeffsInAllCells.resize(coeffsHost.size());
              utils::MemoryTransfer<memorySpace, utils::MemorySpace::HOST>::
                copy(coeffsHost.size(),
                     d_coeffsInAllCells.data(),
                     coeffsHost.data());
            }
        }

      if (basisStorageAttributesBoolMap
            .find(BasisStorageAttributes::StoreGradNiGradNj)
            ->second)
        {
          utils::throwException<utils::InvalidArgument>(
            false,
            "Basis GradNiGradNj not implemented in EFEBDSOnTheFlyComputeDealii");
        }

      if (basisStorageAttributesBoolMap.find(BasisStorageAttributes::StoreJxW)
            ->second)
        {
          std::shared_ptr<
            typename BasisDataStorage<ValueTypeBasisData, memorySpace>::StorageReal>
            jxwQuadStorage;

          const std::vector<double> &jxwVec =
            d_quadratureRuleContainer->getJxW();
          jxwQuadStorage =
            std::make_shared<typename BasisDataStorage<ValueTypeBasisData,
                                                       memorySpace>::StorageReal>(
              jxwVec.size());

          utils::MemoryTransfer<memorySpace, utils::MemorySpace::HOST>::copy(
            jxwVec.size(), jxwQuadStorage->data(), jxwVec.data());

          d_JxWStorage = std::move(jxwQuadStorage);
        }
    }

    template <typename ValueTypeBasisCoeff,
              typename ValueTypeBasisData,
              dftefe::utils::MemorySpace memorySpace,
              size_type                  dim>
    void
    EFEBDSOnTheFlyComputeDealii<ValueTypeBasisCoeff,
                                ValueTypeBasisData,
                                memorySpace,
                                dim>::
      evaluateBasisData(
        const quadrature::QuadratureRuleAttributes &quadratureRuleAttributes,
        std::shared_ptr<const quadrature::QuadratureRuleContainer>
                                            quadratureRuleContainer,
        const BasisStorageAttributesBoolMap basisStorageAttributesBoolMap)
    {
      d_evaluateBasisData = true;
      utils::throwException<utils::InvalidArgument>(
        d_quadratureRuleAttributes == quadratureRuleAttributes,
        "Incorrect quadratureRuleAttributes given.");
      /**
       * @note We assume a linear mapping from the reference cell
       * to the real cell.
       */
      LinearCellMappingDealii<dim> linearCellMappingDealii;

      quadrature::QuadratureFamily quadFamily =
        quadratureRuleAttributes.getQuadratureFamily();

      if (quadFamily == quadrature::QuadratureFamily::GAUSS_SUBDIVIDED ||
          quadFamily == quadrature::QuadratureFamily::GAUSS ||
          quadFamily == quadrature::QuadratureFamily::GLL)
        d_quadratureRuleContainer = quadratureRuleContainer;
      else
        utils::throwException<utils::InvalidArgument>(
          false,
          "Incorrect arguments given for this Quadrature family. On the fly computation is not available for non-uniform quadrature rule in cells.");

      // checked once here, not in the getBasis*DataInCellRange hot loop
      utils::throwException(
        d_cfeBasisDataStorage == nullptr ||
          d_cfeBasisDataStorage->getQuadratureRuleContainer() ==
            d_quadratureRuleContainer,
        "The cfeBasisDataStorage given to EFEBDSOnTheFlyComputeDealii was evaluated on a different QuadratureRuleContainer.");

      std::shared_ptr<
        typename BasisDataStorage<ValueTypeBasisData, memorySpace>::Storage>
        basisParaCellClassQuadStorage;
      std::shared_ptr<
        typename BasisDataStorage<ValueTypeBasisData, memorySpace>::Storage>
        basisGradientParaCellClassQuadStorage;
      std::shared_ptr<
        typename BasisDataStorage<ValueTypeBasisData, memorySpace>::Storage>
        basisJacobianInvQuadStorage;
      std::shared_ptr<
        typename BasisDataStorage<ValueTypeBasisData, memorySpace>::Storage>
        basisHessianQuadStorage;
      std::shared_ptr<
        typename BasisDataStorage<ValueTypeBasisData, memorySpace>::Storage>
        basisGradientEnrichQuadStorage;
      std::shared_ptr<
        typename BasisDataStorage<ValueTypeBasisData, memorySpace>::Storage>
        basisEnrichQuadStorage;

      std::vector<size_type> nQuadPointsInCell(0);
      std::vector<size_type> cellStartIdsBasisJacobianInvQuadStorage(0);
      std::vector<size_type> cellStartIdsBasisHessianQuadStorage(0);

      // std::shared_ptr<FEBasisDataStorage<ValueTypeBasisData, memorySpace>>
      //   cfeBasisDataStorage = nullptr;
      /*
            if (d_efeBDH->isOrthogonalized())
              {
                if (!(basisStorageAttributesBoolMap
                        .find(BasisStorageAttributes::StoreGradient)
                        ->second ||
                      basisStorageAttributesBoolMap
                        .find(BasisStorageAttributes::StoreGradNiGradNj)
                        ->second))
                  {
                    BasisStorageAttributesBoolMap basisAttrMap;
                    basisAttrMap[BasisStorageAttributes::StoreValues]       =
         true; basisAttrMap[BasisStorageAttributes::StoreGradient]     = false;
                    basisAttrMap[BasisStorageAttributes::StoreHessian]      =
         false; basisAttrMap[BasisStorageAttributes::StoreOverlap]      = false;
                    basisAttrMap[BasisStorageAttributes::StoreGradNiGradNj] =
         false; basisAttrMap[BasisStorageAttributes::StoreJxW]          = false;


                    // Set up the FE Basis Data Storage
                    // In HOST !!
                    cfeBasisDataStorage =
                      std::make_shared<CFEBDSOnTheFlyComputeDealii<ValueTypeBasisData,
                                                                   ValueTypeBasisData,
                                                                   memorySpace,
                                                                   dim>>(
                        d_efeBDH->getEnrichmentClassicalInterface()
                          ->getCFEBasisDofHandler(),
                        quadratureRuleAttributes,
                        basisAttrMap,
                        d_maxCellBlock,
                        d_linAlgOpContext);

                    cfeBasisDataStorage->evaluateBasisData(quadratureRuleAttributes,
                                                           d_quadratureRuleContainer,
                                                           basisAttrMap);
                  }
                else if (!(basisStorageAttributesBoolMap
                             .find(BasisStorageAttributes::StoreValues)
                             ->second ||
                           basisStorageAttributesBoolMap
                             .find(BasisStorageAttributes::StoreOverlap)
                             ->second))
                  {
                    BasisStorageAttributesBoolMap basisAttrMap;
                    basisAttrMap[BasisStorageAttributes::StoreValues]       =
         false; basisAttrMap[BasisStorageAttributes::StoreGradient]     = true;
                    basisAttrMap[BasisStorageAttributes::StoreHessian]      =
         false; basisAttrMap[BasisStorageAttributes::StoreOverlap]      = false;
                    basisAttrMap[BasisStorageAttributes::StoreGradNiGradNj] =
         false; basisAttrMap[BasisStorageAttributes::StoreJxW]          = false;


                    // Set up the FE Basis Data Storage
                    cfeBasisDataStorage =
                      std::make_shared<CFEBDSOnTheFlyComputeDealii<ValueTypeBasisData,
                                                                   ValueTypeBasisData,
                                                                   memorySpace,
                                                                   dim>>(
                        d_efeBDH->getEnrichmentClassicalInterface()
                          ->getCFEBasisDofHandler(),
                        quadratureRuleAttributes,
                        basisAttrMap,
                        d_maxCellBlock,
                        d_linAlgOpContext);

                    cfeBasisDataStorage->evaluateBasisData(quadratureRuleAttributes,
                                                           d_quadratureRuleContainer,
                                                           basisAttrMap);
                  }
                else
                  {
                    BasisStorageAttributesBoolMap basisAttrMap;
                    basisAttrMap[BasisStorageAttributes::StoreValues]       =
         true; basisAttrMap[BasisStorageAttributes::StoreGradient]     = true;
                    basisAttrMap[BasisStorageAttributes::StoreHessian]      =
         false; basisAttrMap[BasisStorageAttributes::StoreOverlap]      = false;
                    basisAttrMap[BasisStorageAttributes::StoreGradNiGradNj] =
         false; basisAttrMap[BasisStorageAttributes::StoreJxW]          = false;


                    // Set up the FE Basis Data Storage
                    cfeBasisDataStorage =
                      std::make_shared<CFEBDSOnTheFlyComputeDealii<ValueTypeBasisData,
                                                                   ValueTypeBasisData,
                                                                   memorySpace,
                                                                   dim>>(
                        d_efeBDH->getEnrichmentClassicalInterface()
                          ->getCFEBasisDofHandler(),
                        quadratureRuleAttributes,
                        basisAttrMap,
                        d_maxCellBlock,
                        d_linAlgOpContext);

                    cfeBasisDataStorage->evaluateBasisData(quadratureRuleAttributes,
                                                           d_quadratureRuleContainer,
                                                           basisAttrMap);
                  }
              }
      */
      EFEBDSOnTheFlyComputeDealiiInternal::
        storeValuesHRefinedSameQuadEveryCellBlocked<ValueTypeBasisCoeff,
                                                    ValueTypeBasisData,
                                                    memorySpace,
                                                    dim>(
          d_efeBDH,
          basisParaCellClassQuadStorage,
          basisEnrichQuadStorage,
          basisGradientParaCellClassQuadStorage,
          basisGradientEnrichQuadStorage,
          basisJacobianInvQuadStorage,
          basisHessianQuadStorage,
          quadratureRuleAttributes,
          d_quadratureRuleContainer,
          nQuadPointsInCell,
          cellStartIdsBasisJacobianInvQuadStorage,
          cellStartIdsBasisHessianQuadStorage,
          basisStorageAttributesBoolMap,
          BasisDataStorageDefaults<memorySpace>::CELL_BATCH_SIZE,
          d_linAlgOpContext,
          d_cfeBasisDataStorage == nullptr,
          d_calculateEnrichmentDataOnTheFly);

      if (basisStorageAttributesBoolMap
            .find(BasisStorageAttributes::StoreValues)
            ->second)
        {
          d_basisParaCellClassQuadStorage =
            std::move(basisParaCellClassQuadStorage);
          // refilled from the CFE storage before every use, so it can be the
          // shared buffer
          if (d_scratch != nullptr)
            d_basisParaCellClassQuadStorage = d_scratch->getClassValues();
          if (!d_calculateEnrichmentDataOnTheFly)
            d_basisEnrichQuadStorage = std::move(basisEnrichQuadStorage);
        }

      if (basisStorageAttributesBoolMap
            .find(BasisStorageAttributes::StoreGradient)
            ->second)
        {
          d_basisGradientParaCellClassQuadStorage =
            std::move(basisGradientParaCellClassQuadStorage);
          d_basisJacobianInvQuadStorage =
            std::move(basisJacobianInvQuadStorage);
          d_cellStartIdsBasisJacobianInvQuadStorage =
            cellStartIdsBasisJacobianInvQuadStorage;
          // the classical gradient comes from the CFE storage when there is
          // one, which never reads this block
          if (d_cfeBasisDataStorage == nullptr &&
              (d_maxCellBlock != 1 || d_calculateEnrichmentDataOnTheFly))
            {
              d_tmpGradientBlock = std::make_shared<Storage>(
                d_classialDofsInCell * nQuadPointsInCell[0] * dim *
                d_maxCellBlock);

              size_type       cumulativeOffset = 0;
              const size_type numCopies =
                (d_maxCellBlock != 1) ? d_maxCellBlock : 1;
              for (size_type iCell = 0; iCell < numCopies; ++iCell)
                {
                  const size_type nQuad = nQuadPointsInCell[0];
                  const size_type nDofs = d_classialDofsInCell;
                  linearAlgebra::blasLapack::stridedBlockCopy(
                    nQuad * dim,
                    d_classialDofsInCell,
                    d_classialDofsInCell,
                    0,
                    d_classialDofsInCell,
                    0,
                    d_basisGradientParaCellClassQuadStorage->data(),
                    d_tmpGradientBlock->data() + cumulativeOffset,
                    d_linAlgOpContext);

                  cumulativeOffset += nDofs * nQuad * dim;
                }
            }
          if (!d_useMemOptGradScratchSpace || d_calculateEnrichmentDataOnTheFly)
            {
              if (d_scratch != nullptr)
                {
                  d_basisGradientDataClass = d_scratch->getClassGradients();
                  if (d_basisGradientDataClass->size() <
                      d_classialDofsInCell * nQuadPointsInCell[0] * dim *
                        d_maxCellBlock)
                    d_basisGradientDataClass->resize(d_classialDofsInCell *
                                                     nQuadPointsInCell[0] *
                                                     dim * d_maxCellBlock);
                }
              else
                d_basisGradientDataClass = std::make_shared<Storage>(
                  d_classialDofsInCell * nQuadPointsInCell[0] * dim *
                  d_maxCellBlock);
            }
          if (!d_calculateEnrichmentDataOnTheFly)
            d_basisGradientEnrichQuadStorage =
              std::move(basisGradientEnrichQuadStorage);
        }

      if (basisStorageAttributesBoolMap
            .find(BasisStorageAttributes::StoreHessian)
            ->second)
        {
          d_basisHessianQuadStorage = std::move(basisHessianQuadStorage);
          d_cellStartIdsBasisHessianQuadStorage =
            cellStartIdsBasisHessianQuadStorage;
        }

      d_nQuadPointsIncell = nQuadPointsInCell;

      if (d_calculateEnrichmentDataOnTheFly && !d_nQuadPointsIncell.empty())
        {
          size_type maxEnrich = 0;
          for (auto nDofs : d_dofsInCell)
            maxEnrich = std::max(maxEnrich, nDofs - d_classialDofsInCell);

          if (basisStorageAttributesBoolMap
                .find(BasisStorageAttributes::StoreValues)
                ->second)
            {
              if (d_scratch != nullptr)
                {
                  d_basisEnrichScratch = d_scratch->getEnrichValues();
                  if (d_basisEnrichScratch->size() <
                      maxEnrich * d_nQuadPointsIncell[0] * d_maxCellBlock)
                    d_basisEnrichScratch->resize(
                      maxEnrich * d_nQuadPointsIncell[0] * d_maxCellBlock);
                }
              else
                d_basisEnrichScratch = std::make_shared<Storage>(
                  maxEnrich * d_nQuadPointsIncell[0] * d_maxCellBlock);
            }

          if (basisStorageAttributesBoolMap
                .find(BasisStorageAttributes::StoreGradient)
                ->second)
            {
              if (d_scratch != nullptr)
                {
                  d_basisGradientEnrichScratch =
                    d_scratch->getEnrichGradients();
                  if (d_basisGradientEnrichScratch->size() <
                      maxEnrich * d_nQuadPointsIncell[0] * dim * d_maxCellBlock)
                    d_basisGradientEnrichScratch->resize(
                      maxEnrich * d_nQuadPointsIncell[0] * dim *
                      d_maxCellBlock);
                }
              else
                d_basisGradientEnrichScratch = std::make_shared<Storage>(
                  maxEnrich * d_nQuadPointsIncell[0] * dim * d_maxCellBlock);
            }

          if (d_efeBDH->isOrthogonalized())
            {
              auto coeffsHost = d_efeBDH->getEnrichmentClassicalInterface()
                                  ->getClassicalComponentCoeffsInAllCellsOEFE();
              d_coeffsInAllCells.resize(coeffsHost.size());
              utils::MemoryTransfer<memorySpace, utils::MemorySpace::HOST>::
                copy(coeffsHost.size(),
                     d_coeffsInAllCells.data(),
                     coeffsHost.data());
            }
        }

      if (basisStorageAttributesBoolMap
            .find(BasisStorageAttributes::StoreGradNiGradNj)
            ->second)
        {
          utils::throwException<utils::InvalidArgument>(
            false,
            "Basis GradNiGradNj not implemented in EFEBDSOnTheFlyComputeDealii");
        }

      if (basisStorageAttributesBoolMap.find(BasisStorageAttributes::StoreJxW)
            ->second)
        {
          std::shared_ptr<
            typename BasisDataStorage<ValueTypeBasisData, memorySpace>::StorageReal>
            jxwQuadStorage;

          const std::vector<double> &jxwVec =
            d_quadratureRuleContainer->getJxW();
          jxwQuadStorage =
            std::make_shared<typename BasisDataStorage<ValueTypeBasisData,
                                                       memorySpace>::StorageReal>(
              jxwVec.size());

          utils::MemoryTransfer<memorySpace, utils::MemorySpace::HOST>::copy(
            jxwVec.size(), jxwQuadStorage->data(), jxwVec.data());

          d_JxWStorage = std::move(jxwQuadStorage);
        }
    }


    template <typename ValueTypeBasisCoeff,
              typename ValueTypeBasisData,
              dftefe::utils::MemorySpace memorySpace,
              size_type                  dim>
    void
    EFEBDSOnTheFlyComputeDealii<ValueTypeBasisCoeff,
                                ValueTypeBasisData,
                                memorySpace,
                                dim>::
      evaluateBasisData(
        const quadrature::QuadratureRuleAttributes &quadratureRuleAttributes,
        std::vector<std::shared_ptr<const quadrature::QuadratureRule>>
                                            quadratureRuleVec,
        const BasisStorageAttributesBoolMap basisStorageAttributesBoolMap)
    {
      utils::throwException<utils::InvalidArgument>(
        false,
        "On the fly computation is not available for non-uniform quadrature rule in cells.");
    }

    template <typename ValueTypeBasisCoeff,
              typename ValueTypeBasisData,
              dftefe::utils::MemorySpace memorySpace,
              size_type                  dim>
    void
    EFEBDSOnTheFlyComputeDealii<ValueTypeBasisCoeff,
                                ValueTypeBasisData,
                                memorySpace,
                                dim>::
      evaluateBasisData(
        const quadrature::QuadratureRuleAttributes &quadratureRuleAttributes,
        std::shared_ptr<const quadrature::QuadratureRule>
          baseQuadratureRuleAdaptive,
        std::vector<std::shared_ptr<const utils::ScalarSpatialFunctionReal>>
          &                                 functions,
        const std::vector<double> &         absoluteTolerances,
        const std::vector<double> &         relativeTolerances,
        const std::vector<double> &         integralThresholds,
        const double                        smallestCellVolume,
        const size_type                     maxRecursion,
        const BasisStorageAttributesBoolMap basisStorageAttributesBoolMap)
    {
      utils::throwException<utils::InvalidArgument>(
        false,
        "On the fly computation is not available for non-uniform/adaptive quadrature rule in cells.");
    }

    //------------------OTHER FNS -----------------------------

    template <typename ValueTypeBasisCoeff,
              typename ValueTypeBasisData,
              dftefe::utils::MemorySpace memorySpace,
              size_type                  dim>
    const typename BasisDataStorage<ValueTypeBasisData, memorySpace>::Storage &
    EFEBDSOnTheFlyComputeDealii<ValueTypeBasisCoeff,
                                ValueTypeBasisData,
                                memorySpace,
                                dim>::getBasisDataInAllCells() const
    {
      utils::throwException(
        false,
        "getBasisDataInAllCells() is not implemented in EFEBDSOnTheFlyComputeDealii");
      return *d_tmpGradientBlock;
    }

    template <typename ValueTypeBasisCoeff,
              typename ValueTypeBasisData,
              dftefe::utils::MemorySpace memorySpace,
              size_type                  dim>
    const typename BasisDataStorage<ValueTypeBasisData, memorySpace>::Storage &
    EFEBDSOnTheFlyComputeDealii<ValueTypeBasisCoeff,
                                ValueTypeBasisData,
                                memorySpace,
                                dim>::getBasisGradientDataInAllCells() const
    {
      utils::throwException(
        false,
        "getBasisGradientDataInAllCells() is not implemented in EFEBDSOnTheFlyComputeDealii");
      // typename BasisDataStorage<ValueTypeBasisData, memorySpace>::Storage
      // dummy(
      //   0);
      return *d_tmpGradientBlock;
    }

    template <typename ValueTypeBasisCoeff,
              typename ValueTypeBasisData,
              dftefe::utils::MemorySpace memorySpace,
              size_type                  dim>
    const typename BasisDataStorage<ValueTypeBasisData, memorySpace>::Storage &
    EFEBDSOnTheFlyComputeDealii<ValueTypeBasisCoeff,
                                ValueTypeBasisData,
                                memorySpace,
                                dim>::getBasisHessianDataInAllCells() const
    {
      utils::throwException(
        d_evaluateBasisData,
        "Cannot call function before calling evaluateBasisData()");

      utils::throwException(
        d_basisStorageAttributesBoolMap
          .find(BasisStorageAttributes::StoreHessian)
          ->second,
        "Basis Hessians are not evaluated for the given QuadratureRuleAttributes");
      return *(d_basisHessianQuadStorage);
    }

    template <typename ValueTypeBasisCoeff,
              typename ValueTypeBasisData,
              dftefe::utils::MemorySpace memorySpace,
              size_type                  dim>
    const typename BasisDataStorage<ValueTypeBasisData, memorySpace>::StorageReal &
    EFEBDSOnTheFlyComputeDealii<ValueTypeBasisCoeff,
                                ValueTypeBasisData,
                                memorySpace,
                                dim>::getJxWInAllCells() const
    {
      utils::throwException(
        d_evaluateBasisData,
        "Cannot call function before calling evaluateBasisData()");

      utils::throwException(
        d_basisStorageAttributesBoolMap.find(BasisStorageAttributes::StoreJxW)
          ->second,
        "JxW values are not stored for the given QuadratureRuleAttributes");
      return *(d_JxWStorage);
    }


    template <typename ValueTypeBasisCoeff,
              typename ValueTypeBasisData,
              dftefe::utils::MemorySpace memorySpace,
              size_type                  dim>
    typename BasisDataStorage<ValueTypeBasisData, memorySpace>::Storage
    EFEBDSOnTheFlyComputeDealii<ValueTypeBasisCoeff,
                                ValueTypeBasisData,
                                memorySpace,
                                dim>::getBasisDataInCell(const size_type cellId)
      const
    {
      utils::throwException(
        d_evaluateBasisData,
        "Cannot call function before calling evaluateBasisData()");

      utils::throwException(
        d_basisStorageAttributesBoolMap
          .find(BasisStorageAttributes::StoreValues)
          ->second,
        "Basis values are not evaluated for the given QuadratureRuleAttributes");

      std::pair<size_type, size_type> cellPair(cellId, cellId + 1);

      const std::vector<size_type> &nQuadPointsInCell = d_nQuadPointsIncell;
      const size_type               sizeToCopy =
        nQuadPointsInCell[cellId] * d_dofsInCell[cellId];
      typename BasisDataStorage<ValueTypeBasisData, memorySpace>::Storage
        returnValue(sizeToCopy);
      getBasisDataInCellRange(cellPair, returnValue);

      return returnValue;
    }

    template <typename ValueTypeBasisCoeff,
              typename ValueTypeBasisData,
              dftefe::utils::MemorySpace memorySpace,
              size_type                  dim>
    void
    EFEBDSOnTheFlyComputeDealii<
      ValueTypeBasisCoeff,
      ValueTypeBasisData,
      memorySpace,
      dim>::getBasisDataInCellRange(std::pair<size_type, size_type> cellRange,
                                    Storage &basisData) const
    {
      utils::throwException(
        d_evaluateBasisData == true,
        "Cannot call function before calling evaluateBasisData()");

      utils::throwException(
        d_basisStorageAttributesBoolMap
          .find(BasisStorageAttributes::StoreValues)
          ->second,
        "Basis values are not evaluated for the given QuadratureRuleAttributes");

      if (d_scratch != nullptr)
        d_scratch->acquireStorageScratch(this, d_linAlgOpContext);

      // size_type cumulativeOffsetEnrichQuad = 0;
      // for (size_type cellId = 0; cellId < cellRange.first; cellId++)
      //   {
      //     cumulativeOffsetEnrichQuad +=
      //       (d_dofsInCell[cellId] - d_classialDofsInCell) *
      //       d_nQuadPointsIncell[cellId];
      //   }
      // size_type cumulativeOffset = 0;
      // for (size_type cellId = cellRange.first; cellId < cellRange.second;
      //      cellId++)
      //   {
      //     for (size_type quadId = 0; quadId < d_nQuadPointsIncell[cellId];
      //          quadId++)
      //       {
      //         basisData.template copyFrom<memorySpace>(
      //           d_basisParaCellClassQuadStorage->data(),
      //           d_classialDofsInCell,
      //           d_classialDofsInCell * quadId,
      //           cumulativeOffset + d_dofsInCell[cellId] * quadId);

      //         if (d_dofsInCell[cellId] - d_classialDofsInCell > 0)
      //           basisData.template copyFrom<memorySpace>(
      //             d_basisEnrichQuadStorage->data(),
      //             d_dofsInCell[cellId] - d_classialDofsInCell,
      //             cumulativeOffsetEnrichQuad +
      //               (d_dofsInCell[cellId] - d_classialDofsInCell) * quadId,
      //             cumulativeOffset + d_dofsInCell[cellId] * quadId +
      //               d_classialDofsInCell);
      //       }
      //     cumulativeOffset +=
      //       d_dofsInCell[cellId] * d_nQuadPointsIncell[cellId];
      //     cumulativeOffsetEnrichQuad +=
      //       (d_dofsInCell[cellId] - d_classialDofsInCell) *
      //       d_nQuadPointsIncell[cellId];
      //   }

      size_type cumulativeOffsetEnrichQuad = 0;
      for (size_type cellId = 0; cellId < cellRange.first; cellId++)
        {
          cumulativeOffsetEnrichQuad +=
            (d_dofsInCell[cellId] - d_classialDofsInCell) *
            d_nQuadPointsIncell[cellId];
        }
      // size_type cumulativeOffset = 0;
      // for (size_type cellId = cellRange.first; cellId < cellRange.second;
      // cellId++)
      // {
      //     const size_type nQuad     = d_nQuadPointsIncell[cellId];
      //     const size_type nDofs     = d_dofsInCell[cellId];
      //     const size_type nEnriched = nDofs - d_classialDofsInCell;
      //
      //     linearAlgebra::blasLapack::stridedBlockCopy(
      //         nQuad, d_classialDofsInCell, d_classialDofsInCell, 0,
      //         nDofs, 0,
      //         d_basisParaCellClassQuadStorage->data(),
      //         basisData.data() + cumulativeOffset, d_linAlgOpContext);
      //
      //     if (nEnriched > 0)
      //       linearAlgebra::blasLapack::stridedBlockCopy(
      //           nQuad, nEnriched, nEnriched, 0, nDofs, d_classialDofsInCell,
      //           d_basisEnrichQuadStorage->data() +
      //           cumulativeOffsetEnrichQuad, basisData.data() +
      //           cumulativeOffset, d_linAlgOpContext);
      //
      //     cumulativeOffset           += nDofs * nQuad;
      //     cumulativeOffsetEnrichQuad += nEnriched * nQuad;
      // }

      const size_type numBatch = cellRange.second - cellRange.first;

      DFTEFE_AssertWithMsg(
        d_dofsInCell.size() >= cellRange.second &&
          d_nQuadPointsIncell.size() >= cellRange.second,
        "getBasisDataInCellRange in EFEBDSOnTheFlyComputeDealii was asked for "
        "cells [" +
          std::to_string(cellRange.first) + ", " +
          std::to_string(cellRange.second) + ") but d_dofsInCell holds " +
          std::to_string(d_dofsInCell.size()) +
          " entries and d_nQuadPointsIncell holds " +
          std::to_string(d_nQuadPointsIncell.size()) +
          ". One of them was not filled for this quadrature.");

      size_type basisDataSizeNeeded = 0;
      for (size_type cellId = cellRange.first; cellId < cellRange.second;
           cellId++)
        basisDataSizeNeeded +=
          d_dofsInCell[cellId] * d_nQuadPointsIncell[cellId];

      DFTEFE_AssertWithMsg(
        basisData.size() >= basisDataSizeNeeded,
        "getBasisDataInCellRange in EFEBDSOnTheFlyComputeDealii was given a "
        "buffer of " +
          std::to_string(basisData.size()) + " for cells [" +
          std::to_string(cellRange.first) + ", " +
          std::to_string(cellRange.second) + "), which needs " +
          std::to_string(basisDataSizeNeeded) +
          " (dofsInCell[" + std::to_string(cellRange.first) + "]=" +
          std::to_string(d_dofsInCell[cellRange.first]) +
          ", nQuadPointsIncell[" + std::to_string(cellRange.first) + "]=" +
          std::to_string(d_nQuadPointsIncell[cellRange.first]) +
          "). The caller sized it from its own dofs-per-cell and quadrature "
          "counts, so those disagree with this basis data storage.");

      const bool classFromCfe = d_cfeBasisDataStorage != nullptr;
      if (classFromCfe)
        {
          size_type classSize = 0;
          for (size_type cellId = cellRange.first; cellId < cellRange.second;
               cellId++)
            classSize += d_nQuadPointsIncell[cellId] * d_classialDofsInCell;
          if (d_basisParaCellClassQuadStorage == nullptr)
            d_basisParaCellClassQuadStorage =
              std::make_shared<Storage>(classSize);
          else if (d_basisParaCellClassQuadStorage->size() < classSize)
            d_basisParaCellClassQuadStorage->resize(classSize);
          d_cfeBasisDataStorage->getBasisDataInCellRange(
            cellRange, *d_basisParaCellClassQuadStorage);
        }

      std::vector<size_type> batchStrideSrcClass(numBatch, 0);
      std::vector<size_type> batchStrideDst(numBatch);
      std::vector<size_type> batchVecSize(numBatch);
      std::vector<size_type> batchNumVecClass(numBatch, d_classialDofsInCell);
      std::vector<size_type> batchSrcLDClass(numBatch, d_classialDofsInCell);
      std::vector<size_type> batchSrcStartClass(numBatch, 0);
      std::vector<size_type> batchDstLD(numBatch);
      std::vector<size_type> batchDstStartClass(numBatch, 0);
      std::vector<size_type> batchStrideSrcEnrich(numBatch);
      std::vector<size_type> batchNumVecEnrich(numBatch);
      std::vector<size_type> batchSrcLDEnrich(numBatch);
      std::vector<size_type> batchSrcStartEnrich(numBatch, 0);
      std::vector<size_type> batchDstStartEnrich(numBatch,
                                                 d_classialDofsInCell);

      for (size_type ibatch = 0; ibatch < numBatch; ++ibatch)
        {
          const size_type cellId       = cellRange.first + ibatch;
          const size_type nQuad        = d_nQuadPointsIncell[cellId];
          const size_type nDofs        = d_dofsInCell[cellId];
          const size_type nEnriched    = nDofs - d_classialDofsInCell;
          batchVecSize[ibatch]         = nQuad;
          batchDstLD[ibatch]           = nDofs;
          batchStrideDst[ibatch]       = nDofs * nQuad;
          // zero pins the parametric cell; a fetched range advances per cell
          if (classFromCfe)
            batchStrideSrcClass[ibatch] = nQuad * d_classialDofsInCell;
          batchNumVecEnrich[ibatch]    = nEnriched;
          batchSrcLDEnrich[ibatch]     = nEnriched;
          batchStrideSrcEnrich[ibatch] = nEnriched * nQuad;
        }

      linearAlgebra::blasLapack::varBatchedStridedBlockCopy(
        numBatch,
        batchStrideSrcClass.data(),
        batchStrideDst.data(),
        batchVecSize.data(),
        batchNumVecClass.data(),
        batchSrcLDClass.data(),
        batchSrcStartClass.data(),
        batchDstLD.data(),
        batchDstStartClass.data(),
        d_basisParaCellClassQuadStorage->data(),
        basisData.data(),
        d_linAlgOpContext);

      if (!d_calculateEnrichmentDataOnTheFly)
        {
          linearAlgebra::blasLapack::varBatchedStridedBlockCopy(
            numBatch,
            batchStrideSrcEnrich.data(),
            batchStrideDst.data(),
            batchVecSize.data(),
            batchNumVecEnrich.data(),
            batchSrcLDEnrich.data(),
            batchSrcStartEnrich.data(),
            batchDstLD.data(),
            batchDstStartEnrich.data(),
            d_basisEnrichQuadStorage->data() + cumulativeOffsetEnrichQuad,
            basisData.data(),
            d_linAlgOpContext);
        }
      else
        {
          size_type maxEnrich = 0;
          for (size_type cellId = cellRange.first; cellId < cellRange.second;
               cellId++)
            maxEnrich = std::max(maxEnrich,
                                 d_dofsInCell[cellId] - d_classialDofsInCell);
          const size_type enrichScratchSizeNeeded =
            maxEnrich * d_nQuadPointsIncell[0] * numBatch;
          if (d_basisEnrichScratch->size() < enrichScratchSizeNeeded)
            d_basisEnrichScratch->resize(enrichScratchSizeNeeded);

          d_efeBDH->getEnrichmentClassicalInterface()
            ->getEnrichmentValuesInCellRangeAtQuadPts(
              *d_quadratureRuleContainer,
              d_basisEnrichScratch->data(),
              d_linAlgOpContext,
              cellRange);

          if (d_efeBDH->isOrthogonalized())
            {
              size_type cumulativeCoeffsOffset = 0;
              for (size_type c = 0; c < cellRange.first; c++)
                {
                  DFTEFE_AssertWithMsg(
                    d_dofsInCell[c] >= d_classialDofsInCell,
                    "[EFEBDS] cell " + std::to_string(c) + " has " +
                      std::to_string(d_dofsInCell[c]) +
                      " dofs, below the classical count " +
                      std::to_string(d_classialDofsInCell) +
                      ", so the enrichment count underflows.");
                  cumulativeCoeffsOffset +=
                    (d_dofsInCell[c] - d_classialDofsInCell) *
                    d_classialDofsInCell;
                }

              std::vector<size_type> mSizes(numBatch, 0);
              std::vector<size_type> nSizes(numBatch, 0);
              std::vector<size_type> kSizes(numBatch, 0);
              std::vector<size_type> ldaSizes(numBatch, 0);
              std::vector<size_type> ldbSizes(numBatch, 0);
              std::vector<size_type> ldcSizes(numBatch, 0);
              std::vector<size_type> strideA(numBatch, 0);
              std::vector<size_type> strideB(numBatch, 0);
              std::vector<size_type> strideC(numBatch, 0);
              std::vector<char>      transA(numBatch, 'N');
              std::vector<char>      transB(numBatch, 'N');

              for (size_type iCell = 0; iCell < numBatch; ++iCell)
                {
                  const size_type nEnrich = batchNumVecEnrich[iCell];
                  const size_type nQuad   = batchVecSize[iCell];
                  mSizes[iCell]           = nEnrich;
                  nSizes[iCell]           = nQuad;
                  kSizes[iCell]           = d_classialDofsInCell;
                  ldaSizes[iCell]         = nEnrich;
                  ldbSizes[iCell]         = d_classialDofsInCell;
                  ldcSizes[iCell]         = nEnrich;
                  strideA[iCell]          = nEnrich * d_classialDofsInCell;
                  strideB[iCell]          = 0;
                  strideC[iCell]          = nEnrich * nQuad;
                }

              DFTEFE_AssertWithMsg(
                d_coeffsInAllCells.size() >= cumulativeCoeffsOffset,
                "[EFEBDS gemm] coeffs offset " +
                  std::to_string(cumulativeCoeffsOffset) +
                  " is past the end of d_coeffsInAllCells (" +
                  std::to_string(d_coeffsInAllCells.size()) + ").");
              DFTEFE_AssertWithMsg(
                d_basisEnrichScratch != nullptr &&
                  d_basisParaCellClassQuadStorage != nullptr,
                "[EFEBDS gemm] a gemm operand storage is null: "
                "basisEnrichScratch=" +
                  std::to_string(d_basisEnrichScratch != nullptr) +
                  " basisParaCellClassQuadStorage=" +
                  std::to_string(d_basisParaCellClassQuadStorage != nullptr) +
                  ".");
              linearAlgebra::blasLapack::gemmStridedVarBatched<
                ValueTypeBasisData,
                ValueTypeBasisData,
                memorySpace>(numBatch,
                             transA.data(),
                             transB.data(),
                             strideA.data(),
                             strideB.data(),
                             strideC.data(),
                             mSizes.data(),
                             nSizes.data(),
                             kSizes.data(),
                             (ValueTypeBasisData)-1.0,
                             d_coeffsInAllCells.data() + cumulativeCoeffsOffset,
                             ldaSizes.data(),
                             d_basisParaCellClassQuadStorage->data(),
                             ldbSizes.data(),
                             (ValueTypeBasisData)1.0,
                             d_basisEnrichScratch->data(),
                             ldcSizes.data(),
                             d_linAlgOpContext);
            }

          linearAlgebra::blasLapack::varBatchedStridedBlockCopy(
            numBatch,
            batchStrideSrcEnrich.data(),
            batchStrideDst.data(),
            batchVecSize.data(),
            batchNumVecEnrich.data(),
            batchSrcLDEnrich.data(),
            batchSrcStartEnrich.data(),
            batchDstLD.data(),
            batchDstStartEnrich.data(),
            d_basisEnrichScratch->data(),
            basisData.data(),
            d_linAlgOpContext);
        }

      if (d_scratch != nullptr)
        d_scratch->releaseStorageScratch();
    }

    template <typename ValueTypeBasisCoeff,
              typename ValueTypeBasisData,
              dftefe::utils::MemorySpace memorySpace,
              size_type                  dim>
    typename BasisDataStorage<ValueTypeBasisData, memorySpace>::Storage
    EFEBDSOnTheFlyComputeDealii<ValueTypeBasisCoeff,
                                ValueTypeBasisData,
                                memorySpace,
                                dim>::getBasisGradientDataInCell(const size_type
                                                                   cellId) const
    {
      utils::throwException(
        d_evaluateBasisData,
        "Cannot call function before calling evaluateBasisData()");

      utils::throwException(
        d_basisStorageAttributesBoolMap
          .find(BasisStorageAttributes::StoreGradient)
          ->second,
        "Basis gradient values are not evaluated for the given QuadratureRuleAttributes");

      const size_type sizeToCopy =
        d_nQuadPointsIncell[cellId] * d_dofsInCell[cellId] * dim;
      typename BasisDataStorage<ValueTypeBasisData, memorySpace>::Storage
        returnValue(sizeToCopy);

      std::pair<size_type, size_type> cellPair(cellId, cellId + 1);

      getBasisGradientDataInCellRange(cellPair, returnValue);

      return returnValue;
    }

    template <typename ValueTypeBasisCoeff,
              typename ValueTypeBasisData,
              dftefe::utils::MemorySpace memorySpace,
              size_type                  dim>
    void
    EFEBDSOnTheFlyComputeDealii<ValueTypeBasisCoeff,
                                ValueTypeBasisData,
                                memorySpace,
                                dim>::
      getBasisGradientDataInCellRange(std::pair<size_type, size_type> cellRange,
                                      Storage &basisGradientData) const
    {
      const bool classFromCfe = d_cfeBasisDataStorage != nullptr;

      if (d_scratch != nullptr)
        d_scratch->acquireStorageScratch(this, d_linAlgOpContext);

      std::shared_ptr<Storage> tmpGradientBlock = nullptr;
      if (!classFromCfe && (cellRange.second - cellRange.first) > d_maxCellBlock)
        {
          std::cout
            << "Warning: The cellBlockSize given to "
               "EFEBDSOnTheFlyComputeDealii.getBasisGradientDataInCellRange() "
               "is more than scratch storage. This may cause scratch initilization overheads.";
          tmpGradientBlock = std::make_shared<Storage>(
            d_dofsInCell[0] * d_nQuadPointsIncell[0] * dim *
            (cellRange.second - cellRange.first));

          // size_type gradientParaCellSize =
          //   d_basisGradientParaCellClassQuadStorage->size();
          // for (size_type iCell = 0;
          //      iCell < (cellRange.second - cellRange.first);
          //      ++iCell)
          //   {
          //     tmpGradientBlock->template copyFrom<memorySpace>(
          //       d_basisGradientParaCellClassQuadStorage->data(),
          //       gradientParaCellSize,
          //       0,
          //       gradientParaCellSize * iCell);
          //   }

          // size_type cumulativeOffset = 0;
          // for (size_type cellId = cellRange.first; cellId < cellRange.second;
          // cellId++)
          // {
          //     const size_type nQuad = d_nQuadPointsIncell[cellId];
          //     const size_type nDofs = d_classialDofsInCell;
          //     linearAlgebra::blasLapack::stridedBlockCopy(
          //         nQuad * dim, d_classialDofsInCell, d_classialDofsInCell, 0,
          //         d_classialDofsInCell, 0,
          //         d_basisGradientParaCellClassQuadStorage->data(),
          //         tmpGradientBlock->data() + cumulativeOffset,
          //         d_linAlgOpContext);
          //     cumulativeOffset += nDofs * nQuad * dim;
          // }

          const size_type numBatchGrad = cellRange.second - cellRange.first;
          std::vector<size_type> batchStrideSrcGradClass(numBatchGrad, 0);
          std::vector<size_type> batchStrideDstGrad(numBatchGrad);
          std::vector<size_type> batchVecSizeGrad(numBatchGrad);
          std::vector<size_type> batchNumVecGradClass(numBatchGrad,
                                                      d_classialDofsInCell);
          std::vector<size_type> batchSrcLDGradClass(numBatchGrad,
                                                     d_classialDofsInCell);
          std::vector<size_type> batchSrcStartGradClass(numBatchGrad, 0);
          std::vector<size_type> batchDstLDGradClass(numBatchGrad,
                                                     d_classialDofsInCell);
          std::vector<size_type> batchDstStartGradClass(numBatchGrad, 0);

          for (size_type ibatch = 0; ibatch < numBatchGrad; ++ibatch)
            {
              const size_type cellId     = cellRange.first + ibatch;
              const size_type nQuad      = d_nQuadPointsIncell[cellId];
              batchVecSizeGrad[ibatch]   = nQuad * dim;
              batchStrideDstGrad[ibatch] = d_classialDofsInCell * nQuad * dim;
            }

          linearAlgebra::blasLapack::varBatchedStridedBlockCopy(
            numBatchGrad,
            batchStrideSrcGradClass.data(),
            batchStrideDstGrad.data(),
            batchVecSizeGrad.data(),
            batchNumVecGradClass.data(),
            batchSrcLDGradClass.data(),
            batchSrcStartGradClass.data(),
            batchDstLDGradClass.data(),
            batchDstStartGradClass.data(),
            d_basisGradientParaCellClassQuadStorage->data(),
            tmpGradientBlock->data(),
            d_linAlgOpContext);

          if (!d_useMemOptGradScratchSpace || d_calculateEnrichmentDataOnTheFly)
            d_basisGradientDataClass->resize(
              d_classialDofsInCell * d_nQuadPointsIncell[0] * dim *
              (cellRange.second - cellRange.first));

          if (d_calculateEnrichmentDataOnTheFly)
            {
              size_type maxEnrich = 0;
              for (size_type cellId = cellRange.first;
                   cellId < cellRange.second;
                   cellId++)
                maxEnrich =
                  std::max(maxEnrich,
                           d_dofsInCell[cellId] - d_classialDofsInCell);
              d_basisGradientEnrichScratch->resize(
                maxEnrich * d_nQuadPointsIncell[0] * dim *
                (cellRange.second - cellRange.first));
            }
        }
      else if (!classFromCfe)
        {
          tmpGradientBlock = d_tmpGradientBlock ?
                               d_tmpGradientBlock :
                               d_basisGradientParaCellClassQuadStorage;
        }

      // a shared storage packs classically, so the memopt path cannot apply
      if (classFromCfe || !d_useMemOptGradScratchSpace ||
          d_calculateEnrichmentDataOnTheFly)
        {
          if (classFromCfe)
            {
              size_type classSize = 0;
              for (size_type cellId = cellRange.first;
                   cellId < cellRange.second;
                   cellId++)
                classSize +=
                  d_nQuadPointsIncell[cellId] * d_classialDofsInCell * dim;
              if (d_basisGradientDataClass == nullptr)
                d_basisGradientDataClass = std::make_shared<Storage>(classSize);
              else if (d_basisGradientDataClass->size() < classSize)
                d_basisGradientDataClass->resize(classSize);
            }
          const std::vector<size_type> classDofsInCell(
            d_efeBDH->nLocallyOwnedCells(), d_classialDofsInCell);

          if (classFromCfe)
            d_cfeBasisDataStorage->getBasisGradientDataInCellRange(
              cellRange, *d_basisGradientDataClass);
          else
            EFEBDSOnTheFlyComputeDealiiInternal::computeJacobianInvTimesGradPara<
            ValueTypeBasisData,
            memorySpace,
            dim>(cellRange,
                 d_classialDofsInCell,
                 classDofsInCell,
                 d_nQuadPointsIncell,
                 d_basisJacobianInvQuadStorage->data(),
                 d_cellStartIdsBasisJacobianInvQuadStorage,
                 tmpGradientBlock->data(),
                 d_linAlgOpContext,
                 d_basisGradientDataClass->data());

          const size_type numBatchClassGrad =
            cellRange.second - cellRange.first;
          std::vector<size_type> batchStrideSrcClassGrad(numBatchClassGrad);
          std::vector<size_type> batchStrideDstClassGrad(numBatchClassGrad);
          std::vector<size_type> batchVecSizeClassGrad(numBatchClassGrad);
          std::vector<size_type> batchNumVecClassGrad(numBatchClassGrad,
                                                      d_classialDofsInCell);
          std::vector<size_type> batchSrcLDClassGrad(numBatchClassGrad,
                                                     d_classialDofsInCell);
          std::vector<size_type> batchSrcStartClassGrad(numBatchClassGrad, 0);
          std::vector<size_type> batchDstLDClassGrad(numBatchClassGrad);
          std::vector<size_type> batchDstStartClassGrad(numBatchClassGrad, 0);

          for (size_type ibatch = 0; ibatch < numBatchClassGrad; ++ibatch)
            {
              const size_type cellId        = cellRange.first + ibatch;
              const size_type nDofs         = d_dofsInCell[cellId];
              const size_type nQuad         = d_nQuadPointsIncell[cellId];
              batchVecSizeClassGrad[ibatch] = nQuad * dim;
              batchStrideSrcClassGrad[ibatch] =
                d_classialDofsInCell * nQuad * dim;
              batchDstLDClassGrad[ibatch]     = nDofs;
              batchStrideDstClassGrad[ibatch] = nDofs * nQuad * dim;
            }

          linearAlgebra::blasLapack::varBatchedStridedBlockCopy(
            numBatchClassGrad,
            batchStrideSrcClassGrad.data(),
            batchStrideDstClassGrad.data(),
            batchVecSizeClassGrad.data(),
            batchNumVecClassGrad.data(),
            batchSrcLDClassGrad.data(),
            batchSrcStartClassGrad.data(),
            batchDstLDClassGrad.data(),
            batchDstStartClassGrad.data(),
            d_basisGradientDataClass->data(),
            basisGradientData.data(),
            d_linAlgOpContext);
        }
      else
        {
          EFEBDSOnTheFlyComputeDealiiInternal::computeJacobianInvTimesGradPara<
            ValueTypeBasisData,
            memorySpace,
            dim>(cellRange,
                 d_classialDofsInCell,
                 d_dofsInCell,
                 d_nQuadPointsIncell,
                 d_basisJacobianInvQuadStorage->data(),
                 d_cellStartIdsBasisJacobianInvQuadStorage,
                 tmpGradientBlock->data(),
                 d_linAlgOpContext,
                 basisGradientData.data());
        }

      size_type cumulativeOffsetEnrichQuad = 0;
      for (size_type cellId = 0; cellId < cellRange.first; cellId++)
        {
          cumulativeOffsetEnrichQuad +=
            (d_dofsInCell[cellId] - d_classialDofsInCell) *
            d_nQuadPointsIncell[cellId] * dim;
        }
      // size_type cumulativeOffset = 0;
      // for (size_type cellId = cellRange.first; cellId < cellRange.second;
      //      cellId++)
      //   {
      //     if (d_dofsInCell[cellId] - d_classialDofsInCell > 0)
      //       {
      //         for (size_type quadId = 0; quadId <
      //         d_nQuadPointsIncell[cellId];
      //              quadId++)
      //           {
      //             for (size_type iDim = 0; iDim < dim; iDim++)
      //               {
      //                 basisGradientData.template copyFrom<memorySpace>(
      //                   d_basisGradientEnrichQuadStorage->data(),
      //                   (d_dofsInCell[cellId] - d_classialDofsInCell),
      //                   cumulativeOffsetEnrichQuad +
      //                     (d_dofsInCell[cellId] - d_classialDofsInCell) * dim
      //                     *
      //                       quadId +
      //                     iDim * (d_dofsInCell[cellId] -
      //                     d_classialDofsInCell),
      //                   cumulativeOffset + d_dofsInCell[cellId] * dim *
      //                   quadId +
      //                     d_dofsInCell[cellId] * iDim +
      //                     d_classialDofsInCell);
      //               }
      //           }
      //       }
      //     cumulativeOffset +=
      //       d_dofsInCell[cellId] * d_nQuadPointsIncell[cellId] * dim;
      //     cumulativeOffsetEnrichQuad +=
      //       (d_dofsInCell[cellId] - d_classialDofsInCell) *
      //       d_nQuadPointsIncell[cellId] * dim;
      //   }

      // size_type cumulativeOffset = 0;
      // for (size_type cellId = cellRange.first; cellId < cellRange.second;
      // cellId++)
      // {
      //   const size_type nDofs     = d_dofsInCell[cellId];
      //   const size_type nEnriched = nDofs - d_classialDofsInCell;
      //   const size_type nQuad     = d_nQuadPointsIncell[cellId];
      //   if (nEnriched > 0)
      //     linearAlgebra::blasLapack::stridedBlockCopy(
      //         nQuad * dim, nEnriched, nEnriched, 0, nDofs,
      //         d_classialDofsInCell, d_basisGradientEnrichQuadStorage->data()
      //         + cumulativeOffsetEnrichQuad, basisGradientData.data() +
      //         cumulativeOffset, d_linAlgOpContext);
      //   cumulativeOffset           += nDofs * nQuad * dim;
      //   cumulativeOffsetEnrichQuad += nEnriched * nQuad * dim;
      // }

      const size_type numBatchEnrichGrad = cellRange.second - cellRange.first;
      std::vector<size_type> batchStrideSrcEnrichGrad(numBatchEnrichGrad);
      std::vector<size_type> batchStrideDstEnrichGrad(numBatchEnrichGrad);
      std::vector<size_type> batchVecSizeEnrichGrad(numBatchEnrichGrad);
      std::vector<size_type> batchNumVecEnrichGrad(numBatchEnrichGrad);
      std::vector<size_type> batchSrcLDEnrichGrad(numBatchEnrichGrad);
      std::vector<size_type> batchSrcStartEnrichGrad(numBatchEnrichGrad, 0);
      std::vector<size_type> batchDstLDEnrichGrad(numBatchEnrichGrad);
      std::vector<size_type> batchDstStartEnrichGrad(numBatchEnrichGrad,
                                                     d_classialDofsInCell);

      for (size_type ibatch = 0; ibatch < numBatchEnrichGrad; ++ibatch)
        {
          const size_type cellId           = cellRange.first + ibatch;
          const size_type nDofs            = d_dofsInCell[cellId];
          const size_type nEnriched        = nDofs - d_classialDofsInCell;
          const size_type nQuad            = d_nQuadPointsIncell[cellId];
          batchVecSizeEnrichGrad[ibatch]   = nQuad * dim;
          batchNumVecEnrichGrad[ibatch]    = nEnriched;
          batchSrcLDEnrichGrad[ibatch]     = nEnriched;
          batchStrideSrcEnrichGrad[ibatch] = nEnriched * nQuad * dim;
          batchDstLDEnrichGrad[ibatch]     = nDofs;
          batchStrideDstEnrichGrad[ibatch] = nDofs * nQuad * dim;
        }

      if (!d_calculateEnrichmentDataOnTheFly)
        {
          linearAlgebra::blasLapack::varBatchedStridedBlockCopy(
            numBatchEnrichGrad,
            batchStrideSrcEnrichGrad.data(),
            batchStrideDstEnrichGrad.data(),
            batchVecSizeEnrichGrad.data(),
            batchNumVecEnrichGrad.data(),
            batchSrcLDEnrichGrad.data(),
            batchSrcStartEnrichGrad.data(),
            batchDstLDEnrichGrad.data(),
            batchDstStartEnrichGrad.data(),
            d_basisGradientEnrichQuadStorage->data() +
              cumulativeOffsetEnrichQuad,
            basisGradientData.data(),
            d_linAlgOpContext);
        }
      else
        {
          // d_basisGradientDataClass already has J^{-T}*grad(phi) in compact
          // form (computed by the !d_useMemOptGradScratchSpace ||
          // d_calculateEnrichmentDataOnTheFly
          //  branch above). Use d_basisGradientEnrichScratch (separate from
          //  tmpGradientBlock)
          // so that tmpGradientBlock (ref-space grads) is not corrupted for
          // future calls.
          size_type maxEnrich = 0;
          for (size_type cellId = cellRange.first; cellId < cellRange.second;
               cellId++)
            maxEnrich =
              std::max(maxEnrich, d_dofsInCell[cellId] - d_classialDofsInCell);
          if (d_basisGradientEnrichScratch->size() <
              maxEnrich * d_nQuadPointsIncell[0] * dim * numBatchEnrichGrad)
            d_basisGradientEnrichScratch->resize(
              maxEnrich * d_nQuadPointsIncell[0] * dim * numBatchEnrichGrad);

          d_efeBDH->getEnrichmentClassicalInterface()
            ->getEnrichmentGradientsInCellRangeAtQuadPts(
              *d_quadratureRuleContainer,
              d_basisGradientEnrichScratch->data(),
              d_linAlgOpContext,
              cellRange);

          if (d_efeBDH->isOrthogonalized())
            {
              size_type cumulativeCoeffsOffset = 0;
              for (size_type c = 0; c < cellRange.first; c++)
                {
                  DFTEFE_AssertWithMsg(
                    d_dofsInCell[c] >= d_classialDofsInCell,
                    "[EFEBDS] cell " + std::to_string(c) + " has " +
                      std::to_string(d_dofsInCell[c]) +
                      " dofs, below the classical count " +
                      std::to_string(d_classialDofsInCell) +
                      ", so the enrichment count underflows.");
                  cumulativeCoeffsOffset +=
                    (d_dofsInCell[c] - d_classialDofsInCell) *
                    d_classialDofsInCell;
                }

              std::vector<size_type> mSizes(numBatchEnrichGrad, 0);
              std::vector<size_type> nSizes(numBatchEnrichGrad, 0);
              std::vector<size_type> kSizes(numBatchEnrichGrad, 0);
              std::vector<size_type> ldaSizes(numBatchEnrichGrad, 0);
              std::vector<size_type> ldbSizes(numBatchEnrichGrad, 0);
              std::vector<size_type> ldcSizes(numBatchEnrichGrad, 0);
              std::vector<size_type> strideA(numBatchEnrichGrad, 0);
              std::vector<size_type> strideB(numBatchEnrichGrad, 0);
              std::vector<size_type> strideC(numBatchEnrichGrad, 0);
              std::vector<char>      transA(numBatchEnrichGrad, 'N');
              std::vector<char>      transB(numBatchEnrichGrad, 'N');

              for (size_type iCell = 0; iCell < numBatchEnrichGrad; ++iCell)
                {
                  const size_type nEnrich  = batchNumVecEnrichGrad[iCell];
                  const size_type nQuadDim = batchVecSizeEnrichGrad[iCell];
                  mSizes[iCell]            = nEnrich;
                  nSizes[iCell]            = nQuadDim;
                  kSizes[iCell]            = d_classialDofsInCell;
                  ldaSizes[iCell]          = nEnrich;
                  ldbSizes[iCell]          = d_classialDofsInCell;
                  ldcSizes[iCell]          = nEnrich;
                  strideA[iCell]           = nEnrich * d_classialDofsInCell;
                  strideB[iCell]           = d_classialDofsInCell * nQuadDim;
                  strideC[iCell]           = nEnrich * nQuadDim;
                }

              linearAlgebra::blasLapack::gemmStridedVarBatched<
                ValueTypeBasisData,
                ValueTypeBasisData,
                memorySpace>(numBatchEnrichGrad,
                             transA.data(),
                             transB.data(),
                             strideA.data(),
                             strideB.data(),
                             strideC.data(),
                             mSizes.data(),
                             nSizes.data(),
                             kSizes.data(),
                             (ValueTypeBasisData)-1.0,
                             d_coeffsInAllCells.data() + cumulativeCoeffsOffset,
                             ldaSizes.data(),
                             d_basisGradientDataClass->data(),
                             ldbSizes.data(),
                             (ValueTypeBasisData)1.0,
                             d_basisGradientEnrichScratch->data(),
                             ldcSizes.data(),
                             d_linAlgOpContext);
            }

          linearAlgebra::blasLapack::varBatchedStridedBlockCopy(
            numBatchEnrichGrad,
            batchStrideSrcEnrichGrad.data(),
            batchStrideDstEnrichGrad.data(),
            batchVecSizeEnrichGrad.data(),
            batchNumVecEnrichGrad.data(),
            batchSrcLDEnrichGrad.data(),
            batchSrcStartEnrichGrad.data(),
            batchDstLDEnrichGrad.data(),
            batchDstStartEnrichGrad.data(),
            d_basisGradientEnrichScratch->data(),
            basisGradientData.data(),
            d_linAlgOpContext);
        }

      if (d_scratch != nullptr)
        d_scratch->releaseStorageScratch();
    }

    template <typename ValueTypeBasisCoeff,
              typename ValueTypeBasisData,
              dftefe::utils::MemorySpace memorySpace,
              size_type                  dim>
    typename BasisDataStorage<ValueTypeBasisData, memorySpace>::Storage
    EFEBDSOnTheFlyComputeDealii<ValueTypeBasisCoeff,
                                ValueTypeBasisData,
                                memorySpace,
                                dim>::getBasisHessianDataInCell(const size_type
                                                                  cellId) const
    {
      utils::throwException(
        d_evaluateBasisData,
        "Cannot call function before calling evaluateBasisData()");

      utils::throwException(
        d_basisStorageAttributesBoolMap
          .find(BasisStorageAttributes::StoreHessian)
          ->second,
        "Basis hessian values are not evaluated for the given QuadratureRuleAttributes");
      std::shared_ptr<
        typename BasisDataStorage<ValueTypeBasisData, memorySpace>::Storage>
        basisHessianQuadStorage = d_basisHessianQuadStorage;
      const std::vector<size_type> &cellStartIds =
        d_cellStartIdsBasisHessianQuadStorage;
      const std::vector<size_type> &nQuadPointsInCell = d_nQuadPointsIncell;
      const size_type               sizeToCopy =
        nQuadPointsInCell[cellId] * d_dofsInCell[cellId] * dim * dim;
      typename BasisDataStorage<ValueTypeBasisData, memorySpace>::Storage
        returnValue(sizeToCopy);
      utils::MemoryTransfer<memorySpace, memorySpace>::copy(
        sizeToCopy,
        returnValue.data(),
        basisHessianQuadStorage->data() + cellStartIds[cellId]);
      return returnValue;
    }

    template <typename ValueTypeBasisCoeff,
              typename ValueTypeBasisData,
              dftefe::utils::MemorySpace memorySpace,
              size_type                  dim>
    typename BasisDataStorage<ValueTypeBasisData, memorySpace>::StorageReal
    EFEBDSOnTheFlyComputeDealii<ValueTypeBasisCoeff,
                                ValueTypeBasisData,
                                memorySpace,
                                dim>::getJxWInCell(const size_type cellId) const
    {
      utils::throwException(
        d_evaluateBasisData,
        "Cannot call function before calling evaluateBasisData()");

      utils::throwException(
        d_basisStorageAttributesBoolMap.find(BasisStorageAttributes::StoreJxW)
          ->second,
        "JxW values are not evaluated for the given QuadratureRuleAttributes");
      std::shared_ptr<
        typename BasisDataStorage<ValueTypeBasisData, memorySpace>::StorageReal>
        jxwQuadStorage = d_JxWStorage;

      const std::vector<size_type> &nQuadPointsInCell = d_nQuadPointsIncell;
      const size_type               sizeToCopy = nQuadPointsInCell[cellId];
      typename BasisDataStorage<ValueTypeBasisData, memorySpace>::StorageReal
        returnValue(sizeToCopy);
      utils::MemoryTransfer<memorySpace, memorySpace>::copy(
        sizeToCopy,
        returnValue.data(),
        jxwQuadStorage->data() +
          d_quadratureRuleContainer->getCellQuadStartId(cellId));
      return returnValue;
    }

    template <typename ValueTypeBasisCoeff,
              typename ValueTypeBasisData,
              dftefe::utils::MemorySpace memorySpace,
              size_type                  dim>
    typename BasisDataStorage<ValueTypeBasisData, memorySpace>::Storage
    EFEBDSOnTheFlyComputeDealii<
      ValueTypeBasisCoeff,
      ValueTypeBasisData,
      memorySpace,
      dim>::getBasisData(const QuadraturePointAttributes &attributes,
                         const size_type                  basisId) const
    {
      utils::throwException(
        d_evaluateBasisData,
        "Cannot call function before calling evaluateBasisData()");
      utils::throwException(
        d_basisStorageAttributesBoolMap
          .find(BasisStorageAttributes::StoreValues)
          ->second,
        "Basis values are not evaluated for the given QuadraturePointAttributes");
      const quadrature::QuadratureRuleAttributes quadratureRuleAttributes =
        *(attributes.quadratureRuleAttributesPtr);
      const size_type cellId      = attributes.cellId;
      const size_type quadPointId = attributes.quadPointId;
      typename BasisDataStorage<ValueTypeBasisData, memorySpace>::Storage
        basisQuadStorage(getBasisDataInCell(cellId));

      const std::vector<size_type> &nQuadPointsInCell = d_nQuadPointsIncell;
      typename BasisDataStorage<ValueTypeBasisData, memorySpace>::Storage
        returnValue(1);
      utils::MemoryTransfer<memorySpace, memorySpace>::copy(
        1,
        returnValue.data(),
        basisQuadStorage.data() + quadPointId * d_dofsInCell[cellId] + basisId);
      return returnValue;
    }

    template <typename ValueTypeBasisCoeff,
              typename ValueTypeBasisData,
              dftefe::utils::MemorySpace memorySpace,
              size_type                  dim>
    typename BasisDataStorage<ValueTypeBasisData, memorySpace>::Storage
    EFEBDSOnTheFlyComputeDealii<
      ValueTypeBasisCoeff,
      ValueTypeBasisData,
      memorySpace,
      dim>::getBasisGradientData(const QuadraturePointAttributes &attributes,
                                 const size_type                  basisId) const
    {
      utils::throwException(
        d_evaluateBasisData,
        "Cannot call function before calling evaluateBasisData()");
      utils::throwException(
        d_basisStorageAttributesBoolMap
          .find(BasisStorageAttributes::StoreGradient)
          ->second,
        "Basis gradient values are not evaluated for the given QuadraturePointAttributes");
      const quadrature::QuadratureRuleAttributes quadratureRuleAttributes =
        *(attributes.quadratureRuleAttributesPtr);
      const size_type cellId      = attributes.cellId;
      const size_type quadPointId = attributes.quadPointId;
      typename BasisDataStorage<ValueTypeBasisData, memorySpace>::Storage
        basisGradientQuadStorage(getBasisGradientDataInCell(cellId));
      const std::vector<size_type> &nQuadPointsInCell = d_nQuadPointsIncell;
      typename BasisDataStorage<ValueTypeBasisData, memorySpace>::Storage
        returnValue(dim);
      for (size_type iDim = 0; iDim < dim; ++iDim)
        {
          utils::MemoryTransfer<memorySpace, memorySpace>::copy(
            1,
            returnValue.data() + iDim,
            basisGradientQuadStorage.data() +
              quadPointId * d_dofsInCell[cellId] * dim +
              iDim * d_dofsInCell[cellId] + basisId);
        }
      return returnValue;
    }

    template <typename ValueTypeBasisCoeff,
              typename ValueTypeBasisData,
              dftefe::utils::MemorySpace memorySpace,
              size_type                  dim>
    typename BasisDataStorage<ValueTypeBasisData, memorySpace>::Storage
    EFEBDSOnTheFlyComputeDealii<
      ValueTypeBasisCoeff,
      ValueTypeBasisData,
      memorySpace,
      dim>::getBasisHessianData(const QuadraturePointAttributes &attributes,
                                const size_type                  basisId) const
    {
      utils::throwException(
        d_evaluateBasisData,
        "Cannot call function before calling evaluateBasisData()");
      utils::throwException(
        d_basisStorageAttributesBoolMap
          .find(BasisStorageAttributes::StoreHessian)
          ->second,
        "Basis hessian values are not evaluated for the given QuadraturePointAttributes");
      const quadrature::QuadratureRuleAttributes quadratureRuleAttributes =
        *(attributes.quadratureRuleAttributesPtr);
      const size_type cellId      = attributes.cellId;
      const size_type quadPointId = attributes.quadPointId;
      std::shared_ptr<
        typename BasisDataStorage<ValueTypeBasisData, memorySpace>::Storage>
        basisHessianQuadStorage = d_basisHessianQuadStorage;
      const std::vector<size_type> &cellStartIds =
        d_cellStartIdsBasisHessianQuadStorage;
      const std::vector<size_type> &nQuadPointsInCell = d_nQuadPointsIncell;
      typename BasisDataStorage<ValueTypeBasisData, memorySpace>::Storage
        returnValue(dim * dim);
      for (size_type iDim = 0; iDim < dim; ++iDim)
        {
          for (size_type jDim = 0; jDim < dim; ++jDim)
            {
              utils::MemoryTransfer<memorySpace, memorySpace>::copy(
                1,
                returnValue.data() + iDim * dim + jDim,
                basisHessianQuadStorage->data() + cellStartIds[cellId] +
                  quadPointId * d_dofsInCell[cellId] * dim * dim +
                  (iDim * dim + jDim) * d_dofsInCell[cellId] + basisId);
            }
        }
      return returnValue;
    }


    template <typename ValueTypeBasisCoeff,
              typename ValueTypeBasisData,
              dftefe::utils::MemorySpace memorySpace,
              size_type                  dim>
    const typename BasisDataStorage<ValueTypeBasisData, memorySpace>::Storage &
    EFEBDSOnTheFlyComputeDealii<ValueTypeBasisCoeff,
                                ValueTypeBasisData,
                                memorySpace,
                                dim>::getBasisOverlapInAllCells() const
    {
      utils::throwException<utils::InvalidArgument>(
        false, "Basis Overlap not implemented in EFEBDSOnTheFlyComputeDealii");
      // typename BasisDataStorage<ValueTypeBasisData, memorySpace>::Storage
      // dummy(
      //   0);
      return *d_tmpGradientBlock;
    }

    template <typename ValueTypeBasisCoeff,
              typename ValueTypeBasisData,
              dftefe::utils::MemorySpace memorySpace,
              size_type                  dim>
    typename BasisDataStorage<ValueTypeBasisData, memorySpace>::Storage
    EFEBDSOnTheFlyComputeDealii<ValueTypeBasisCoeff,
                                ValueTypeBasisData,
                                memorySpace,
                                dim>::getBasisOverlapInCell(const size_type
                                                              cellId) const
    {
      utils::throwException<utils::InvalidArgument>(
        false, "Basis Overlap not implemented in EFEBDSOnTheFlyComputeDealii");
      typename BasisDataStorage<ValueTypeBasisData, memorySpace>::Storage dummy(
        0);
      return dummy;
    }

    template <typename ValueTypeBasisCoeff,
              typename ValueTypeBasisData,
              dftefe::utils::MemorySpace memorySpace,
              size_type                  dim>
    typename BasisDataStorage<ValueTypeBasisData, memorySpace>::Storage
    EFEBDSOnTheFlyComputeDealii<ValueTypeBasisCoeff,
                                ValueTypeBasisData,
                                memorySpace,
                                dim>::getBasisOverlap(const size_type cellId,
                                                      const size_type basisId1,
                                                      const size_type basisId2)
      const
    {
      utils::throwException<utils::InvalidArgument>(
        false, "Basis Overlap not implemented in EFEBDSOnTheFlyComputeDealii");
      typename BasisDataStorage<ValueTypeBasisData, memorySpace>::Storage dummy(
        0);
      return dummy;
    }

    template <typename ValueTypeBasisCoeff,
              typename ValueTypeBasisData,
              dftefe::utils::MemorySpace memorySpace,
              size_type                  dim>
    void
    EFEBDSOnTheFlyComputeDealii<ValueTypeBasisCoeff,
                                ValueTypeBasisData,
                                memorySpace,
                                dim>::deleteBasisData()
    {
      utils::throwException(
        (d_basisParaCellClassQuadStorage).use_count() == 1,
        "More than one owner for the basis quadrature storage found in EFEBDSOnTheFlyComputeDealii. Not safe to delete it.");
      delete (d_basisParaCellClassQuadStorage).get();

      utils::throwException(
        (d_basisJacobianInvQuadStorage).use_count() == 1,
        "More than one owner for the basis quadrature storage found in EFEBDSOnTheFlyComputeDealii. Not safe to delete it.");
      delete (d_basisJacobianInvQuadStorage).get();

      utils::throwException(
        (d_basisGradientParaCellClassQuadStorage).use_count() == 1,
        "More than one owner for the basis quadrature storage found in EFEBDSOnTheFlyComputeDealii. Not safe to delete it.");
      delete (d_basisGradientParaCellClassQuadStorage).get();

      utils::throwException(
        (d_basisHessianQuadStorage).use_count() == 1,
        "More than one owner for the basis quadrature storage found in EFEBDSOnTheFlyComputeDealii. Not safe to delete it.");
      delete (d_basisHessianQuadStorage).get();

      if (d_tmpGradientBlock != nullptr)
        d_tmpGradientBlock->resize(0);
    }

    template <typename ValueTypeBasisCoeff,
              typename ValueTypeBasisData,
              dftefe::utils::MemorySpace memorySpace,
              size_type                  dim>
    typename BasisDataStorage<ValueTypeBasisData, memorySpace>::Storage
    EFEBDSOnTheFlyComputeDealii<ValueTypeBasisCoeff,
                                ValueTypeBasisData,
                                memorySpace,
                                dim>::getBasisDataInCell(const size_type cellId,
                                                         const size_type
                                                           basisId) const
    {
      utils::throwException(
        false,
        "getBasisDataInCell() for a given basisId is not implemented in EFEBDSOnTheFlyComputeDealii");
      typename BasisDataStorage<ValueTypeBasisData, memorySpace>::Storage dummy(
        0);
      return dummy;
    }

    template <typename ValueTypeBasisCoeff,
              typename ValueTypeBasisData,
              dftefe::utils::MemorySpace memorySpace,
              size_type                  dim>
    typename BasisDataStorage<ValueTypeBasisData, memorySpace>::Storage
    EFEBDSOnTheFlyComputeDealii<
      ValueTypeBasisCoeff,
      ValueTypeBasisData,
      memorySpace,
      dim>::getBasisGradientDataInCell(const size_type cellId,
                                       const size_type basisId) const
    {
      utils::throwException(
        false,
        "getBasisGradientDataInCell() for a given basisId is not implemented in EFEBDSOnTheFlyComputeDealii");
      typename BasisDataStorage<ValueTypeBasisData, memorySpace>::Storage dummy(
        0);
      return dummy;
    }

    template <typename ValueTypeBasisCoeff,
              typename ValueTypeBasisData,
              dftefe::utils::MemorySpace memorySpace,
              size_type                  dim>
    typename BasisDataStorage<ValueTypeBasisData, memorySpace>::Storage
    EFEBDSOnTheFlyComputeDealii<
      ValueTypeBasisCoeff,
      ValueTypeBasisData,
      memorySpace,
      dim>::getBasisHessianDataInCell(const size_type cellId,
                                      const size_type basisId) const
    {
      utils::throwException(
        false,
        "getBasisHessianDataInCell() for a given basisId is not implemented in EFEBDSOnTheFlyComputeDealii");
      typename BasisDataStorage<ValueTypeBasisData, memorySpace>::Storage dummy(
        0);
      return dummy;
    }

    template <typename ValueTypeBasisCoeff,
              typename ValueTypeBasisData,
              dftefe::utils::MemorySpace memorySpace,
              size_type                  dim>
    std::shared_ptr<const quadrature::QuadratureRuleContainer>
    EFEBDSOnTheFlyComputeDealii<ValueTypeBasisCoeff,
                                ValueTypeBasisData,
                                memorySpace,
                                dim>::getQuadratureRuleContainer() const
    {
      utils::throwException(
        d_evaluateBasisData,
        "Cannot call function before calling evaluateBasisData()");

      return d_quadratureRuleContainer;
    }

    template <typename ValueTypeBasisCoeff,
              typename ValueTypeBasisData,
              dftefe::utils::MemorySpace memorySpace,
              size_type                  dim>
    std::shared_ptr<BasisScratch<ValueTypeBasisData, memorySpace>>
    EFEBDSOnTheFlyComputeDealii<ValueTypeBasisCoeff,
                                ValueTypeBasisData,
                                memorySpace,
                                dim>::getScratch() const
    {
      return d_scratch;
    }

    template <typename ValueTypeBasisCoeff,
              typename ValueTypeBasisData,
              dftefe::utils::MemorySpace memorySpace,
              size_type                  dim>
    typename BasisDataStorage<ValueTypeBasisData, memorySpace>::Storage
    EFEBDSOnTheFlyComputeDealii<ValueTypeBasisCoeff,
                                ValueTypeBasisData,
                                memorySpace,
                                dim>::getBasisGradNiGradNjInCell(const size_type
                                                                   cellId) const
    {
      utils::throwException<utils::InvalidArgument>(
        false,
        "Basis GradNiGradNj not implemented in EFEBDSOnTheFlyComputeDealii");
      typename BasisDataStorage<ValueTypeBasisData, memorySpace>::Storage dummy(
        0);
      return dummy;
    }

    // get overlap of all the basis functions in all cells
    template <typename ValueTypeBasisCoeff,
              typename ValueTypeBasisData,
              dftefe::utils::MemorySpace memorySpace,
              size_type                  dim>
    const typename BasisDataStorage<ValueTypeBasisData, memorySpace>::Storage &
    EFEBDSOnTheFlyComputeDealii<ValueTypeBasisCoeff,
                                ValueTypeBasisData,
                                memorySpace,
                                dim>::getBasisGradNiGradNjInAllCells() const
    {
      utils::throwException<utils::InvalidArgument>(
        false,
        "Basis GradNiGradNj not implemented in EFEBDSOnTheFlyComputeDealii");
      // typename BasisDataStorage<ValueTypeBasisData, memorySpace>::Storage
      // dummy(
      //   0);
      return *d_tmpGradientBlock;
    }

    template <typename ValueTypeBasisCoeff,
              typename ValueTypeBasisData,
              dftefe::utils::MemorySpace memorySpace,
              size_type                  dim>
    std::shared_ptr<const BasisDofHandler>
    EFEBDSOnTheFlyComputeDealii<ValueTypeBasisCoeff,
                                ValueTypeBasisData,
                                memorySpace,
                                dim>::getBasisDofHandler() const
    {
      return d_efeBDH;
    }
  } // namespace basis
} // namespace dftefe
