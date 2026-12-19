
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
 * @author Bikash Kanungo, Vishal Subramanian, Avirup Sircar
 */

#include <utils/Exceptions.h>
#include <utils/MathFunctions.h>
#include "DealiiConversions.h"
#include <basis/TriangulationCellDealii.h>
#include <deal.II/base/quadrature.h>
#include <deal.II/base/quadrature_lib.h>
#include <deal.II/fe/fe_values.h>
#include <quadrature/QuadratureAttributes.h>
#include <utility>
#include <map>
#include <basis/ParentToChildCellsManagerDealii.h>
namespace dftefe
{
  namespace basis
  {
    namespace CFEBasisDataStorageDealiiInternal
    {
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
        std::shared_ptr<
          const CFEBasisDofHandlerDealii<ValueTypeBasisCoeff, memorySpace, dim>>
          feBDH,
        std::shared_ptr<
          typename BasisDataStorage<ValueTypeBasisData, memorySpace>::Storage>
          &basisQuadStorage,
        std::shared_ptr<
          typename BasisDataStorage<ValueTypeBasisData, memorySpace>::Storage>
          &basisGradientQuadStorage,
        std::shared_ptr<
          typename BasisDataStorage<ValueTypeBasisData, memorySpace>::Storage>
          &basisHessianQuadStorage,
        std::shared_ptr<
          typename BasisDataStorage<ValueTypeBasisData, memorySpace>::Storage>
          &                                         basisOverlap,
        const quadrature::QuadratureRuleAttributes &quadratureRuleAttributes,
        std::shared_ptr<const quadrature::QuadratureRuleContainer>
                                quadratureRuleContainer,
        std::vector<size_type> &nQuadPointsInCell,
        std::vector<size_type> &cellStartIdsBasisQuadStorage,
        std::vector<size_type> &cellStartIdsBasisGradientQuadStorage,
        std::vector<size_type> &cellStartIdsBasisHessianQuadStorage,
        const BasisStorageAttributesBoolMap basisStorageAttributesBoolMap,
        dealii::Quadrature<dim> &           dealiiQuadratureRule)
      {
        bool numCellsZero = feBDH->nLocallyOwnedCells() == 0 ? true : false;
        const quadrature::QuadratureFamily quadratureFamily =
          quadratureRuleAttributes.getQuadratureFamily();
        const size_type num1DQuadPoints =
          quadratureRuleAttributes.getNum1DPoints();
        // dealii::Quadrature<dim> dealiiQuadratureRule;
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
            const quadrature::QuadratureRuleGaussIterated &quadRule =
              dynamic_cast<const quadrature::QuadratureRuleGaussIterated &>(
                quadratureRuleContainer->getQuadratureRule(0));
            // if (!numCellsZero)
            //   {
            //     // get the parametric points and jxw in each cell according
            //     to
            //     // the attribute.
            //     size_type                     cellIndex = 0;
            //     const std::vector<utils::Point> &cellParametricQuadPoints =
            //       quadratureRuleContainer->getCellParametricPoints(cellIndex);
            //     std::vector<dealii::Point<dim, double>>
            //       dealiiParametricQuadPoints(0);

            //     // get the quad weights in each cell
            //     const std::vector<double> &quadWeights =
            //       quadratureRuleContainer->getCellQuadratureWeights(cellIndex);
            //     convertToDealiiPoint<dim>(cellParametricQuadPoints,
            //                               dealiiParametricQuadPoints);

            //     // Ask dealii to create quad rule in each cell
            //     dealiiQuadratureRule =
            //       dealii::Quadrature<dim>(dealiiParametricQuadPoints,
            //                               quadWeights);
            //   }
            dealiiQuadratureRule =
              dealii::QIterated<dim>(dealii::QGauss<1>(quadRule.order1D()),
                                     quadRule.numCopies());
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
          dealiiUpdateFlags |= dealii::update_gradients;
        if (basisStorageAttributesBoolMap
              .find(BasisStorageAttributes::StoreHessian)
              ->second)
          dealiiUpdateFlags |= dealii::update_hessians;

        // NOTE: cellId 0 passed as we assume h-refine finite element mesh in
        // this function
        const size_type       cellId = 0;
        dealii::FEValues<dim> dealiiFEValues(feBDH->getReferenceFE(cellId),
                                             dealiiQuadratureRule,
                                             dealiiUpdateFlags);
        const size_type numLocallyOwnedCells = feBDH->nLocallyOwnedCells();
        // NOTE: cellId 0 passed as we assume only H refined in this function
        const size_type dofsPerCell = feBDH->nCellDofs(cellId);
        const size_type nQuadPointsPerCell =
          numCellsZero ? 0 :
                         quadratureRuleContainer->nCellQuadraturePoints(cellId);
        // const size_type nQuadPointsPerCell =
        //   utils::mathFunctions::sizeTypePow(num1DQuadPoints, dim);
        const size_type nDimxDofsPerCellxNumQuad =
          dim * dofsPerCell * nQuadPointsPerCell;
        const size_type nDimSqxDofsPerCellxNumQuad =
          dim * dim * dofsPerCell * nQuadPointsPerCell;
        const size_type DofsPerCellxNumQuad = dofsPerCell * nQuadPointsPerCell;

        nQuadPointsInCell.assign(numLocallyOwnedCells, nQuadPointsPerCell);
        std::vector<ValueTypeBasisData> basisQuadStorageTmp(0);
        std::vector<ValueTypeBasisData> basisGradientQuadStorageTmp(0);
        std::vector<ValueTypeBasisData> basisHessianQuadStorageTmp(0);
        std::vector<ValueTypeBasisData> basisOverlapTmp(0);

        if (basisStorageAttributesBoolMap
              .find(BasisStorageAttributes::StoreValues)
              ->second)
          {
            basisQuadStorage =
              std::make_shared<typename BasisDataStorage<ValueTypeBasisData,
                                                         memorySpace>::Storage>(
                dofsPerCell * nQuadPointsPerCell);
            basisQuadStorageTmp.resize(dofsPerCell * nQuadPointsPerCell,
                                       ValueTypeBasisData(0));
            cellStartIdsBasisQuadStorage.resize(numLocallyOwnedCells, 0);
          }

        if (basisStorageAttributesBoolMap
              .find(BasisStorageAttributes::StoreGradient)
              ->second)
          {
            basisGradientQuadStorage =
              std::make_shared<typename BasisDataStorage<ValueTypeBasisData,
                                                         memorySpace>::Storage>(
                numLocallyOwnedCells * nDimxDofsPerCellxNumQuad);
            basisGradientQuadStorageTmp.resize(numLocallyOwnedCells *
                                                 nDimxDofsPerCellxNumQuad,
                                               ValueTypeBasisData(0));
            cellStartIdsBasisGradientQuadStorage.resize(numLocallyOwnedCells,
                                                        0);
          }
        if (basisStorageAttributesBoolMap
              .find(BasisStorageAttributes::StoreHessian)
              ->second)
          {
            basisHessianQuadStorage =
              std::make_shared<typename BasisDataStorage<ValueTypeBasisData,
                                                         memorySpace>::Storage>(
                numLocallyOwnedCells * nDimSqxDofsPerCellxNumQuad);
            basisHessianQuadStorageTmp.resize(numLocallyOwnedCells *
                                                nDimSqxDofsPerCellxNumQuad,
                                              ValueTypeBasisData(0));
            cellStartIdsBasisHessianQuadStorage.resize(numLocallyOwnedCells, 0);
          }

        if (basisStorageAttributesBoolMap
              .find(BasisStorageAttributes::StoreOverlap)
              ->second)
          {
            basisOverlap =
              std::make_shared<typename BasisDataStorage<ValueTypeBasisData,
                                                         memorySpace>::Storage>(
                numLocallyOwnedCells * dofsPerCell * dofsPerCell);
            basisOverlapTmp.resize(numLocallyOwnedCells * dofsPerCell *
                                     dofsPerCell,
                                   ValueTypeBasisData(0));
          }

        auto locallyOwnedCellIter = feBDH->beginLocallyOwnedCells();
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

        auto      basisOverlapTmpIter = basisOverlapTmp.begin();
        size_type cellIndex           = 0;
        for (; locallyOwnedCellIter != feBDH->endLocallyOwnedCells();
             ++locallyOwnedCellIter)
          {
            feCellDealii = std::dynamic_pointer_cast<FECellDealii<dim>>(
              *locallyOwnedCellIter);
            dealiiFEValues.reinit(feCellDealii->getDealiiFECellIter());
            //
            // NOTE: For a h-refined (i.e., uniform FE order) mesh with the same
            // quadraure rule in all elements, the classical FE basis values
            // remain the same across as in the reference cell (unit
            // n-dimensional cell). Thus, to optimize on memory we only store
            // the classical FE basis values on the first cell
            //
            if (basisStorageAttributesBoolMap
                  .find(BasisStorageAttributes::StoreValues)
                  ->second &&
                locallyOwnedCellIter == feBDH->beginLocallyOwnedCells())
              {
                for (size_type iNode = 0; iNode < dofsPerCell; iNode++)
                  {
                    for (size_type qPoint = 0; qPoint < nQuadPointsPerCell;
                         qPoint++)
                      {
                        auto it = basisQuadStorageTmp.begin() +
                                  cellIndex * DofsPerCellxNumQuad +
                                  qPoint * dofsPerCell + iNode;
                        // iNode * nQuadPointsPerCell + qPoint;
                        *it = dealiiFEValues.shape_value(iNode, qPoint);
                      }
                  }
              }

            if (basisStorageAttributesBoolMap
                  .find(BasisStorageAttributes::StoreOverlap)
                  ->second)
              {
                for (size_type iNode = 0; iNode < dofsPerCell; iNode++)
                  {
                    for (size_type jNode = 0; jNode < dofsPerCell; jNode++)
                      {
                        *basisOverlapTmpIter = 0.0;
                        for (size_type qPoint = 0; qPoint < nQuadPointsPerCell;
                             qPoint++)
                          {
                            *basisOverlapTmpIter +=
                              dealiiFEValues.shape_value(iNode, qPoint) *
                              dealiiFEValues.shape_value(jNode, qPoint) *
                              dealiiFEValues.JxW(qPoint);
                          }
                        basisOverlapTmpIter++;
                      }
                  }
              }

            if (basisStorageAttributesBoolMap
                  .find(BasisStorageAttributes::StoreGradient)
                  ->second)
              {
                cellStartIdsBasisGradientQuadStorage[cellIndex] =
                  cellIndex * nDimxDofsPerCellxNumQuad;
                for (size_type iNode = 0; iNode < dofsPerCell; iNode++)
                  {
                    for (size_type qPoint = 0; qPoint < nQuadPointsPerCell;
                         qPoint++)
                      {
                        auto shapeGrad =
                          dealiiFEValues.shape_grad(iNode, qPoint);
                        for (size_type iDim = 0; iDim < dim; iDim++)
                          {
                            auto it = basisGradientQuadStorageTmp.begin() +
                                      cellIndex * nDimxDofsPerCellxNumQuad +
                                      qPoint * dim * dofsPerCell +
                                      iDim * dofsPerCell + iNode;
                            // iDim * DofsPerCellxNumQuad +
                            // iNode * nQuadPointsPerCell + qPoint;
                            *it = shapeGrad[iDim];
                          }
                      }
                  }
              }

            if (basisStorageAttributesBoolMap
                  .find(BasisStorageAttributes::StoreHessian)
                  ->second)
              {
                cellStartIdsBasisHessianQuadStorage[cellIndex] =
                  cellIndex * nDimSqxDofsPerCellxNumQuad;
                for (size_type iNode = 0; iNode < dofsPerCell; iNode++)
                  {
                    for (size_type qPoint = 0; qPoint < nQuadPointsPerCell;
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
                                  cellIndex * nDimSqxDofsPerCellxNumQuad +
                                  qPoint * dim * dim * dofsPerCell +
                                  iDim * dim * dofsPerCell +
                                  jDim * dofsPerCell + iNode;
                                // iDim * nDimxDofsPerCellxNumQuad +
                                // jDim * DofsPerCellxNumQuad +
                                // iNode * nQuadPointsPerCell + qPoint;
                                *it = shapeHessian[iDim][jDim];
                              }
                          }
                      }
                  }
              }

            cellIndex++;
          }

        if (basisStorageAttributesBoolMap
              .find(BasisStorageAttributes::StoreValues)
              ->second)
          {
            utils::MemoryTransfer<memorySpace, utils::MemorySpace::HOST>::copy(
              basisQuadStorageTmp.size(),
              basisQuadStorage->data(),
              basisQuadStorageTmp.data());
          }

        if (basisStorageAttributesBoolMap
              .find(BasisStorageAttributes::StoreGradient)
              ->second)
          {
            utils::MemoryTransfer<memorySpace, utils::MemorySpace::HOST>::copy(
              basisGradientQuadStorageTmp.size(),
              basisGradientQuadStorage->data(),
              basisGradientQuadStorageTmp.data());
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

        if (basisStorageAttributesBoolMap
              .find(BasisStorageAttributes::StoreOverlap)
              ->second)
          {
            utils::MemoryTransfer<memorySpace, utils::MemorySpace::HOST>::copy(
              basisOverlapTmp.size(),
              basisOverlap->data(),
              basisOverlapTmp.data());
          }
      }


      template <typename ValueTypeBasisCoeff,
                typename ValueTypeBasisData,
                utils::MemorySpace memorySpace,
                size_type          dim>
      void
      storeGradNiGradNjHRefinedSameQuadEveryCell(
        std::shared_ptr<
          const CFEBasisDofHandlerDealii<ValueTypeBasisCoeff, memorySpace, dim>>
          feBDH,
        std::shared_ptr<
          typename BasisDataStorage<ValueTypeBasisData, memorySpace>::Storage>
          &                                         basisGradNiGradNj,
        const quadrature::QuadratureRuleAttributes &quadratureRuleAttributes,
        std::shared_ptr<const quadrature::QuadratureRuleContainer>
                                 quadratureRuleContainer,
        dealii::Quadrature<dim> &dealiiQuadratureRule)

      {
        bool numCellsZero = feBDH->nLocallyOwnedCells() == 0 ? true : false;
        const quadrature::QuadratureFamily quadratureFamily =
          quadratureRuleAttributes.getQuadratureFamily();
        const size_type num1DQuadPoints =
          quadratureRuleAttributes.getNum1DPoints();
        // dealii::Quadrature<dim> dealiiQuadratureRule;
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
            const quadrature::QuadratureRuleGaussIterated &quadRule =
              dynamic_cast<const quadrature::QuadratureRuleGaussIterated &>(
                quadratureRuleContainer->getQuadratureRule(0));
            // if (!numCellsZero)
            //   {
            //     // get the parametric points and jxw in each cell according
            //     to
            //     // the attribute.
            //     size_type                     cellIndex = 0;
            //     const std::vector<utils::Point> &cellParametricQuadPoints =
            //       quadratureRuleContainer->getCellParametricPoints(cellIndex);
            //     std::vector<dealii::Point<dim, double>>
            //       dealiiParametricQuadPoints(0);

            //     // get the quad weights in each cell
            //     const std::vector<double> &quadWeights =
            //       quadratureRuleContainer->getCellQuadratureWeights(cellIndex);
            //     convertToDealiiPoint<dim>(cellParametricQuadPoints,
            //                               dealiiParametricQuadPoints);

            //     // Ask dealii to create quad rule in each cell
            //     dealiiQuadratureRule =
            //       dealii::Quadrature<dim>(dealiiParametricQuadPoints,
            //                               quadWeights);
            //   }
            dealiiQuadratureRule =
              dealii::QIterated<dim>(dealii::QGauss<1>(quadRule.order1D()),
                                     quadRule.numCopies());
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

        dealii::UpdateFlags dealiiUpdateFlags =
          dealii::update_gradients | dealii::update_JxW_values;

        // NOTE: cellId 0 passed as we assume h-refine finite element mesh in
        // this function
        const size_type       cellId = 0;
        dealii::FEValues<dim> dealiiFEValues(feBDH->getReferenceFE(cellId),
                                             dealiiQuadratureRule,
                                             dealiiUpdateFlags);
        const size_type numLocallyOwnedCells = feBDH->nLocallyOwnedCells();
        // NOTE: cellId 0 passed as we assume only H refined in this function
        const size_type                 dofsPerCell = feBDH->nCellDofs(cellId);
        std::vector<ValueTypeBasisData> basisGradNiGradNjTmp(0);


        basisGradNiGradNj = std::make_shared<
          typename BasisDataStorage<ValueTypeBasisData, memorySpace>::Storage>(
          numLocallyOwnedCells * dofsPerCell * dofsPerCell);
        basisGradNiGradNjTmp.resize(numLocallyOwnedCells * dofsPerCell *
                                      dofsPerCell,
                                    ValueTypeBasisData(0));
        auto locallyOwnedCellIter = feBDH->beginLocallyOwnedCells();
        std::shared_ptr<FECellDealii<dim>> feCellDealii = nullptr;
        if (numLocallyOwnedCells != 0)
          {
            feCellDealii = std::dynamic_pointer_cast<FECellDealii<dim>>(
              *locallyOwnedCellIter);
            utils::throwException(
              feCellDealii != nullptr,
              "Dynamic casting of FECellBase to FECellDealii not successful");
          }
        auto      basisGradNiGradNjTmpIter = basisGradNiGradNjTmp.begin();
        size_type cellIndex                = 0;

        const size_type nQuadPointsPerCell =
          numCellsZero ?
            0 :
            quadratureRuleContainer->nCellQuadraturePoints(cellIndex);
        // const size_type nQuadPointsPerCell =
        //   utils::mathFunctions::sizeTypePow(num1DQuadPoints, dim);

        for (; locallyOwnedCellIter != feBDH->endLocallyOwnedCells();
             ++locallyOwnedCellIter)
          {
            feCellDealii = std::dynamic_pointer_cast<FECellDealii<dim>>(
              *locallyOwnedCellIter);
            dealiiFEValues.reinit(feCellDealii->getDealiiFECellIter());
            //
            // NOTE: For a h-refined (i.e., uniform FE order) mesh with the same
            // quadraure rule in all elements, the classical FE basis values
            // remain the same across as in the reference cell (unit
            // n-dimensional cell). Thus, to optimize on memory we only store
            // the classical FE basis values on the first cell
            //

            for (size_type iNode = 0; iNode < dofsPerCell; iNode++)
              {
                for (size_type jNode = 0; jNode < dofsPerCell; jNode++)
                  {
                    *basisGradNiGradNjTmpIter = 0.0;
                    for (size_type qPoint = 0; qPoint < nQuadPointsPerCell;
                         qPoint++)
                      {
                        *basisGradNiGradNjTmpIter +=
                          (dealiiFEValues.shape_grad(iNode, qPoint) *
                           dealiiFEValues.shape_grad(jNode, qPoint)) *
                          dealiiFEValues.JxW(qPoint);
                      }
                    basisGradNiGradNjTmpIter++;
                  }
              }


            cellIndex++;
          }

        utils::MemoryTransfer<memorySpace, utils::MemorySpace::HOST>::copy(
          basisGradNiGradNjTmp.size(),
          basisGradNiGradNj->data(),
          basisGradNiGradNjTmp.data());
      }


      //
      // stores the classical FE basis data for a h-refined FE mesh
      // (i.e., uniform p in all elements) and for an adaptive quadrature
      //
      template <typename ValueTypeBasisCoeff,
                typename ValueTypeBasisData,
                utils::MemorySpace memorySpace,
                size_type          dim>
      void
      storeValuesHRefinedAdaptiveQuad(
        std::shared_ptr<
          const CFEBasisDofHandlerDealii<ValueTypeBasisCoeff, memorySpace, dim>>
          feBDH,
        std::shared_ptr<
          typename BasisDataStorage<ValueTypeBasisData, memorySpace>::Storage>
          &basisQuadStorage,
        std::shared_ptr<
          typename BasisDataStorage<ValueTypeBasisData, memorySpace>::Storage>
          &basisGradientQuadStorage,
        std::shared_ptr<
          typename BasisDataStorage<ValueTypeBasisData, memorySpace>::Storage>
          &basisHessianQuadStorage,
        std::shared_ptr<
          typename BasisDataStorage<ValueTypeBasisData, memorySpace>::Storage>
          &                                         basisOverlap,
        const quadrature::QuadratureRuleAttributes &quadratureRuleAttributes,
        std::shared_ptr<const quadrature::QuadratureRuleContainer>
                                quadratureRuleContainer,
        std::vector<size_type> &nQuadPointsInCell,
        std::vector<size_type> &cellStartIdsBasisQuadStorage,
        std::vector<size_type> &cellStartIdsBasisGradientQuadStorage,
        std::vector<size_type> &cellStartIdsBasisHessianQuadStorage,
        const BasisStorageAttributesBoolMap basisStorageAttributesBoolMap,
        // isFast selects, per cell, how the dealii::FEValues used below is
        // obtained
        const bool isFast = true)
      {
        const quadrature::QuadratureFamily quadratureFamily =
          quadratureRuleAttributes.getQuadratureFamily();
        if (!((quadratureFamily ==
               quadrature::QuadratureFamily::GAUSS_VARIABLE) ||
              (quadratureFamily ==
               quadrature::QuadratureFamily::GLL_VARIABLE) ||
              (quadratureFamily == quadrature::QuadratureFamily::ADAPTIVE)))
          {
            utils::throwException(
              false,
              "For storing of basis values for classical finite element basis "
              "on a variable quadrature rule across cells, the underlying "
              "quadrature family has to be quadrature::QuadratureFamily::GAUSS_VARIABLE "
              "or quadrature::QuadratureFamily::GLL_VARIABLE or quadrature::QuadratureFamily::ADAPTIVE");
          }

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
          dealiiUpdateFlags |= dealii::update_gradients;
        if (basisStorageAttributesBoolMap
              .find(BasisStorageAttributes::StoreHessian)
              ->second)
          dealiiUpdateFlags |= dealii::update_hessians;
        // NOTE: cellId 0 passed as we assume h-refined finite element mesh in
        // this function
        const size_type cellId               = 0;
        const size_type feOrder              = feBDH->getFEOrder(cellId);
        const size_type numLocallyOwnedCells = feBDH->nLocallyOwnedCells();
        // NOTE: cellId 0 passed as we assume only H refined in this function
        const size_type dofsPerCell = feBDH->nCellDofs(cellId);

        std::vector<ValueTypeBasisData> basisQuadStorageTmp(0);
        std::vector<ValueTypeBasisData> basisGradientQuadStorageTmp(0);
        std::vector<ValueTypeBasisData> basisHessianQuadStorageTmp(0);
        std::vector<ValueTypeBasisData> basisOverlapTmp(0);
        nQuadPointsInCell.resize(numLocallyOwnedCells, 0);

        const size_type nTotalQuadPoints =
          quadratureRuleContainer->nQuadraturePoints();
        if (basisStorageAttributesBoolMap
              .find(BasisStorageAttributes::StoreValues)
              ->second)
          {
            basisQuadStorage =
              std::make_shared<typename BasisDataStorage<ValueTypeBasisData,
                                                         memorySpace>::Storage>(
                dofsPerCell * nTotalQuadPoints);
            basisQuadStorageTmp.resize(dofsPerCell * nTotalQuadPoints,
                                       ValueTypeBasisData(0));
            cellStartIdsBasisQuadStorage.resize(numLocallyOwnedCells, 0);
          }

        if (basisStorageAttributesBoolMap
              .find(BasisStorageAttributes::StoreGradient)
              ->second)
          {
            basisGradientQuadStorage =
              std::make_shared<typename BasisDataStorage<ValueTypeBasisData,
                                                         memorySpace>::Storage>(
                dofsPerCell * dim * nTotalQuadPoints);
            basisGradientQuadStorageTmp.resize(dofsPerCell * dim *
                                                 nTotalQuadPoints,
                                               ValueTypeBasisData(0));
            cellStartIdsBasisGradientQuadStorage.resize(numLocallyOwnedCells,
                                                        0);
          }
        if (basisStorageAttributesBoolMap
              .find(BasisStorageAttributes::StoreHessian)
              ->second)
          {
            basisHessianQuadStorage =
              std::make_shared<typename BasisDataStorage<ValueTypeBasisData,
                                                         memorySpace>::Storage>(
                dofsPerCell * dim * dim * nTotalQuadPoints);
            basisHessianQuadStorageTmp.resize(dofsPerCell * dim * dim *
                                                nTotalQuadPoints,
                                              ValueTypeBasisData(0));
            cellStartIdsBasisHessianQuadStorage.resize(numLocallyOwnedCells, 0);
          }

        if (basisStorageAttributesBoolMap
              .find(BasisStorageAttributes::StoreOverlap)
              ->second)
          {
            basisOverlap =
              std::make_shared<typename BasisDataStorage<ValueTypeBasisData,
                                                         memorySpace>::Storage>(
                numLocallyOwnedCells * dofsPerCell * dofsPerCell);
            basisOverlapTmp.resize(numLocallyOwnedCells * dofsPerCell *
                                     dofsPerCell,
                                   ValueTypeBasisData(0));
          }

        auto locallyOwnedCellIter = feBDH->beginLocallyOwnedCells();
        std::shared_ptr<FECellDealii<dim>> feCellDealii = nullptr;
        if (numLocallyOwnedCells != 0)
          {
            feCellDealii = std::dynamic_pointer_cast<FECellDealii<dim>>(
              *locallyOwnedCellIter);
            utils::throwException(
              feCellDealii != nullptr,
              "Dynamic casting of FECellBase to FECellDealii not successful");
          }

        auto      basisOverlapTmpIter = basisOverlapTmp.begin();
        size_type cellIndex           = 0;

        // get the dealii FiniteElement object
        std::shared_ptr<const dealii::DoFHandler<dim>> dealiiDofHandler =
          feBDH->getDoFHandler();

        // Used only when isFast: holds one dealii::FEValues per *distinct*
        // quadrature rule (i.e. distinct set of points and weights)
        // encountered so far, not one per cell. Adaptive quadrature
        // typically leaves the bulk of cells (away from a
        // refined/singular region) sharing the exact same (unrefined)
        // rule -- even though quadrature::QuadratureRuleContainer hands
        // back a distinct QuadratureRule *object* per cell regardless, so
        // cells are matched by comparing actual point/weight content, not
        // object identity. Plain vector with a linear scan, since the
        // number of distinct adaptive-quadrature rules across a mesh is
        // expected to be small.
        std::vector<std::pair<std::vector<double>,
                              std::shared_ptr<dealii::FEValues<dim>>>>
          uniqueQuadFEValues;

        // only a rule shared by several cells keeps its FEValues
        std::map<std::vector<double>, size_type> numCellsWithQuadRule;
        if (isFast)
          for (size_type iCell = 0; iCell < numLocallyOwnedCells; iCell++)
            {
              std::vector<double> quadKey = utils::flatten(
                quadratureRuleContainer->getCellParametricPoints(iCell));
              const std::vector<double> &quadWeights =
                quadratureRuleContainer->getCellQuadratureWeights(iCell);
              quadKey.insert(quadKey.end(),
                             quadWeights.begin(),
                             quadWeights.end());
              numCellsWithQuadRule[quadKey]++;
            }

        size_type cumulativeQuadPoints = 0;
        for (; locallyOwnedCellIter != feBDH->endLocallyOwnedCells();
             ++locallyOwnedCellIter)
          {
            size_type nQuadPointInCell =
              quadratureRuleContainer->nCellQuadraturePoints(cellIndex);
            nQuadPointsInCell[cellIndex] = nQuadPointInCell;
            const std::vector<dftefe::utils::Point> &cellParametricQuadPoints =
              quadratureRuleContainer->getCellParametricPoints(cellIndex);
            std::vector<double> cellJxWValues =
              quadratureRuleContainer->getCellJxW(cellIndex);
            std::vector<dealii::Point<dim, double>> dealiiParametricQuadPoints(
              0);
            const std::vector<double> &quadWeights =
              quadratureRuleContainer->getCellQuadratureWeights(cellIndex);
            convertToDealiiPoint<dim>(cellParametricQuadPoints,
                                      dealiiParametricQuadPoints);
            feCellDealii = std::dynamic_pointer_cast<FECellDealii<dim>>(
              *locallyOwnedCellIter);

            // The only place isFast changes anything: how dealiiFEValues
            // is obtained. isFast == false rebuilds it fresh every cell
            // (the original behaviour); isFast == true looks it up from
            // uniqueQuadFEValues by exact quadrature-content match,
            // building (and remembering) a new one only on a miss.
            // Everything below that reads off dealiiFEValues is identical
            // either way -- the speedup comes entirely from skipping
            // the repeated, expensive dealii::FEValues construction
            // (dofsPerCell x nQuadPoint shape function evaluation) on a
            // cache hit; reinit() itself is cheap.
            std::unique_ptr<dealii::FEValues<dim>> freshFEValues;
            dealii::FEValues<dim> *                dealiiFEValuesPtr = nullptr;
            std::vector<double> quadKey;
            if (isFast)
              {
                quadKey = utils::flatten(cellParametricQuadPoints);
                quadKey.insert(quadKey.end(),
                               quadWeights.begin(),
                               quadWeights.end());
              }
            if (isFast && numCellsWithQuadRule[quadKey] > 1)
              {
                std::shared_ptr<dealii::FEValues<dim>> matchedFEValues;
                for (const auto &entry : uniqueQuadFEValues)
                  if (entry.first == quadKey)
                    {
                      matchedFEValues = entry.second;
                      break;
                    }

                if (!matchedFEValues)
                  {
                    dealii::Quadrature<dim> dealiiQuadratureRule(
                      dealiiParametricQuadPoints, quadWeights);
                    matchedFEValues = std::make_shared<dealii::FEValues<dim>>(
                      feBDH->getReferenceFE(cellIndex),
                      dealiiQuadratureRule,
                      dealiiUpdateFlags);
                    uniqueQuadFEValues.emplace_back(std::move(quadKey),
                                                    matchedFEValues);
                  }
                matchedFEValues->reinit(feCellDealii->getDealiiFECellIter());
                dealiiFEValuesPtr = matchedFEValues.get();
              }
            else
              {
                dealii::Quadrature<dim> dealiiQuadratureRule(
                  dealiiParametricQuadPoints, quadWeights);
                freshFEValues =
                  std::make_unique<dealii::FEValues<dim>>(feBDH->getReferenceFE(
                                                            cellIndex),
                                                          dealiiQuadratureRule,
                                                          dealiiUpdateFlags);
                freshFEValues->reinit(feCellDealii->getDealiiFECellIter());
                dealiiFEValuesPtr = freshFEValues.get();
              }
            dealii::FEValues<dim> &dealiiFEValues = *dealiiFEValuesPtr;
            if (basisStorageAttributesBoolMap
                  .find(BasisStorageAttributes::StoreValues)
                  ->second)
              {
                cellStartIdsBasisQuadStorage[cellIndex] =
                  cumulativeQuadPoints * dofsPerCell;
                for (size_type iNode = 0; iNode < dofsPerCell; iNode++)
                  {
                    for (size_type qPoint = 0; qPoint < nQuadPointInCell;
                         qPoint++)
                      {
                        auto it = basisQuadStorageTmp.begin() +
                                  cumulativeQuadPoints * dofsPerCell +
                                  qPoint * dofsPerCell + iNode;
                        // iNode * nQuadPointInCell + qPoint;
                        *it = dealiiFEValues.shape_value(iNode, qPoint);
                      }
                  }
              }

            if (basisStorageAttributesBoolMap
                  .find(BasisStorageAttributes::StoreOverlap)
                  ->second)
              {
                for (size_type iNode = 0; iNode < dofsPerCell; iNode++)
                  {
                    for (size_type jNode = 0; jNode < dofsPerCell; jNode++)
                      {
                        *basisOverlapTmpIter = 0.0;
                        for (size_type qPoint = 0; qPoint < nQuadPointInCell;
                             qPoint++)
                          {
                            *basisOverlapTmpIter +=
                              dealiiFEValues.shape_value(iNode, qPoint) *
                              dealiiFEValues.shape_value(jNode, qPoint) *
                              cellJxWValues[qPoint];
                          }
                        basisOverlapTmpIter++;
                      }
                  }
              }

            if (basisStorageAttributesBoolMap
                  .find(BasisStorageAttributes::StoreGradient)
                  ->second)
              {
                cellStartIdsBasisGradientQuadStorage[cellIndex] =
                  cumulativeQuadPoints * dim * dofsPerCell;
                for (size_type iNode = 0; iNode < dofsPerCell; iNode++)
                  {
                    for (size_type qPoint = 0; qPoint < nQuadPointInCell;
                         qPoint++)
                      {
                        auto shapeGrad =
                          dealiiFEValues.shape_grad(iNode, qPoint);
                        for (size_type iDim = 0; iDim < dim; iDim++)
                          {
                            auto it = basisGradientQuadStorageTmp.begin() +
                                      cumulativeQuadPoints * dim * dofsPerCell +
                                      qPoint * dim * dofsPerCell +
                                      iDim * dofsPerCell + iNode;
                            // iDim * dofsPerCell * nQuadPointInCell +
                            // iNode * nQuadPointInCell + qPoint;
                            *it = shapeGrad[iDim];
                          }
                      }
                  }
              }

            if (basisStorageAttributesBoolMap
                  .find(BasisStorageAttributes::StoreHessian)
                  ->second)
              {
                cellStartIdsBasisHessianQuadStorage[cellIndex] =
                  cumulativeQuadPoints * dim * dim * dofsPerCell;
                for (size_type iNode = 0; iNode < dofsPerCell; iNode++)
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
                                auto it = basisHessianQuadStorageTmp.begin() +
                                          cumulativeQuadPoints * dim * dim *
                                            dofsPerCell +
                                          qPoint * dim * dim * dofsPerCell +
                                          iDim * dim * dofsPerCell +
                                          jDim * dofsPerCell + iNode;
                                // iDim * dim * dofsPerCell * nQuadPointInCell +
                                // jDim * dofsPerCell * nQuadPointInCell +
                                // iNode * nQuadPointInCell + qPoint;
                                *it = shapeHessian[iDim][jDim];
                              }
                          }
                      }
                  }
              }

            cellIndex++;
            cumulativeQuadPoints += nQuadPointInCell;
          }

        if (basisStorageAttributesBoolMap
              .find(BasisStorageAttributes::StoreValues)
              ->second)
          {
            utils::MemoryTransfer<memorySpace, utils::MemorySpace::HOST>::copy(
              basisQuadStorageTmp.size(),
              basisQuadStorage->data(),
              basisQuadStorageTmp.data());
          }

        if (basisStorageAttributesBoolMap
              .find(BasisStorageAttributes::StoreGradient)
              ->second)
          {
            utils::MemoryTransfer<memorySpace, utils::MemorySpace::HOST>::copy(
              basisGradientQuadStorageTmp.size(),
              basisGradientQuadStorage->data(),
              basisGradientQuadStorageTmp.data());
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

        if (basisStorageAttributesBoolMap
              .find(BasisStorageAttributes::StoreOverlap)
              ->second)
          {
            utils::MemoryTransfer<memorySpace, utils::MemorySpace::HOST>::copy(
              basisOverlapTmp.size(),
              basisOverlap->data(),
              basisOverlapTmp.data());
          }
      }

      template <typename ValueTypeBasisCoeff,
                typename ValueTypeBasisData,
                utils::MemorySpace memorySpace,
                size_type          dim>
      void
      storeGradNiGradNjHRefinedAdaptiveQuad(
        std::shared_ptr<
          const CFEBasisDofHandlerDealii<ValueTypeBasisCoeff, memorySpace, dim>>
          feBDH,
        std::shared_ptr<
          typename BasisDataStorage<ValueTypeBasisData, memorySpace>::Storage>
          &                                         basisGradNiGradNj,
        const quadrature::QuadratureRuleAttributes &quadratureRuleAttributes,
        std::shared_ptr<const quadrature::QuadratureRuleContainer>
          quadratureRuleContainer)
      {
        const quadrature::QuadratureFamily quadratureFamily =
          quadratureRuleAttributes.getQuadratureFamily();
        if (!((quadratureFamily ==
               quadrature::QuadratureFamily::GAUSS_VARIABLE) ||
              (quadratureFamily ==
               quadrature::QuadratureFamily::GLL_VARIABLE) ||
              (quadratureFamily == quadrature::QuadratureFamily::ADAPTIVE)))
          {
            utils::throwException(
              false,
              "For storing of basis values for classical finite element basis "
              "on a variable quadrature rule across cells, the underlying "
              "quadrature family has to be quadrature::QuadratureFamily::GAUSS_VARIABLE "
              "or quadrature::QuadratureFamily::GLL_VARIABLE or quadrature::QuadratureFamily::ADAPTIVE");
          }


        dealii::UpdateFlags dealiiUpdateFlags =
          dealii::update_gradients | dealii::update_JxW_values;

        // NOTE: cellId 0 passed as we assume h-refined finite element mesh in
        // this function
        const size_type cellId               = 0;
        const size_type feOrder              = feBDH->getFEOrder(cellId);
        const size_type numLocallyOwnedCells = feBDH->nLocallyOwnedCells();
        // NOTE: cellId 0 passed as we assume only H refined in this function
        const size_type dofsPerCell = feBDH->nCellDofs(cellId);

        std::vector<ValueTypeBasisData> basisGradNiGradNjTmp(0);

        const size_type nTotalQuadPoints =
          quadratureRuleContainer->nQuadraturePoints();


        basisGradNiGradNj = std::make_shared<
          typename BasisDataStorage<ValueTypeBasisData, memorySpace>::Storage>(
          numLocallyOwnedCells * dofsPerCell * dofsPerCell);
        basisGradNiGradNjTmp.resize(numLocallyOwnedCells * dofsPerCell *
                                      dofsPerCell,
                                    ValueTypeBasisData(0));
        auto locallyOwnedCellIter = feBDH->beginLocallyOwnedCells();
        std::shared_ptr<FECellDealii<dim>> feCellDealii = nullptr;
        if (numLocallyOwnedCells != 0)
          {
            feCellDealii = std::dynamic_pointer_cast<FECellDealii<dim>>(
              *locallyOwnedCellIter);
            utils::throwException(
              feCellDealii != nullptr,
              "Dynamic casting of FECellBase to FECellDealii not successful");
          }

        auto      basisGradNiGradNjTmpIter = basisGradNiGradNjTmp.begin();
        size_type cellIndex                = 0;

        // get the dealii FiniteElement object
        std::shared_ptr<const dealii::DoFHandler<dim>> dealiiDofHandler =
          feBDH->getDoFHandler();

        size_type cumulativeQuadPoints = 0;
        for (; locallyOwnedCellIter != feBDH->endLocallyOwnedCells();
             ++locallyOwnedCellIter)
          {
            size_type nQuadPointInCell =
              quadratureRuleContainer->nCellQuadraturePoints(cellIndex);
            const std::vector<dftefe::utils::Point> &cellParametricQuadPoints =
              quadratureRuleContainer->getCellParametricPoints(cellIndex);
            std::vector<double> cellJxWValues =
              quadratureRuleContainer->getCellJxW(cellIndex);
            std::vector<dealii::Point<dim, double>> dealiiParametricQuadPoints(
              0);
            const std::vector<double> &quadWeights =
              quadratureRuleContainer->getCellQuadratureWeights(cellIndex);
            convertToDealiiPoint<dim>(cellParametricQuadPoints,
                                      dealiiParametricQuadPoints);
            dealii::Quadrature<dim> dealiiQuadratureRule(
              dealiiParametricQuadPoints, quadWeights);
            dealii::FEValues<dim> dealiiFEValues(feBDH->getReferenceFE(
                                                   cellIndex),
                                                 dealiiQuadratureRule,
                                                 dealiiUpdateFlags);
            feCellDealii = std::dynamic_pointer_cast<FECellDealii<dim>>(
              *locallyOwnedCellIter);
            dealiiFEValues.reinit(feCellDealii->getDealiiFECellIter());

            for (size_type iNode = 0; iNode < dofsPerCell; iNode++)
              {
                for (size_type jNode = 0; jNode < dofsPerCell; jNode++)
                  {
                    *basisGradNiGradNjTmpIter = 0.0;
                    for (size_type qPoint = 0; qPoint < nQuadPointInCell;
                         qPoint++)
                      {
                        *basisGradNiGradNjTmpIter +=
                          (dealiiFEValues.shape_grad(iNode, qPoint) *
                           dealiiFEValues.shape_grad(jNode, qPoint)) *
                          cellJxWValues[qPoint];
                      }
                    basisGradNiGradNjTmpIter++;
                  }
              }


            cellIndex++;
            cumulativeQuadPoints += nQuadPointInCell;
          }

        utils::MemoryTransfer<memorySpace, utils::MemorySpace::HOST>::copy(
          basisGradNiGradNjTmp.size(),
          basisGradNiGradNj->data(),
          basisGradNiGradNjTmp.data());
      }
      /*
            template <typename ValueTypeBasisData,utils::MemorySpace
         memorySpace, size_type dim> void storeValues(std::shared_ptr<const
         CFEBasisDofHandlerDealii<ValueTypeBasisCoeff, memorySpace, dim>> feBDH,
         std::shared_ptr<typename BasisDataStorage<ValueTypeBasisData,
         memorySpace>::Storage> basisQuadStorage, std::shared_ptr<typename
         BasisDataStorage<ValueTypeBasisData, memorySpace>::Storage>
         basisGradientQuadStorage, std::shared_ptr<typename
         BasisDataStorage<ValueTypeBasisData, memorySpace>::Storage>
         basisHessianQuadStorage, std::shared_ptr<typename
         BasisDataStorage<ValueTypeBasisData, memorySpace>::Storage>
         basisOverlap, const quadrature::QuadratureRuleAttributes
         &quadratureRuleAttributes, const bool                      storeValues,
         const bool storeGradients, const bool storeHessians)
            {
              const quadrature::QuadratureFamily quadratureFamily =
                quadratureRuleAttributes.getQuadratureFamily();
              if ((quadratureFamily == quadrature::QuadratureFamily::GAUSS) ||
                  (quadratureFamily == quadrature::QuadratureFamily::GLL))
                {
                  if (feBDH->isHPRefined() == false)
                    {
                      storeValuesHRefinedSameQuadEveryCell
                        <ValueTypeBasisData,memorySpace, dim >(feBDH,
                                                           basisQuadStorage,
                                                           basisGradientQuadStorage,
                                                           basisHessianQuadStorage,
                                                           basisOverlap,
                                                           quadratureRuleAttributes,
                                                           storeValues,
                                                           storeGradients,
                                                           storeHessians);
                    }
                }
            }

            */

    } // namespace CFEBasisDataStorageDealiiInternal

    template <typename ValueTypeBasisCoeff,
              typename ValueTypeBasisData,
              dftefe::utils::MemorySpace memorySpace,
              size_type                  dim>
    CFEBasisDataStorageDealii<ValueTypeBasisCoeff,
                              ValueTypeBasisData,
                              memorySpace,
                              dim>::
      CFEBasisDataStorageDealii(
        std::shared_ptr<const BasisDofHandler>      feBDH,
        const quadrature::QuadratureRuleAttributes &quadratureRuleAttributes,
        const BasisStorageAttributesBoolMap basisStorageAttributesBoolMap,
        linearAlgebra::LinAlgOpContext<memorySpace> &linAlgOpContext)
      : d_dofsInCell(0)
      , d_cellStartIdsBasisOverlap(0)
      , d_quadratureRuleAttributes(quadratureRuleAttributes)
      , d_basisStorageAttributesBoolMap(basisStorageAttributesBoolMap)
      , d_linAlgOpContext(linAlgOpContext)
    {
      d_evaluateBasisData = false;
      d_isUniformQuad     = false;
      d_feBDH             = std::dynamic_pointer_cast<
        const CFEBasisDofHandlerDealii<ValueTypeBasisCoeff, memorySpace, dim>>(
        feBDH);
      utils::throwException(
        d_feBDH != nullptr,
        " Could not cast the FEBasisDofHandler to CFEBasisDofHandlerDealii in CFEBasisDataStorageDealii");
      //      const size_type numConstraints  = constraintsVec.size();
      // const size_type numQuadRuleType = quadratureRuleAttributesVec.size();
      std::shared_ptr<const dealii::DoFHandler<dim>> dofHandler =
        d_feBDH->getDoFHandler();
      const size_type numLocallyOwnedCells = d_feBDH->nLocallyOwnedCells();
      d_dofsInCell.resize(numLocallyOwnedCells, 0);
      d_cellStartIdsBasisOverlap.resize(numLocallyOwnedCells, 0);
      d_cellStartIdsGradNiGradNj.resize(numLocallyOwnedCells, 0);
      size_type cumulativeBasisOverlapId = 0;
      for (size_type iCell = 0; iCell < numLocallyOwnedCells; ++iCell)
        {
          d_dofsInCell[iCell]               = d_feBDH->nCellDofs(iCell);
          d_cellStartIdsBasisOverlap[iCell] = cumulativeBasisOverlapId;

          // Storing this is redundant but can help in readability
          d_cellStartIdsGradNiGradNj[iCell] = d_cellStartIdsBasisOverlap[iCell];

          cumulativeBasisOverlapId +=
            d_feBDH->nCellDofs(iCell) * d_feBDH->nCellDofs(iCell);
        }
    }

    // template <typename ValueTypeBasisData,
    //           utils::MemorySpace memorySpace,
    //           size_type          dim>
    // void
    // CFEBasisDataStorageDealii<ValueTypeBasisCoeff, ValueTypeBasisData,
    // memorySpace, dim>::
    //   evaluateBasisData(
    //     std::shared_ptr<const quadrature::QuadratureRuleContainer>
    //                                                 quadratureRuleContainer,
    //     const quadrature::QuadratureRuleAttributes &quadratureRuleAttributes,
    //     const BasisStorageAttributesBoolMap basisStorageAttributesBoolMap)
    // {
    //   std::shared_ptr<
    //     typename BasisDataStorage<ValueTypeBasisData, memorySpace>::Storage>
    //     basisQuadStorage;
    //   std::shared_ptr<
    //     typename BasisDataStorage<ValueTypeBasisData, memorySpace>::Storage>
    //     basisGradientQuadStorage;
    //   std::shared_ptr<
    //     typename BasisDataStorage<ValueTypeBasisData, memorySpace>::Storage>
    //     basisHessianQuadStorage;
    //   std::shared_ptr<
    //     typename BasisDataStorage<ValueTypeBasisData, memorySpace>::Storage>
    //                          basisOverlap;
    //   std::vector<size_type> nQuadPointsInCell(0);
    //   std::vector<size_type> cellStartIdsBasisQuadStorage(0);
    //   std::vector<size_type> cellStartIdsBasisGradientQuadStorage(0);
    //   std::vector<size_type> cellStartIdsBasisHessianQuadStorage(0);

    //   CFEBasisDataStorageDealiiInternal::
    //     storeValuesHRefinedAdaptiveQuad<ValueTypeBasisData, memorySpace,
    //     dim>(
    //       d_feBDH,
    //       basisQuadStorage,
    //       basisGradientQuadStorage,
    //       basisHessianQuadStorage,
    //       basisOverlap,
    //       quadratureRuleAttributes,
    //       quadratureRuleContainer,
    //       nQuadPointsInCell,
    //       cellStartIdsBasisQuadStorage,
    //       cellStartIdsBasisGradientQuadStorage,
    //       cellStartIdsBasisHessianQuadStorage,
    //       basisStorageAttributesBoolMap);

    //   d_quadratureRuleContainer[quadratureRuleAttributes] =
    //     quadratureRuleContainer;

    //   if (basisStorageAttributesBoolMap
    //         .find(BasisStorageAttributes::StoreValues)
    //         ->second)
    //     {
    //       d_basisQuadStorage[quadratureRuleAttributes] = basisQuadStorage;
    //       d_cellStartIdsBasisQuadStorage[quadratureRuleAttributes] =
    //         cellStartIdsBasisQuadStorage;
    //     }

    //   if (basisStorageAttributesBoolMap
    //         .find(BasisStorageAttributes::StoreGradient)
    //         ->second)
    //     {
    //       d_basisGradientQuadStorage[quadratureRuleAttributes] =
    //         basisGradientQuadStorage;
    //       d_cellStartIdsBasisGradientQuadStorage[quadratureRuleAttributes] =
    //         cellStartIdsBasisGradientQuadStorage;
    //     }
    //   if (basisStorageAttributesBoolMap
    //         .find(BasisStorageAttributes::StoreHessian)
    //         ->second)
    //     {
    //       d_basisHessianQuadStorage[quadratureRuleAttributes] =
    //         basisHessianQuadStorage;
    //       d_cellStartIdsBasisHessianQuadStorage[quadratureRuleAttributes] =
    //         cellStartIdsBasisHessianQuadStorage;
    //     }

    //   d_basisOverlap[quadratureRuleAttributes]      = basisOverlap;
    //   d_nQuadPointsIncell[quadratureRuleAttributes] = nQuadPointsInCell;


    //   if (basisStorageAttributesBoolMap
    //         .find(BasisStorageAttributes::StoreGradNiGradNj)
    //         ->second)
    //     {
    //       std::shared_ptr<
    //         typename BasisDataStorage<ValueTypeBasisData,
    //         memorySpace>::Storage> basisGradNiGradNj;

    //       CFEBasisDataStorageDealiiInternal::
    //         storeGradNiGradNjHRefinedAdaptiveQuad<ValueTypeBasisData,
    //                                               memorySpace,
    //                                               dim>(d_feBDH,
    //                                                    basisGradNiGradNj,
    //                                                    quadratureRuleAttributes,
    //                                                    quadratureRuleContainer);
    //       d_basisGradNiGradNj[quadratureRuleAttributes] = basisGradNiGradNj;
    //     }
    //   if
    //   (basisStorageAttributesBoolMap.find(BasisStorageAttributes::StoreJxW)
    //         ->second)
    //     {
    //       std::shared_ptr<
    //         typename BasisDataStorage<ValueTypeBasisData,
    //         memorySpace>::Storage> jxwQuadStorage;

    //       const std::vector<double> &jxwVec =
    //         d_quadratureRuleContainer[quadratureRuleAttributes]->getJxW();
    //       jxwQuadStorage =
    //         std::make_shared<typename BasisDataStorage<ValueTypeBasisData,
    //                                                    memorySpace>::Storage>(
    //           jxwVec.size());

    //       utils::MemoryTransfer<memorySpace, utils::MemorySpace::HOST>::copy(
    //         jxwVec.size(), jxwQuadStorage->data(), jxwVec.data());

    //       d_JxWStorage[quadratureRuleAttributes] = jxwQuadStorage;
    //     }
    // }

    template <typename ValueTypeBasisCoeff,
              typename ValueTypeBasisData,
              dftefe::utils::MemorySpace memorySpace,
              size_type                  dim>
    void
    CFEBasisDataStorageDealii<ValueTypeBasisCoeff,
                              ValueTypeBasisData,
                              memorySpace,
                              dim>::
      evaluateBasisData(
        const quadrature::QuadratureRuleAttributes &quadratureRuleAttributes,
        const BasisStorageAttributesBoolMap basisStorageAttributesBoolMap)
    {
      d_evaluateBasisData = true;
      d_isUniformQuad     = true;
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
              d_feBDH->getTriangulation(),
              linearCellMappingDealii);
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
              d_feBDH->getTriangulation(),
              linearCellMappingDealii);
        }
      else
        utils::throwException<utils::InvalidArgument>(
          false, "Incorrect arguments given for this Quadrature family.");

      std::shared_ptr<
        typename BasisDataStorage<ValueTypeBasisData, memorySpace>::Storage>
        basisQuadStorage;
      std::shared_ptr<
        typename BasisDataStorage<ValueTypeBasisData, memorySpace>::Storage>
        basisGradientQuadStorage;
      std::shared_ptr<
        typename BasisDataStorage<ValueTypeBasisData, memorySpace>::Storage>
        basisHessianQuadStorage;
      std::shared_ptr<
        typename BasisDataStorage<ValueTypeBasisData, memorySpace>::Storage>
        basisOverlap;

      std::vector<size_type> nQuadPointsInCell(0);
      std::vector<size_type> cellStartIdsBasisQuadStorage(0);
      std::vector<size_type> cellStartIdsBasisGradientQuadStorage(0);
      std::vector<size_type> cellStartIdsBasisHessianQuadStorage(0);
      CFEBasisDataStorageDealiiInternal::storeValuesHRefinedSameQuadEveryCell<
        ValueTypeBasisCoeff,
        ValueTypeBasisData,
        memorySpace,
        dim>(d_feBDH,
             basisQuadStorage,
             basisGradientQuadStorage,
             basisHessianQuadStorage,
             basisOverlap,
             quadratureRuleAttributes,
             d_quadratureRuleContainer,
             nQuadPointsInCell,
             cellStartIdsBasisQuadStorage,
             cellStartIdsBasisGradientQuadStorage,
             cellStartIdsBasisHessianQuadStorage,
             basisStorageAttributesBoolMap,
             d_dealiiQuadratureRule);

      if (basisStorageAttributesBoolMap
            .find(BasisStorageAttributes::StoreValues)
            ->second)
        {
          d_basisQuadStorage             = std::move(basisQuadStorage);
          d_cellStartIdsBasisQuadStorage = cellStartIdsBasisQuadStorage;
        }

      if (basisStorageAttributesBoolMap
            .find(BasisStorageAttributes::StoreGradient)
            ->second)
        {
          d_basisGradientQuadStorage = std::move(basisGradientQuadStorage);
          d_cellStartIdsBasisGradientQuadStorage =
            cellStartIdsBasisGradientQuadStorage;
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
          d_basisOverlap = std::move(basisOverlap);
        }
      d_nQuadPointsIncell = nQuadPointsInCell;

      if (basisStorageAttributesBoolMap
            .find(BasisStorageAttributes::StoreGradNiGradNj)
            ->second)
        {
          std::shared_ptr<
            typename BasisDataStorage<ValueTypeBasisData, memorySpace>::Storage>
            basisGradNiNj;
          CFEBasisDataStorageDealiiInternal::
            storeGradNiGradNjHRefinedSameQuadEveryCell<ValueTypeBasisCoeff,
                                                       ValueTypeBasisData,
                                                       memorySpace,
                                                       dim>(
              d_feBDH,
              basisGradNiNj,
              quadratureRuleAttributes,
              d_quadratureRuleContainer,
              d_dealiiQuadratureRule);

          d_basisGradNiGradNj = std::move(basisGradNiNj);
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
    CFEBasisDataStorageDealii<ValueTypeBasisCoeff,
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

      if (quadFamily == quadrature::QuadratureFamily::GAUSS_VARIABLE ||
          quadFamily == quadrature::QuadratureFamily::GLL_VARIABLE ||
          quadFamily == quadrature::QuadratureFamily::ADAPTIVE ||
          quadFamily == quadrature::QuadratureFamily::GAUSS_SUBDIVIDED ||
          quadFamily == quadrature::QuadratureFamily::GAUSS ||
          quadFamily == quadrature::QuadratureFamily::GLL)
        d_quadratureRuleContainer = quadratureRuleContainer;
      else
        utils::throwException<utils::InvalidArgument>(
          false, "Incorrect arguments given for this Quadrature family.");

      std::shared_ptr<
        typename BasisDataStorage<ValueTypeBasisData, memorySpace>::Storage>
        basisQuadStorage;
      std::shared_ptr<
        typename BasisDataStorage<ValueTypeBasisData, memorySpace>::Storage>
        basisGradientQuadStorage;
      std::shared_ptr<
        typename BasisDataStorage<ValueTypeBasisData, memorySpace>::Storage>
        basisHessianQuadStorage;
      std::shared_ptr<
        typename BasisDataStorage<ValueTypeBasisData, memorySpace>::Storage>
                             basisOverlap;
      std::vector<size_type> nQuadPointsInCell(0);
      std::vector<size_type> cellStartIdsBasisQuadStorage(0);
      std::vector<size_type> cellStartIdsBasisGradientQuadStorage(0);
      std::vector<size_type> cellStartIdsBasisHessianQuadStorage(0);

      if (quadFamily == quadrature::QuadratureFamily::GAUSS_VARIABLE ||
          quadFamily == quadrature::QuadratureFamily::GLL_VARIABLE ||
          quadFamily == quadrature::QuadratureFamily::ADAPTIVE)
        CFEBasisDataStorageDealiiInternal::storeValuesHRefinedAdaptiveQuad<
          ValueTypeBasisCoeff,
          ValueTypeBasisData,
          memorySpace,
          dim>(d_feBDH,
               basisQuadStorage,
               basisGradientQuadStorage,
               basisHessianQuadStorage,
               basisOverlap,
               quadratureRuleAttributes,
               d_quadratureRuleContainer,
               nQuadPointsInCell,
               cellStartIdsBasisQuadStorage,
               cellStartIdsBasisGradientQuadStorage,
               cellStartIdsBasisHessianQuadStorage,
               basisStorageAttributesBoolMap);
      else
        {
          CFEBasisDataStorageDealiiInternal::
            storeValuesHRefinedSameQuadEveryCell<ValueTypeBasisCoeff,
                                                 ValueTypeBasisData,
                                                 memorySpace,
                                                 dim>(
              d_feBDH,
              basisQuadStorage,
              basisGradientQuadStorage,
              basisHessianQuadStorage,
              basisOverlap,
              quadratureRuleAttributes,
              d_quadratureRuleContainer,
              nQuadPointsInCell,
              cellStartIdsBasisQuadStorage,
              cellStartIdsBasisGradientQuadStorage,
              cellStartIdsBasisHessianQuadStorage,
              basisStorageAttributesBoolMap,
              d_dealiiQuadratureRule);
          d_isUniformQuad = true;
        }

      if (basisStorageAttributesBoolMap
            .find(BasisStorageAttributes::StoreValues)
            ->second)
        {
          d_basisQuadStorage             = std::move(basisQuadStorage);
          d_cellStartIdsBasisQuadStorage = cellStartIdsBasisQuadStorage;
        }

      if (basisStorageAttributesBoolMap
            .find(BasisStorageAttributes::StoreGradient)
            ->second)
        {
          d_basisGradientQuadStorage = std::move(basisGradientQuadStorage);
          d_cellStartIdsBasisGradientQuadStorage =
            cellStartIdsBasisGradientQuadStorage;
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
          d_basisOverlap = std::move(basisOverlap);
        }
      d_nQuadPointsIncell = nQuadPointsInCell;

      if (basisStorageAttributesBoolMap
            .find(BasisStorageAttributes::StoreGradNiGradNj)
            ->second)
        {
          std::shared_ptr<
            typename BasisDataStorage<ValueTypeBasisData, memorySpace>::Storage>
            basisGradNiGradNj;

          if (quadFamily == quadrature::QuadratureFamily::GAUSS_VARIABLE ||
              quadFamily == quadrature::QuadratureFamily::GLL_VARIABLE ||
              quadFamily == quadrature::QuadratureFamily::ADAPTIVE)
            CFEBasisDataStorageDealiiInternal::
              storeGradNiGradNjHRefinedAdaptiveQuad<ValueTypeBasisCoeff,
                                                    ValueTypeBasisData,
                                                    memorySpace,
                                                    dim>(
                d_feBDH,
                basisGradNiGradNj,
                quadratureRuleAttributes,
                quadratureRuleContainer);
          else
            CFEBasisDataStorageDealiiInternal::
              storeGradNiGradNjHRefinedSameQuadEveryCell<ValueTypeBasisCoeff,
                                                         ValueTypeBasisData,
                                                         memorySpace,
                                                         dim>(
                d_feBDH,
                basisGradNiGradNj,
                quadratureRuleAttributes,
                quadratureRuleContainer,
                d_dealiiQuadratureRule);
          d_basisGradNiGradNj = std::move(basisGradNiGradNj);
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
    CFEBasisDataStorageDealii<ValueTypeBasisCoeff,
                              ValueTypeBasisData,
                              memorySpace,
                              dim>::
      evaluateBasisData(
        const quadrature::QuadratureRuleAttributes &quadratureRuleAttributes,
        std::vector<std::shared_ptr<const quadrature::QuadratureRule>>
                                            quadratureRuleVec,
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

      // storeQuadRealPointsBool |=
      //     basisStorageAttributesBoolMap
      //     .find(BasisStorageAttributes::StoreQuadRealPoints)
      //     ->second;
      quadrature::QuadratureFamily quadFamily =
        quadratureRuleAttributes.getQuadratureFamily();

      if (quadFamily == quadrature::QuadratureFamily::GAUSS_VARIABLE ||
          quadFamily == quadrature::QuadratureFamily::GLL_VARIABLE)
        d_quadratureRuleContainer =
          std::make_shared<quadrature::QuadratureRuleContainer>(
            quadratureRuleAttributes,
            quadratureRuleVec,
            d_feBDH->getTriangulation(),
            linearCellMappingDealii);
      else
        utils::throwException<utils::InvalidArgument>(
          false, "Incorrect arguments given for this Quadrature family.");

      std::shared_ptr<
        typename BasisDataStorage<ValueTypeBasisData, memorySpace>::Storage>
        basisQuadStorage;
      std::shared_ptr<
        typename BasisDataStorage<ValueTypeBasisData, memorySpace>::Storage>
        basisGradientQuadStorage;
      std::shared_ptr<
        typename BasisDataStorage<ValueTypeBasisData, memorySpace>::Storage>
        basisHessianQuadStorage;
      std::shared_ptr<
        typename BasisDataStorage<ValueTypeBasisData, memorySpace>::Storage>
                             basisOverlap;
      std::vector<size_type> nQuadPointsInCell(0);
      std::vector<size_type> cellStartIdsBasisQuadStorage(0);
      std::vector<size_type> cellStartIdsBasisGradientQuadStorage(0);
      std::vector<size_type> cellStartIdsBasisHessianQuadStorage(0);

      CFEBasisDataStorageDealiiInternal::storeValuesHRefinedAdaptiveQuad<
        ValueTypeBasisCoeff,
        ValueTypeBasisData,
        memorySpace,
        dim>(d_feBDH,
             basisQuadStorage,
             basisGradientQuadStorage,
             basisHessianQuadStorage,
             basisOverlap,
             quadratureRuleAttributes,
             d_quadratureRuleContainer,
             nQuadPointsInCell,
             cellStartIdsBasisQuadStorage,
             cellStartIdsBasisGradientQuadStorage,
             cellStartIdsBasisHessianQuadStorage,
             basisStorageAttributesBoolMap);

      if (basisStorageAttributesBoolMap
            .find(BasisStorageAttributes::StoreValues)
            ->second)
        {
          d_basisQuadStorage             = std::move(basisQuadStorage);
          d_cellStartIdsBasisQuadStorage = cellStartIdsBasisQuadStorage;
        }

      if (basisStorageAttributesBoolMap
            .find(BasisStorageAttributes::StoreGradient)
            ->second)
        {
          d_basisGradientQuadStorage = std::move(basisGradientQuadStorage);
          d_cellStartIdsBasisGradientQuadStorage =
            cellStartIdsBasisGradientQuadStorage;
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
          d_basisOverlap = std::move(basisOverlap);
        }
      d_nQuadPointsIncell = nQuadPointsInCell;

      if (basisStorageAttributesBoolMap
            .find(BasisStorageAttributes::StoreGradNiGradNj)
            ->second)
        {
          std::shared_ptr<
            typename BasisDataStorage<ValueTypeBasisData, memorySpace>::Storage>
            basisGradNiGradNj;

          CFEBasisDataStorageDealiiInternal::
            storeGradNiGradNjHRefinedAdaptiveQuad<ValueTypeBasisCoeff,
                                                  ValueTypeBasisData,
                                                  memorySpace,
                                                  dim>(
              d_feBDH,
              basisGradNiGradNj,
              quadratureRuleAttributes,
              d_quadratureRuleContainer);
          d_basisGradNiGradNj = std::move(basisGradNiGradNj);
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
    CFEBasisDataStorageDealii<ValueTypeBasisCoeff,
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
      d_evaluateBasisData = true;
      utils::throwException<utils::InvalidArgument>(
        d_quadratureRuleAttributes == quadratureRuleAttributes,
        "Incorrect quadratureRuleAttributes given.");
      /**
       * @note We assume a linear mapping from the reference cell
       * to the real cell.
       */
      LinearCellMappingDealii<dim>         linearCellMappingDealii;
      ParentToChildCellsManagerDealii<dim> parentToChildCellsManagerDealii;

      quadrature::QuadratureFamily quadFamily =
        quadratureRuleAttributes.getQuadratureFamily();

      if (quadFamily == quadrature::QuadratureFamily::ADAPTIVE)
        {
          d_quadratureRuleContainer =
            std::make_shared<quadrature::QuadratureRuleContainer>(
              quadratureRuleAttributes,
              baseQuadratureRuleAdaptive,
              d_feBDH->getTriangulation(),
              linearCellMappingDealii,
              parentToChildCellsManagerDealii,
              functions,
              absoluteTolerances,
              relativeTolerances,
              integralThresholds,
              smallestCellVolume,
              maxRecursion);
        }
      else
        utils::throwException<utils::InvalidArgument>(
          false, "Incorrect arguments given for this Quadrature family.");

      std::shared_ptr<
        typename BasisDataStorage<ValueTypeBasisData, memorySpace>::Storage>
        basisQuadStorage;
      std::shared_ptr<
        typename BasisDataStorage<ValueTypeBasisData, memorySpace>::Storage>
        basisGradientQuadStorage;
      std::shared_ptr<
        typename BasisDataStorage<ValueTypeBasisData, memorySpace>::Storage>
        basisHessianQuadStorage;
      std::shared_ptr<
        typename BasisDataStorage<ValueTypeBasisData, memorySpace>::Storage>
                             basisOverlap;
      std::vector<size_type> nQuadPointsInCell(0);
      std::vector<size_type> cellStartIdsBasisQuadStorage(0);
      std::vector<size_type> cellStartIdsBasisGradientQuadStorage(0);
      std::vector<size_type> cellStartIdsBasisHessianQuadStorage(0);

      CFEBasisDataStorageDealiiInternal::storeValuesHRefinedAdaptiveQuad<
        ValueTypeBasisCoeff,
        ValueTypeBasisData,
        memorySpace,
        dim>(d_feBDH,
             basisQuadStorage,
             basisGradientQuadStorage,
             basisHessianQuadStorage,
             basisOverlap,
             quadratureRuleAttributes,
             d_quadratureRuleContainer,
             nQuadPointsInCell,
             cellStartIdsBasisQuadStorage,
             cellStartIdsBasisGradientQuadStorage,
             cellStartIdsBasisHessianQuadStorage,
             basisStorageAttributesBoolMap);

      if (basisStorageAttributesBoolMap
            .find(BasisStorageAttributes::StoreValues)
            ->second)
        {
          d_basisQuadStorage             = std::move(basisQuadStorage);
          d_cellStartIdsBasisQuadStorage = cellStartIdsBasisQuadStorage;
        }

      if (basisStorageAttributesBoolMap
            .find(BasisStorageAttributes::StoreGradient)
            ->second)
        {
          d_basisGradientQuadStorage = std::move(basisGradientQuadStorage);
          d_cellStartIdsBasisGradientQuadStorage =
            cellStartIdsBasisGradientQuadStorage;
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
          d_basisOverlap = std::move(basisOverlap);
        }
      d_nQuadPointsIncell = nQuadPointsInCell;

      if (basisStorageAttributesBoolMap
            .find(BasisStorageAttributes::StoreGradNiGradNj)
            ->second)
        {
          std::shared_ptr<
            typename BasisDataStorage<ValueTypeBasisData, memorySpace>::Storage>
            basisGradNiGradNj;

          CFEBasisDataStorageDealiiInternal::
            storeGradNiGradNjHRefinedAdaptiveQuad<ValueTypeBasisCoeff,
                                                  ValueTypeBasisData,
                                                  memorySpace,
                                                  dim>(
              d_feBDH,
              basisGradNiGradNj,
              quadratureRuleAttributes,
              d_quadratureRuleContainer);
          d_basisGradNiGradNj = std::move(basisGradNiGradNj);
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

    //------------------OTHER FNS -----------------------------

    //    template <typename ValueTypeBasisData, utils::MemorySpace memorySpace,
    //    size_type dim> std::shared_ptr<const
    //    quadrature::QuadratureRuleContainer>
    //    CFEBasisDataStorageDealii<ValueTypeBasisData, memorySpace,
    //    dim>::getCellQuadratureRuleContainer(
    //      const QuadratureRuleAttributes &quadratureRuleAttributes) const
    //    {
    //      utils::throwException(
    //        false,
    //        "  getCellQuadratureRuleContainer is not implemented ");
    //
    //      std::shared_ptr<const quadrature::QuadratureRuleContainer> cellQuad;
    //      return ;
    //
    //    }

    template <typename ValueTypeBasisCoeff,
              typename ValueTypeBasisData,
              dftefe::utils::MemorySpace memorySpace,
              size_type                  dim>
    const typename BasisDataStorage<ValueTypeBasisData, memorySpace>::Storage &
    CFEBasisDataStorageDealii<ValueTypeBasisCoeff,
                              ValueTypeBasisData,
                              memorySpace,
                              dim>::getBasisDataInAllCells() const
    {
      utils::throwException(
        d_evaluateBasisData,
        "Cannot call function before calling evaluateBasisData()");

      utils::throwException(
        d_basisStorageAttributesBoolMap
          .find(BasisStorageAttributes::StoreValues)
          ->second,
        "Basis values are not evaluated for the given QuadratureRuleAttributes");
      return *(d_basisQuadStorage);
    }

    template <typename ValueTypeBasisCoeff,
              typename ValueTypeBasisData,
              dftefe::utils::MemorySpace memorySpace,
              size_type                  dim>
    const typename BasisDataStorage<ValueTypeBasisData, memorySpace>::Storage &
    CFEBasisDataStorageDealii<ValueTypeBasisCoeff,
                              ValueTypeBasisData,
                              memorySpace,
                              dim>::getBasisGradientDataInAllCells() const
    {
      utils::throwException(
        d_evaluateBasisData,
        "Cannot call function before calling evaluateBasisData()");

      utils::throwException(
        d_basisStorageAttributesBoolMap
          .find(BasisStorageAttributes::StoreGradient)
          ->second,
        "Basis Gradients are not evaluated for the given QuadratureRuleAttributes");
      return *(d_basisGradientQuadStorage);
    }

    template <typename ValueTypeBasisCoeff,
              typename ValueTypeBasisData,
              dftefe::utils::MemorySpace memorySpace,
              size_type                  dim>
    const typename BasisDataStorage<ValueTypeBasisData, memorySpace>::Storage &
    CFEBasisDataStorageDealii<ValueTypeBasisCoeff,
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
    CFEBasisDataStorageDealii<ValueTypeBasisCoeff,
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
    CFEBasisDataStorageDealii<ValueTypeBasisCoeff,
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
      std::shared_ptr<
        typename BasisDataStorage<ValueTypeBasisData, memorySpace>::Storage>
                                    basisQuadStorage = d_basisQuadStorage;
      const std::vector<size_type> &cellStartIds =
        d_cellStartIdsBasisQuadStorage;
      const std::vector<size_type> &nQuadPointsInCell = d_nQuadPointsIncell;
      const size_type               sizeToCopy =
        nQuadPointsInCell[cellId] * d_dofsInCell[cellId];
      typename BasisDataStorage<ValueTypeBasisData, memorySpace>::Storage
        returnValue(sizeToCopy);
      // utils::MemoryTransfer<memorySpace, memorySpace>::copy(
      //   sizeToCopy,
      //   returnValue.data(),
      //   basisQuadStorage->data() + cellStartIds[cellId]);

      linearAlgebra::blasLapack::copyValueType1ArrToValueType2Arr(
        sizeToCopy,
        basisQuadStorage->data() + cellStartIds[cellId],
        returnValue.data(),
        d_linAlgOpContext);

      return returnValue;
    }

    template <typename ValueTypeBasisCoeff,
              typename ValueTypeBasisData,
              dftefe::utils::MemorySpace memorySpace,
              size_type                  dim>
    void
    CFEBasisDataStorageDealii<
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

      // std::shared_ptr<
      //   typename BasisDataStorage<ValueTypeBasisData, memorySpace>::Storage>
      //                               basisQuadStorage = d_basisQuadStorage;
      const std::vector<size_type> &cellStartIds =
        d_cellStartIdsBasisQuadStorage;
      // const std::vector<size_type> &nQuadPointsInCell = d_nQuadPointsIncell;
      // size_type                     sizeToCopy        = 0;
      // for (size_type cellId = cellRange.first; cellId < cellRange.second;
      //      cellId++)
      //   sizeToCopy += nQuadPointsInCell[cellId] * d_dofsInCell[cellId];
      // for (size_type cellId = cellRange.first; cellId < cellRange.second;
      //      cellId++)
      // {
      //   // utils::MemoryTransfer<memorySpace, memorySpace>::copy(
      //   //   nQuadPointsInCell[cellId] * d_dofsInCell[cellId],
      //   //   basisData.data() + cellStartIds[cellId] -
      //   //     cellStartIds[cellRange.first],
      //   //   basisQuadStorage->data() + cellStartIds[cellId]);

      //   linearAlgebra::blasLapack::copyValueType1ArrToValueType2Arr(
      //     nQuadPointsInCell[cellId] * d_dofsInCell[cellId],
      //     basisQuadStorage->data() + cellStartIds[cellId],
      //     basisData.data() + cellStartIds[cellId] -
      //       cellStartIds[cellRange.first],
      //     d_linAlgOpContext);
      // }

      size_type cumulativeOffset = 0;
      for (size_type cellId = cellRange.first; cellId < cellRange.second;
           cellId++)
        {
          const size_type nQuad = d_nQuadPointsIncell[cellId];
          const size_type nDofs = d_dofsInCell[cellId];

          linearAlgebra::blasLapack::stridedBlockCopy(
            nQuad, // vecSize: number of quadrature points (slowest)
            nDofs, // numVec: number of classical DOFs (fastest)
            nDofs, // srcLeadingDim
            0,     // srcBlockStartId
            nDofs, // dstLeadingDim
            0,     // dstBlockStartId
            d_basisQuadStorage->data() + cellStartIds[cellId], // src
            basisData.data() + cumulativeOffset,               // dst
            d_linAlgOpContext);

          cumulativeOffset += nDofs * nQuad;
        }
    }

    template <typename ValueTypeBasisCoeff,
              typename ValueTypeBasisData,
              dftefe::utils::MemorySpace memorySpace,
              size_type                  dim>
    typename BasisDataStorage<ValueTypeBasisData, memorySpace>::Storage
    CFEBasisDataStorageDealii<ValueTypeBasisCoeff,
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
      std::shared_ptr<
        typename BasisDataStorage<ValueTypeBasisData, memorySpace>::Storage>
        basisGradientQuadStorage = d_basisGradientQuadStorage;
      const std::vector<size_type> &cellStartIds =
        d_cellStartIdsBasisGradientQuadStorage;
      const std::vector<size_type> &nQuadPointsInCell = d_nQuadPointsIncell;
      const size_type               sizeToCopy =
        nQuadPointsInCell[cellId] * d_dofsInCell[cellId] * dim;
      typename BasisDataStorage<ValueTypeBasisData, memorySpace>::Storage
        returnValue(sizeToCopy);
      // utils::MemoryTransfer<memorySpace, memorySpace>::copy(
      //   sizeToCopy,
      //   returnValue.data(),
      //   basisGradientQuadStorage->data() + cellStartIds[cellId]);

      linearAlgebra::blasLapack::copyValueType1ArrToValueType2Arr(
        sizeToCopy,
        basisGradientQuadStorage->data() + cellStartIds[cellId],
        returnValue.data(),
        d_linAlgOpContext);

      return returnValue;
    }

    template <typename ValueTypeBasisCoeff,
              typename ValueTypeBasisData,
              dftefe::utils::MemorySpace memorySpace,
              size_type                  dim>
    void
    CFEBasisDataStorageDealii<ValueTypeBasisCoeff,
                              ValueTypeBasisData,
                              memorySpace,
                              dim>::
      getBasisGradientDataInCellRange(std::pair<size_type, size_type> cellRange,
                                      Storage &basisGradientData) const
    {
      utils::throwException(
        d_evaluateBasisData,
        "Cannot call function before calling evaluateBasisData()");

      utils::throwException(
        d_basisStorageAttributesBoolMap
          .find(BasisStorageAttributes::StoreGradient)
          ->second,
        "Basis gradient values are not evaluated for the given QuadratureRuleAttributes");

      std::shared_ptr<
        typename BasisDataStorage<ValueTypeBasisData, memorySpace>::Storage>
        basisGradientQuadStorage = d_basisGradientQuadStorage;
      const std::vector<size_type> &cellStartIds =
        d_cellStartIdsBasisGradientQuadStorage;
      const std::vector<size_type> &nQuadPointsInCell = d_nQuadPointsIncell;
      size_type                     sizeToCopy        = 0;
      for (size_type cellId = cellRange.first; cellId < cellRange.second;
           cellId++)
        sizeToCopy += nQuadPointsInCell[cellId] * d_dofsInCell[cellId] * dim;
      for (size_type cellId = cellRange.first; cellId < cellRange.second;
           cellId++)
        {
          // utils::MemoryTransfer<memorySpace, memorySpace>::copy(
          //   nQuadPointsInCell[cellId] * d_dofsInCell[cellId] * dim,
          //   basisGradientData.data() + cellStartIds[cellId] -
          //     cellStartIds[cellRange.first],
          //   basisGradientQuadStorage->data() + cellStartIds[cellId]);

          linearAlgebra::blasLapack::copyValueType1ArrToValueType2Arr(
            nQuadPointsInCell[cellId] * d_dofsInCell[cellId] * dim,
            basisGradientQuadStorage->data() + cellStartIds[cellId],
            basisGradientData.data() + cellStartIds[cellId] -
              cellStartIds[cellRange.first],
            d_linAlgOpContext);
        }
    }

    template <typename ValueTypeBasisCoeff,
              typename ValueTypeBasisData,
              dftefe::utils::MemorySpace memorySpace,
              size_type                  dim>
    typename BasisDataStorage<ValueTypeBasisData, memorySpace>::Storage
    CFEBasisDataStorageDealii<ValueTypeBasisCoeff,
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
      // utils::MemoryTransfer<memorySpace, memorySpace>::copy(
      //   sizeToCopy,
      //   returnValue.data(),
      //   basisHessianQuadStorage->data() + cellStartIds[cellId]);

      linearAlgebra::blasLapack::copyValueType1ArrToValueType2Arr(
        sizeToCopy,
        basisHessianQuadStorage->data() + cellStartIds[cellId],
        returnValue.data(),
        d_linAlgOpContext);
      return returnValue;
    }

    template <typename ValueTypeBasisCoeff,
              typename ValueTypeBasisData,
              dftefe::utils::MemorySpace memorySpace,
              size_type                  dim>
    typename BasisDataStorage<ValueTypeBasisData, memorySpace>::StorageReal
    CFEBasisDataStorageDealii<ValueTypeBasisCoeff,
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
      // utils::MemoryTransfer<memorySpace, memorySpace>::copy(
      //   sizeToCopy,
      //   returnValue.data(),
      //   jxwQuadStorage->data() +
      //     d_quadratureRuleContainer->getCellQuadStartId(cellId));

      linearAlgebra::blasLapack::copyValueType1ArrToValueType2Arr(
        sizeToCopy,
        jxwQuadStorage->data() +
          d_quadratureRuleContainer->getCellQuadStartId(cellId),
        returnValue.data(),
        d_linAlgOpContext);
      return returnValue;
    }

    template <typename ValueTypeBasisCoeff,
              typename ValueTypeBasisData,
              dftefe::utils::MemorySpace memorySpace,
              size_type                  dim>
    typename BasisDataStorage<ValueTypeBasisData, memorySpace>::Storage
    CFEBasisDataStorageDealii<ValueTypeBasisCoeff,
                              ValueTypeBasisData,
                              memorySpace,
                              dim>::getBasisData(const QuadraturePointAttributes
                                                   &             attributes,
                                                 const size_type basisId) const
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
      std::shared_ptr<
        typename BasisDataStorage<ValueTypeBasisData, memorySpace>::Storage>
                                    basisQuadStorage = d_basisQuadStorage;
      const std::vector<size_type> &cellStartIds =
        d_cellStartIdsBasisQuadStorage;
      const std::vector<size_type> &nQuadPointsInCell = d_nQuadPointsIncell;
      typename BasisDataStorage<ValueTypeBasisData, memorySpace>::Storage
        returnValue(1);
      // utils::MemoryTransfer<memorySpace, memorySpace>::copy(
      //   1,
      //   returnValue.data(),
      //   basisQuadStorage->data() + cellStartIds[cellId] +
      //     quadPointId * d_dofsInCell[cellId] + basisId);
      linearAlgebra::blasLapack::copyValueType1ArrToValueType2Arr(
        1,
        basisQuadStorage->data() + cellStartIds[cellId] +
          quadPointId * d_dofsInCell[cellId] + basisId,
        returnValue.data(),
        d_linAlgOpContext);
      return returnValue;
    }

    template <typename ValueTypeBasisCoeff,
              typename ValueTypeBasisData,
              dftefe::utils::MemorySpace memorySpace,
              size_type                  dim>
    typename BasisDataStorage<ValueTypeBasisData, memorySpace>::Storage
    CFEBasisDataStorageDealii<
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
      std::shared_ptr<
        typename BasisDataStorage<ValueTypeBasisData, memorySpace>::Storage>
        basisGradientQuadStorage = d_basisGradientQuadStorage;
      const std::vector<size_type> &cellStartIds =
        d_cellStartIdsBasisGradientQuadStorage;
      const std::vector<size_type> &nQuadPointsInCell = d_nQuadPointsIncell;
      typename BasisDataStorage<ValueTypeBasisData, memorySpace>::Storage
        returnValue(dim);
      for (size_type iDim = 0; iDim < dim; ++iDim)
        {
          // utils::MemoryTransfer<memorySpace, memorySpace>::copy(
          //   1,
          //   returnValue.data() + iDim,
          //   basisGradientQuadStorage->data() + cellStartIds[cellId] +
          //     quadPointId * d_dofsInCell[cellId] * dim +
          //     iDim * d_dofsInCell[cellId] + basisId);

          linearAlgebra::blasLapack::copyValueType1ArrToValueType2Arr(
            1,
            basisGradientQuadStorage->data() + cellStartIds[cellId] +
              quadPointId * d_dofsInCell[cellId] * dim +
              iDim * d_dofsInCell[cellId] + basisId,
            returnValue.data() + iDim,
            d_linAlgOpContext);
        }
      return returnValue;
    }

    template <typename ValueTypeBasisCoeff,
              typename ValueTypeBasisData,
              dftefe::utils::MemorySpace memorySpace,
              size_type                  dim>
    typename BasisDataStorage<ValueTypeBasisData, memorySpace>::Storage
    CFEBasisDataStorageDealii<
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
              // utils::MemoryTransfer<memorySpace, memorySpace>::copy(
              //   1,
              //   returnValue.data() + iDim * dim + jDim,
              //   basisHessianQuadStorage->data() + cellStartIds[cellId] +
              //     quadPointId * d_dofsInCell[cellId] * dim * dim +
              //     (iDim * dim + jDim) * d_dofsInCell[cellId] + basisId);

              linearAlgebra::blasLapack::copyValueType1ArrToValueType2Arr(
                1,
                basisHessianQuadStorage->data() + cellStartIds[cellId] +
                  quadPointId * d_dofsInCell[cellId] * dim * dim +
                  (iDim * dim + jDim) * d_dofsInCell[cellId] + basisId,
                returnValue.data() + iDim * dim + jDim,
                d_linAlgOpContext);
            }
        }
      return returnValue;
    }


    template <typename ValueTypeBasisCoeff,
              typename ValueTypeBasisData,
              dftefe::utils::MemorySpace memorySpace,
              size_type                  dim>
    const typename BasisDataStorage<ValueTypeBasisData, memorySpace>::Storage &
    CFEBasisDataStorageDealii<ValueTypeBasisCoeff,
                              ValueTypeBasisData,
                              memorySpace,
                              dim>::getBasisOverlapInAllCells() const
    {
      utils::throwException(
        d_evaluateBasisData,
        "Cannot call function before calling evaluateBasisData()");

      utils::throwException(
        d_basisStorageAttributesBoolMap
          .find(BasisStorageAttributes::StoreOverlap)
          ->second,
        "Basis overlap values are not evaluated for the given QuadratureRuleAttributes");
      return *(d_basisOverlap);
    }

    template <typename ValueTypeBasisCoeff,
              typename ValueTypeBasisData,
              dftefe::utils::MemorySpace memorySpace,
              size_type                  dim>
    typename BasisDataStorage<ValueTypeBasisData, memorySpace>::Storage
    CFEBasisDataStorageDealii<ValueTypeBasisCoeff,
                              ValueTypeBasisData,
                              memorySpace,
                              dim>::getBasisOverlapInCell(const size_type
                                                            cellId) const
    {
      utils::throwException(
        d_evaluateBasisData,
        "Cannot call function before calling evaluateBasisData()");

      utils::throwException(
        d_basisStorageAttributesBoolMap
          .find(BasisStorageAttributes::StoreOverlap)
          ->second,
        "Basis overlap values are not evaluated for the given QuadratureRuleAttributes");
      std::shared_ptr<
        typename BasisDataStorage<ValueTypeBasisData, memorySpace>::Storage>
                      basisOverlapStorage = d_basisOverlap;
      const size_type sizeToCopy = d_dofsInCell[cellId] * d_dofsInCell[cellId];
      typename BasisDataStorage<ValueTypeBasisData, memorySpace>::Storage
        returnValue(sizeToCopy);
      // utils::MemoryTransfer<memorySpace, memorySpace>::copy(
      //   sizeToCopy,
      //   returnValue.data(),
      //   basisOverlapStorage->data() + d_cellStartIdsBasisOverlap[cellId]);

      linearAlgebra::blasLapack::copyValueType1ArrToValueType2Arr(
        sizeToCopy,
        basisOverlapStorage->data() + d_cellStartIdsBasisOverlap[cellId],
        returnValue.data(),
        d_linAlgOpContext);
      return returnValue;
    }

    template <typename ValueTypeBasisCoeff,
              typename ValueTypeBasisData,
              dftefe::utils::MemorySpace memorySpace,
              size_type                  dim>
    typename BasisDataStorage<ValueTypeBasisData, memorySpace>::Storage
    CFEBasisDataStorageDealii<ValueTypeBasisCoeff,
                              ValueTypeBasisData,
                              memorySpace,
                              dim>::getBasisOverlap(const size_type cellId,
                                                    const size_type basisId1,
                                                    const size_type basisId2)
      const
    {
      utils::throwException(
        d_evaluateBasisData,
        "Cannot call function before calling evaluateBasisData()");

      utils::throwException(
        d_basisStorageAttributesBoolMap
          .find(BasisStorageAttributes::StoreOverlap)
          ->second,
        "Basis overlap values are not evaluated for the given QuadratureRuleAttributes");
      std::shared_ptr<
        typename BasisDataStorage<ValueTypeBasisData, memorySpace>::Storage>
        basisOverlapStorage = d_basisOverlap;
      typename BasisDataStorage<ValueTypeBasisData, memorySpace>::Storage
                      returnValue(1);
      const size_type sizeToCopy = d_dofsInCell[cellId] * d_dofsInCell[cellId];
      // utils::MemoryTransfer<memorySpace, memorySpace>::copy(
      //   sizeToCopy,
      //   returnValue.data(),
      //   basisOverlapStorage->data() + d_cellStartIdsBasisOverlap[cellId] +
      //     basisId1 * d_dofsInCell[cellId] + basisId2);

      linearAlgebra::blasLapack::copyValueType1ArrToValueType2Arr(
        sizeToCopy,
        basisOverlapStorage->data() + d_cellStartIdsBasisOverlap[cellId] +
          basisId1 * d_dofsInCell[cellId] + basisId2,
        returnValue.data(),
        d_linAlgOpContext);
      return returnValue;
    }

    template <typename ValueTypeBasisCoeff,
              typename ValueTypeBasisData,
              dftefe::utils::MemorySpace memorySpace,
              size_type                  dim>
    void
    CFEBasisDataStorageDealii<ValueTypeBasisCoeff,
                              ValueTypeBasisData,
                              memorySpace,
                              dim>::deleteBasisData()
    {
      utils::throwException(
        (d_basisQuadStorage).use_count() == 1,
        "More than one owner for the basis quadrature storage found in CFEBasisDataStorageDealii. Not safe to delete it.");
      delete (d_basisQuadStorage).get();

      utils::throwException(
        (d_basisGradientQuadStorage).use_count() == 1,
        "More than one owner for the basis quadrature storage found in CFEBasisDataStorageDealii. Not safe to delete it.");
      delete (d_basisGradientQuadStorage).get();

      utils::throwException(
        (d_basisHessianQuadStorage).use_count() == 1,
        "More than one owner for the basis quadrature storage found in CFEBasisDataStorageDealii. Not safe to delete it.");
      delete (d_basisHessianQuadStorage).get();

      utils::throwException(
        (d_basisOverlap).use_count() == 1,
        "More than one owner for the basis quadrature storage found in CFEBasisDataStorageDealii. Not safe to delete it.");
      delete (d_basisOverlap).get();
    }

    template <typename ValueTypeBasisCoeff,
              typename ValueTypeBasisData,
              dftefe::utils::MemorySpace memorySpace,
              size_type                  dim>
    typename BasisDataStorage<ValueTypeBasisData, memorySpace>::Storage
    CFEBasisDataStorageDealii<ValueTypeBasisCoeff,
                              ValueTypeBasisData,
                              memorySpace,
                              dim>::getBasisDataInCell(const size_type cellId,
                                                       const size_type basisId)
      const
    {
      utils::throwException(
        false,
        "getBasisDataInCell() for a given basisId is not implemented in CFEBasisDataStorageDealii");
      typename BasisDataStorage<ValueTypeBasisData, memorySpace>::Storage dummy(
        0);
      return dummy;
    }

    template <typename ValueTypeBasisCoeff,
              typename ValueTypeBasisData,
              dftefe::utils::MemorySpace memorySpace,
              size_type                  dim>
    typename BasisDataStorage<ValueTypeBasisData, memorySpace>::Storage
    CFEBasisDataStorageDealii<
      ValueTypeBasisCoeff,
      ValueTypeBasisData,
      memorySpace,
      dim>::getBasisGradientDataInCell(const size_type cellId,
                                       const size_type basisId) const
    {
      utils::throwException(
        false,
        "getBasisGradientDataInCell() for a given basisId is not implemented in CFEBasisDataStorageDealii");
      typename BasisDataStorage<ValueTypeBasisData, memorySpace>::Storage dummy(
        0);
      return dummy;
    }

    template <typename ValueTypeBasisCoeff,
              typename ValueTypeBasisData,
              dftefe::utils::MemorySpace memorySpace,
              size_type                  dim>
    typename BasisDataStorage<ValueTypeBasisData, memorySpace>::Storage
    CFEBasisDataStorageDealii<
      ValueTypeBasisCoeff,
      ValueTypeBasisData,
      memorySpace,
      dim>::getBasisHessianDataInCell(const size_type cellId,
                                      const size_type basisId) const
    {
      utils::throwException(
        false,
        "getBasisHessianDataInCell() for a given basisId is not implemented in CFEBasisDataStorageDealii");
      typename BasisDataStorage<ValueTypeBasisData, memorySpace>::Storage dummy(
        0);
      return dummy;
    }

    template <typename ValueTypeBasisCoeff,
              typename ValueTypeBasisData,
              dftefe::utils::MemorySpace memorySpace,
              size_type                  dim>
    std::shared_ptr<const quadrature::QuadratureRuleContainer>
    CFEBasisDataStorageDealii<ValueTypeBasisCoeff,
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
    typename BasisDataStorage<ValueTypeBasisData, memorySpace>::Storage
    CFEBasisDataStorageDealii<ValueTypeBasisCoeff,
                              ValueTypeBasisData,
                              memorySpace,
                              dim>::getBasisGradNiGradNjInCell(const size_type
                                                                 cellId) const
    {
      utils::throwException(
        d_evaluateBasisData,
        "Cannot call function before calling evaluateBasisData()");

      utils::throwException(
        d_basisStorageAttributesBoolMap
          .find(BasisStorageAttributes::StoreGradNiGradNj)
          ->second,
        "Basis Grad Ni Grad Nj values are not evaluated for the given QuadratureRuleAttributes");
      std::shared_ptr<
        typename BasisDataStorage<ValueTypeBasisData, memorySpace>::Storage>
                      basisGradNiNj = d_basisGradNiGradNj;
      const size_type sizeToCopy = d_dofsInCell[cellId] * d_dofsInCell[cellId];
      typename BasisDataStorage<ValueTypeBasisData, memorySpace>::Storage
        returnValue(sizeToCopy);
      // utils::MemoryTransfer<memorySpace, memorySpace>::copy(
      //   sizeToCopy,
      //   returnValue.data(),
      //   basisGradNiNj->data() + d_cellStartIdsGradNiGradNj[cellId]);
      linearAlgebra::blasLapack::copyValueType1ArrToValueType2Arr(
        sizeToCopy,
        basisGradNiNj->data() + d_cellStartIdsGradNiGradNj[cellId],
        returnValue.data(),
        d_linAlgOpContext);
      return returnValue;
    }

    // get overlap of all the basis functions in all cells
    template <typename ValueTypeBasisCoeff,
              typename ValueTypeBasisData,
              dftefe::utils::MemorySpace memorySpace,
              size_type                  dim>
    const typename BasisDataStorage<ValueTypeBasisData, memorySpace>::Storage &
    CFEBasisDataStorageDealii<ValueTypeBasisCoeff,
                              ValueTypeBasisData,
                              memorySpace,
                              dim>::getBasisGradNiGradNjInAllCells() const
    {
      utils::throwException(
        d_evaluateBasisData,
        "Cannot call function before calling evaluateBasisData()");

      utils::throwException(
        d_basisStorageAttributesBoolMap
          .find(BasisStorageAttributes::StoreGradNiGradNj)
          ->second,
        "Basis Grad Ni Grad Nj values are not evaluated for the given QuadratureRuleAttributes");
      return *(d_basisGradNiGradNj);
    }

    template <typename ValueTypeBasisCoeff,
              typename ValueTypeBasisData,
              dftefe::utils::MemorySpace memorySpace,
              size_type                  dim>
    std::shared_ptr<const BasisDofHandler>
    CFEBasisDataStorageDealii<ValueTypeBasisCoeff,
                              ValueTypeBasisData,
                              memorySpace,
                              dim>::getBasisDofHandler() const
    {
      return d_feBDH;
    }

    template <typename ValueTypeBasisCoeff,
              typename ValueTypeBasisData,
              dftefe::utils::MemorySpace memorySpace,
              size_type                  dim>
    const dealii::Quadrature<dim> &
    CFEBasisDataStorageDealii<ValueTypeBasisCoeff,
                              ValueTypeBasisData,
                              memorySpace,
                              dim>::getDealiiQuadratureRule() const
    {
      return d_dealiiQuadratureRule;
    }

  } // namespace basis
} // namespace dftefe
