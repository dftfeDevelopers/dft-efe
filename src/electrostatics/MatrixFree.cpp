// ---------------------------------------------------------------------
//
// Copyright (c) 2017-2022 The Regents of the University of Michigan and DFT-FE
// authors.
//
// This file is part of the DFT-FE code.
//
// The DFT-FE code is free software; you can use it, redistribute
// it, and/or modify it under the terms of the GNU Lesser General
// Public License as published by the Free Software Foundation; either
// version 2.1 of the License, or (at your option) any later version.
// The full text of the license can be found in the file LICENSE at
// the top level of the DFT-FE distribution.
//
// ---------------------------------------------------------------------
//

/**
 * @author Gourab Panigrahi
 *
 */

#include <electrostatics/MatrixFree.h>

namespace dftefe
{
  template <typename T,
            dftefe::operatorList       operatorID,
            dftefe::utils::MemorySpace memorySpace,
            bool                       isComplex,
            std::uint32_t              nDofsPerDim,
            std::uint32_t              nQuadPointsPerDim,
            std::uint32_t              batchSize,
            std::uint32_t              subBatchSize>
  MatrixFree<T,
             operatorID,
             memorySpace,
             isComplex,
             nDofsPerDim,
             nQuadPointsPerDim,
             batchSize,
             subBatchSize>::MatrixFree(const MPI_Comm &mpi_comm,
                                       const dealii::MatrixFree<3, double>
                                         *matrixFreeDataPtr,
                                       const dealii::AffineConstraints<double>
                                         &                 constraintMatrix,
                                       const std::uint32_t dofHandlerID,
                                       const std::uint32_t quadratureID,
                                       const dftefe::uInt  nVectors)
    : mpi_communicator(mpi_comm)
    , n_mpi_processes(dealii::Utilities::MPI::n_mpi_processes(mpi_comm))
    , this_mpi_process(dealii::Utilities::MPI::this_mpi_process(mpi_comm))
    , d_matrixFreeDataPtr(matrixFreeDataPtr)
    , d_constraintMatrixPtr(&constraintMatrix)
    , d_dofHandlerID(dofHandlerID)
    , d_quadratureID(quadratureID)
    , d_nVectors(nVectors)
    , d_nBatch(nVectors / batchSize)
    , d_nDofsPerCell(nDofsPerDim * nDofsPerDim * nDofsPerDim)
    , d_nQuadsPerCell(nQuadPointsPerDim * nQuadPointsPerDim * nQuadPointsPerDim)
  {
    AssertThrow(memorySpace == dftefe::utils::MemorySpace::DEVICE,
                dealii::ExcMessage(
                  "Matrix-Free framework is implemented only on GPUs\n"));

    AssertThrow(
      batchSize % subBatchSize == 0,
      dealii::ExcMessage(
        "Set batchSize as multiple of subBatchSize for real and same as subBatchSize for complex\n"));

    AssertThrow(nVectors % batchSize == 0,
                dealii::ExcMessage("Set nVectors as multiple of batchSize\n"));

    AssertThrow(
      operatorID < 2,
      dealii::ExcMessage(
        "Only Laplace and Helmholtz operators are implemented in Matrix-Free framework\n"));
  }


  template <typename T,
            dftefe::operatorList       operatorID,
            dftefe::utils::MemorySpace memorySpace,
            bool                       isComplex,
            std::uint32_t              nDofsPerDim,
            std::uint32_t              nQuadPointsPerDim,
            std::uint32_t              batchSize,
            std::uint32_t              subBatchSize>
  void
  MatrixFree<T,
             operatorID,
             memorySpace,
             isComplex,
             nDofsPerDim,
             nQuadPointsPerDim,
             batchSize,
             subBatchSize>::init()
  {
    d_nCells     = d_matrixFreeDataPtr->n_physical_cells();
    d_nOwnedDofs = d_matrixFreeDataPtr->get_vector_partitioner(d_dofHandlerID)
                     ->locally_owned_size();
    d_nGhostDofs = d_matrixFreeDataPtr->get_vector_partitioner(d_dofHandlerID)
                     ->n_ghost_indices();
    d_nRelaventDofs = d_nOwnedDofs + d_nGhostDofs;

    auto dofInfo = d_matrixFreeDataPtr->get_dof_info(d_dofHandlerID);
    auto shapeData =
      d_matrixFreeDataPtr->get_shape_info(d_dofHandlerID, d_quadratureID)
        .get_shape_data();
    auto mappingData =
      d_matrixFreeDataPtr->get_mapping_info().cell_data[d_quadratureID];

    // Initialize shape and gradient functions
    std::array<double, nDofsPerDim * nQuadPointsPerDim>
      nodalShapeFunctionValuesAtQuadPoints;
    std::array<double, nQuadPointsPerDim * nQuadPointsPerDim>
      quadShapeFunctionGradientsAtQuadPoints;

    for (std::uint32_t iQuad = 0; iQuad < nQuadPointsPerDim; iQuad++)
      quadratureWeights[iQuad] = shapeData.quadrature.weight(iQuad);

    for (std::uint32_t iDoF = 0; iDoF < nDofsPerDim; iDoF++)
      for (std::uint32_t iQuad = 0; iQuad < nQuadPointsPerDim; iQuad++)
        nodalShapeFunctionValuesAtQuadPoints[iQuad + iDoF * nQuadPointsPerDim] =

#if (DEAL_II_VERSION_MAJOR >= 9 && DEAL_II_VERSION_MINOR >= 6)
          shapeData.shape_values[iQuad + iDoF * nQuadPointsPerDim] *
          (operatorID < 3 ? std::sqrt(shapeData.quadrature.weight(iQuad)) : 1);
#else
          shapeData.shape_values[iQuad + iDoF * nQuadPointsPerDim][0] *
          (operatorID < 3 ? std::sqrt(shapeData.quadrature.weight(iQuad)) : 1);
#endif

    for (std::uint32_t iQuad2 = 0; iQuad2 < nQuadPointsPerDim; iQuad2++)
      for (std::uint32_t iQuad1 = 0; iQuad1 < nQuadPointsPerDim; iQuad1++)
        quadShapeFunctionGradientsAtQuadPoints[iQuad1 +
                                               iQuad2 * nQuadPointsPerDim] =
#if (DEAL_II_VERSION_MAJOR >= 9 && DEAL_II_VERSION_MINOR >= 6)
          shapeData
            .shape_gradients_collocation[iQuad1 + iQuad2 * nQuadPointsPerDim] *
          (operatorID < 3 ? std::sqrt(shapeData.quadrature.weight(iQuad1)) /
                              std::sqrt(shapeData.quadrature.weight(iQuad2)) :
                            1);
#else
          shapeData.shape_gradients_collocation[iQuad1 +
                                                iQuad2 * nQuadPointsPerDim][0] *
          (operatorID < 3 ? std::sqrt(shapeData.quadrature.weight(iQuad1)) /
                              std::sqrt(shapeData.quadrature.weight(iQuad2)) :
                            1);
#endif

    for (std::uint32_t iDoF = 0; iDoF < d_dofEDim; iDoF++)
      for (std::uint32_t iQuad = 0; iQuad < d_quadEDim; iQuad++)
        nodalShapeFunctionValuesAtQuadPointsEO[iQuad + iDoF * d_quadEDim] =
          (nodalShapeFunctionValuesAtQuadPoints[iQuad +
                                                iDoF * nQuadPointsPerDim] +
           nodalShapeFunctionValuesAtQuadPoints[iQuad +
                                                (nDofsPerDim - 1 - iDoF) *
                                                  nQuadPointsPerDim]) *
          0.5;

    for (std::uint32_t iDoF = 0; iDoF < d_dofODim; iDoF++)
      for (std::uint32_t iQuad = 0; iQuad < d_quadODim; iQuad++)
        nodalShapeFunctionValuesAtQuadPointsEO[iQuad + iDoF * d_quadODim +
                                               d_quadEDim * d_dofEDim] =
          (nodalShapeFunctionValuesAtQuadPoints[iQuad +
                                                iDoF * nQuadPointsPerDim] -
           nodalShapeFunctionValuesAtQuadPoints[iQuad +
                                                (nDofsPerDim - 1 - iDoF) *
                                                  nQuadPointsPerDim]) *
          0.5;

    for (std::uint32_t iQuad2 = 0; iQuad2 < d_quadEDim; iQuad2++)
      for (std::uint32_t iQuad1 = 0; iQuad1 < d_quadODim; iQuad1++)
        quadShapeFunctionGradientsAtQuadPointsEO[iQuad1 + iQuad2 * d_quadODim] =
          (quadShapeFunctionGradientsAtQuadPoints[iQuad1 +
                                                  iQuad2 * nQuadPointsPerDim] +
           quadShapeFunctionGradientsAtQuadPoints
             [iQuad1 + (nQuadPointsPerDim - 1 - iQuad2) * nQuadPointsPerDim]) *
          0.5;

    for (std::uint32_t iQuad2 = 0; iQuad2 < d_quadODim; iQuad2++)
      for (std::uint32_t iQuad1 = 0; iQuad1 < d_quadEDim; iQuad1++)
        quadShapeFunctionGradientsAtQuadPointsEO[iQuad1 + iQuad2 * d_quadEDim +
                                                 d_quadEDim * d_quadODim] =
          (quadShapeFunctionGradientsAtQuadPoints[iQuad1 +
                                                  iQuad2 * nQuadPointsPerDim] -
           quadShapeFunctionGradientsAtQuadPoints
             [iQuad1 + (nQuadPointsPerDim - 1 - iQuad2) * nQuadPointsPerDim]) *
          0.5;

    // Construct cellIndexToMacroCellSubCellIndexMap
    auto d_nMacroCells = d_matrixFreeDataPtr->n_cell_batches();
    auto cellPtr =
      d_matrixFreeDataPtr->get_dof_handler(d_dofHandlerID).begin_active();
    auto endcPtr = d_matrixFreeDataPtr->get_dof_handler(d_dofHandlerID).end();

    std::map<dealii::CellId, dftefe::uInt> cellIdToCellIndexMap;
    std::vector<dftefe::uInt> cellIndexToMacroCellSubCellIndexMap(d_nCells);

    dftefe::uInt iCell = 0;
    for (; cellPtr != endcPtr; cellPtr++)
      if (cellPtr->is_locally_owned())
        {
          cellIdToCellIndexMap[cellPtr->id()] = iCell;
          iCell++;
        }

    iCell = 0;
    for (dftefe::uInt iMacroCell = 0; iMacroCell < d_nMacroCells; iMacroCell++)
      {
        const dftefe::uInt numberSubCells =
          d_matrixFreeDataPtr->n_active_entries_per_cell_batch(iMacroCell);

        for (dftefe::uInt iSubCell = 0; iSubCell < numberSubCells; iSubCell++)
          {
            cellPtr = d_matrixFreeDataPtr->get_cell_iterator(iMacroCell,
                                                             iSubCell,
                                                             d_dofHandlerID);

            dftefe::uInt cellIndex = cellIdToCellIndexMap[cellPtr->id()];
            cellIndexToMacroCellSubCellIndexMap[cellIndex] = iCell;

            iCell++;
          }
      }

    double coeff = 1.0;

    if constexpr (operatorID == operatorList::Laplace)
      coeff = 1.0 / (4.0 * M_PI);

    if constexpr (operatorID == operatorList::Helmholtz)
      coeff = 1.0;

    // the factor below keeps one Jacobian per cell, which only a Cartesian
    // or affine cell has; a deformed cell stores one per quadrature point
    for (dftefe::uInt iMacroCell = 0; iMacroCell < d_nMacroCells; iMacroCell++)
      AssertThrow(
        d_matrixFreeDataPtr->get_mapping_info().get_cell_type(iMacroCell) <=
          dealii::internal::MatrixFreeFunctions::affine,
        dealii::ExcMessage(
          "The matrix-free Poisson operator stores one Jacobian per cell, "
          "which needs Cartesian or affine cells; this mesh has a deformed "
          "cell.\n"));

    // Initialize Jacobian matrix
    constexpr dftefe::uInt dim = 3;
    dftefe::utils::MemoryStorage<T, dftefe::utils::MemorySpace::HOST>
      jacobianFactorTemp(dim * dim * d_nCells),
      jacobianFactor(dim * dim * d_nCells);

    auto cellOffsets = mappingData.data_index_offsets;

    for (dftefe::uInt iCellBatch = 0, cellCount = 0;
         iCellBatch < dofInfo.n_vectorization_lanes_filled[2].size();
         iCellBatch++)
      for (dftefe::uInt iCell = 0;
           iCell < dofInfo.n_vectorization_lanes_filled[2][iCellBatch];
           iCell++, cellCount++)
        for (dftefe::uInt k = 0; k < dim; k++)
          for (dftefe::uInt j = 0; j < dim; j++)
            for (dftefe::uInt i = 0; i < dim; i++)
              jacobianFactorTemp[i + j * dim + cellCount * dim * dim] +=
                coeff * mappingData.JxW_values[cellOffsets[iCellBatch]][iCell] *
                mappingData.jacobians[0][cellOffsets[iCellBatch]][k][i][iCell] *
                mappingData.jacobians[0][cellOffsets[iCellBatch]][k][j][iCell];

    for (dftefe::uInt iCell = 0; iCell < d_nCells; iCell++)
      for (dftefe::uInt iDim = 0; iDim < dim * dim; iDim++)
        jacobianFactor[iDim + iCell * dim * dim] =
          jacobianFactorTemp[iDim + cellIndexToMacroCellSubCellIndexMap[iCell] *
                                      dim * dim];

    d_jacobianFactor.resize(jacobianFactor.size());
    d_jacobianFactor.copyFrom(jacobianFactor);

    // Create matrix-free maps
    dftefe::utils::MemoryStorage<dftefe::uInt, dftefe::utils::MemorySpace::HOST>
      singleVectorGlobalToLocalMapTemp(d_nDofsPerCell * d_nCells),
      singleVectorGlobalToLocalMap(d_nDofsPerCell * d_nCells);

    // Construct singleVectorGlobalToLocalMap with matrix-free cell ordering
    for (dftefe::uInt iCell = 0; iCell < d_nCells; iCell++)
      {
        auto checkExpr = dofInfo.row_starts[iCell].second ==
                           dofInfo.row_starts[iCell + 1].second &&
                         dofInfo.row_starts_plain_indices[iCell] ==
                           dealii::numbers::invalid_unsigned_int;

        auto trueClause =
          dofInfo.dof_indices.data() + dofInfo.row_starts[iCell].first;

        auto falseClause = dofInfo.plain_dof_indices.data() +
                           dofInfo.row_starts_plain_indices[iCell];

        std::transform(checkExpr ? trueClause : falseClause,
                       checkExpr ? trueClause + d_nDofsPerCell :
                                   falseClause + d_nDofsPerCell,
                       singleVectorGlobalToLocalMapTemp.data() +
                         iCell * d_nDofsPerCell,
                       [](unsigned int &v) {
                         return static_cast<dftefe::uInt>(v);
                       });
      }

    // Reorder cell numbering to cell-matrix order
    for (dftefe::uInt iCell = 0; iCell < d_nCells; iCell++)
      for (dftefe::uInt iDof = 0; iDof < d_nDofsPerCell; iDof++)
        singleVectorGlobalToLocalMap[iDof + iCell * d_nDofsPerCell] =
          singleVectorGlobalToLocalMapTemp
            [iDof +
             cellIndexToMacroCellSubCellIndexMap[iCell] * d_nDofsPerCell];

    d_map.resize(singleVectorGlobalToLocalMap.size());
    d_map.copyFrom(singleVectorGlobalToLocalMap);

    // Initialize constraints
    initConstraints();

    if constexpr (memorySpace == dftefe::utils::MemorySpace::DEVICE)
      {
        dftefe::utils::MemoryStorage<T, dftefe::utils::MemorySpace::HOST>
          shapeFunctionValueGradient(
            2 * d_quadEDim * d_dofEDim + 2 * d_quadODim * d_dofODim +
            4 * d_quadEDim * d_quadODim + nQuadPointsPerDim * nDofsPerDim +
            nQuadPointsPerDim);

        for (std::uint32_t iDoF = 0; iDoF < d_dofEDim; iDoF++)
          for (std::uint32_t iQuad = 0; iQuad < d_quadEDim; iQuad++)
            {
              shapeFunctionValueGradient[iQuad + iDoF * d_quadEDim] =
                nodalShapeFunctionValuesAtQuadPointsEO[iQuad +
                                                       iDoF * d_quadEDim];

              shapeFunctionValueGradient[iDoF + iQuad * d_dofEDim +
                                         d_quadEDim * d_dofEDim +
                                         d_quadODim * d_dofODim +
                                         2 * d_quadEDim * d_quadODim] =
                nodalShapeFunctionValuesAtQuadPointsEO[iQuad +
                                                       iDoF * d_quadEDim];
            }

        for (std::uint32_t iDoF = 0; iDoF < d_dofODim; iDoF++)
          for (std::uint32_t iQuad = 0; iQuad < d_quadODim; iQuad++)
            {
              shapeFunctionValueGradient[iQuad + iDoF * d_quadODim +
                                         d_quadEDim * d_dofEDim] =
                nodalShapeFunctionValuesAtQuadPointsEO[iQuad +
                                                       iDoF * d_quadODim +
                                                       d_quadEDim * d_dofEDim];
              shapeFunctionValueGradient[iDoF + iQuad * d_dofODim +
                                         2 * d_quadEDim * d_dofEDim +
                                         d_quadODim * d_dofODim +
                                         2 * d_quadEDim * d_quadODim] =
                nodalShapeFunctionValuesAtQuadPointsEO[iQuad +
                                                       iDoF * d_quadODim +
                                                       d_quadEDim * d_dofEDim];
            }

        for (std::uint32_t iQuad2 = 0; iQuad2 < d_quadEDim; iQuad2++)
          for (std::uint32_t iQuad1 = 0; iQuad1 < d_quadODim; iQuad1++)
            {
              shapeFunctionValueGradient[iQuad1 + iQuad2 * d_quadODim +
                                         d_quadEDim * d_dofEDim +
                                         d_quadODim * d_dofODim] =
                quadShapeFunctionGradientsAtQuadPointsEO[iQuad1 +
                                                         iQuad2 * d_quadODim];

              shapeFunctionValueGradient[iQuad2 + iQuad1 * d_quadEDim +
                                         2 * d_quadEDim * d_dofEDim +
                                         2 * d_quadODim * d_dofODim +
                                         2 * d_quadEDim * d_quadODim] =
                quadShapeFunctionGradientsAtQuadPointsEO[iQuad1 +
                                                         iQuad2 * d_quadODim];
            }

        for (std::uint32_t iQuad2 = 0; iQuad2 < d_quadODim; iQuad2++)
          for (std::uint32_t iQuad1 = 0; iQuad1 < d_quadEDim; iQuad1++)
            {
              shapeFunctionValueGradient[iQuad1 + iQuad2 * d_quadEDim +
                                         d_quadEDim * d_dofEDim +
                                         d_quadODim * d_dofODim +
                                         d_quadEDim * d_quadODim] =
                quadShapeFunctionGradientsAtQuadPointsEO
                  [iQuad1 + iQuad2 * d_quadEDim + d_quadEDim * d_quadODim];

              shapeFunctionValueGradient[iQuad2 + iQuad1 * d_quadODim +
                                         2 * d_quadEDim * d_dofEDim +
                                         2 * d_quadODim * d_dofODim +
                                         3 * d_quadEDim * d_quadODim] =
                quadShapeFunctionGradientsAtQuadPointsEO
                  [iQuad1 + iQuad2 * d_quadEDim + d_quadEDim * d_quadODim];
            }

        for (std::uint32_t iDoF = 0; iDoF < nDofsPerDim; iDoF++)
          for (std::uint32_t iQuad = 0; iQuad < nQuadPointsPerDim; iQuad++)
            shapeFunctionValueGradient[iQuad + iDoF * nQuadPointsPerDim +
                                       2 * d_quadEDim * d_dofEDim +
                                       2 * d_quadODim * d_dofODim +
                                       4 * d_quadEDim * d_quadODim] =
              nodalShapeFunctionValuesAtQuadPoints[iQuad +
                                                   iDoF * nQuadPointsPerDim];

        for (std::uint32_t iQuad = 0; iQuad < nQuadPointsPerDim; iQuad++)
          shapeFunctionValueGradient[iQuad + 2 * d_quadEDim * d_dofEDim +
                                     2 * d_quadODim * d_dofODim +
                                     4 * d_quadEDim * d_quadODim +
                                     nQuadPointsPerDim * nDofsPerDim] =
            quadratureWeights[iQuad];

        dftefe::utils::MemoryStorage<dftefe::uInt,
                                     dftefe::utils::MemorySpace::HOST>
          constrainingNodeOffset(d_constrainingNodeBuckets.size() + 1),
          constrainedNodeOffset(d_constrainedNodeBuckets.size() + 1),
          weightMatrixOffset(d_weightMatrixList.size() + 1);

        dftefe::uInt k = 0;

        for (dftefe::uInt i = 0; i < d_constrainingNodeBuckets.size(); i++)
          {
            constrainingNodeOffset[i] = k;
            k += d_constrainingNodeBuckets[i].size();
          }

        constrainingNodeOffset[d_constrainingNodeBuckets.size()] = k;
        d_constrainingNodeBucketsDevice.resize(k);

        for (dftefe::uInt i = 0; i < d_constrainingNodeBuckets.size(); i++)
          dftefe::utils::MemoryTransfer<dftefe::utils::MemorySpace::DEVICE,
                                        dftefe::utils::MemorySpace::HOST>::
            copy(d_constrainingNodeBuckets[i].size(),
                 d_constrainingNodeBucketsDevice.data() +
                   constrainingNodeOffset[i],
                 d_constrainingNodeBuckets[i].data());

        k = 0;

        for (dftefe::uInt i = 0; i < d_constrainedNodeBuckets.size(); i++)
          {
            constrainedNodeOffset[i] = k;
            k += d_constrainedNodeBuckets[i].size();
          }

        constrainedNodeOffset[d_constrainedNodeBuckets.size()] = k;
        d_constrainedNodeBucketsDevice.resize(k);

        for (dftefe::uInt i = 0; i < d_constrainedNodeBuckets.size(); i++)
          dftefe::utils::MemoryTransfer<dftefe::utils::MemorySpace::DEVICE,
                                        dftefe::utils::MemorySpace::HOST>::
            copy(d_constrainedNodeBuckets[i].size(),
                 d_constrainedNodeBucketsDevice.data() +
                   constrainedNodeOffset[i],
                 d_constrainedNodeBuckets[i].data());

        k = 0;

        for (dftefe::uInt i = 0; i < d_weightMatrixList.size(); i++)
          {
            weightMatrixOffset[i] = k;
            k += d_weightMatrixList[i].size();
          }

        weightMatrixOffset[d_weightMatrixList.size()] = k;
        d_weightMatrixListDevice.resize(k);

        for (dftefe::uInt i = 0; i < d_weightMatrixList.size(); i++)
          dftefe::utils::MemoryTransfer<dftefe::utils::MemorySpace::DEVICE,
                                        dftefe::utils::MemorySpace::HOST>::
            copy(d_weightMatrixList[i].size(),
                 d_weightMatrixListDevice.data() + weightMatrixOffset[i],
                 d_weightMatrixList[i].data());

        d_constrainingNodeOffsetDevice.resize(constrainingNodeOffset.size());
        d_constrainingNodeOffsetDevice.copyFrom(constrainingNodeOffset);

        d_constrainedNodeOffsetDevice.resize(constrainedNodeOffset.size());
        d_constrainedNodeOffsetDevice.copyFrom(constrainedNodeOffset);

        d_weightMatrixOffsetDevice.resize(weightMatrixOffset.size());
        d_weightMatrixOffsetDevice.copyFrom(weightMatrixOffset);

        d_inhomogenityListDevice.resize(d_inhomogenityList.size());
        d_inhomogenityListDevice.copyFrom(d_inhomogenityList);

#ifdef DFTEFE_WITH_DEVICE_LANG_SYCL

        constexpr std::uint32_t d_maxDofsPerDim = 17;

        shapeBufferDevice.resize(
          (d_maxDofsPerDim * d_maxDofsPerDim * 5 + d_maxDofsPerDim));

        dftefe::utils::MemoryTransfer<dftefe::utils::MemorySpace::DEVICE,
                                      dftefe::utils::MemorySpace::HOST>::
          copy(shapeFunctionValueGradient.size(),
               shapeBufferDevice.data(),
               shapeFunctionValueGradient.data());
#else
        dftefe::MatrixFreeDevice<
          T,
          operatorID,
          nDofsPerDim,
          nQuadPointsPerDim,
          batchSize>::init(shapeFunctionValueGradient.data(),
                           shapeFunctionValueGradient.size());
#endif
      }

    // const auto mpi_comm =
    //   d_matrixFreeDataPtr->get_vector_partitioner(d_dofHandlerID)
    //     ->get_mpi_communicator();

    // const unsigned int my_rank =
    //   dealii::Utilities::MPI::this_mpi_process(mpi_comm);
    // const unsigned int n_procs =
    //   dealii::Utilities::MPI::n_mpi_processes(mpi_comm);

    // std::ostringstream oss;
    // oss << std::fixed << std::setprecision(8);

    // oss << "\n===== Rank " << my_rank << " =====\n";

    // oss << "\n===== d_nCells " << d_nCells << " =====\n";
    // oss << "\n===== d_nOwnedDofs " << d_nOwnedDofs << " =====\n";
    // oss << "\n===== d_nGhostDofs " << d_nGhostDofs << " =====\n";
    // oss << "\n===== d_nRelaventDofs " << d_nRelaventDofs << " =====\n";


    // //cellIndexToMacroCellSubCellIndexMap
    // oss << "cellIndexToMacroCellSubCellIndexMap:\n";
    // for (size_t i = 0; i < cellIndexToMacroCellSubCellIndexMap.size(); ++i)
    //   oss << cellIndexToMacroCellSubCellIndexMap[i] << " ";
    // oss << "\n";

    // // d_map
    // oss << "d_map:\n";
    // for (size_t i = 0; i < singleVectorGlobalToLocalMap.size(); ++i)
    //   oss << singleVectorGlobalToLocalMap[i] << " ";
    // oss << "\n";

    // // d_jacobianFactor
    // oss << "d_jacobianFactor:\n";
    // for (size_t i = 0; i < jacobianFactor.size(); ++i)
    //   oss << jacobianFactor[i] << " ";
    // oss << "\n";

    // std::string local_str = oss.str();

    // // ---- gather all strings to rank 0 ----
    // std::vector<std::string> all_strings =
    //   dealii::Utilities::MPI::gather(mpi_comm, local_str, 0);

    // if (my_rank == 0)
    // {
    //   for (const auto &s : all_strings)
    //     std::cout << s;
    // }
  }


  template <typename T,
            dftefe::operatorList       operatorID,
            dftefe::utils::MemorySpace memorySpace,
            bool                       isComplex,
            std::uint32_t              nDofsPerDim,
            std::uint32_t              nQuadPointsPerDim,
            std::uint32_t              batchSize,
            std::uint32_t              subBatchSize>
  void
  MatrixFree<T,
             operatorID,
             memorySpace,
             isComplex,
             nDofsPerDim,
             nQuadPointsPerDim,
             batchSize,
             subBatchSize>::initOperatorCoeffs(T coeffHelmholtz)
  {
    d_coeffHelmholtz = coeffHelmholtz;
  }


  template <typename T,
            dftefe::operatorList       operatorID,
            dftefe::utils::MemorySpace memorySpace,
            bool                       isComplex,
            std::uint32_t              nDofsPerDim,
            std::uint32_t              nQuadPointsPerDim,
            std::uint32_t              batchSize,
            std::uint32_t              subBatchSize>
  void
  MatrixFree<T,
             operatorID,
             memorySpace,
             isComplex,
             nDofsPerDim,
             nQuadPointsPerDim,
             batchSize,
             subBatchSize>::initConstraints()
  {
    // Initialize constraint data structures
    const dealii::IndexSet &locallyOwnedDofs =
      d_matrixFreeDataPtr->get_vector_partitioner(d_dofHandlerID)
        ->locally_owned_range();

    setupConstraints(locallyOwnedDofs);

    const dealii::IndexSet &ghostDofs =
      d_matrixFreeDataPtr->get_vector_partitioner(d_dofHandlerID)
        ->ghost_indices();

    setupConstraints(ghostDofs);
  }


  template <typename T,
            dftefe::operatorList       operatorID,
            dftefe::utils::MemorySpace memorySpace,
            bool                       isComplex,
            std::uint32_t              nDofsPerDim,
            std::uint32_t              nQuadPointsPerDim,
            std::uint32_t              batchSize,
            std::uint32_t              subBatchSize>
  void
  MatrixFree<T,
             operatorID,
             memorySpace,
             isComplex,
             nDofsPerDim,
             nQuadPointsPerDim,
             batchSize,
             subBatchSize>::setupConstraints(const dealii::IndexSet &indexSet)
  {
    for (dealii::IndexSet::ElementIterator iter = indexSet.begin();
         iter != indexSet.end();
         iter++)
      if (d_constraintMatrixPtr->is_constrained(*iter))
        {
          bool isConstraintRhsExpandingOutOfIndexSet    = false;
          const dealii::types::global_dof_index lineDof = *iter;
          const std::vector<std::pair<dealii::types::global_dof_index, double>>
            *rowData = d_constraintMatrixPtr->get_constraint_entries(lineDof);

          for (dftefe::uInt j = 0; j < rowData->size(); j++)
            {
              if (!(d_matrixFreeDataPtr->get_vector_partitioner(d_dofHandlerID)
                      ->is_ghost_entry((*rowData)[j].first) ||
                    d_matrixFreeDataPtr->get_vector_partitioner(d_dofHandlerID)
                      ->in_local_range((*rowData)[j].first)))
                {
                  isConstraintRhsExpandingOutOfIndexSet = true;
                  break;
                }
            }

          if (isConstraintRhsExpandingOutOfIndexSet)
            continue;

          std::vector<dftefe::uInt> constrainingData(rowData->size());
          std::vector<T>            weightData(rowData->size());

          for (auto i = 0; i < rowData->size(); i++)
            {
              constrainingData[i] =
                d_matrixFreeDataPtr->get_vector_partitioner(d_dofHandlerID)
                  ->global_to_local((*rowData)[i].first);

              weightData[i] = (*rowData)[i].second;
            }

          bool         constraintExists = false;
          dftefe::uInt constraintIndex  = 0;
          T inhomogenity = d_constraintMatrixPtr->get_inhomogeneity(lineDof);

          for (auto i = 0; i < d_constrainingNodeBuckets.size(); i++)
            if ((d_constrainingNodeBuckets[i] == constrainingData) &&
                (d_inhomogenityList[i] == inhomogenity))
              {
                constraintIndex  = i;
                constraintExists = true;
                break;
              }

          if (constraintExists)
            {
              d_constrainedNodeBuckets[constraintIndex].push_back(
                d_matrixFreeDataPtr->get_vector_partitioner(d_dofHandlerID)
                  ->global_to_local(lineDof));

              d_weightMatrixList[constraintIndex].insert(
                d_weightMatrixList[constraintIndex].end(),
                weightData.begin(),
                weightData.end());
            }
          else
            {
              d_constrainedNodeBuckets.push_back(std::vector<dftefe::uInt>(
                1,
                d_matrixFreeDataPtr->get_vector_partitioner(d_dofHandlerID)
                  ->global_to_local(lineDof)));

              d_weightMatrixList.push_back(weightData);
              d_constrainingNodeBuckets.push_back(constrainingData);
              d_inhomogenityList.push_back(inhomogenity);
            }
        }
  }


  template <typename T,
            dftefe::operatorList       operatorID,
            dftefe::utils::MemorySpace memorySpace,
            bool                       isComplex,
            std::uint32_t              nDofsPerDim,
            std::uint32_t              nQuadPointsPerDim,
            std::uint32_t              batchSize,
            std::uint32_t              subBatchSize>
  inline void
  MatrixFree<T,
             operatorID,
             memorySpace,
             isComplex,
             nDofsPerDim,
             nQuadPointsPerDim,
             batchSize,
             subBatchSize>::constraintsDistribute(T *src)
  {
    if constexpr (memorySpace == dftefe::utils::MemorySpace::DEVICE)
      {
        if (d_constrainedNodeBucketsDevice.size() == 0)
          return;

        dftefe::MatrixFreeDevice<T,
                                 operatorID,
                                 nDofsPerDim,
                                 nQuadPointsPerDim,
                                 batchSize>::
          constraintsDistribute(src,
                                d_constrainingNodeBucketsDevice.data(),
                                d_constrainingNodeOffsetDevice.data(),
                                d_constrainedNodeBucketsDevice.data(),
                                d_constrainedNodeOffsetDevice.data(),
                                d_weightMatrixListDevice.data(),
                                d_weightMatrixOffsetDevice.data(),
                                d_inhomogenityListDevice.data(),
                                d_map.data(),
                                d_inhomogenityListDevice.size(),
                                d_nBatch,
                                d_nOwnedDofs,
                                d_nGhostDofs);
      }
  }


  template <typename T,
            dftefe::operatorList       operatorID,
            dftefe::utils::MemorySpace memorySpace,
            bool                       isComplex,
            std::uint32_t              nDofsPerDim,
            std::uint32_t              nQuadPointsPerDim,
            std::uint32_t              batchSize,
            std::uint32_t              subBatchSize>
  inline void
  MatrixFree<T,
             operatorID,
             memorySpace,
             isComplex,
             nDofsPerDim,
             nQuadPointsPerDim,
             batchSize,
             subBatchSize>::constraintsDistributeTranspose(T *dst, T *src)
  {
    if constexpr (memorySpace == dftefe::utils::MemorySpace::DEVICE)
      {
        if (d_constrainedNodeBucketsDevice.size() == 0)
          return;

        dftefe::MatrixFreeDevice<T,
                                 operatorID,
                                 nDofsPerDim,
                                 nQuadPointsPerDim,
                                 batchSize>::
          constraintsDistributeTranspose(dst,
                                         src,
                                         d_constrainingNodeBucketsDevice.data(),
                                         d_constrainingNodeOffsetDevice.data(),
                                         d_constrainedNodeBucketsDevice.data(),
                                         d_constrainedNodeOffsetDevice.data(),
                                         d_weightMatrixListDevice.data(),
                                         d_weightMatrixOffsetDevice.data(),
                                         d_map.data(),
                                         d_inhomogenityListDevice.size(),
                                         d_nBatch,
                                         d_nOwnedDofs,
                                         d_nGhostDofs);
      }
  }


  template <typename T,
            dftefe::operatorList       operatorID,
            dftefe::utils::MemorySpace memorySpace,
            bool                       isComplex,
            std::uint32_t              nDofsPerDim,
            std::uint32_t              nQuadPointsPerDim,
            std::uint32_t              batchSize,
            std::uint32_t              subBatchSize>
  inline void
  MatrixFree<T,
             operatorID,
             memorySpace,
             isComplex,
             nDofsPerDim,
             nQuadPointsPerDim,
             batchSize,
             subBatchSize>::computeAX(T *dst, T *src)
  {
    if constexpr (memorySpace == dftefe::utils::MemorySpace::DEVICE)
      {
        if constexpr (operatorID == dftefe::operatorList::Laplace)
          dftefe::MatrixFreeDevice<
            T,
            operatorID,
            nDofsPerDim,
            nQuadPointsPerDim,
            batchSize>::computeLaplaceX(dst,
                                        src,
                                        d_jacobianFactor.data(),
                                        d_map.data(),
                                        shapeBufferDevice.data(),
                                        d_nCells,
                                        d_nBatch);

        if constexpr (operatorID == dftefe::operatorList::Helmholtz)
          dftefe::MatrixFreeDevice<
            T,
            operatorID,
            nDofsPerDim,
            nQuadPointsPerDim,
            batchSize>::computeHelmholtzX(dst,
                                          src,
                                          d_jacobianFactor.data(),
                                          d_map.data(),
                                          shapeBufferDevice.data(),
                                          d_coeffHelmholtz,
                                          d_nCells,
                                          d_nBatch);
      }
  }

#include "MatrixFree.inst.cpp"
} // namespace dftefe
