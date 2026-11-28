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
#ifndef dftefeEnrichmentDataEvalKernels_h
#define dftefeEnrichmentDataEvalKernels_h

#include <utils/TypeConfig.h>
#include <utils/MemorySpaceType.h>
#include <memory>
#include <utils/MemoryStorage.h>
#include <atoms/SphericalData.h>
#include <atoms/SphericalDataNumerical.h>
#include <linearAlgebra/BlasLapack.h>
#include <utils/Point.h>
#include <complex>

namespace dftefe
{
  namespace basis
  {
    // One definition for every consumer: the .t.cpp files are included into
    // headers, so a per-file copy collides inside a single translation unit.
    // A class, so the host/device kernel .cpp files keep their own overloads.
    class EnrichmentDataEvalBlochKernels
    {
    public:
      // real and complex differ only in how the phase is built
      static void
      getBlochPhase(double *out, const double *, const utils::Point &)
      {
        *out = 1.0;
      }

      static void
      getBlochPhase(std::complex<double> *out,
                    const double *        kPointCoord,
                    const utils::Point &  xMinusOrigin)
      {
        double kDotR = 0.0;
        for (size_type iDim = 0; iDim < xMinusOrigin.size(); iDim++)
          kDotR += kPointCoord[iDim] * xMinusOrigin[iDim];
        *out = std::complex<double>(std::cos(kDotR), -std::sin(kDotR));
      }

      // the (grad psi - i k psi) bracket of the product rule
      static void
      getBlochGradientTerm(double *        out,
                           const double *,
                           const size_type,
                           const double,
                           const double gradientValue)
      {
        *out = gradientValue;
      }

      static void
      getBlochGradientTerm(std::complex<double> *out,
                           const double *        kPointCoord,
                           const size_type       iDim,
                           const double          enrichmentValue,
                           const double          gradientValue)
      {
        *out = std::complex<double>(gradientValue,
                                    -kPointCoord[iDim] * enrichmentValue);
      }
    }; // end of class EnrichmentDataEvalBlochKernels

    template <typename ValueType, utils::MemorySpace memorySpace>
    class EnrichmentDataEvalKernels
    {
    public:
      // Bloch phase over the real evaluation; scratchReal holds it, N or 4N
      static void
      getEnrichmentValues(
        const size_type               numEnrichmentFunc,
        const std::vector<size_type> &pointsPerEnrichId,
        const std::vector<std::shared_ptr<atoms::SphericalData>>
          &                                          sphericalDataVec,
        const double *                               points,
        const double *                               origin,
        ValueType *                                  values,
        double *                                     scratchReal,
        linearAlgebra::LinAlgOpContext<memorySpace> &linAlgOpContext,
        const double *                               kPointCoord = nullptr);

      static void
      getEnrichmentGradients(
        const size_type               numEnrichmentFunc,
        const std::vector<size_type> &pointsPerEnrichId,
        const std::vector<std::shared_ptr<atoms::SphericalData>>
          &                                          sphericalDataVec,
        const double *                               points,
        const double *                               origin,
        ValueType *                                  values,
        double *                                     scratchReal,
        linearAlgebra::LinAlgOpContext<memorySpace> &linAlgOpContext,
        const double *                               kPointCoord = nullptr);

      static void
      getEnrichmentValuesInCellRange(
        const double *                  quadPtsInAllCells,
        const double *                  originPtsInAllCells,
        const size_type *               originOffsetPerCellEnrich,
        std::pair<size_type, size_type> cellRange,
        const std::vector<size_type>    numEnrichIdsInAllCells,
        const std::vector<size_type>    numQuadPtsInAllCells,
        const atoms::SphericalDataNumerical::Func<memorySpace>
          *     sphericalDataFuncInAllCells,
        ValueType *output,
        linearAlgebra::LinAlgOpContext<memorySpace> &linAlgOpContext,
        const double *                               kPointCoord = nullptr);

      static void
      getEnrichmentGradientsInCellRange(
        const double *                  quadPtsInAllCells,
        const double *                  originPtsInAllCells,
        const size_type *               originOffsetPerCellEnrich,
        std::pair<size_type, size_type> cellRange,
        const std::vector<size_type>    numEnrichIdsInAllCells,
        const std::vector<size_type>    numQuadPtsInAllCells,
        const atoms::SphericalDataNumerical::Func<memorySpace>
          *     sphericalDataFuncInAllCells,
        ValueType *output,
        linearAlgebra::LinAlgOpContext<memorySpace> &linAlgOpContext,
        const double *                               kPointCoord = nullptr);

      // In place: c_i += alpha * p_{A,i} * d_A over the sparse (A, i) pairs,
      // alpha -1 one way and +1 back. Safe in place because the two id sets
      // are disjoint. Ids are EFE-local, so the caller owns the layout.
      static void
      changeBasisRep(
        const utils::MemoryStorage<size_type, memorySpace> &enrichmentLocalIds,
        const utils::MemoryStorage<size_type, memorySpace> &classicalLocalIds,
        const utils::MemoryStorage<ValueType, memorySpace> &interfaceCoeffs,
        const size_type                                     numComponents,
        const ValueType                                     alpha,
        ValueType *                                         data,
        linearAlgebra::LinAlgOpContext<memorySpace> &       linAlgOpContext);
    }; // end of class EnrichmentDataEvalKernels

#ifdef DFTEFE_WITH_DEVICE
    template <typename ValueType>
    class EnrichmentDataEvalKernels<ValueType,
                                    dftefe::utils::MemorySpace::DEVICE>
    {
    public:
      // Bloch phase over the real evaluation; scratchReal holds it, N or 4N
      static void
      getEnrichmentValues(
        const size_type               numEnrichmentFunc,
        const std::vector<size_type> &pointsPerEnrichId,
        const std::vector<std::shared_ptr<atoms::SphericalData>>
          &           sphericalDataVec,
        const double *points,
        const double *origin,
        ValueType *   values,
        double *      scratchReal,
        linearAlgebra::LinAlgOpContext<dftefe::utils::MemorySpace::DEVICE>
          &           linAlgOpContext,
        const double *kPointCoord = nullptr);

      static void
      getEnrichmentGradients(
        const size_type               numEnrichmentFunc,
        const std::vector<size_type> &pointsPerEnrichId,
        const std::vector<std::shared_ptr<atoms::SphericalData>>
          &           sphericalDataVec,
        const double *points,
        const double *origin,
        ValueType *   values,
        double *      scratchReal,
        linearAlgebra::LinAlgOpContext<dftefe::utils::MemorySpace::DEVICE>
          &           linAlgOpContext,
        const double *kPointCoord = nullptr);

      static void
      getEnrichmentValuesInCellRange(
        const double *                  quadPtsInAllCells,
        const double *                  originPtsInAllCells,
        const size_type *               originOffsetPerCellEnrich,
        std::pair<size_type, size_type> cellRange,
        const std::vector<size_type>    numEnrichIdsInAllCells,
        const std::vector<size_type>    numQuadPtsInAllCells,
        const atoms::SphericalDataNumerical::Func<
          dftefe::utils::MemorySpace::DEVICE> *sphericalDataFuncInAllCells,
        ValueType *                   output,
        linearAlgebra::LinAlgOpContext<dftefe::utils::MemorySpace::DEVICE>
          &           linAlgOpContext,
        const double *kPointCoord = nullptr);

      static void
      getEnrichmentGradientsInCellRange(
        const double *                  quadPtsInAllCells,
        const double *                  originPtsInAllCells,
        const size_type *               originOffsetPerCellEnrich,
        std::pair<size_type, size_type> cellRange,
        const std::vector<size_type>    numEnrichIdsInAllCells,
        const std::vector<size_type>    numQuadPtsInAllCells,
        const atoms::SphericalDataNumerical::Func<
          dftefe::utils::MemorySpace::DEVICE> *sphericalDataFuncInAllCells,
        ValueType *                   output,
        linearAlgebra::LinAlgOpContext<dftefe::utils::MemorySpace::DEVICE>
          &           linAlgOpContext,
        const double *kPointCoord = nullptr);

      // In place: c_i += alpha * p_{A,i} * d_A over the sparse (A, i) pairs,
      // alpha -1 one way and +1 back. Safe in place because the two id sets
      // are disjoint. Ids are EFE-local, so the caller owns the layout.
      static void
      changeBasisRep(
        const utils::MemoryStorage<size_type,
                                   dftefe::utils::MemorySpace::DEVICE>
          &enrichmentLocalIds,
        const utils::MemoryStorage<size_type,
                                   dftefe::utils::MemorySpace::DEVICE>
          &classicalLocalIds,
        const utils::MemoryStorage<ValueType,
                                   dftefe::utils::MemorySpace::DEVICE>
          &               interfaceCoeffs,
        const size_type   numComponents,
        const ValueType   alpha,
        ValueType *       data,
        linearAlgebra::LinAlgOpContext<dftefe::utils::MemorySpace::DEVICE>
          &linAlgOpContext);
    }; // end of class EnrichmentDataEvalKernels
#endif
  } // end of namespace basis
} // end of namespace dftefe
#endif // dftefeEnrichmentDataEvalKernels_h
