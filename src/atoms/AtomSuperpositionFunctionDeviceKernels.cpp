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

#ifdef DFTEFE_WITH_DEVICE
#  include <utils/DeviceKernelLauncherHelpers.h>
#  include <utils/DeviceAPICalls.h>
#  include <atoms/AtomSuperpositionFunction.h>
#  include <cmath>
#  include <limits>
#  include <algorithm>
#  include <vector>

namespace dftefe
{
  namespace atoms
  {
    namespace
    {
      // Contracts nComp values per point: q[iPoint] += constant * sum_k
      // pow(values[iPoint*nComp+k], power)
      DFTEFE_CREATE_KERNEL(
        void,
        addPowSumKernel,
        {
          for (size_type iPoint = globalThreadId; iPoint < numPoints;
               iPoint += nThreadsPerBlock * nThreadBlock)
            {
              double s = 0.0;
              for (size_type k = 0; k < nComp; ++k)
                s +=
                  pow(values[iPoint * nComp + k], static_cast<double>(power));
              q[iPoint] += constant * s;
            }
        },
        const size_type numPoints,
        const size_type nComp,
        const size_type power,
        const double    constant,
        const double *  values,
        double *        q);

      // Each thread reduces the points it strides over to one partial box,
      // written to its own slot (lo then hi, dim values each); no shared
      // memory or atomics, the partials being combined on the host.
      DFTEFE_CREATE_KERNEL(
        void,
        partialBoundingBoxKernel,
        {
          // no comma-separated initialisers: the body is a macro argument
          double lo[3];
          double hi[3];
          for (size_type iDim = 0; iDim < 3; ++iDim)
            {
              lo[iDim] = 1e300;
              hi[iDim] = -1e300;
            }
          for (size_type iPoint = globalThreadId; iPoint < numPoints;
               iPoint += nThreadsPerBlock * nThreadBlock)
            for (size_type iDim = 0; iDim < dim; ++iDim)
              {
                const double x = t[iPoint * dim + iDim];
                lo[iDim]       = x < lo[iDim] ? x : lo[iDim];
                hi[iDim]       = x > hi[iDim] ? x : hi[iDim];
              }
          for (size_type iDim = 0; iDim < dim; ++iDim)
            {
              partial[globalThreadId * 2 * dim + iDim]       = lo[iDim];
              partial[globalThreadId * 2 * dim + dim + iDim] = hi[iDim];
            }
        },
        const size_type numPoints,
        const size_type dim,
        const double *  t,
        double *        partial);

    } // namespace

    template <>
    void
    AtomSuperpositionFunction<utils::MemorySpace::HOST>::pointsBoundingBoxDevice(
      const size_type      numPoints,
      const double *       t,
      std::vector<double> &lo,
      std::vector<double> &hi) const
    {
      utils::throwException(
        false,
        "AtomSuperpositionFunction<HOST>::pointsBoundingBoxDevice should not "
        "be called.");
    }

    template <>
    void
    AtomSuperpositionFunction<utils::MemorySpace::DEVICE>::
      pointsBoundingBoxDevice(const size_type      numPoints,
                              const double *       t,
                              std::vector<double> &lo,
                              std::vector<double> &hi) const
    {
      utils::throwException(
        d_dim <= 3,
        "AtomSuperpositionFunction::pointsBoundingBoxDevice handles at most "
        "three dimensions.");
      lo.assign(d_dim, std::numeric_limits<double>::max());
      hi.assign(d_dim, -std::numeric_limits<double>::max());
      if (numPoints == 0)
        return;

      // a few blocks are plenty: the work is one pass over the points, and
      // the partials copied back grow with the thread count
      const size_type blockSize = utils::DEVICE_BLOCK_SIZE;
      const size_type grid =
        std::min<size_type>((numPoints + blockSize - 1) / blockSize, 4);
      const size_type nThreads = grid * blockSize;

      utils::MemoryStorage<double, utils::MemorySpace::DEVICE> partialDevice(
        nThreads * 2 * d_dim);
      DFTEFE_LAUNCH_KERNEL(partialBoundingBoxKernel,
                           grid,
                           blockSize,
                           0,
                           numPoints,
                           d_dim,
                           t,
                           partialDevice.data());

      std::vector<double> partialHost(nThreads * 2 * d_dim);
      partialDevice.copyTo(partialHost);
      for (size_type iThread = 0; iThread < nThreads; ++iThread)
        for (size_type iDim = 0; iDim < d_dim; ++iDim)
          {
            lo[iDim] = std::min(lo[iDim],
                                partialHost[iThread * 2 * d_dim + iDim]);
            hi[iDim] = std::max(
              hi[iDim], partialHost[iThread * 2 * d_dim + d_dim + iDim]);
          }
    }

    template <>
    void
    AtomSuperpositionFunction<utils::MemorySpace::HOST>::evalDevice(
      size_type                       numPoints,
      const AtomSuperpositionFuncType atomSupType,
      const double                    constant,
      const double *                  t,
      double *                        q,
      const std::vector<double> &     atomWeights) const
    {
      utils::throwException(
        false,
        "AtomSuperpositionFunction<HOST>::evalDevice should not be called.");
    }

    template <>
    void
    AtomSuperpositionFunction<utils::MemorySpace::DEVICE>::evalDevice(
      size_type                       numPoints,
      const AtomSuperpositionFuncType atomSupType,
      const double                    constant,
      const double *                  t,
      double *                        q,
      const std::vector<double> &     atomWeights) const
    {
      utils::throwException(
        d_atomSphericalDataContainer != nullptr,
        "AtomSuperpositionFunction \"" + d_fieldName +
          "\" holds no spherical data, so it cannot be superposed.");

      utils::throwException(
        d_linAlgOpContext != nullptr,
        "AtomSuperpositionFunction::evalDevice requires a non-null LinAlgOpContext.");

      const size_type blockSize = utils::DEVICE_BLOCK_SIZE;

      utils::MemoryStorage<double, utils::MemorySpace::DEVICE> d_values;

      // Only the spherical functions that reach the points' bounding box are
      // launched; the rest are zero at every one of these points. With
      // periodic images that drops most of the per-function launches.
      std::vector<double> boxLo, boxHi;
      pointsBoundingBoxInMemorySpace(numPoints, t, boxLo, boxHi);
      const std::vector<size_type> sphericalDataIds =
        sphericalDataIdsReachingBox(boxLo, boxHi);

      if (atomSupType == AtomSuperpositionFuncType::Identity ||
          atomSupType == AtomSuperpositionFuncType::IdentitySq)
        {
          const size_type nComp = 1;
          const size_type power =
            (atomSupType == AtomSuperpositionFuncType::IdentitySq) ? 2 : 1;
          const size_type addGrid = (numPoints + blockSize - 1) / blockSize;

          if (d_values.size() != numPoints * nComp)
            d_values.resize(numPoints * nComp);

          utils::deviceSetValue(q, 0.0, numPoints);

          const std::vector<size_type> pointsPerEnrich(1, numPoints);
          for (const size_type e : sphericalDataIds)
            {
              const double wt =
                (atomWeights.empty() ||
                 atomSupType == AtomSuperpositionFuncType::IdentitySq) ?
                  1.0 :
                  atomWeights[d_enrichmentToAtomId[e]];
              const std::vector<std::shared_ptr<atoms::SphericalData>>
                singleVec = {d_sphericalDataVecAll[e]};
              AtomSuperpositionFunctionEvalKernels<utils::MemorySpace::DEVICE>::
                getEnrichmentValues(1,
                                    pointsPerEnrich,
                                    singleVec,
                                    t,
                                    d_originsFlat.data() + e * d_dim,
                                    d_values.data(),
                                    *d_linAlgOpContext);
              DFTEFE_LAUNCH_KERNEL(addPowSumKernel,
                                   addGrid,
                                   blockSize,
                                   0,
                                   numPoints,
                                   nComp,
                                   power,
                                   constant * wt,
                                   d_values.data(),
                                   q);
            }
        }
      else if (atomSupType == AtomSuperpositionFuncType::GradDotGradSq)
        {
          const size_type nComp   = d_dim;
          const size_type power   = 2;
          const size_type addGrid = (numPoints + blockSize - 1) / blockSize;

          if (d_values.size() != numPoints * nComp)
            d_values.resize(numPoints * nComp);

          utils::deviceSetValue(q, 0.0, numPoints);

          const std::vector<size_type> pointsPerEnrich(1, numPoints);
          for (const size_type e : sphericalDataIds)
            {
              const std::vector<std::shared_ptr<atoms::SphericalData>>
                singleVec = {d_sphericalDataVecAll[e]};
              AtomSuperpositionFunctionEvalKernels<utils::MemorySpace::DEVICE>::
                getEnrichmentGradients(1,
                                       pointsPerEnrich,
                                       singleVec,
                                       t,
                                       d_originsFlat.data() + e * d_dim,
                                       d_values.data(),
                                       *d_linAlgOpContext);
              DFTEFE_LAUNCH_KERNEL(addPowSumKernel,
                                   addGrid,
                                   blockSize,
                                   0,
                                   numPoints,
                                   nComp,
                                   power,
                                   constant,
                                   d_values.data(),
                                   q);
            }
        }
      else if (atomSupType == AtomSuperpositionFuncType::Grad)
        {
          const size_type nComp       = d_dim;
          const size_type numElements = numPoints * d_dim;
          const size_type addGrid = (numElements + blockSize - 1) / blockSize;

          if (d_values.size() != numElements)
            d_values.resize(numElements);

          utils::deviceSetValue(q, 0.0, numElements);

          const std::vector<size_type> pointsPerEnrich(1, numPoints);
          for (const size_type e : sphericalDataIds)
            {
              const double wt = atomWeights.empty() ?
                                  1.0 :
                                  atomWeights[d_enrichmentToAtomId[e]];
              const std::vector<std::shared_ptr<atoms::SphericalData>>
                singleVec = {d_sphericalDataVecAll[e]};
              AtomSuperpositionFunctionEvalKernels<utils::MemorySpace::DEVICE>::
                getEnrichmentGradients(1,
                                       pointsPerEnrich,
                                       singleVec,
                                       t,
                                       d_originsFlat.data() + e * d_dim,
                                       d_values.data(),
                                       *d_linAlgOpContext);
              DFTEFE_LAUNCH_KERNEL(addPowSumKernel,
                                   addGrid,
                                   blockSize,
                                   0,
                                   numElements,
                                   1,
                                   1,
                                   constant * wt,
                                   d_values.data(),
                                   q);
            }
        }
    }

  } // namespace atoms
} // namespace dftefe
#endif // DFTEFE_WITH_DEVICE
