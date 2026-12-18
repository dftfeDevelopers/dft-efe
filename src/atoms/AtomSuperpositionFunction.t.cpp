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

#include <cmath>
#include <limits>
#include <algorithm>
#include <atoms/SphericalDataNumerical.h>

namespace dftefe
{
  namespace atoms
  {
    template <utils::MemorySpace memorySpace>
    AtomSuperpositionFunction<memorySpace>::AtomSuperpositionFunction(
      std::shared_ptr<const AtomSphericalDataContainer>
                                                   atomSphericalDataContainer,
      const std::vector<std::string> &             atomSymbol,
      const std::vector<utils::Point> &            atomCoordinates,
      const std::string                            fieldName,
      linearAlgebra::LinAlgOpContext<memorySpace> *linAlgOpContext)
      : d_atomSphericalDataContainer(atomSphericalDataContainer)
      , d_atomSymbolVec(atomSymbol)
      , d_atomCoordinatesVec(atomCoordinates)
      , d_fieldName(fieldName)
      , d_numAtoms(atomCoordinates.size())
      , d_dim(atomCoordinates[0].size())
      , d_numEnrichmentFuncTotal(0)
      , d_linAlgOpContext(linAlgOpContext)
    {
      std::vector<double> originsFlat(0);
      for (size_type atomId = 0; atomId < d_numAtoms; atomId++)
        {
          auto vec = d_atomSphericalDataContainer->getSphericalData(
            d_atomSymbolVec[atomId], d_fieldName);
          for (auto &enrichmentObjId : vec)
            {
              d_sphericalDataVecAll.push_back(enrichmentObjId);
              d_enrichmentToAtomId.push_back(atomId);
              // only the numerical data is known to vanish past
              // cutoff + cutoff/smoothness (its getValue tests exactly that);
              // anything else is never culled
              const SphericalDataNumerical *numerical =
                dynamic_cast<const SphericalDataNumerical *>(
                  enrichmentObjId.get());
              d_sphericalDataReach.push_back(
                numerical != nullptr ?
                  numerical->getCutoff() +
                    numerical->getCutoff() / numerical->getSmoothness() :
                  std::numeric_limits<double>::infinity());
              for (size_type iDim = 0; iDim < d_dim; iDim++)
                originsFlat.push_back(d_atomCoordinatesVec[atomId][iDim]);
              d_numEnrichmentFuncTotal++;
            }
        }
      d_originsFlat.resize(originsFlat.size());
      d_originsFlat.copyFrom(originsFlat);
    }

    template <utils::MemorySpace memorySpace>
    AtomSuperpositionFunction<memorySpace>::AtomSuperpositionFunction(
      const std::vector<utils::Point> &            atomCoordinates,
      const std::string                            fieldName,
      linearAlgebra::LinAlgOpContext<memorySpace> *linAlgOpContext)
      : d_atomSphericalDataContainer(nullptr)
      , d_atomSymbolVec(0)
      , d_atomCoordinatesVec(atomCoordinates)
      , d_fieldName(fieldName)
      , d_numAtoms(atomCoordinates.size())
      , d_dim(atomCoordinates[0].size())
      , d_numEnrichmentFuncTotal(0)
      , d_linAlgOpContext(linAlgOpContext)
    {}

    template <utils::MemorySpace memorySpace>
    void
    AtomSuperpositionFunction<memorySpace>::pointsBoundingBox(
      const size_type      numPoints,
      const size_type      dim,
      const double *       tHost,
      std::vector<double> &lo,
      std::vector<double> &hi)
    {
      lo.assign(dim, std::numeric_limits<double>::max());
      hi.assign(dim, -std::numeric_limits<double>::max());
      for (size_type iPoint = 0; iPoint < numPoints; ++iPoint)
        for (size_type iDim = 0; iDim < dim; ++iDim)
          {
            const double x = tHost[iPoint * dim + iDim];
            lo[iDim]       = std::min(lo[iDim], x);
            hi[iDim]       = std::max(hi[iDim], x);
          }
    }

    template <utils::MemorySpace memorySpace>
    void
    AtomSuperpositionFunction<memorySpace>::pointsBoundingBoxInMemorySpace(
      const size_type      numPoints,
      const double *       t,
      std::vector<double> &lo,
      std::vector<double> &hi) const
    {
#ifdef DFTEFE_WITH_DEVICE
      if constexpr (memorySpace == utils::MemorySpace::DEVICE)
        {
          pointsBoundingBoxDevice(numPoints, t, lo, hi);
          return;
        }
#endif
      pointsBoundingBox(numPoints, d_dim, t, lo, hi);
    }

    template <utils::MemorySpace memorySpace>
    double
    AtomSuperpositionFunction<memorySpace>::distanceToBox(
      const utils::Point &       x,
      const std::vector<double> &lo,
      const std::vector<double> &hi)
    {
      double distSq = 0.0;
      for (size_type iDim = 0; iDim < lo.size(); ++iDim)
        {
          const double d =
            std::max(0.0, std::max(lo[iDim] - x[iDim], x[iDim] - hi[iDim]));
          distSq += d * d;
        }
      return std::sqrt(distSq);
    }

    template <utils::MemorySpace memorySpace>
    std::vector<size_type>
    AtomSuperpositionFunction<memorySpace>::sphericalDataIdsReachingBox(
      const std::vector<double> &lo,
      const std::vector<double> &hi) const
    {
      std::vector<size_type> ids;
      // an empty box (no points) reaches nothing
      if (lo.empty() || lo[0] > hi[0])
        return ids;
      ids.reserve(d_numEnrichmentFuncTotal);
      // one distance per atom, shared by all its spherical functions
      std::vector<double> atomDistance(d_numAtoms, -1.0);
      for (size_type e = 0; e < d_numEnrichmentFuncTotal; ++e)
        {
          const size_type atomId = d_enrichmentToAtomId[e];
          if (atomDistance[atomId] < 0.0)
            atomDistance[atomId] =
              distanceToBox(d_atomCoordinatesVec[atomId], lo, hi);
          // the slack only ever keeps an extra function, never drops one
          // that getValue's own "r <= reach" test would let through
          if (atomDistance[atomId] <=
              d_sphericalDataReach[e] * (1.0 + 1e-12) + 1e-12)
            ids.push_back(e);
        }
      return ids;
    }

    template <utils::MemorySpace memorySpace>
    bool
    AtomSuperpositionFunction<memorySpace>::isAnyAtomWithinDistanceOfBox(
      const std::vector<double> &lo,
      const std::vector<double> &hi,
      const double               distance) const
    {
      if (lo.empty() || lo[0] > hi[0])
        return false;
      for (const utils::Point &x : d_atomCoordinatesVec)
        if (distanceToBox(x, lo, hi) <= distance * (1.0 + 1e-12) + 1e-12)
          return true;
      return false;
    }

    template <utils::MemorySpace memorySpace>
    void
    AtomSuperpositionFunction<memorySpace>::evalHost(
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

      utils::Point              p(d_dim);
      std::vector<utils::Point> points(numPoints, p);
      for (size_type iPoint = 0; iPoint < numPoints; ++iPoint)
        for (size_type iDim = 0; iDim < d_dim; ++iDim)
          points[iPoint][iDim] = t[iPoint * d_dim + iDim];

      std::vector<double> boxLo, boxHi;
      pointsBoundingBox(numPoints, d_dim, t, boxLo, boxHi);
      const std::vector<size_type> sphericalDataIds =
        sphericalDataIdsReachingBox(boxLo, boxHi);

      if (atomSupType == AtomSuperpositionFuncType::Identity)
        {
          for (size_type iPoint = 0; iPoint < numPoints; ++iPoint)
            q[iPoint] = 0.0;
          for (const size_type e : sphericalDataIds)
            {
              const size_type atomId = d_enrichmentToAtomId[e];
              const double wt = atomWeights.empty() ? 1.0 : atomWeights[atomId];
              utils::Point origin(d_atomCoordinatesVec[atomId]);
              std::vector<double> val =
                d_sphericalDataVecAll[e]->getValue(points, origin);
              for (size_type iPoint = 0; iPoint < numPoints; ++iPoint)
                q[iPoint] += wt * val[iPoint];
            }
          for (size_type iPoint = 0; iPoint < numPoints; ++iPoint)
            q[iPoint] *= constant;
        }
      else if (atomSupType == AtomSuperpositionFuncType::IdentitySq)
        {
          for (size_type iPoint = 0; iPoint < numPoints; ++iPoint)
            q[iPoint] = 0.0;
          for (const size_type e : sphericalDataIds)
            {
              utils::Point origin(
                d_atomCoordinatesVec[d_enrichmentToAtomId[e]]);
              std::vector<double> val =
                d_sphericalDataVecAll[e]->getValue(points, origin);
              for (size_type iPoint = 0; iPoint < numPoints; ++iPoint)
                q[iPoint] += val[iPoint] * val[iPoint];
            }
          for (size_type iPoint = 0; iPoint < numPoints; ++iPoint)
            q[iPoint] *= constant;
        }
      else if (atomSupType == AtomSuperpositionFuncType::GradDotGradSq)
        {
          for (size_type iPoint = 0; iPoint < numPoints; ++iPoint)
            q[iPoint] = 0.0;
          for (const size_type e : sphericalDataIds)
            {
              utils::Point origin(
                d_atomCoordinatesVec[d_enrichmentToAtomId[e]]);
              std::vector<double> val =
                d_sphericalDataVecAll[e]->getGradientValue(points, origin);
              for (size_type iPoint = 0; iPoint < numPoints; ++iPoint)
                for (size_type iDim = 0; iDim < d_dim; ++iDim)
                  q[iPoint] +=
                    val[iPoint * d_dim + iDim] * val[iPoint * d_dim + iDim];
            }
          for (size_type iPoint = 0; iPoint < numPoints; ++iPoint)
            q[iPoint] *= constant;
        }
      else if (atomSupType == AtomSuperpositionFuncType::Grad)
        {
          for (size_type iPoint = 0; iPoint < numPoints; ++iPoint)
            for (size_type iDim = 0; iDim < d_dim; ++iDim)
              q[iPoint * d_dim + iDim] = 0.0;
          for (const size_type e : sphericalDataIds)
            {
              const size_type atomId = d_enrichmentToAtomId[e];
              const double wt = atomWeights.empty() ? 1.0 : atomWeights[atomId];
              utils::Point origin(d_atomCoordinatesVec[atomId]);
              std::vector<double> val =
                d_sphericalDataVecAll[e]->getGradientValue(points, origin);
              for (size_type iPoint = 0; iPoint < numPoints; ++iPoint)
                for (size_type iDim = 0; iDim < d_dim; ++iDim)
                  q[iPoint * d_dim + iDim] += wt * val[iPoint * d_dim + iDim];
            }
          for (size_type iPoint = 0; iPoint < numPoints; ++iPoint)
            for (size_type iDim = 0; iDim < d_dim; ++iDim)
              q[iPoint * d_dim + iDim] *= constant;
        }
    }

  } // namespace atoms
} // namespace dftefe
