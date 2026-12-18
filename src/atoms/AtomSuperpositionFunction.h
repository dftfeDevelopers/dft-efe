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

#ifndef dftefeAtomSuperpositionFunction_h
#define dftefeAtomSuperpositionFunction_h

#include <utils/ScalarSpatialFunction.h>
#include <utils/Exceptions.h>
#include <utils/TypeConfig.h>
#include <utils/Point.h>
#include <utils/MemorySpaceType.h>
#include <utils/MemoryStorage.h>
#include <linearAlgebra/LinAlgOpContext.h>
#include <atoms/AtomSuperpositionFunctionEvalKernels.h>
#include <memory>
#include <basis/AtomIdsPartition.h>
#include <atoms/AtomSphericalDataContainer.h>
#include <basis/EnrichmentIdsPartition.h>

namespace dftefe
{
  namespace atoms
  {
    enum class AtomSuperpositionFuncType
    {
      Identity,
      Grad,
      IdentitySq, // for the adaptive quadrature builfing
      GradDotGradSq,
    };

    template <utils::MemorySpace memorySpace>
    class AtomSuperpositionFunction
    {
    public:
      AtomSuperpositionFunction(
        std::shared_ptr<const AtomSphericalDataContainer>
                                                     atomSphericalDataContainer,
        const std::vector<std::string> &             atomSymbol,
        const std::vector<utils::Point> &            atomCoordinates,
        const std::string                            fieldName,
        linearAlgebra::LinAlgOpContext<memorySpace> *linAlgOpContext = nullptr);

      // superposes no spherical data, so no container and no atom symbols
      AtomSuperpositionFunction(
        const std::vector<utils::Point> &            atomCoordinates,
        const std::string                            fieldName,
        linearAlgebra::LinAlgOpContext<memorySpace> *linAlgOpContext = nullptr);

      void
      evaluate(const size_type                 numPoints,
               const AtomSuperpositionFuncType atomSupType,
               const double *                  t,
               double *                        q,
               const double                    constant    = 1.0,
               const std::vector<double> &     atomWeights = {}) const
      {
        // the weights are read by the same atom id as the coordinates, so a
        // shorter list would be read past its end for every atom beyond it
        utils::throwException(
          atomWeights.empty() ||
            atomWeights.size() == d_atomCoordinatesVec.size(),
          "AtomSuperpositionFunction \"" + d_fieldName +
            "\" was given per-atom weights for a different number of atoms "
            "than the " +
            std::to_string(d_atomCoordinatesVec.size()) +
            " it holds.");
#ifdef DFTEFE_WITH_DEVICE
        if (memorySpace == utils::MemorySpace::DEVICE)
          evalDevice(numPoints, atomSupType, constant, t, q, atomWeights);
        else
#endif
          evalHost(numPoints, atomSupType, constant, t, q, atomWeights);
      }

    protected:
      void
      evalHost(size_type                       numPoints,
               const AtomSuperpositionFuncType atomSupType,
               const double                    constant,
               const double *                  t,
               double *                        q,
               const std::vector<double> &     atomWeights = {}) const;

#ifdef DFTEFE_WITH_DEVICE
      void
      evalDevice(size_type                       numPoints,
                 const AtomSuperpositionFuncType atomSupType,
                 const double                    constant,
                 const double *                  t,
                 double *                        q,
                 const std::vector<double> &     atomWeights = {}) const;

      /**
       * @brief Bounding box of points held on the device: a grid-stride
       * kernel leaves one partial box per thread, and only those partials
       * come back to the host to be combined.
       */
      void
      pointsBoundingBoxDevice(const size_type      numPoints,
                              const double *       t,
                              std::vector<double> &lo,
                              std::vector<double> &hi) const;
#endif

      /**
       * @brief Axis-aligned bounding box of @p numPoints points stored flat
       * (x0,y0,z0,x1,...) in host memory.
       */
      static void
      pointsBoundingBox(const size_type      numPoints,
                        const size_type      dim,
                        const double *       tHost,
                        std::vector<double> &lo,
                        std::vector<double> &hi);

      /**
       * @brief Bounding box of points held in this class's memory space,
       * copying them to the host first when they live on the device.
       */
      void
      pointsBoundingBoxInMemorySpace(const size_type      numPoints,
                                     const double *       t,
                                     std::vector<double> &lo,
                                     std::vector<double> &hi) const;

      /**
       * @brief Euclidean distance from @p x to the box [lo, hi]; zero inside.
       */
      static double
      distanceToBox(const utils::Point &       x,
                    const std::vector<double> &lo,
                    const std::vector<double> &hi);

      /**
       * @brief Ids (into d_sphericalDataVecAll) of the spherical functions
       * whose support can reach a point of the box [lo, hi]. Every function
       * left out is exactly zero throughout the box, so summing over the
       * returned ids alone changes no value; it only skips the evaluations of
       * functions centred too far away, which with periodic images are most
       * of them.
       */
      std::vector<size_type>
      sphericalDataIdsReachingBox(const std::vector<double> &lo,
                                  const std::vector<double> &hi) const;

      /**
       * @brief Whether any atom lies within @p distance of the box [lo, hi].
       * For a factor that vanishes beyond a fixed radius of every atom, a
       * false answer means the factor is zero throughout the box.
       */
      bool
      isAnyAtomWithinDistanceOfBox(const std::vector<double> &lo,
                                   const std::vector<double> &hi,
                                   const double               distance) const;

    protected:
      const std::shared_ptr<const AtomSphericalDataContainer>
                                     d_atomSphericalDataContainer;
      const std::vector<std::string> d_atomSymbolVec;
      std::vector<utils::Point>      d_atomCoordinatesVec;
      const std::string              d_fieldName;
      size_type                      d_numAtoms;
      size_type                      d_dim;

      std::vector<std::shared_ptr<SphericalData>> d_sphericalDataVecAll;
      std::vector<size_type>                      d_enrichmentToAtomId;
      size_type                                   d_numEnrichmentFuncTotal;
      // distance from its atom beyond which each spherical function is
      // exactly zero; infinite for spherical data that publishes no such
      // cutoff
      std::vector<double> d_sphericalDataReach;

      linearAlgebra::LinAlgOpContext<memorySpace> *d_linAlgOpContext;
      utils::MemoryStorage<double, memorySpace>    d_originsFlat;
      // mutable utils::MemoryStorage<double, memorySpace> d_values;
    };

  } // namespace atoms
} // namespace dftefe

#include <atoms/AtomSuperpositionFunction.t.cpp>

#endif // dftefeAtomSuperpositionFunction_h
