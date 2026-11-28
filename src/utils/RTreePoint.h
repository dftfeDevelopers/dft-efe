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

#ifndef dftefeRTreePoint_h
#define dftefeRTreePoint_h

#include <utils/TypeConfig.h>
#include <utils/Point.h>
#include <boost/geometry.hpp>
#include <boost/geometry/index/rtree.hpp>
#include <boost/range/adaptors.hpp>
#include <memory>
#include <vector>

namespace dftefe
{
  namespace utils
  {
    namespace
    {
      namespace BG  = boost::geometry;
      namespace BGI = boost::geometry::index;
    } // namespace

    /**
     * @brief An R-tree over a set of points, for asking which of them fall
     * inside a box. A port of dftfe::utils::RTreePoint.
     *
     * @tparam dim dimension of the points
     * @tparam M   maximum number of child nodes a parent node may have
     */
    template <size_type dim, size_type M>
    class RTreePoint
    {
    public:
      using BPoint       = BG::model::point<double, dim, BG::cs::cartesian>;
      using BBox         = BG::model::box<BPoint>;
      using BPointI      = std::pair<BPoint, size_type>;
      using BRTreePointI = BGI::rtree<BPointI, BGI::quadratic<M>>;

      /**
       * @brief Builds the tree over @p srcPts. The ids returned by the
       * queries below index into that vector.
       */
      RTreePoint(const std::vector<utils::Point> &srcPts);

      ~RTreePoint() = default;

      /**
       * @brief The ids of the points covered by the box, bounds included.
       */
      std::vector<size_type>
      getPointIdsInsideBox(const std::vector<double> &lowerLeft,
                           const std::vector<double> &upperRight) const;

      /**
       * @brief The ids of the @p nNearestNeighbours points closest to
       * @p inputPoint.
       */
      std::vector<size_type>
      getPointIdsNearInputPoint(const utils::Point &inputPoint,
                                const size_type     nNearestNeighbours) const;

    private:
      std::shared_ptr<BRTreePointI> d_rtreePtr;

    }; // end of class RTreePoint
  }    // end of namespace utils
} // end of namespace dftefe
#include <utils/RTreePoint.t.cpp>
#endif // dftefeRTreePoint_h
