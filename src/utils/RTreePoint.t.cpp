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

namespace dftefe
{
  namespace utils
  {
    namespace RTreePointInternal
    {
      // boost's point has no runtime-indexed setter, so each dimension is
      // written through its own compile-time accessor
      template <size_type dim>
      void
      assignValueToBoostPoint(
        BG::model::point<double, dim, BG::cs::cartesian> &p,
        const std::vector<double> &                       vec)
      {
        utils::throwException(
          false, "RTreePoint is not specialized for this dimension.");
      }

      template <>
      inline void
      assignValueToBoostPoint<3>(
        BG::model::point<double, 3, BG::cs::cartesian> &p,
        const std::vector<double> &                     vec)
      {
        BG::assign_values(p, vec[0], vec[1], vec[2]);
      }

      template <>
      inline void
      assignValueToBoostPoint<2>(
        BG::model::point<double, 2, BG::cs::cartesian> &p,
        const std::vector<double> &                     vec)
      {
        BG::assign_values(p, vec[0], vec[1]);
      }

      template <>
      inline void
      assignValueToBoostPoint<1>(
        BG::model::point<double, 1, BG::cs::cartesian> &p,
        const std::vector<double> &                     vec)
      {
        p.template set<0>(vec[0]);
      }

      template <size_type dim>
      BG::model::box<BG::model::point<double, dim, BG::cs::cartesian>>
      convertToBBox(const std::vector<double> &lowerLeft,
                    const std::vector<double> &upperRight)
      {
        BG::model::point<double, dim, BG::cs::cartesian> pointLowerLeft;
        BG::model::point<double, dim, BG::cs::cartesian> pointUpperRight;
        assignValueToBoostPoint<dim>(pointLowerLeft, lowerLeft);
        assignValueToBoostPoint<dim>(pointUpperRight, upperRight);
        return BG::model::box<BG::model::point<double, dim, BG::cs::cartesian>>(
          pointLowerLeft, pointUpperRight);
      }
    } // end of namespace RTreePointInternal

    template <size_type dim, size_type M>
    RTreePoint<dim, M>::RTreePoint(const std::vector<utils::Point> &srcPts)
    {
      const size_type      numPoints = srcPts.size();
      std::vector<BPointI> srcPtsI(numPoints);
      std::vector<double>  coords(dim, 0.0);
      for (size_type i = 0; i < numPoints; i++)
        {
          utils::throwException<utils::InvalidArgument>(
            srcPts[i].size() == dim,
            "RTreePoint was given a point whose dimension does not match "
            "the tree's.");
          for (size_type iDim = 0; iDim < dim; iDim++)
            coords[iDim] = srcPts[i][iDim];
          BPoint p;
          RTreePointInternal::assignValueToBoostPoint<dim>(p, coords);
          srcPtsI[i] = std::make_pair(p, i);
        }

      d_rtreePtr =
        std::make_shared<BRTreePointI>(srcPtsI.begin(), srcPtsI.end());
    }

    template <size_type dim, size_type M>
    std::vector<size_type>
    RTreePoint<dim, M>::getPointIdsInsideBox(
      const std::vector<double> &lowerLeft,
      const std::vector<double> &upperRight) const
    {
      utils::throwException<utils::InvalidArgument>(
        lowerLeft.size() == dim && upperRight.size() == dim,
        "RTreePoint::getPointIdsInsideBox was given a box whose dimension "
        "does not match the tree's.");

      std::vector<BPointI> found(0);
      BBox bbox = RTreePointInternal::convertToBBox<dim>(lowerLeft, upperRight);
      d_rtreePtr->query(BGI::covered_by(bbox), std::back_inserter(found));

      std::vector<size_type> pointIds(found.size(), 0);
      for (size_type i = 0; i < found.size(); i++)
        pointIds[i] = found[i].second;
      return pointIds;
    }

    template <size_type dim, size_type M>
    std::vector<size_type>
    RTreePoint<dim, M>::getPointIdsNearInputPoint(
      const utils::Point &inputPoint,
      const size_type     nNearestNeighbours) const
    {
      utils::throwException<utils::InvalidArgument>(
        inputPoint.size() == dim,
        "RTreePoint::getPointIdsNearInputPoint was given a point whose "
        "dimension does not match the tree's.");

      std::vector<double> coords(dim, 0.0);
      for (size_type iDim = 0; iDim < dim; iDim++)
        coords[iDim] = inputPoint[iDim];
      BPoint bgInputPoint;
      RTreePointInternal::assignValueToBoostPoint<dim>(bgInputPoint, coords);

      std::vector<BPointI> found(0);
      d_rtreePtr->query(BGI::nearest(bgInputPoint, nNearestNeighbours),
                        std::back_inserter(found));

      std::vector<size_type> pointIds(found.size(), 0);
      for (size_type i = 0; i < found.size(); i++)
        pointIds[i] = found[i].second;
      return pointIds;
    }

  } // end of namespace utils
} // end of namespace dftefe
