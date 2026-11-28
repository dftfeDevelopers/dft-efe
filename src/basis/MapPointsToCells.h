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

#ifndef dftefeMapPointsToCells_h
#define dftefeMapPointsToCells_h

#include <utils/TypeConfig.h>
#include <utils/Point.h>
#include <utils/MPITypes.h>
#include <basis/TriangulationCellBase.h>
#include <basis/CellMappingBase.h>
#include <memory>
#include <utility>
#include <vector>

namespace dftefe
{
  namespace basis
  {
    /**
     * @brief Finds, for each cell of this processor, which of a set of target
     * points lie inside it. Points this processor does not own are exchanged
     * with the others, so a point is found by whichever rank holds its cell.
     *
     * @tparam M maximum number of child nodes a parent R-tree node may have
     */
    template <size_type M = 8>
    class MapPointsToCells
    {
    public:
      MapPointsToCells(const size_type            verbosity,
                       const utils::mpi::MPIComm &mpiComm);

      ~MapPointsToCells() = default;

      /**
       * @brief Does the search.
       *
       * @param[in] srcCells            this processor's cells
       * @param[in] cellMapping         real to parametric map for those cells
       * @param[in] targetPts           this processor's share of the points
       * @param[out] mapCellsToRealCoordinates  points found in each cell
       * @param[out] mapCellLocalToProcLocal    where each of those points
       * sits in this processor's own numbering: below targetPts.size() if
       * this processor owns it, above if it came from another
       * @param[out] locallyOwnedRange  this processor's slice of the global
       * point ids, which are contiguous by rank
       * @param[out] ghostGlobalIds     global ids of points owned elsewhere
       * but found in a cell here, ordered and non repeating
       * @param[in] paramCoordsTol      tolerance on the parametric
       * coordinates of the inside test
       */
      void
      init(const std::vector<std::shared_ptr<const TriangulationCellBase>>
             &                                     srcCells,
           const CellMappingBase &                 cellMapping,
           const std::vector<utils::Point> &       targetPts,
           std::vector<std::vector<utils::Point>> &mapCellsToRealCoordinates,
           std::vector<std::vector<size_type>> &   mapCellLocalToProcLocal,
           std::pair<global_size_type, global_size_type> &locallyOwnedRange,
           std::vector<global_size_type> &                ghostGlobalIds,
           const double                                   paramCoordsTol);

    private:
      utils::mpi::MPIComm d_mpiComm;
      int                 d_numMPIRank;
      int                 d_thisRank;
      size_type           d_verbosity;

    }; // end of class MapPointsToCells
  }    // end of namespace basis
} // end of namespace dftefe
// The implementation is compiled on its own rather than included here, so
// the boost geometry headers it needs stay in that one object file. They
// cannot be parsed in a translation unit that has also seen ELPA's header,
// which defines I as a macro while boost uses I as a template parameter.
// Only the instantiations listed in MapPointsToCells.cpp are available.
#endif // dftefeMapPointsToCells_h
