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

#ifndef dftefeSpglibWrapper_h
#define dftefeSpglibWrapper_h

#include <utils/TypeConfig.h>
#include <utils/Point.h>
#include <vector>

namespace dftefe
{
  namespace basis
  {
    /**
     * @brief Marshalling to and from spglib; no symmetry logic, that is
     * SpaceGroup's job. Never includes spglib.h, so it reads the same with
     * and without DFTEFE_WITH_SPGLIB and spglib can link PRIVATE.
     */
    namespace SpglibWrapper
    {
      /**
       * @brief True when dft-efe was built with spglib. Everything below
       * throws when this is false.
       */
      bool
      isAvailable();

      /**
       * @brief The space group operations of the cell, via
       * spg_get_symmetry. Returns how many were found.
       *
       * @param[in] latticeVectors   the 3 lattice vectors; spglib is 3D only
       * @param[in] fractionalCoords one per atom, wrapped into [0,1) here
       * @param[in] atomTypes        one id per atom, shared id = one species
       * @param[in] symprec          spglib's distance tolerance
       * @param[out] rotations       9 per op, row major, fractional, integer
       * @param[out] translations    3 per op, fractional
       * @param[in] atomSpins        collinear moment per atom. Empty means a
       * non magnetic cell; otherwise operations that do not preserve the
       * moments are excluded, which is what an antiferromagnet needs.
       */
      size_type
      getSymmetry(const std::vector<utils::Point> &latticeVectors,
                  const std::vector<utils::Point> &fractionalCoords,
                  const std::vector<size_type> &   atomTypes,
                  const double                     symprec,
                  std::vector<int> &               rotations,
                  std::vector<double> &            translations,
                  const std::vector<double> &atomSpins = std::vector<double>());

    } // end of namespace SpglibWrapper
  }   // end of namespace basis
} // end of namespace dftefe
#endif // dftefeSpglibWrapper_h
