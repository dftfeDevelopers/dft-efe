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

// This is the one translation unit that parses boost geometry, by way of
// RTreePoint.h inside the implementation. Keeping it here is what lets
// ksdft headers reach this class without boost meeting ELPA's <complex.h>,
// which defines I as a macro that boost's template parameters collide with.
#include <basis/MapPointsToCells.h>
#include <basis/MapPointsToCells.t.cpp>

namespace dftefe
{
  namespace basis
  {
    // the only width the code asks for; another needs a line here
    template class MapPointsToCells<8>;

  } // end of namespace basis
} // end of namespace dftefe
