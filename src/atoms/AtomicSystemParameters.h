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


#ifndef dftefeAtomicSystemParameters_h
#define dftefeAtomicSystemParameters_h

#include <utils/TypeConfig.h>
#include <utils/JsonReader.h>
#include <utils/Point.h>
#include <map>
#include <string>
#include <vector>

namespace dftefe
{
  namespace atoms
  {
    /**
     * @brief The cell, its periodicity, and the files holding the atomic
     * data. The files are named here but not opened; each is read by the
     * class that needs it.
     */
    struct AtomicSystemParameters
    {
      // one lattice vector per entry, so a non-orthorhombic cell is
      // expressible
      std::vector<utils::Point> domainVectors;
      std::vector<bool>         isPeriodicFlags;

      std::string coordinatesFile;
      std::string basisDataFile;
      std::string basisDataFileRhoVtot;
      std::string PSPDataFile;

      // The same maps written in the parameter file instead of in a file
      // of their own, already resolved. Either form may be used for a
      // given map, never both.
      std::map<std::string, std::string> enrichmentData;
      std::map<std::string, std::string> enrichmentDataRhoVtot;
      std::map<std::string, std::string> pseudopotentialData;
    };

    /**
     * @brief Fill @p paramsOut from the "Geometry" and "Atoms" groups. A
     * path not beginning with a slash resolves against the directory the
     * parameter file names for it, and failing that against
     * @p baseDirectory, the directory holding the parameter file.
     */
    void
    readAtomicSystemParameters(const utils::JsonReader &json,
                               const size_type          dim,
                               const std::string &      baseDirectory,
                               AtomicSystemParameters & paramsOut);

  } // end of namespace atoms
} // end of namespace dftefe

#endif // dftefeAtomicSystemParameters_h
