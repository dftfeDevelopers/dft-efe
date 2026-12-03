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


#include <atoms/AtomicSystemParameters.h>
#include <utils/Exceptions.h>

namespace dftefe
{
  namespace atoms
  {
    namespace
    {
      std::string
      resolvePath(const std::string &path, const std::string &baseDirectory)
      {
        if (path.empty() || path[0] == '/' || baseDirectory.empty())
          return path;
        return baseDirectory + "/" + path;
      }
    } // end of anonymous namespace

    void
    readAtomicSystemParameters(const utils::JsonReader &json,
                               const size_type          dim,
                               const std::string &      baseDirectory,
                               AtomicSystemParameters & paramsOut)
    {
      const std::vector<double> &vectors =
        json.getDoubleArray("Geometry/domainVectors");
      const std::vector<size_type> &shape =
        json.getArrayShape("Geometry/domainVectors");

      utils::throwException(
        shape.size() == 2 && shape[0] == dim && shape[1] == dim,
        "\"Geometry/domainVectors\" must hold " + std::to_string(dim) +
          " rows of " + std::to_string(dim) + ", one lattice vector per row.");

      paramsOut.domainVectors.resize(dim, utils::Point(dim, 0.0));
      for (size_type i = 0; i < dim; i++)
        {
          for (size_type j = 0; j < dim; j++)
            paramsOut.domainVectors[i][j] = vectors[i * dim + j];
        }

      paramsOut.isPeriodicFlags.resize(dim);
      paramsOut.isPeriodicFlags[0] = json.getBool("Geometry/periodicX");
      paramsOut.isPeriodicFlags[1] = json.getBool("Geometry/periodicY");
      paramsOut.isPeriodicFlags[2] = json.getBool("Geometry/periodicZ");

      paramsOut.coordinatesFile =
        resolvePath(json.getString("Atoms/coordinatesFile"), baseDirectory);

      // the enrichment and pseudopotential maps are optional: a classical
      // run needs no enrichment, an all-electron run no pseudopotential
      paramsOut.basisDataFile =
        resolvePath(json.getString("Atoms/basisDataFile", ""), baseDirectory);
      paramsOut.basisDataFileRhoVtot =
        resolvePath(json.getString("Atoms/basisDataFileRhoVtot", ""),
                    baseDirectory);
      paramsOut.PSPDataFile =
        resolvePath(json.getString("Atoms/PSPDataFile", ""), baseDirectory);
    }

  } // end of namespace atoms
} // end of namespace dftefe
