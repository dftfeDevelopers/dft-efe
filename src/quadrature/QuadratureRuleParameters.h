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


#ifndef dftefeQuadratureRuleParameters_h
#define dftefeQuadratureRuleParameters_h

#include <utils/TypeConfig.h>
#include <utils/JsonReader.h>
#include <quadrature/QuadratureAttributes.h>
#include <string>
#include <vector>

namespace dftefe
{
  namespace quadrature
  {
    /**
     * @brief One quadrature rule, written out in full. The reader zeroes
     * what @p family ignores, so two specs are equal when written alike.
     */
    struct QuadratureRuleParameters
    {
      QuadratureFamily family;

      // GAUSS, GLL, GAUSS_SUBDIVIDED
      size_type order1D;

      // GAUSS_SUBDIVIDED only
      size_type copies;

      // ADAPTIVE only. SMALLEST_CELL_VOLUME and MAX_RECURSION are not
      // here: they are in QuadratureRuleAdaptiveDefaults.
      std::vector<std::string> functionNames;
      QuadratureFamily         baseFamily;
      size_type                baseOrder1D;
      double                   absTolerance;
      double                   relTolerance;
      double                   integralThreshold;
    };

    /**
     * @brief Fill @p paramsOut from the spec at @p path, taking anything
     * the file leaves out from @p defaults. The caller owns the defaults,
     * so what a quadrature is for stays its business and not ours.
     */
    void
    readQuadratureRuleParameters(const utils::JsonReader &       json,
                                 const std::string &             path,
                                 const QuadratureRuleParameters &defaults,
                                 QuadratureRuleParameters &      paramsOut);

  } // end of namespace quadrature
} // end of namespace dftefe

#endif // dftefeQuadratureRuleParameters_h
