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


#ifndef dftefePoissonParameters_h
#define dftefePoissonParameters_h

#include <utils/TypeConfig.h>
#include <utils/JsonReader.h>
#include <atoms/AtomTCIASpline.h>
#include <string>

namespace dftefe
{
  namespace electrostatics
  {
    /**
     * @brief The electrostatics solve: the smeared nuclear charge radius,
     * which route the Poisson solve takes, and where the TCI-A data lives.
     */
    struct PoissonParameters
    {
      // smearedChargeRadius in KohnShamDFT; rc in the older input files
      double rc;

      bool isNumericalNuclearSolve;
      bool isDeltaRhoPoissonSolve;

      atoms::TCIADataParams tciaParams;
    };

    /**
     * @brief Fill @p paramsOut from the "Electrostatics" group. A
     * tciaFolder not beginning with a slash resolves against
     * @p baseDirectory, the directory holding the parameter file.
     */
    void
    readPoissonParameters(const utils::JsonReader &json,
                          const std::string &      baseDirectory,
                          PoissonParameters &      paramsOut);

  } // end of namespace electrostatics
} // end of namespace dftefe

#endif // dftefePoissonParameters_h
