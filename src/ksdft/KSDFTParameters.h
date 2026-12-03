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


#ifndef dftefeKSDFTParameters_h
#define dftefeKSDFTParameters_h

#include <utils/TypeConfig.h>
#include <utils/JsonReader.h>
#include <linearAlgebra/LinearAlgebraTypes.h>
#include <string>

namespace dftefe
{
  namespace ksdft
  {
    /**
     * @brief The self-consistency loop: when to stop, and how to mix.
     */
    struct SCFParameters
    {
      size_type maxSCFIter;
      double    scfDensityResidualNormTolerance;
      size_type mixingHistory;
      double    mixingParameter;
      bool      isAdaptiveAndersonMixingParameter;
      bool      evaluateEnergyEverySCF;
    };

    /**
     * @brief The eigensolver: how many states, how hard to filter, and how
     * the orbitals are kept orthonormal.
     */
    struct EigenSolverParameters
    {
      size_type numWantedEigenvalues;
      double    eigenSolveResidualTolerance;
      size_type maxChebyshevFilterPass;

      // 0 means the degree is computed from the spectrum rather than given
      size_type chebyshevPolynomialDegree;

      double smearingTemperature;
      double fermiEnergyTolerance;
      double fracOccupancyTolerance;

      // isGHEP carries the overlap matrix instead of orthogonalizing, so
      // orthoType is unused then and the reader rejects it.
      bool                                 isGHEP;
      linearAlgebra::OrthogonalizationType orthoType;
    };

    /**
     * @brief The exchange-correlation functional, named as LIBXC names it.
     */
    struct XCParameters
    {
      std::string functional;
    };

    /**
     * @brief Fill @p paramsOut from the "SCF" group of @p json. Throws
     * naming the key when a required entry is absent.
     */
    void
    readSCFParameters(const utils::JsonReader &json, SCFParameters &paramsOut);

    /**
     * @brief Fill @p paramsOut from the "EigenSolver" group of @p json.
     * Throws naming the key for a missing required entry, an unknown
     * orthoType, or an orthoType set while isGHEP leaves it unused.
     */
    void
    readEigenSolverParameters(const utils::JsonReader &json,
                              EigenSolverParameters &  paramsOut);

    /**
     * @brief Fill @p paramsOut from the "XC" group of @p json.
     */
    void
    readXCParameters(const utils::JsonReader &json, XCParameters &paramsOut);

  } // end of namespace ksdft
} // end of namespace dftefe

#endif // dftefeKSDFTParameters_h
