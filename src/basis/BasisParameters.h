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


#ifndef dftefeBasisParameters_h
#define dftefeBasisParameters_h

#include <utils/TypeConfig.h>
#include <utils/JsonReader.h>
#include <quadrature/QuadratureRuleParameters.h>
#include <map>
#include <string>
#include <vector>

namespace dftefe
{
  namespace basis
  {
    /**
     * @brief Which finite element basis a run uses. Not BasisRep, which is
     * the enrichment representation of an EFE basis rather than a choice
     * between the classical and enriched bases.
     */
    enum class BasisType
    {
      CFE,
      ORTHO_EFE
    };

    /**
     * @brief The triangulation and the finite element orders on it.
     */
    struct MeshParameters
    {
      size_type feOrderElectrostatics;
      size_type feOrderEigenSolve;

      double radiusAtAtom;
      double meshSizeAtAtom;
      double radiusAroundAtom;
      double meshSizeAroundAtom;
    };

    /**
     * @brief Which basis to build.
     */
    struct BasisParameters
    {
      BasisType basisType;
    };

    /**
     * @brief The k-point set. Absent from the file means Gamma only, which
     * is the whole content for a non-periodic run.
     */
    struct KPointParameters
    {
      std::vector<size_type> samplingPoints;
      std::vector<bool>      samplingShift;

      bool useGroupSymmetry;
      bool useTimeReversalSymmetry;

      std::string kPointRuleFile;
    };

    /**
     * @brief The basis data storages every run builds. The optional ones
     * -- the projectors and the two numerical nuclear solve entries -- are
     * added by readQuadratureParameters when the run needs them.
     */
    const std::vector<std::string> &
    basisDataStorageNames();

    /**
     * @brief The rule to use for @p storageName when the file gives none,
     * taken from what the analysis drivers run with. An all-electron
     * enriched run is adaptive; everything else is a fixed order.
     */
    void
    defaultQuadratureRule(const BasisType       basisType,
                          const bool            isPseudopotential,
                          const bool            isDeltaRhoPoissonSolve,
                          const bool            isNumericalNuclearSolve,
                          const bool            isTCIPoissonEnabled,
                          const std::string &   storageName,
                          const MeshParameters &meshParams,
                          quadrature::QuadratureRuleParameters &paramsOut);

    /**
     * @brief Fill @p paramsOut from the "Mesh" group of @p json. Throws
     * naming the key when a required entry is absent.
     */
    void
    readMeshParameters(const utils::JsonReader &json,
                       MeshParameters &         paramsOut);

    /**
     * @brief Fill @p paramsOut from the "Basis" group of @p json. Throws
     * naming the key when basisType is absent or unknown.
     */
    void
    readBasisParameters(const utils::JsonReader &json,
                        BasisParameters &        paramsOut);

    /**
     * @brief Fill @p quadParamsOut from the "Quadrature" group, one entry
     * per basis data storage the run builds.
     */
    void
    readQuadratureParameters(
      const utils::JsonReader &json,
      const BasisType          basisType,
      const MeshParameters &   meshParams,
      const bool               isPseudopotential,
      const bool               isDeltaRhoPoissonSolve,
      const bool               isNumericalNuclearSolve,
      const bool               isTCIPoissonEnabled,
      std::map<std::string, quadrature::QuadratureRuleParameters>
        &quadParamsOut);

    /**
     * @brief Fill @p paramsOut from the "KPointInfo" group of @p json.
     * Every entry is optional. Throws when a sampling array is not of
     * length @p dim.
     */
    void
    readKPointParameters(const utils::JsonReader &json,
                         const size_type          dim,
                         KPointParameters &       paramsOut);

  } // end of namespace basis
} // end of namespace dftefe

#endif // dftefeBasisParameters_h
