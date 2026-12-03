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


#include <quadrature/QuadratureRuleParameters.h>
#include <quadrature/Defaults.h>
#include <utils/Exceptions.h>

namespace dftefe
{
  namespace quadrature
  {
    namespace
    {
      QuadratureFamily
      familyFromString(const std::string &name, const std::string &path)
      {
        if (name == "Gauss")
          return QuadratureFamily::GAUSS;
        if (name == "GaussSubdivided")
          return QuadratureFamily::GAUSS_SUBDIVIDED;
        if (name == "GLL")
          return QuadratureFamily::GLL;
        if (name == "Adaptive")
          return QuadratureFamily::ADAPTIVE;

        utils::throwException(
          false,
          "Unknown quadrature family \"" + name + "\" at \"" + path +
            "\". Expected one of Gauss, GaussSubdivided, GLL, Adaptive. "
            "QuadratureFamily also has GAUSS_VARIABLE and GLL_VARIABLE, but "
            "no rule is built from those here.");
        return QuadratureFamily::GAUSS;
      }

    } // end of anonymous namespace

    // What the family does not use is zeroed rather than defaulted, so
    // two specs compare equal exactly when they were written alike.
    void
    readQuadratureRuleParameters(const utils::JsonReader &       json,
                                 const std::string &             path,
                                 const QuadratureRuleParameters &defaults,
                                 QuadratureRuleParameters &      paramsOut)
    {
      const std::string base = path + "/";

      paramsOut.family =
        json.hasKey(base + "family") ?
          familyFromString(json.getString(base + "family"), base + "family") :
          defaults.family;

      const bool isSubdivided =
        paramsOut.family == QuadratureFamily::GAUSS_SUBDIVIDED;
      const bool isAdaptive = paramsOut.family == QuadratureFamily::ADAPTIVE;

      const std::string adaptiveOnly[] = {"functions",
                                          "base/family",
                                          "base/order1D",
                                          "absTolerance",
                                          "relTolerance",
                                          "integralThreshold"};
      for (const std::string &option : adaptiveOnly)
        utils::throwException(isAdaptive || !json.hasKey(base + option),
                              "\"" + base + option +
                                "\" applies only to the Adaptive family, "
                                "but \"" +
                                base +
                                "family\" is not Adaptive. Remove it, or "
                                "change the family.");

      utils::throwException(isSubdivided || !json.hasKey(base + "copies"),
                            "\"" + base +
                              "copies\" applies only to the GaussSubdivided "
                              "family, but \"" +
                              base +
                              "family\" is not GaussSubdivided. "
                              "Remove it, or change the family.");

      utils::throwException(!isAdaptive || !json.hasKey(base + "order1D"),
                            "\"" + base +
                              "order1D\" does not apply to the Adaptive "
                              "family, whose points come from refining "
                              "\"" +
                              base + "base\". Set it there instead.");

      paramsOut.functionNames.resize(0);

      if (!isAdaptive)
        {
          paramsOut.order1D = json.getInt(base + "order1D", defaults.order1D);
          paramsOut.copies =
            isSubdivided ? json.getInt(base + "copies", defaults.copies) : 1;

          paramsOut.baseFamily        = QuadratureFamily::GAUSS;
          paramsOut.baseOrder1D       = 0;
          paramsOut.absTolerance      = 0.0;
          paramsOut.relTolerance      = 0.0;
          paramsOut.integralThreshold = 0.0;
          return;
        }

      paramsOut.order1D = 0;
      paramsOut.copies  = 1;

      if (json.hasKey(base + "functions"))
        {
          const std::vector<std::string> &functions =
            json.getStringArray(base + "functions");
          paramsOut.functionNames.resize(functions.size());
          for (size_type i = 0; i < functions.size(); i++)
            paramsOut.functionNames[i] = functions[i];
        }
      else
        {
          paramsOut.functionNames.resize(defaults.functionNames.size());
          for (size_type i = 0; i < defaults.functionNames.size(); i++)
            paramsOut.functionNames[i] = defaults.functionNames[i];
        }

      utils::throwException(!paramsOut.functionNames.empty(),
                            "\"" + base +
                              "functions\" is needed by the Adaptive "
                              "family: it is what the grid refines "
                              "against.");

      paramsOut.baseFamily =
        json.hasKey(base + "base/family") ?
          familyFromString(json.getString(base + "base/family"),
                           base + "base/family") :
          defaults.baseFamily;
      paramsOut.baseOrder1D =
        json.getInt(base + "base/order1D", defaults.baseOrder1D);

      utils::throwException(paramsOut.baseFamily != QuadratureFamily::ADAPTIVE,
                            "\"" + base +
                              "base/family\" cannot itself be Adaptive.");

      paramsOut.absTolerance =
        json.getDouble(base + "absTolerance", defaults.absTolerance);
      paramsOut.relTolerance =
        json.getDouble(base + "relTolerance", defaults.relTolerance);
      paramsOut.integralThreshold =
        json.getDouble(base + "integralThreshold", defaults.integralThreshold);
    }
  } // end of namespace quadrature
} // end of namespace dftefe
