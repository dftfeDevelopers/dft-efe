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

#ifndef dftefeJsonReader_h
#define dftefeJsonReader_h

#include <utils/TypeConfig.h>
#include <map>
#include <set>
#include <string>
#include <vector>

namespace dftefe
{
  namespace utils
  {
    /**
     * @brief Reads a JSON file into dftefe containers in one forward pass,
     * then serves it by slash-separated path. Each getter throws when the
     * entry is absent, or returns a second argument given as the default.
     */
    class JsonReader
    {
    public:
      /**
       * @brief Parse @p filename. Throws if it cannot be read or is not
       * well-formed JSON.
       */
      JsonReader(const std::string &filename);

      /**
       * @brief True when @p path names a scalar or an array that is present.
       */
      bool
      hasKey(const std::string &path) const;

      double
      getDouble(const std::string &path) const;

      double
      getDouble(const std::string &path, const double defaultValue) const;

      size_type
      getInt(const std::string &path) const;

      size_type
      getInt(const std::string &path, const size_type defaultValue) const;

      bool
      getBool(const std::string &path) const;

      bool
      getBool(const std::string &path, const bool defaultValue) const;

      std::string
      getString(const std::string &path) const;

      std::string
      getString(const std::string &path, const std::string &defaultValue) const;

      /**
       * @brief Whatever scalar is at @p path, rendered as a string, for
       * metadata whose type is not known to the caller. Integers render
       * exactly; doubles render as @p std::to_string does.
       */
      std::string
      getScalarAsString(const std::string &path) const;

      /**
       * @brief A rectangular array of any nesting depth, flattened row
       * major. Booleans count as 0 or 1. Throws when absent or when it
       * holds no numbers.
       */
      const std::vector<double> &
      getDoubleArray(const std::string &path) const;

      /**
       * @brief The extent of each nesting level of the array at @p path.
       */
      const std::vector<size_type> &
      getArrayShape(const std::string &path) const;

      const std::vector<std::string> &
      getStringArray(const std::string &path) const;

      /**
       * @brief The immediate child keys of the object at @p path, or of the
       * document when @p path is empty.
       */
      std::vector<std::string>
      getKeys(const std::string &path) const;

      /**
       * @brief Throws naming every entry no getter asked for, which catches
       * a mistyped key. A last path component beginning with an underscore
       * is exempt, so "_note" serves as a comment.
       */
      void
      throwOnUnusedKeys() const;

    private:
      std::string d_fileName;

      // d_rendered is every scalar as text, as std::to_string gave it. The
      // typed maps hold only scalars of that type, so a wrong ask is an
      // error, and d_numbers keeps precision that rendering would lose.
      std::map<std::string, std::string> d_rendered;
      std::map<std::string, double>      d_numbers;
      std::map<std::string, bool>        d_booleans;
      std::map<std::string, std::string> d_strings;

      std::map<std::string, std::vector<double>>      d_doubleArrays;
      std::map<std::string, std::vector<size_type>>   d_arrayShapes;
      std::map<std::string, std::vector<std::string>> d_stringArrays;

      mutable std::set<std::string> d_consumed;
    };

  } // end of namespace utils
} // end of namespace dftefe

#endif // dftefeJsonReader_h
