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

#include <utils/JsonReader.h>
#include <utils/Exceptions.h>

#include "simdjson.h"

namespace dftefe
{
  namespace utils
  {
    namespace
    {
      std::string
      joinPath(const std::string &prefix, const std::string &key)
      {
        if (prefix.empty())
          return key;
        return prefix + "/" + key;
      }

      // The one place a container is filled without its size known first:
      // a JSON array gives up its length only by being walked.
      void
      flattenArray(simdjson::ondemand::array arr,
                   const size_type           depth,
                   std::vector<double> &     numbers,
                   std::vector<std::string> &strings,
                   std::vector<size_type> &  shape)
      {
        if (shape.size() <= depth)
          shape.resize(depth + 1, 0);

        size_type count = 0;
        for (auto elementResult : arr)
          {
            simdjson::ondemand::value element;
            throwException(!elementResult.get(element),
                           "Unreadable array element while reading a JSON "
                           "file.");
            count++;

            simdjson::ondemand::json_type type;
            throwException(!element.type().get(type),
                           "Untypeable array element while reading a JSON "
                           "file.");

            if (type == simdjson::ondemand::json_type::array)
              {
                simdjson::ondemand::array nested;
                throwException(!element.get_array().get(nested),
                               "Unreadable nested array while reading a JSON "
                               "file.");
                flattenArray(nested, depth + 1, numbers, strings, shape);
              }
            else if (type == simdjson::ondemand::json_type::number)
              {
                double asDouble = 0.0;
                throwException(!element.get_double().get(asDouble),
                               "Unreadable number in an array while reading "
                               "a JSON file.");
                numbers.push_back(asDouble);
              }
            else if (type == simdjson::ondemand::json_type::string)
              {
                std::string_view asString;
                throwException(!element.get_string().get(asString),
                               "Unreadable string in an array while reading "
                               "a JSON file.");
                strings.push_back(std::string(asString));
              }
            else if (type == simdjson::ondemand::json_type::boolean)
              {
                // collected as 0 or 1, so that a flag array such as
                // [false, true, false] reads back through getDoubleArray
                bool asBool = false;
                throwException(!element.get_bool().get(asBool),
                               "Unreadable boolean in an array while reading "
                               "a JSON file.");
                numbers.push_back(asBool ? 1.0 : 0.0);
              }
          }

        // the first array seen at this depth fixes the extent; a rectangular
        // array gives the same count on every branch
        if (shape[depth] == 0)
          shape[depth] = count;
      }

      std::string
      renderNumber(simdjson::ondemand::value value, double &numberOut)
      {
        simdjson::ondemand::number number;
        throwException(!value.get_number().get(number),
                       "Unreadable number while reading a JSON file.");
        if (number.is_int64())
          {
            const int64_t asInt = number.get_int64();
            numberOut           = (double)asInt;
            return std::to_string(asInt);
          }
        if (number.is_uint64())
          {
            const uint64_t asUint = number.get_uint64();
            numberOut             = (double)asUint;
            return std::to_string(asUint);
          }
        numberOut = number.get_double();
        return std::to_string(numberOut);
      }

      // One forward pass: objects recurse, arrays flatten, scalars are
      // stored rendered and, by type, natively.
      void
      walkObject(simdjson::ondemand::object                       object,
                 const std::string &                              prefix,
                 const std::string &                              fileName,
                 std::map<std::string, std::string> &             rendered,
                 std::map<std::string, double> &                  numbers,
                 std::map<std::string, bool> &                    booleans,
                 std::map<std::string, std::string> &             strings,
                 std::map<std::string, std::vector<double>> &     doubleArrays,
                 std::map<std::string, std::vector<size_type>> &  arrayShapes,
                 std::map<std::string, std::vector<std::string>> &stringArrays)
      {
        // the loop variable is a simdjson_result<field>, whose value() is the
        // field's JSON value rather than an unwrap, so it is used directly
        for (auto field : object)
          {
            std::string_view keyView;
            throwException(!field.unescaped_key().get(keyView),
                           "Unreadable key in the JSON file " + fileName + ".");
            const std::string path = joinPath(prefix, std::string(keyView));

            simdjson::ondemand::value value;
            throwException(!field.value().get(value),
                           "Unreadable value at \"" + path +
                             "\" in the JSON file " + fileName + ".");

            switch (value.type().value())
              {
                case simdjson::ondemand::json_type::object:
                  {
                    simdjson::ondemand::object nested;
                    throwException(!value.get_object().get(nested),
                                   "Unreadable object at \"" + path +
                                     "\" in the JSON file " + fileName + ".");
                    walkObject(nested,
                               path,
                               fileName,
                               rendered,
                               numbers,
                               booleans,
                               strings,
                               doubleArrays,
                               arrayShapes,
                               stringArrays);
                    break;
                  }

                case simdjson::ondemand::json_type::array:
                  {
                    simdjson::ondemand::array nested;
                    throwException(!value.get_array().get(nested),
                                   "Unreadable array at \"" + path +
                                     "\" in the JSON file " + fileName + ".");
                    std::vector<double>      arrayNumbers(0);
                    std::vector<std::string> arrayStrings(0);
                    std::vector<size_type>   shape(0);
                    flattenArray(nested, 0, arrayNumbers, arrayStrings, shape);
                    if (!arrayStrings.empty())
                      stringArrays[path] = std::move(arrayStrings);
                    else
                      {
                        doubleArrays[path] = std::move(arrayNumbers);
                        arrayShapes[path]  = std::move(shape);
                      }
                    break;
                  }

                case simdjson::ondemand::json_type::number:
                  {
                    double number  = 0.0;
                    rendered[path] = renderNumber(value, number);
                    numbers[path]  = number;
                    break;
                  }

                case simdjson::ondemand::json_type::string:
                  {
                    std::string_view stringView;
                    throwException(!value.get_string().get(stringView),
                                   "Unreadable string at \"" + path +
                                     "\" in the JSON file " + fileName + ".");
                    strings[path]  = std::string(stringView);
                    rendered[path] = strings[path];
                    break;
                  }

                case simdjson::ondemand::json_type::boolean:
                  {
                    bool asBool = false;
                    throwException(!value.get_bool().get(asBool),
                                   "Unreadable boolean at \"" + path +
                                     "\" in the JSON file " + fileName + ".");
                    booleans[path] = asBool;
                    rendered[path] = asBool ? "true" : "false";
                    break;
                  }

                default:
                  rendered[path] = "";
                  break;
              }
          }
      }
    } // end of anonymous namespace

    JsonReader::JsonReader(const std::string &filename)
      : d_fileName(filename)
      , d_rendered()
      , d_numbers()
      , d_booleans()
      , d_strings()
      , d_doubleArrays()
      , d_arrayShapes()
      , d_stringArrays()
      , d_consumed()
    {
      auto loadResult = simdjson::padded_string::load(d_fileName);
      throwException(
        !loadResult.error(),
        "Unable to read the JSON file " + d_fileName + ": " +
          std::string(simdjson::error_message(loadResult.error())) + ".");
      simdjson::padded_string json = std::move(loadResult).value();

      simdjson::ondemand::parser   parser;
      simdjson::ondemand::document document;
      const auto iterateError = parser.iterate(json).get(document);
      throwException(!iterateError,
                     "Unable to parse the JSON file " + d_fileName + ": " +
                       std::string(simdjson::error_message(iterateError)) +
                       ".");

      // a truncated file fails here too, so the two are told apart: only
      // INCORRECT_TYPE means the top level really is not an object
      simdjson::ondemand::object root;
      const auto                 rootError = document.get_object().get(root);
      throwException(!rootError,
                     rootError == simdjson::INCORRECT_TYPE ?
                       "The JSON file " + d_fileName +
                         " does not hold an object at the top level." :
                       "The JSON file " + d_fileName + " is not well formed: " +
                         std::string(simdjson::error_message(rootError)) + ".");

      // iterate() validates almost nothing, because on-demand parsing is
      // lazy; the document is actually checked by the walk below, so a
      // malformed file is reported from here naming the file
      try
        {
          walkObject(root,
                     "",
                     d_fileName,
                     d_rendered,
                     d_numbers,
                     d_booleans,
                     d_strings,
                     d_doubleArrays,
                     d_arrayShapes,
                     d_stringArrays);
        }
      catch (const simdjson::simdjson_error &error)
        {
          throwException(false,
                         "The JSON file " + d_fileName +
                           " is not well formed: " + std::string(error.what()) +
                           ".");
        }
    }

    bool
    JsonReader::hasKey(const std::string &path) const
    {
      return d_rendered.count(path) > 0 || d_doubleArrays.count(path) > 0 ||
             d_stringArrays.count(path) > 0;
    }

    double
    JsonReader::getDouble(const std::string &path) const
    {
      const auto iter = d_numbers.find(path);
      throwException(iter != d_numbers.end(),
                     "No numeric entry \"" + path + "\" in the JSON file " +
                       d_fileName + ".");
      d_consumed.insert(path);
      return iter->second;
    }

    double
    JsonReader::getDouble(const std::string &path,
                          const double       defaultValue) const
    {
      d_consumed.insert(path);
      if (d_numbers.count(path) == 0)
        return defaultValue;
      return getDouble(path);
    }

    size_type
    JsonReader::getInt(const std::string &path) const
    {
      return (size_type)getDouble(path);
    }

    size_type
    JsonReader::getInt(const std::string &path,
                       const size_type    defaultValue) const
    {
      d_consumed.insert(path);
      if (d_numbers.count(path) == 0)
        return defaultValue;
      return getInt(path);
    }

    bool
    JsonReader::getBool(const std::string &path) const
    {
      const auto iter = d_booleans.find(path);
      throwException(iter != d_booleans.end(),
                     "No boolean entry \"" + path + "\" in the JSON file " +
                       d_fileName + ".");
      d_consumed.insert(path);
      return iter->second;
    }

    bool
    JsonReader::getBool(const std::string &path, const bool defaultValue) const
    {
      d_consumed.insert(path);
      if (d_booleans.count(path) == 0)
        return defaultValue;
      return getBool(path);
    }

    std::string
    JsonReader::getString(const std::string &path) const
    {
      const auto iter = d_strings.find(path);
      throwException(iter != d_strings.end(),
                     "No string entry \"" + path + "\" in the JSON file " +
                       d_fileName + ".");
      d_consumed.insert(path);
      return iter->second;
    }

    std::string
    JsonReader::getString(const std::string &path,
                          const std::string &defaultValue) const
    {
      d_consumed.insert(path);
      if (d_strings.count(path) == 0)
        return defaultValue;
      return getString(path);
    }

    std::string
    JsonReader::getScalarAsString(const std::string &path) const
    {
      const auto iter = d_rendered.find(path);
      throwException(iter != d_rendered.end(),
                     "No entry \"" + path + "\" in the JSON file " +
                       d_fileName + ".");
      d_consumed.insert(path);
      return iter->second;
    }

    const std::vector<double> &
    JsonReader::getDoubleArray(const std::string &path) const
    {
      const auto iter = d_doubleArrays.find(path);
      throwException(iter != d_doubleArrays.end(),
                     "No numeric array \"" + path + "\" in the JSON file " +
                       d_fileName + ".");
      d_consumed.insert(path);
      return iter->second;
    }

    const std::vector<size_type> &
    JsonReader::getArrayShape(const std::string &path) const
    {
      const auto iter = d_arrayShapes.find(path);
      throwException(iter != d_arrayShapes.end(),
                     "No numeric array \"" + path + "\" in the JSON file " +
                       d_fileName + ".");
      d_consumed.insert(path);
      return iter->second;
    }

    const std::vector<std::string> &
    JsonReader::getStringArray(const std::string &path) const
    {
      const auto iter = d_stringArrays.find(path);
      throwException(iter != d_stringArrays.end(),
                     "No string array \"" + path + "\" in the JSON file " +
                       d_fileName + ".");
      d_consumed.insert(path);
      return iter->second;
    }

    std::vector<std::string>
    JsonReader::getKeys(const std::string &path) const
    {
      const std::string prefix = path.empty() ? "" : path + "/";

      std::set<std::string> present;
      for (const auto &entry : d_rendered)
        present.insert(entry.first);
      for (const auto &entry : d_doubleArrays)
        present.insert(entry.first);
      for (const auto &entry : d_stringArrays)
        present.insert(entry.first);

      std::set<std::string> immediate;
      for (const auto &full : present)
        {
          if (full.size() <= prefix.size() ||
              full.compare(0, prefix.size(), prefix) != 0)
            continue;
          const std::string tail  = full.substr(prefix.size());
          const auto        slash = tail.find('/');
          immediate.insert(slash == std::string::npos ? tail :
                                                        tail.substr(0, slash));
        }

      std::vector<std::string> keys(immediate.size());
      size_type                index = 0;
      for (const auto &key : immediate)
        {
          keys[index] = key;
          index++;
        }
      return keys;
    }

    void
    JsonReader::throwOnUnusedKeys() const
    {
      std::set<std::string> present;
      for (const auto &entry : d_rendered)
        present.insert(entry.first);
      for (const auto &entry : d_doubleArrays)
        present.insert(entry.first);
      for (const auto &entry : d_stringArrays)
        present.insert(entry.first);

      std::string unused;
      size_type   numUnused = 0;
      for (const auto &path : present)
        {
          if (d_consumed.count(path) > 0)
            continue;

          // an underscore on the last component marks a comment
          const auto        slash = path.rfind('/');
          const std::string tail =
            slash == std::string::npos ? path : path.substr(slash + 1);
          if (!tail.empty() && tail[0] == '_')
            continue;

          if (numUnused > 0)
            unused += ", ";
          unused += "\"" + path + "\"";
          numUnused++;
        }

      throwException(numUnused == 0,
                     "Unrecognised " +
                       std::string(numUnused == 1 ? "entry" : "entries") +
                       " in the JSON file " + d_fileName + ": " + unused +
                       ". Check for a misspelt name.");
    }

  } // end of namespace utils
} // end of namespace dftefe
