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
#include <utils/Exceptions.h>
#include "AtomTCIASpline.h"
#include <utils/JsonReader.h>
#include <fstream>
#include <unordered_set>
namespace dftefe
{
  namespace atoms
  {
    namespace
    {
      double
      linf_error(const std::vector<double> &a, const std::vector<double> &b)
      {
        if (a.size() != b.size())
          {
            throw std::runtime_error("Vectors must have the same size!");
          }

        double max_err = 0.0;
        for (size_t i = 0; i < a.size(); i++)
          {
            max_err = std::max(max_err, std::fabs(a[i] - b[i]));
          }
        return max_err;
      }
    } // namespace
    void
    AtomTCIASpline::touch(const std::string &key)
    {
      auto it = d_keyToIter.find(key);
      if (it != d_keyToIter.end())
        {
          d_lruList.erase(it->second);
        }
      d_lruList.push_front(key);
      d_keyToIter[key] = d_lruList.begin();
    }

    void
    AtomTCIASpline::evictIfNeeded()
    {
      if (d_cache.size() > d_maxSize)
        {
          std::string victim = d_lruList.back();
          d_lruList.pop_back();
          d_keyToIter.erase(victim);
          d_cache.erase(victim);
        }
    }

    bool
    AtomTCIASpline::loadAtomCombination(
      const std::string &               atomCombination,
      std::vector<std::vector<double>> &values)
    {
      const std::string jsonfile = d_tciaparams.folderName + "/" +
                                   d_tciaparams.outFilePrefix + "." +
                                   atomCombination + ".json";

      // checked before opening so the message can name the parameters that
      // build the path, which is the usual cause of a miss here
      utils::throwException(
        std::ifstream(jsonfile).good(),
        "Failed to load JSON file: '" + jsonfile +
          "'. It is built from folderName='" + d_tciaparams.folderName +
          "' and outFilePrefix='" + d_tciaparams.outFilePrefix +
          "', i.e. parameters tciaFolder and tciaOutFilePrefix.");

      const utils::JsonReader json(jsonfile);

      values.clear();
      values.resize(d_tciTypes.size());
      for (size_type i = 0; i < d_tciTypes.size(); i++)
        {
          const std::string path = d_fieldName + "/" + d_tciTypes[i];
          if (!json.hasKey(path))
            return false;

          values[i] = json.getDoubleArray(path);
          if (values[i].empty())
            return false;
        }
      return true;
    }

    AtomTCIASpline::AtomTCIASpline(const std::string &            fieldName,
                                   const TCIADataParams &         params,
                                   const std::vector<std::string> atomSymbols,
                                   const std::vector<std::string> tciTypes,
                                   const size_type                maxPairs)
      : d_dgrid(0)
      , d_maxSize(maxPairs)
      , d_tciaparams(params)
      , d_fieldName(fieldName)
      , d_tciTypes(tciTypes)
    {
      // Create an unordered_set from the vector, which automatically handles
      // uniqueness
      std::unordered_set<std::string> uniqueSymbolsSet(atomSymbols.begin(),
                                                       atomSymbols.end());

      // Create a new vector from the set
      std::vector<std::string> uniqueAtomsymbols(uniqueSymbolsSet.begin(),
                                                 uniqueSymbolsSet.end());

      for (int i = 0; i < d_tciTypes.size(); i++)
        {
          if (d_tciTypes[i] == "S")
            d_tciTypeToIndex["S"] = i;
          else if (d_tciTypes[i] == "Sprime")
            d_tciTypeToIndex["Sprime"] = i;
          else
            utils::throwException(false,
                                  "tciTypes can be just be S or Sprime.");
        }
      if (!(fieldName == "rhoAtom-vlocCorrection" ||
            fieldName == "rhoAtom-phiAtom" || fieldName == "bSmear-phiAtom" ||
            fieldName == "sumBZZCorrBSmear-diffVZZCorrVSmear"))
        {
          utils::throwException(false,
                                "FieldName '" + fieldName +
                                  "' not found in JSON");
        }
      // Load rgrid once (top-level "d")
      std::vector<std::string> atomComb(0);
      for (int i = 0; i < uniqueAtomsymbols.size(); i++)
        {
          for (int j = 0; j < uniqueAtomsymbols.size(); j++)
            {
              if (fieldName == "rhoAtom-vlocCorrection" ||
                  fieldName == "rhoAtom-phiAtom")
                {
                  atomComb.push_back(std::string(uniqueAtomsymbols[i] + "-" +
                                                 uniqueAtomsymbols[j]));
                }
            }
          if (fieldName == "bSmear-phiAtom")
            {
              atomComb.push_back(std::string(uniqueAtomsymbols[i]));
            }
        }
      if (fieldName == "sumBZZCorrBSmear-diffVZZCorrVSmear")
        {
          atomComb.push_back(std::string("DefaultAtom"));
        }

      std::vector<double> dGridTmp(0);

      for (auto &comb : atomComb)
        {
          const std::string jsonfile = d_tciaparams.folderName + "/" +
                                       d_tciaparams.outFilePrefix + "." + comb +
                                       ".json";

          // checked before opening so the message can name the parameters
          // that build the path
          utils::throwException(
            std::ifstream(jsonfile).good(),
            "Failed to load JSON file: '" + jsonfile +
              "' from the input JSON data folder. It is built from "
              "folderName='" +
              d_tciaparams.folderName + "' and outFilePrefix='" +
              d_tciaparams.outFilePrefix +
              "', i.e. parameters tciaFolder and tciaOutFilePrefix.");

          const utils::JsonReader json(jsonfile);

          if (fieldName == "bSmear-phiAtom")
            {
              utils::throwException(json.hasKey("vlocInfo/type"),
                                    "vlocInfo.type not found");
              const std::string type = json.getString("vlocInfo/type");

              if (type == "psp")
                {
                  const std::string paramsPath =
                    "vlocInfo/params/" + comb + "/";

                  utils::throwException(json.hasKey(paramsPath + "z_valence"),
                                        "z_valence not found");
                  utils::throwException(json.hasKey(paramsPath +
                                                    "total_psenergy"),
                                        "total_psenergy not found");
                  utils::throwException(json.hasKey(paramsPath + "pseudo_type"),
                                        "pseudo_type not found");

                  d_vLocParams[comb]["z_valence"] =
                    json.getString(paramsPath + "z_valence");
                  d_vLocParams[comb]["total_psenergy"] =
                    json.getString(paramsPath + "total_psenergy");
                  d_vLocParams[comb]["pseudo_type"] =
                    json.getString(paramsPath + "pseudo_type");
                }
            }

          // Check fieldName exists
          utils::throwException(!json.getKeys(fieldName).empty(),
                                "FieldName '" + fieldName +
                                  "' not found in JSON");

          // Check which exists inside fieldName
          for (auto &i : d_tciTypes)
            {
              utils::throwException(json.hasKey(fieldName + "/" + i),
                                    i + "' not found under field '" +
                                      fieldName + "'");
            }

          d_dgrid.clear();
          d_dgrid = json.getDoubleArray("d");

          dGridTmp = d_dgrid;

          if (linf_error(dGridTmp, d_dgrid) > 1e-12)
            {
              utils::throwException(
                false,
                "d Grid is different for different files in the folder.");
            }

          utils::throwException(json.hasKey("rcSmear"),
                                "rcSmear not found in JSON file.");
          d_rcSmear = json.getDouble("rcSmear");

          // optional; falls back to rcSmear
          d_rcSmearZZCorr = json.getDouble("rcZZCorr", d_rcSmear);
        }
    }

    utils::Spline *
    AtomTCIASpline::getSpline(const std::string &atomCombination,
                              const std::string  tciType)
    {
      // Using std::find to get an iterator
      auto iter = std::find(d_tciTypes.begin(), d_tciTypes.end(), tciType);
      if (iter != d_tciTypes.end())
        int index = std::distance(d_tciTypes.begin(), iter);
      else
        utils::throwException(false,
                              "TCI Type '" + tciType + "' not found in JSON");
      auto it = d_cache.find(atomCombination);
      if (it != d_cache.end())
        {
          touch(atomCombination);
          return it->second[d_tciTypeToIndex[tciType]].get();
        }
      std::vector<std::vector<double>> values(0);
      if (!loadAtomCombination(atomCombination, values))
        {
          utils::throwException(false,
                                "Not found tcia data for the atom " +
                                  atomCombination);
        }

      d_cache[atomCombination].clear();
      for (int i = 0; i < d_tciTypes.size(); i++)
        {
          d_cache[atomCombination].push_back(std::make_unique<utils::Spline>(
            d_dgrid,
            values[i],
            false,
            utils::Spline::spline_type::cspline,
            false,
            utils::Spline::bd_type::second_deriv,
            0.0,
            utils::Spline::bd_type::second_deriv,
            0.0));
        }
      touch(atomCombination);
      evictIfNeeded();

      return d_cache[atomCombination][d_tciTypeToIndex[tciType]].get();
    }

    double
    AtomTCIASpline::maxRadialGrid()
    {
      return d_dgrid.back();
    }

    double
    AtomTCIASpline::smearedChargeRadius()
    {
      return d_rcSmear;
    }

    double
    AtomTCIASpline::smearedChargeRadiusZZCorr()
    {
      return d_rcSmearZZCorr;
    }

    std::string
    AtomTCIASpline::getVLocInfo(std::string atomSymbol, std::string paramName)
    {
      if (d_fieldName == "bSmear-phiAtom")
        {
          auto iter = d_vLocParams.find(atomSymbol);
          if (iter != d_vLocParams.end())
            {
              auto iter1 = iter->second.find(paramName);
              if (iter1 != iter->second.end())
                {
                  return iter1->second;
                }
              else
                {
                  utils::throwException(false,
                                        "paramName '" + paramName +
                                          "' not found in JSON folder files.");
                  return "";
                }
            }
          else
            utils::throwException(false,
                                  "atomSymbol Type '" + atomSymbol +
                                    "' not found in JSON folder.");
          return "";
        }
      else
        {
          utils::throwException(
            false, "getVLocInfo only avalibale for bSmear-phiAtom fieldname.");
          return "";
        }
    }

  } // end of namespace atoms
} // end of namespace dftefe
