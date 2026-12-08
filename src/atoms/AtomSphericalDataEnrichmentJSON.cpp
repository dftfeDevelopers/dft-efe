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
 * @author Bikash Kanungo
 */

#include <atoms/AtomSphericalDataEnrichmentJSON.h>
#include <atoms/Defaults.h>
#include <utils/SmearChargePotentialFunction.h>
#include <utils/Exceptions.h>
#include <utils/StringOperations.h>
#include <utils/MathConstants.h>
#include <sstream>
#include <algorithm>
#include <set>
namespace dftefe
{
  namespace atoms
  {
    namespace
    {
      int
      findLastExtremumIndex(const std::vector<double> &f)
      {
        if (f.size() < 3)
          utils::throwException(false, "Vector f must have at least length 3.");

        const double eps =
          10 * std::numeric_limits<double>::epsilon(); // robust tolerance
        int lastIndex = -1;

        for (size_t i = 1; i + 1 < f.size(); ++i)
          {
            double slope1 = f[i] - f[i - 1];
            double slope2 = f[i + 1] - f[i];

            // Normalize tolerance relative to local magnitudes
            double scale = std::max(
              {std::fabs(f[i - 1]), std::fabs(f[i]), std::fabs(f[i + 1]), 1.0});
            double tol = eps * scale;

            // Skip near-zero slopes — treat them as flat
            if (std::fabs(slope1) < tol || std::fabs(slope2) < tol)
              continue;

            // Detect robust sign change (avoid false flips near zero)
            if (slope1 * slope2 < -tol * tol)
              lastIndex = static_cast<int>(i);
          }

        if (lastIndex == -1)
          lastIndex = static_cast<int>(f.size() - 1);

        return lastIndex;
      }

      void
      derivativef(const std::vector<double> &x,
                  const std::vector<double> &f,
                  std::vector<double> &      res)
      {
        res.clear();
        for (size_type j = 0; j < f.size() - 1; j++)
          {
            res.push_back((f[j + 1] - f[j]) / (x[j + 1] - x[j]));
          }
        res.push_back(res[f.size() - 2]);
      }

      void
      integralxSqfSq(const std::vector<double> &x,
                     const std::vector<double> &f,
                     std::vector<double> &      res)
      {
        double sum = 0;
        res.clear();
        res.push_back(0);
        for (size_type j = 0; j < f.size() - 1; j++)
          {
            sum += 0.5 *
                   (f[j + 1] * f[j + 1] * x[j + 1] * x[j + 1] +
                    f[j] * f[j] * x[j] * x[j]) *
                   (x[j + 1] - x[j]);
            res.push_back(sum);
          }
      }

      // Cumulative radial quadrature of x^2 f(x) on the grid's own weights;
      // the grid is strongly non uniform, so a trapezoid rule is not enough.
      void
      integralxSqf(const std::vector<double> &x,
                   const std::vector<double> &w,
                   const std::vector<double> &f,
                   std::vector<double> &      res)
      {
        res.clear();
        res.resize(f.size(), 0.0);
        res[0] = w[0] * x[0] * x[0] * f[0];
        for (size_type j = 1; j < f.size(); j++)
          {
            res[j] = res[j - 1] + w[j] * x[j] * x[j] * f[j];
          }
      }

      void
      createSplineFromSphericalData(
        std::vector<std::shared_ptr<SphericalData>> &sphericalDataVec,
        const std::vector<double> &                  radialPoints,
        std::vector<std::vector<double>> &           radialValuesVec,
        std::vector<std::vector<int>> &              qNumVec,
        std::vector<std::pair<double, double>> &     cutOffInfoVec,
        const SphericalHarmonicFunctions &           sphericalHarmonicFunc)
      {
        for (int i = 0; i < radialValuesVec.size(); i++)
          {
            double cutoff     = cutOffInfoVec[i].first;
            double smoothness = cutOffInfoVec[i].second;

            sphericalDataVec.push_back(
              std::make_shared<SphericalDataNumerical>(qNumVec[i],
                                                       radialPoints,
                                                       radialValuesVec[i],
                                                       cutoff,
                                                       smoothness,
                                                       sphericalHarmonicFunc));
          }
      }

      void
      storeQNumbersToDataIdMap(
        const std::vector<std::shared_ptr<SphericalData>> &sphericalDataVec,
        std::map<std::vector<int>, size_type> &            qNumbersToDataIdMap)
      {
        size_type N = sphericalDataVec.size();
        for (size_type i = 0; i < N; ++i)
          {
            qNumbersToDataIdMap[sphericalDataVec[i]->getQNumbers()] = i;
          }
      }
    } // namespace

    AtomSphericalDataEnrichmentJSON::AtomSphericalDataEnrichmentJSON(
      const std::string                        fileName,
      const std::vector<std::string> &         fieldNames,
      const std::vector<std::string> &         metadataNames,
      const SphericalHarmonicFunctions &       sphericalHarmonicFunc,
      const std::map<std::string, std::string> additionalParams)
      : d_vTotCutOffSmoothness(0.0, 0.0)
      , d_isVTotCutOffSmoothnessSet(false)
      , d_fileName(fileName)
      , d_fieldNames(fieldNames)
      , d_metadataNames(metadataNames)
    {
      // the whole document is read once here and indexed from memory
      // afterwards, so neither this constructor nor anything it calls parses
      // the file again
      const utils::JsonReader json(d_fileName);

      const double nspin = json.getDouble("nspin");

      utils::throwException(
        nspin == 1,
        "The number of spin channels in the JSON data should be one.");

      if (std::find(d_metadataNames.begin(), d_metadataNames.end(), "Z") ==
          d_metadataNames.end())
        {
          d_metadataNames.push_back("Z");
        }

      //
      // storing meta data
      //
      for (size_type iMeta = 0; iMeta < d_metadataNames.size(); ++iMeta)
        {
          const std::string &metadataName = d_metadataNames[iMeta];

          std::string path;
          if (metadataName == "symbol" || metadataName == "Z")
            path = "vext/" + metadataName;
          else if (metadataName != "NR")
            path = metadataName;
          else
            continue;

          utils::throwException(json.hasKey(path),
                                metadataName +
                                  " metadataName type not found for " +
                                  fileName + ".");

          d_metadata[metadataName] = json.getScalarAsString(path);
        }

      if (std::find(fieldNames.begin(), fieldNames.end(), "vtotal") !=
          fieldNames.end())
        {
          d_atomCharge = std::stod(d_metadata["Z"]);
          auto iter    = additionalParams.find("rcsmear");
          if (iter != additionalParams.end())
            {
              d_smearedCharge = std::stod(iter->second);
            }
          else
            {
              utils::throwException(
                false,
                "rcsmear not found in additionalParams. Required for vtotal field");
            }
          // optional "cutoff,smoothness"; the scanned default pairs a hard
          // 1e6 smoothness with a radius that can push the enrichment reach
          // past the periodic image envelope
          iter = additionalParams.find("vTotCutOffSmoothness");
          if (iter != additionalParams.end())
            {
              const std::string &value = iter->second;
              const auto         comma = value.find(',');
              utils::throwException(
                comma != std::string::npos,
                "vTotCutOffSmoothness in additionalParams must be given as "
                "\"cutoff,smoothness\".");
              d_vTotCutOffSmoothness = {std::stod(value.substr(0, comma)),
                                        std::stod(value.substr(comma + 1))};
              utils::throwException(
                d_vTotCutOffSmoothness.first > 0.0 &&
                  d_vTotCutOffSmoothness.second > 0.0,
                "vTotCutOffSmoothness in additionalParams must be positive.");
              d_isVTotCutOffSmoothnessSet = true;
            }
        }

      d_occupancies.clear();
      d_eigenValues.clear();

      if (std::find(fieldNames.begin(), fieldNames.end(), "orbital") !=
          fieldNames.end())
        {
          auto iter = additionalParams.find("PSP/AE");
          if (iter != additionalParams.end())
            {
              d_PSPorAE = iter->second;
            }
          else
            {
              utils::throwException(
                false,
                "PSP/AE not found in additionalParams. Required for orbital field");
            }
          // eigVals and occupancies are [nspin][nL][nN]; only the first spin
          // channel is taken, as before, so element [0][l][n] of the flat
          // array lies at l * shape[2] + n
          utils::throwException(json.hasKey("eigVals"),
                                "eigVals type not found.");
          const std::vector<double> &eigValsFlat =
            json.getDoubleArray("eigVals");
          const std::vector<size_type> &eigValsShape =
            json.getArrayShape("eigVals");
          utils::throwException(eigValsShape.size() == 3,
                                "eigVals in the JSON file must be nested "
                                "three deep as [nspin][nL][nN].");

          d_eigenValues.resize(eigValsShape[1]);
          for (size_type l = 0; l < eigValsShape[1]; l++)
            {
              d_eigenValues[l].resize(eigValsShape[2]);
              for (size_type n = 0; n < eigValsShape[2]; n++)
                d_eigenValues[l][n] = eigValsFlat[l * eigValsShape[2] + n];
            }

          utils::throwException(!d_eigenValues.empty(),
                                "Not found eigVals in JSON file.");

          utils::throwException(json.hasKey("occupancies"),
                                "occupancies type not found.");
          const std::vector<double> &occupanciesFlat =
            json.getDoubleArray("occupancies");
          const std::vector<size_type> &occupanciesShape =
            json.getArrayShape("occupancies");
          utils::throwException(occupanciesShape.size() == 3,
                                "occupancies in the JSON file must be nested "
                                "three deep as [nspin][nL][nN].");

          d_occupancies.resize(occupanciesShape[1]);
          for (size_type l = 0; l < occupanciesShape[1]; l++)
            {
              d_occupancies[l].resize(occupanciesShape[2]);
              for (size_type n = 0; n < occupanciesShape[2]; n++)
                d_occupancies[l][n] =
                  occupanciesFlat[l * occupanciesShape[2] + n];
            }
          utils::throwException(!d_occupancies.empty(),
                                "Not found occupancies in JSON file.");
        }

      // ---------------------This class constructor is only designed for
      // SphericalDataNumerical for now , hence radial grid
      // hard-coded------------------------

      utils::throwException(json.hasKey("rQPts"),
                            "Not found rQpts grid in JSON file.");
      const std::vector<double> &radialPoints = json.getDoubleArray("rQPts");
      if (radialPoints.empty())
        {
          utils::throwException(false, "Not found rQpts grid in JSON file.");
        }

      utils::throwException(
        json.hasKey("rWts"),
        "Not found rWts radial quadrature weights in JSON file.");
      const std::vector<double> &radialWeights = json.getDoubleArray("rWts");
      if (radialWeights.size() != radialPoints.size())
        {
          utils::throwException(
            false, "Not found rWts radial quadrature weights in JSON file.");
        }

      d_metadata["NR"] = std::to_string(radialPoints.size());

      //
      // store field spherical data
      //
      for (size_type iField = 0; iField < fieldNames.size(); ++iField)
        {
          const std::string fieldName = fieldNames[iField];
          std::vector<std::shared_ptr<SphericalData>> sphericalDataVec(0);
          std::map<std::vector<int>, size_type>       qNumbersToIdMap;

          std::vector<std::pair<int, int>> nlPairs(0);
          size_type                        numUnoccupiedOrbitalsTaken = 0;
          if (fieldName == "orbital")
            {
              double d_homoEigenVal = -1e6;
              for (int l = 0; l < d_occupancies.size(); l++)
                {
                  for (int n = 0; n < d_occupancies[l].size(); n++)
                    {
                      if (d_occupancies[l][n] >
                          AtomSphDataEnrichmentJSONDefaults::OCCUPANCY_TOL)
                        {
                          nlPairs.push_back({n, l});
                          if (d_homoEigenVal < d_eigenValues[l][n])
                            {
                              d_homoEigenVal = d_eigenValues[l][n];
                            }
                        }
                    }
                }
              if (numUnoccupiedOrbitalsTaken > 0)
                {
                  std::vector<double>              unOccEig(0);
                  std::vector<std::pair<int, int>> nlPairUnOcc(0);
                  int                              count = 0;
                  for (int l = 0; l < d_eigenValues.size(); l++)
                    {
                      for (int n = 0; n < d_eigenValues[l].size(); n++)
                        {
                          if (d_eigenValues[l][n] > d_homoEigenVal &&
                              d_eigenValues[l][n] < 0 &&
                              count < numUnoccupiedOrbitalsTaken)
                            {
                              nlPairUnOcc.push_back({n, l});
                              unOccEig.push_back(d_eigenValues[l][n]);
                              count += 1;
                            }
                        }
                    }
                  std::vector<size_type> idx(unOccEig.size());
                  for (size_type i = 0; i < idx.size(); ++i)
                    idx[i] = i;
                  std::sort(idx.begin(),
                            idx.end(),
                            [&](size_type i1, size_type i2) {
                              return unOccEig[i1] < unOccEig[i2];
                            });
                  std::vector<double> values_sorted(unOccEig.size());
                  std::vector<std::pair<int, int>> other_sorted(
                    nlPairUnOcc.size());
                  for (size_type i = 0; i < idx.size(); ++i)
                    {
                      values_sorted[i] = unOccEig[idx[i]];
                      other_sorted[i]  = nlPairUnOcc[idx[i]];
                    }
                  unOccEig    = std::move(values_sorted);
                  nlPairUnOcc = std::move(other_sorted);
                  nlPairs.insert(nlPairs.end(),
                                 nlPairUnOcc.begin(),
                                 nlPairUnOcc.end());
                }
            }
          else
            {
              nlPairs.push_back({0, 0});
            }
          std::vector<std::vector<double>>       radialValuesVec;
          std::vector<std::vector<int>>          qNumVec;
          std::vector<std::pair<double, double>> cutOffInfoVec;
          getSphericalDataFromJSON(
            radialValuesVec, qNumVec, radialPoints, fieldName, json, nlPairs);
          getCutoffs(cutOffInfoVec,
                     radialValuesVec,
                     qNumVec,
                     radialPoints,
                     radialWeights,
                     fieldName,
                     json,
                     nlPairs);
          createSplineFromSphericalData(sphericalDataVec,
                                        radialPoints,
                                        radialValuesVec,
                                        qNumVec,
                                        cutOffInfoVec,
                                        sphericalHarmonicFunc);
          storeQNumbersToDataIdMap(sphericalDataVec, qNumbersToIdMap);
          d_sphericalData[fieldName]   = sphericalDataVec;
          d_qNumbersToIdMap[fieldName] = qNumbersToIdMap;
        }
    }


    void
    AtomSphericalDataEnrichmentJSON::getSphericalDataFromJSON(
      std::vector<std::vector<double>>
        &radialValuesVec, // returns n,l,m pairs where m = -l to l
      std::vector<std::vector<int>> &   qNumVec,
      const std::vector<double> &       radialPoints,
      const std::string &               fieldName,
      const utils::JsonReader &         json,
      std::vector<std::pair<int, int>> &nlPairs)
    {
      radialValuesVec.clear();

      const size_type numRadialPoints = radialPoints.size();

      //
      // The field array is read once here and indexed arithmetically below.
      // Fetching one element at a time from the document instead costs a
      // walk per element, which is quadratic in the radial grid size.
      //
      utils::throwException(fieldName == "orbital" || fieldName == "vhartree" ||
                              fieldName == "vtotal" || fieldName == "density",
                            "Incorrect fieldname given.");

      std::string fieldKey;
      if (fieldName == "orbital")
        fieldKey = "eigVecsQuad";
      else if (fieldName == "vhartree" || fieldName == "vtotal")
        fieldKey = "vhartreeQuad";
      else
        fieldKey = "rhoQuad";

      const std::vector<double> &   fieldValues = json.getDoubleArray(fieldKey);
      const std::vector<size_type> &fieldShape  = json.getArrayShape(fieldKey);

      utils::throwException(fieldShape[0] >= numRadialPoints ||
                              fieldName == "density",
                            "The " + fieldKey +
                              " array in the JSON file is shorter than the "
                              "radial grid.");

      // eigVecsQuad is [NR][nspin][nL][nN], so [i][0][l][n] lies at
      // ((i * nspin) * nL + l) * nN + n; the first spin channel is taken, as
      // before
      size_type numSpin = 1, numL = 1, numN = 1;
      if (fieldName == "orbital")
        {
          utils::throwException(fieldShape.size() == 4,
                                "eigVecsQuad in the JSON file must be nested "
                                "four deep as [NR][nspin][nL][nN].");
          numSpin = fieldShape[1];
          numL    = fieldShape[2];
          numN    = fieldShape[3];
        }

      // one entry per (n, l) pair per m, sized before filling
      size_type numFunctions = 0;
      for (size_type j = 0; j < nlPairs.size(); j++)
        numFunctions += 2 * (size_type)nlPairs[j].second + 1;
      radialValuesVec.resize(numFunctions);
      qNumVec.resize(numFunctions);

      size_type iFunction = 0;
      for (int j = 0; j < nlPairs.size(); j++)
        {
          for (int m = -nlPairs[j].second; m <= nlPairs[j].second; m++)
            {
              std::vector<double> radialValues(numRadialPoints);
              std::vector<int>    qNumbers(0);
              for (size_type i = 0; i < numRadialPoints; i++)
                {
                  if (fieldName == "orbital")
                    radialValues[i] =
                      fieldValues[((i * numSpin) * numL +
                                   (size_type)nlPairs[j].second) *
                                    numN +
                                  (size_type)nlPairs[j].first];
                  else
                    // vhartreeQuad is [NR]; rhoQuad is [nspin][NR] and the
                    // first channel is taken, so both index as [i]
                    radialValues[i] = fieldValues[i];
                }
              if (fieldName == "vtotal")
                {
                  std::vector<double> nuclearChargePot(radialPoints.size());

                  const utils::SmearChargePotentialFunction smfuncPot(
                    {utils::Point({0, 0, 0})},
                    -1.0 * std::abs(d_atomCharge),
                    d_smearedCharge);

                  for (int i = 0; i < radialPoints.size(); i++)
                    {
                      radialValues[i] +=
                        smfuncPot(utils::Point({radialPoints[i], 0, 0}));
                    }
                }
              qNumbers = {nlPairs[j].first, nlPairs[j].second, m};
              radialValuesVec[iFunction] = radialValues;
              qNumVec[iFunction]         = qNumbers;
              iFunction++;
            }
        }
    }

    void
    AtomSphericalDataEnrichmentJSON::getCutoffs(
      std::vector<std::pair<double, double>> &cutOffInfoVec,
      std::vector<std::vector<double>> &      radialValuesVec,
      std::vector<std::vector<int>> &         qNumVec,
      const std::vector<double> &             radialPoints,
      const std::vector<double> &             radialWeights,
      const std::string &                     fieldName,
      const utils::JsonReader &               json,
      std::vector<std::pair<int, int>> &      nlPairs)
    {
      cutOffInfoVec.clear();
      cutOffInfoVec.resize(qNumVec.size());
      if (fieldName == "vhartree")
        {
          for (int i = 0; i < qNumVec.size(); i++)
            {
              cutOffInfoVec[i] = {1e6, 1e6};
            }
        }
      if (fieldName == "density")
        {
          for (int i = 0; i < qNumVec.size(); i++)
            {
              for (int j = radialPoints.size() - 1; j > 0; j--)
                {
                  if (std::abs(radialValuesVec[i][j]) >
                      AtomSphDataEnrichmentJSONDefaults::DENSITY_MAGNITUDE_TOL)
                    {
                      cutOffInfoVec[i].first  = radialPoints[j];
                      cutOffInfoVec[i].second = 1e6;
                      break;
                    }
                }
            }
          // // Cut off once all but 1e-4 of the atom's electrons are inside;
          // // rhoQuad is the 3D radial density, so the count carries 4 pi.
          // const double fourPi = 4.0 * utils::mathConstants::pi;
          // for (int i = 0; i < qNumVec.size(); i++)
          //   {
          //     std::vector<double> numElectrons(0);
          //     integralxSqf(radialPoints,
          //                  radialWeights,
          //                  radialValuesVec[i],
          //                  numElectrons);
          //     const double numElectronsTotal =
          //       fourPi * numElectrons[numElectrons.size() - 1];

          //     cutOffInfoVec[i].first  = radialPoints[radialPoints.size() - 1];
          //     cutOffInfoVec[i].second = 1e6;
          //     for (int j = 0; j < radialPoints.size(); j++)
          //       {
          //         if (std::abs(numElectronsTotal - fourPi * numElectrons[j]) <= 1e-4)
          //           {
          //             cutOffInfoVec[i].first = radialPoints[j];
          //             break;
          //           }
          //       }
          //   }
        }
      if (fieldName == "vtotal")
        {
          for (int i = 0; i < qNumVec.size(); i++)
            {
              if (d_isVTotCutOffSmoothnessSet)
                {
                  cutOffInfoVec[i] = d_vTotCutOffSmoothness;
                  continue;
                }
              for (int j = radialPoints.size() - 1; j > 0; j--)
                {
                  if (std::abs(radialValuesVec[i][j]) >
                      AtomSphDataEnrichmentJSONDefaults::VTOTAL_MAGNITUDE_TOL)
                    {
                      cutOffInfoVec[i].first  = radialPoints[j];
                      cutOffInfoVec[i].second = 1e6;
                      break;
                    }
                }
            }
        }
      if (fieldName == "orbital")
        {
          // both are optional; without them the heuristics below are used
          const bool useHeurestics =
            !json.hasKey("eigVecsCutoff") || !json.hasKey("eigVecsSmoothness");

          if (!useHeurestics)
            {
              // [nspin][nL][nN], first spin channel, so [0][l][n] lies at
              // l * shape[2] + n
              const std::vector<double> &cutoffFlat =
                json.getDoubleArray("eigVecsCutoff");
              const std::vector<size_type> &cutoffShape =
                json.getArrayShape("eigVecsCutoff");
              const std::vector<double> &smoothnessFlat =
                json.getDoubleArray("eigVecsSmoothness");
              const std::vector<size_type> &smoothnessShape =
                json.getArrayShape("eigVecsSmoothness");

              utils::throwException(
                cutoffShape.size() == 3 && smoothnessShape.size() == 3,
                "eigVecsCutoff and eigVecsSmoothness in the JSON file must "
                "be nested three deep as [nspin][nL][nN].");

              // use from file
              for (int i = 0; i < qNumVec.size(); i++)
                {
                  cutOffInfoVec[i].first =
                    cutoffFlat[(size_type)qNumVec[i][1] * cutoffShape[2] +
                               (size_type)qNumVec[i][0]];
                  cutOffInfoVec[i].second =
                    smoothnessFlat[(size_type)qNumVec[i][1] *
                                     smoothnessShape[2] +
                                   (size_type)qNumVec[i][0]];
                }
            }
          else
            {
              for (int i = 0; i < qNumVec.size(); i++)
                {
                  std::vector<double> h(radialPoints.size());
                  for (int j = 0; j < h.size(); j++)
                    {
                      h[j] = radialPoints[j] * radialPoints[j] *
                             radialValuesVec[i][j] * radialValuesVec[i][j];
                    }
                  int lastTurningPtId =
                    std::min(findLastExtremumIndex(radialValuesVec[i]),
                             findLastExtremumIndex(h));
                  std::vector<double> der(0), intgl(0);
                  derivativef(radialPoints, radialValuesVec[i], der);
                  integralxSqfSq(radialPoints, radialValuesVec[i], intgl);
                  int cutoffId  = lastTurningPtId;
                  int cutoffId1 = lastTurningPtId;
                  for (int j = radialPoints.size() - 2; j > lastTurningPtId;
                       j--)
                    {
                      if (std::abs(der[j]) >
                          intgl[j] * AtomSphDataEnrichmentJSONDefaults::
                                       ORBITAL_DERIVATIVE_TOL)
                        {
                          cutoffId = j;
                          break;
                        }
                      if (1 - intgl[j] >
                          AtomSphDataEnrichmentJSONDefaults::
                            ORBITAL_NORM_TAIL_TOL)
                        {
                          cutoffId1 = j;
                          break;
                        }
                    }
                  // if (std::abs(der[findLastExtremumIndex(der)]) > 5e-1 &&
                  //     radialPoints[std::max(cutoffId, cutoffId1)] < 8)
                  //   {
                  //     for (int j = radialPoints.size() - 2; j >
                  //     lastTurningPtId;
                  //          j--)
                  //       {
                  //         if (std::abs(der[j]) > intgl[j] * 1.e-3)
                  //           {
                  //             cutoffId = j;
                  //             break;
                  //           }
                  //       }
                  //   }
                  if (d_PSPorAE == "PSP")
                    {
                      double smoothness =
                        AtomSphDataEnrichmentJSONDefaults::PSP_SMOOTHNESS;
                      if (radialPoints[std::max(cutoffId, cutoffId1)] >
                          AtomSphDataEnrichmentJSONDefaults::
                            MAX_ORBITAL_CUTOFF_RADIUS)
                        {
                          cutOffInfoVec[i].first =
                            AtomSphDataEnrichmentJSONDefaults::
                              MAX_ORBITAL_CUTOFF_RADIUS *
                            (smoothness / (1 + smoothness));
                        }
                      else
                        {
                          cutOffInfoVec[i].first =
                            radialPoints[std::max(cutoffId, cutoffId1)] *
                            (smoothness / (1 + smoothness));
                        }
                      cutOffInfoVec[i].second = smoothness;
                    }
                  else if (d_PSPorAE == "AE")
                    {
                      double smoothness =
                        AtomSphDataEnrichmentJSONDefaults::AE_SMOOTHNESS;
                      if (radialPoints[std::max(cutoffId, cutoffId1)] >
                          AtomSphDataEnrichmentJSONDefaults::
                            MAX_ORBITAL_CUTOFF_RADIUS)
                        {
                          cutOffInfoVec[i].first =
                            AtomSphDataEnrichmentJSONDefaults::
                              MAX_ORBITAL_CUTOFF_RADIUS *
                            (smoothness / (1 + smoothness));
                        }
                      else
                        {
                          cutOffInfoVec[i].first =
                            radialPoints[std::max(cutoffId, cutoffId1)] *
                            (smoothness / (1 + smoothness));
                        }
                      cutOffInfoVec[i].second = smoothness;
                    }
                  else
                    {
                      utils::throwException(
                        false,
                        "Heuristic cutoffs only defined for PSP/AE type calculation.");
                    }
                }
            }
        }
    }

    void
    AtomSphericalDataEnrichmentJSON::addFieldName(const std::string fieldName)
    {
      utils::throwException(
        false,
        "addFieldName() not yet implemented in AtomSphericalDataEnrichmentJSON class.");
    }

    std::string
    AtomSphericalDataEnrichmentJSON::getFileName() const
    {
      return d_fileName;
    }

    std::vector<std::string>
    AtomSphericalDataEnrichmentJSON::getFieldNames() const
    {
      return d_fieldNames;
    }

    std::vector<std::string>
    AtomSphericalDataEnrichmentJSON::getMetadataNames() const
    {
      return d_metadataNames;
    }

    const std::vector<std::shared_ptr<SphericalData>> &
    AtomSphericalDataEnrichmentJSON::getSphericalData(
      const std::string fieldName) const
    {
      auto it = d_sphericalData.find(fieldName);
      DFTEFE_AssertWithMsg(it != d_sphericalData.end(),
                           ("FieldName " + fieldName +
                            " not while parsing the JSON file:" + d_fileName)
                             .c_str());
      return it->second;
    }


    const std::shared_ptr<SphericalData>
    AtomSphericalDataEnrichmentJSON::getSphericalData(
      const std::string       fieldName,
      const std::vector<int> &qNumbers) const
    {
      auto it = d_sphericalData.find(fieldName);
      DFTEFE_AssertWithMsg(it != d_sphericalData.end(),
                           ("Unable to find the field " + fieldName +
                            " while parsing the JSON file " + d_fileName)
                             .c_str());
      auto iter = d_qNumbersToIdMap.find(fieldName);
      DFTEFE_AssertWithMsg(iter != d_qNumbersToIdMap.end(),
                           ("Unable to find the field " + fieldName +
                            " while parsing the JSON file " + d_fileName)
                             .c_str());
      auto iterQNumberToId = (iter->second).find(qNumbers);
      if (iterQNumberToId != (iter->second).end())
        return *((it->second).begin() + iterQNumberToId->second);
      else
        {
          std::string s = "";
          for (size_type i = 0; i < qNumbers.size(); i++)
            s += std::to_string(qNumbers[i]) + " ";

          DFTEFE_AssertWithMsg(false,
                               ("Unable to find the qNumbers " + s + " for " +
                                " the field " + fieldName +
                                " while parsing the JSON file " + d_fileName)
                                 .c_str());
          return *((it->second).begin() + iterQNumberToId->second);
        }
    }

    std::string
    AtomSphericalDataEnrichmentJSON::getMetadata(
      const std::string metadataName) const
    {
      auto it = d_metadata.find(metadataName);
      utils::throwException(it != d_metadata.end(),
                            "Unable to find the metadata " + metadataName +
                              " while parsing the JSON file " + d_fileName);

      return it->second;
    }


    size_type
    AtomSphericalDataEnrichmentJSON::getQNumberID(
      const std::string       fieldName,
      const std::vector<int> &qNumbers) const
    {
      auto it = d_qNumbersToIdMap.find(fieldName);
      utils::throwException<utils::InvalidArgument>(
        it != d_qNumbersToIdMap.end(),
        "Cannot find the atom symbol provided to AtomSphericalDataEnrichmentJSON::getQNumberID");
      auto it1 = (it->second).find(qNumbers);
      utils::throwException<utils::InvalidArgument>(
        it1 != (it->second).end(),
        "Cannot find the qnumbers provided to AtomSphericalDataEnrichmentJSON::getQNumberID");
      return (it1)->second;
    }

    size_type
    AtomSphericalDataEnrichmentJSON::nSphericalData(std::string fieldName) const
    {
      auto it = d_sphericalData.find(fieldName);
      utils::throwException<utils::InvalidArgument>(
        it != d_sphericalData.end(),
        "Cannot find the atom symbol provided to AtomSphericalDataEnrichmentJSON::nSphericalData");
      return (it->second).size();
    }

  } // end of namespace atoms
} // end of namespace dftefe
