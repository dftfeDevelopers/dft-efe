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


#include <atoms/AtomicSystemSetup.h>
#include <utils/Exceptions.h>
#include <utils/MPIWrapper.h>
#include <cmath>
#include <fstream>
#include <sstream>

namespace dftefe
{
  namespace atoms
  {
    namespace
    {
      // symbol -> path, one pair per line, no symbol repeated
      void
      readSymbolToFileMap(const std::string &                 fileName,
                          const std::string &                 parameterName,
                          std::map<std::string, std::string> &mapOut)
      {
        std::fstream fstream;
        fstream.open(fileName, std::fstream::in);
        utils::throwException(fstream.is_open(),
                              "Parameter '" + parameterName +
                                "' names a file that could not be opened: '" +
                                fileName + "'");

        std::string line;
        while (std::getline(fstream, line))
          {
            std::stringstream ss(line);
            std::string       symbol, path;
            ss >> symbol;
            ss >> path;
            if (symbol.empty())
              continue;

            utils::throwException(mapOut.find(symbol) == mapOut.end(),
                                  "The atom symbol '" + symbol +
                                    "' is repeated in '" + fileName + "'.");
            mapOut[symbol] = path;
          }
        fstream.close();
      }
    } // end of anonymous namespace

    AtomicSystemSetup::AtomicSystemSetup(const AtomicSystemParameters &params,
                                         const utils::mpi::MPIComm &   comm)
      : d_atomCoordinates()
      , d_atomSymbols(0)
      , d_atomCharges(0)
      , d_atomMagZFactors(0)
      , d_atomMagMoments(0)
      , d_numElectrons(0)
      , d_anyDirectionPeriodic(false)
      , d_atomSymbolToCharge()
      , d_atomSymbolToBasisFileName()
      , d_atomSymbolToBasisFileNameRhoVtot()
      , d_atomSymbolToPSPFileName()
      , d_enrichmentData(nullptr)
      , d_rhoVtotData(nullptr)
    {
      const size_type dim = params.domainVectors.size();

      for (size_type i = 0; i < params.isPeriodicFlags.size(); i++)
        d_anyDirectionPeriodic =
          d_anyDirectionPeriodic || params.isPeriodicFlags[i];

      // each map comes either from a file naming it or from the parameter
      // file itself, the reader having already rejected being given both
      if (!params.basisDataFile.empty())
        readSymbolToFileMap(params.basisDataFile,
                            "Atoms/basisDataFile",
                            d_atomSymbolToBasisFileName);
      else
        d_atomSymbolToBasisFileName = params.enrichmentData;

      if (!params.basisDataFileRhoVtot.empty())
        readSymbolToFileMap(params.basisDataFileRhoVtot,
                            "Atoms/basisDataFileRhoVtot",
                            d_atomSymbolToBasisFileNameRhoVtot);
      else
        d_atomSymbolToBasisFileNameRhoVtot = params.enrichmentDataRhoVtot;

      if (!params.PSPDataFile.empty())
        readSymbolToFileMap(params.PSPDataFile,
                            "Atoms/PSPDataFile",
                            d_atomSymbolToPSPFileName);
      else
        d_atomSymbolToPSPFileName = params.pseudopotentialData;

      std::fstream fstream;
      fstream.open(params.coordinatesFile, std::fstream::in);
      utils::throwException(
        fstream.is_open(),
        "Parameter 'Atoms/coordinatesFile' names a file that could not be "
        "opened: '" +
          params.coordinatesFile + "'");

      // sized before filling, so one pass counts and the next fills
      size_type   numAtoms = 0;
      std::string line;
      while (std::getline(fstream, line))
        {
          std::stringstream ss(line);
          std::string       symbol;
          ss >> symbol;
          if (!symbol.empty())
            numAtoms++;
        }
      utils::throwException(numAtoms > 0,
                            "No atoms were found in '" +
                              params.coordinatesFile + "'.");

      fstream.clear();
      fstream.seekg(0, std::ios::beg);

      d_atomCoordinates.resize(numAtoms, utils::Point(dim, 0.0));
      d_atomSymbols.resize(numAtoms);
      d_atomCharges.resize(numAtoms);

      d_atomMagMoments.resize(numAtoms, 0.0);
      std::vector<double> &magMoments = d_atomMagMoments;

      size_type iAtom = 0;
      while (std::getline(fstream, line) && iAtom < numAtoms)
        {
          std::stringstream ss(line);
          std::string       symbol;
          ss >> symbol;
          if (symbol.empty())
            continue;

          double valenceNumber = 0.0;
          ss >> valenceNumber;

          std::vector<double> coordinates(dim, 0.0);
          for (size_type i = 0; i < dim; i++)
            ss >> coordinates[i];

          double magMoment = 0.0;
          ss >> magMoment;
          magMoments[iAtom] = magMoment;

          // a file is fractional whenever any direction is periodic, and is
          // converted to cell centred Cartesian, as dftfe does
          if (d_anyDirectionPeriodic)
            {
              utils::Point cartesian(dim, 0.0);
              for (size_type c = 0; c < dim; c++)
                {
                  double value = 0.0;
                  for (size_type j = 0; j < dim; j++)
                    value += coordinates[j] * params.domainVectors[j][c] -
                             0.5 * params.domainVectors[j][c];
                  cartesian[c] = value;
                }
              for (size_type c = 0; c < dim; c++)
                coordinates[c] = cartesian[c];
            }

          for (size_type c = 0; c < dim; c++)
            d_atomCoordinates[iAtom][c] = coordinates[c];

          d_atomSymbols[iAtom] = symbol;
          d_atomCharges[iAtom] = (-1.0) * valenceNumber;

          utils::throwException(
            d_atomSymbolToPSPFileName.empty() ||
              d_atomSymbolToPSPFileName.find(symbol) !=
                d_atomSymbolToPSPFileName.end(),
            "The atom symbol '" + symbol +
              "' in the coordinates file has no entry in the "
              "pseudopotential file map.");
          utils::throwException(
            d_atomSymbolToBasisFileName.empty() ||
              d_atomSymbolToBasisFileName.find(symbol) !=
                d_atomSymbolToBasisFileName.end(),
            "The atom symbol '" + symbol +
              "' in the coordinates file has no entry in the basis file "
              "map.");

          if (d_atomSymbolToCharge.find(symbol) == d_atomSymbolToCharge.end())
            d_atomSymbolToCharge[symbol] = valenceNumber;

          iAtom++;
        }
      fstream.close();
      utils::mpi::MPIBarrier(comm);

      // the last column is a fraction of the valence, as dftfe's is; it is
      // left empty when every moment is zero, which means unpolarized
      bool anyNonZero = false;
      for (size_type i = 0; i < numAtoms; i++)
        anyNonZero = anyNonZero || std::abs(magMoments[i]) > 1e-12;

      if (anyNonZero)
        {
          d_atomMagZFactors.resize(numAtoms);
          for (size_type i = 0; i < numAtoms; i++)
            d_atomMagZFactors[i] = magMoments[i] / (-d_atomCharges[i]);
        }

      for (size_type i = 0; i < numAtoms; i++)
        d_numElectrons += (size_type)(std::abs(d_atomCharges[i]));
    }

    AtomicSystemSetup::AtomicSystemSetup(
      const AtomicSystemSetup &        reference,
      const std::vector<utils::Point> &atomCoordinates)
      : d_atomCoordinates(atomCoordinates)
      , d_atomSymbols(reference.d_atomSymbols)
      , d_atomCharges(reference.d_atomCharges)
      , d_atomMagZFactors(reference.d_atomMagZFactors)
      , d_atomMagMoments(reference.d_atomMagMoments)
      , d_numElectrons(reference.d_numElectrons)
      , d_anyDirectionPeriodic(reference.d_anyDirectionPeriodic)
      , d_atomSymbolToCharge(reference.d_atomSymbolToCharge)
      , d_atomSymbolToBasisFileName(reference.d_atomSymbolToBasisFileName)
      , d_atomSymbolToBasisFileNameRhoVtot(
          reference.d_atomSymbolToBasisFileNameRhoVtot)
      , d_atomSymbolToPSPFileName(reference.d_atomSymbolToPSPFileName)
      , d_enrichmentData(reference.d_enrichmentData)
      , d_rhoVtotData(reference.d_rhoVtotData)
    {
      // only the positions move: species, charges and moments are the same
      // atoms, so a displaced system must have the same count
      utils::throwException(atomCoordinates.size() ==
                              reference.d_atomSymbols.size(),
                            "A displaced AtomicSystemSetup must have the "
                            "same number of atoms as its reference.");
    }

    void
    AtomicSystemSetup::readEnrichmentData(const double rc,
                                          const bool   isDeltaRhoPoissonSolve,
                                          const bool   isPseudopotential)
    {
      utils::throwException(!d_atomSymbolToBasisFileName.empty(),
                            "readEnrichmentData needs Atoms/basisDataFile, "
                            "which names the enrichment data per species.");

      // vtotal comes from here unless rho and vtotal have their own file and
      // the delta-rho route is taken; density comes from here unless they do
      const bool rhoVtotFromOwnFile =
        !d_atomSymbolToBasisFileNameRhoVtot.empty();
      const bool vtotalFromThisFile =
        !rhoVtotFromOwnFile || !isDeltaRhoPoissonSolve;

      std::vector<std::string> fieldNames(1 + (vtotalFromThisFile ? 1 : 0) +
                                          (rhoVtotFromOwnFile ? 0 : 1));
      size_type                iField = 0;
      fieldNames[iField++]            = "orbital";
      if (vtotalFromThisFile)
        fieldNames[iField++] = "vtotal";
      if (!rhoVtotFromOwnFile)
        fieldNames[iField++] = "density";

      const std::vector<std::string> metadataNames{"symbol",
                                                   "Z",
                                                   "charge",
                                                   "NR"};

      std::map<std::string, std::string> additionalParams;
      additionalParams["rcsmear"] = std::to_string(rc);
      additionalParams["PSP/AE"]  = isPseudopotential ? "PSP" : "AE";

      // the long tail is only wanted by the delta-rho solve, so elsewhere
      // vtotal is cut off
      std::map<std::string, std::string> additionalParamsVtot =
        additionalParams;
      if (!isDeltaRhoPoissonSolve)
        additionalParamsVtot["vTotCutOffSmoothness"] = "3.01,0.5";

      d_enrichmentData = std::make_shared<const AtomSphericalDataContainer>(
        AtomSphericalDataType::ENRICHMENT,
        d_atomSymbolToBasisFileName,
        fieldNames,
        metadataNames,
        vtotalFromThisFile ? additionalParamsVtot : additionalParams);

      if (!rhoVtotFromOwnFile)
        {
          d_rhoVtotData = d_enrichmentData;
          return;
        }

      const std::vector<std::string> fieldNamesRhoVtot{"vtotal", "density"};
      d_rhoVtotData = std::make_shared<const AtomSphericalDataContainer>(
        AtomSphericalDataType::ENRICHMENT,
        d_atomSymbolToBasisFileNameRhoVtot,
        fieldNamesRhoVtot,
        metadataNames,
        additionalParamsVtot);
    }

    std::shared_ptr<const AtomSphericalDataContainer>
    AtomicSystemSetup::getEnrichmentDataContainer() const
    {
      utils::throwException(d_enrichmentData != nullptr,
                            "readEnrichmentData has not been called.");
      return d_enrichmentData;
    }

    std::shared_ptr<const AtomSphericalDataContainer>
    AtomicSystemSetup::getRhoVtotDataContainer() const
    {
      utils::throwException(d_rhoVtotData != nullptr,
                            "readEnrichmentData has not been called.");
      return d_rhoVtotData;
    }

    const std::vector<utils::Point> &
    AtomicSystemSetup::getAtomCoordinates() const
    {
      return d_atomCoordinates;
    }

    const std::vector<std::string> &
    AtomicSystemSetup::getAtomSymbols() const
    {
      return d_atomSymbols;
    }

    const std::vector<double> &
    AtomicSystemSetup::getAtomCharges() const
    {
      return d_atomCharges;
    }

    const std::vector<double> &
    AtomicSystemSetup::getAtomMagZFactors() const
    {
      return d_atomMagZFactors;
    }

    const std::vector<double> &
    AtomicSystemSetup::getAtomMagMoments() const
    {
      return d_atomMagMoments;
    }

    size_type
    AtomicSystemSetup::getNumElectrons() const
    {
      return d_numElectrons;
    }

    const std::map<std::string, double> &
    AtomicSystemSetup::getAtomSymbolToCharge() const
    {
      return d_atomSymbolToCharge;
    }

    const std::map<std::string, std::string> &
    AtomicSystemSetup::getAtomSymbolToBasisFileName() const
    {
      return d_atomSymbolToBasisFileName;
    }

    const std::map<std::string, std::string> &
    AtomicSystemSetup::getAtomSymbolToBasisFileNameRhoVtot() const
    {
      return d_atomSymbolToBasisFileNameRhoVtot;
    }

    const std::map<std::string, std::string> &
    AtomicSystemSetup::getAtomSymbolToPSPFileName() const
    {
      return d_atomSymbolToPSPFileName;
    }

    bool
    AtomicSystemSetup::isAnyDirectionPeriodic() const
    {
      return d_anyDirectionPeriodic;
    }

  } // end of namespace atoms
} // end of namespace dftefe
