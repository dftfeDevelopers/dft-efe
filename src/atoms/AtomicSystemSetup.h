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


#ifndef dftefeAtomicSystemSetup_h
#define dftefeAtomicSystemSetup_h

#include <atoms/AtomicSystemParameters.h>
#include <atoms/AtomSphericalDataContainer.h>
#include <utils/MPITypes.h>
#include <utils/Point.h>
#include <map>
#include <string>
#include <vector>

namespace dftefe
{
  namespace atoms
  {
    /**
     * @brief Reads the atom files named in AtomicSystemParameters and holds
     * what they yield: symbols, coordinates, charges, magnetization and the
     * per-species file maps.
     */
    class AtomicSystemSetup
    {
    public:
      AtomicSystemSetup(const AtomicSystemParameters &params,
                        const utils::mpi::MPIComm &   comm);

      /**
       * @brief The same system at displaced coordinates, for molecular
       * dynamics and finite-difference forces. Coordinates are Cartesian
       * here, since they no longer come from a file (see driver.md 5.1).
       */
      AtomicSystemSetup(const AtomicSystemSetup &        reference,
                        const std::vector<utils::Point> &atomCoordinates);

      ~AtomicSystemSetup() = default;

      /**
       * @brief Cartesian, and centred on the cell. A coordinates file is
       * read as fractional whenever any direction is periodic.
       */
      const std::vector<utils::Point> &
      getAtomCoordinates() const;

      const std::vector<std::string> &
      getAtomSymbols() const;

      /**
       * @brief Negated valence, as the electrostatics expects.
       */
      const std::vector<double> &
      getAtomCharges() const;

      /**
       * @brief Magnetization as a fraction of valence, one per atom. Empty
       * when the file gives no moments, which means unpolarized.
       */
      const std::vector<double> &
      getAtomMagZFactors() const;

      /**
       * @brief The moments as the file gives them, before dividing by
       * valence. Symmetry detection groups atoms by these.
       */
      const std::vector<double> &
      getAtomMagMoments() const;

      size_type
      getNumElectrons() const;

      const std::map<std::string, double> &
      getAtomSymbolToCharge() const;

      const std::map<std::string, std::string> &
      getAtomSymbolToBasisFileName() const;

      const std::map<std::string, std::string> &
      getAtomSymbolToBasisFileNameRhoVtot() const;

      const std::map<std::string, std::string> &
      getAtomSymbolToPSPFileName() const;

      bool
      isAnyDirectionPeriodic() const;

      /**
       * @brief Read the enrichment data the basis files name. Depends on
       * electrostatics choices, so they are passed rather than stored.
       */
      void
      readEnrichmentData(const double rc,
                         const bool   isDeltaRhoPoissonSolve,
                         const bool   isPseudopotential);

      /**
       * @brief The enrichment data. Throws before readEnrichmentData.
       */
      std::shared_ptr<const AtomSphericalDataContainer>
      getEnrichmentDataContainer() const;

      /**
       * @brief rho_at and phi_at, which come from basisDataFileRhoVtot when
       * it is given and from the same container otherwise.
       */
      std::shared_ptr<const AtomSphericalDataContainer>
      getRhoVtotDataContainer() const;

    private:
      std::vector<utils::Point> d_atomCoordinates;
      std::vector<std::string>  d_atomSymbols;
      std::vector<double>       d_atomCharges;
      std::vector<double>       d_atomMagZFactors;
      std::vector<double>       d_atomMagMoments;
      size_type                 d_numElectrons;
      bool                      d_anyDirectionPeriodic;

      std::map<std::string, double>      d_atomSymbolToCharge;
      std::map<std::string, std::string> d_atomSymbolToBasisFileName;
      std::map<std::string, std::string> d_atomSymbolToBasisFileNameRhoVtot;
      std::map<std::string, std::string> d_atomSymbolToPSPFileName;

      std::shared_ptr<const AtomSphericalDataContainer> d_enrichmentData;
      std::shared_ptr<const AtomSphericalDataContainer> d_rhoVtotData;
    };

  } // end of namespace atoms
} // end of namespace dftefe

#endif // dftefeAtomicSystemSetup_h
