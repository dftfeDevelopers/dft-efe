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

#ifndef dftefeSphericalDataDefaults_h
#define dftefeSphericalDataDefaults_h

#include <utils/TypeConfig.h>
#include <map>
#include <vector>

namespace dftefe
{
  namespace atoms
  {
    class SphericalDataDefaults
    {
    public:
      //
      // The polar angle tolerance
      //
      static const double POL_ANG_TOL;

      //
      // The tolerance in the derivative calcuation of the
      // smooth cutoff function ananlytically
      //
      static const double CUTOFF_TOL;

      //
      // Tolerance to see if an atom is close to quadrature point for
      // cases where derivative at  theatom is not defined
      //
      static const double RADIUS_TOL;

      //
      // The spherical data are defined for a 3 dimensional case only for now.
      //
      static const size_type DEFAULT_DIM;

    }; // end of class SphericalDataDefaults

    class AtomSphDataPSPDefaults
    {
    public:
      //
      // lookup maps for upf file
      //
      static const std::map<std::string, std::string> UPF_PARENT_PATH_LOOKUP;

      static const std::vector<std::string> METADATANAMES;

    }; // end of class AtomSphDataPSPDefaults

    class AtomSphDataEnrichmentJSONDefaults
    {
    public:
      //
      // An orbital is taken as an enrichment only above this occupancy
      //
      static const double OCCUPANCY_TOL;

      //
      // The density cuts off at the outermost radius where it still
      // exceeds this
      //
      static const double DENSITY_MAGNITUDE_TOL;

      //
      // The same for the total potential
      //
      static const double VTOTAL_MAGNITUDE_TOL;

      //
      // The orbital tail is cut where its derivative first exceeds this
      // fraction of the norm enclosed so far
      //
      static const double ORBITAL_DERIVATIVE_TOL;

      //
      // or, failing that, where this much of the norm still lies outside
      //
      static const double ORBITAL_NORM_TAIL_TOL;

      //
      // The largest cutoff radius an orbital heuristic may return, in bohr
      //
      static const double MAX_ORBITAL_CUTOFF_RADIUS;

      //
      // Smoothness of the heuristic cutoff, one per calculation type
      //
      static const double PSP_SMOOTHNESS;

      static const double AE_SMOOTHNESS;

    }; // end of class AtomSphDataEnrichmentJSONDefaults

  } // end of namespace atoms
} // end of namespace dftefe
#endif // dftefeSphericalDataDefaults_h
