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

#include <basis/SpglibWrapper.h>
#include <utils/Exceptions.h>
#include <array>
#include <cmath>

#ifdef DFTEFE_WITH_SPGLIB
#  include <spglib.h>
#endif

namespace dftefe
{
  namespace basis
  {
    namespace SpglibWrapper
    {
      namespace
      {
        // dftfe's cap on the operation count (groupSymmetry.cc:99). 2000
        // comfortably exceeds the 48 of the largest crystallographic point
        // group times a supercell's translations.
        const size_type maxNumSymOps = 2000;
      } // end of anonymous namespace

      bool
      isAvailable()
      {
#ifdef DFTEFE_WITH_SPGLIB
        return true;
#else
        return false;
#endif
      }

      size_type
      getSymmetry(const std::vector<utils::Point> &latticeVectors,
                  const std::vector<utils::Point> &fractionalCoords,
                  const std::vector<size_type> &   atomTypes,
                  const double                     symprec,
                  std::vector<int> &               rotations,
                  std::vector<double> &            translations,
                  const std::vector<double> &      atomSpins)
      {
        utils::throwException(
          isAvailable(),
          "SpglibWrapper::getSymmetry was called but dft-efe was built "
          "without spglib. Reconfigure with --SPGLIB_DIR=/path/to/prefix, "
          "or leave k-point symmetrization disabled.");

        utils::throwException<utils::InvalidArgument>(
          latticeVectors.size() == 3,
          "SpglibWrapper::getSymmetry needs exactly 3 lattice vectors; "
          "spglib is three dimensional.");

        utils::throwException<utils::InvalidArgument>(
          fractionalCoords.size() == atomTypes.size(),
          "SpglibWrapper::getSymmetry was given " +
            std::to_string(fractionalCoords.size()) + " atom coordinates but " +
            std::to_string(atomTypes.size()) + " atom types.");

        utils::throwException<utils::InvalidArgument>(
          !atomTypes.empty(), "SpglibWrapper::getSymmetry was given no atoms.");

        utils::throwException<utils::InvalidArgument>(
          atomSpins.empty() || atomSpins.size() == atomTypes.size(),
          "SpglibWrapper::getSymmetry was given " +
            std::to_string(atomSpins.size()) + " moments for " +
            std::to_string(atomTypes.size()) +
            " atoms; it wants either one each or none at all.");

#ifdef DFTEFE_WITH_SPGLIB
        const size_type numAtoms = atomTypes.size();

        // spglib reads lattice[row][col] with the lattice VECTORS as its
        // COLUMNS, hence the transpose here. Same as dftfe
        // (groupSymmetry.cc:107-109).
        double lattice[3][3];
        for (size_type iVec = 0; iVec < 3; iVec++)
          {
            utils::throwException<utils::InvalidArgument>(
              latticeVectors[iVec].size() == 3,
              "SpglibWrapper::getSymmetry was given a lattice vector that "
              "is not three dimensional.");
            for (size_type jDim = 0; jDim < 3; jDim++)
              lattice[jDim][iVec] = latticeVectors[iVec][jDim];
          }

        // wrapped into [0,1) as dftfe does (groupSymmetry.cc:65-69), so
        // callers may pass coordinates from any image
        std::vector<std::array<double, 3>> position(numAtoms);
        std::vector<int>                   types(numAtoms, 0);
        for (size_type iAtom = 0; iAtom < numAtoms; iAtom++)
          {
            utils::throwException<utils::InvalidArgument>(
              fractionalCoords[iAtom].size() == 3,
              "SpglibWrapper::getSymmetry was given an atom coordinate "
              "that is not three dimensional.");
            types[iAtom] = (int)atomTypes[iAtom];
            for (size_type jDim = 0; jDim < 3; jDim++)
              position[iAtom][jDim] = fractionalCoords[iAtom][jDim] -
                                      std::floor(fractionalCoords[iAtom][jDim]);
          }

        // std::array of std::array is layout compatible with the C arrays
        // spglib declares
        std::vector<std::array<std::array<int, 3>, 3>> rotationScratch(
          maxNumSymOps);
        std::vector<std::array<double, 3>> translationScratch(maxNumSymOps);

        // With moments, only the operations that also preserve them are
        // symmetries: an antiferromagnet's spatial group is too large.
        int numSymOps = 0;
        if (atomSpins.empty())
          numSymOps = spg_get_symmetry(
            reinterpret_cast<int(*)[3][3]>(rotationScratch.data()),
            reinterpret_cast<double(*)[3]>(translationScratch.data()),
            (int)maxNumSymOps,
            lattice,
            reinterpret_cast<double(*)[3]>(position.data()),
            types.data(),
            (int)numAtoms,
            symprec);
        else
          {
            // spg_get_symmetry_with_collinear_spin does NOT discriminate:
            // on an antiferromagnet it returns the full spatial group and
            // reports the up and down atoms as equivalent. The site tensor
            // call with rank 0 and time reversal off is the one that drops
            // the operations mapping one moment onto another.
            std::vector<int>    equivalentAtoms(numAtoms, 0);
            std::vector<int>    spinFlips(maxNumSymOps, 0);
            std::vector<double> spins(atomSpins);
            double              primitiveLattice[3][3];
            numSymOps = spg_get_symmetry_with_site_tensors(
              reinterpret_cast<int(*)[3][3]>(rotationScratch.data()),
              reinterpret_cast<double(*)[3]>(translationScratch.data()),
              equivalentAtoms.data(),
              primitiveLattice,
              spinFlips.data(),
              (int)maxNumSymOps,
              lattice,
              reinterpret_cast<double(*)[3]>(position.data()),
              types.data(),
              spins.data(),
              0,
              (int)numAtoms,
              0,
              0,
              symprec);
          }

        utils::throwException(
          numSymOps > 0,
          "spg_get_symmetry found no symmetry operations, which it also "
          "reports when the cell is malformed. Check the lattice vectors, "
          "the atom coordinates and symprec.");

        utils::throwException(
          (size_type)numSymOps < maxNumSymOps,
          "spg_get_symmetry filled its operation buffer, so operations may "
          "have been dropped. Raise maxNumSymOps.");

        const size_type nOps = (size_type)numSymOps;
        rotations.resize(9 * nOps, 0);
        translations.resize(3 * nOps, 0.0);
        for (size_type iOp = 0; iOp < nOps; iOp++)
          {
            for (size_type iRow = 0; iRow < 3; iRow++)
              {
                for (size_type jCol = 0; jCol < 3; jCol++)
                  rotations[9 * iOp + 3 * iRow + jCol] =
                    rotationScratch[iOp][iRow][jCol];
                translations[3 * iOp + iRow] = translationScratch[iOp][iRow];
              }
          }
        return nOps;
#else
        return 0;
#endif
      }

    } // end of namespace SpglibWrapper
  }   // end of namespace basis
} // end of namespace dftefe
