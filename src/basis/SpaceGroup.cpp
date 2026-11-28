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

#include <basis/SpaceGroup.h>
#include <basis/SpglibWrapper.h>
#include <basis/ReciprocalLattice.h>
#include <utils/Exceptions.h>
#include <utils/MathConstants.h>
#include <algorithm>
#include <cmath>

namespace dftefe
{
  namespace basis
  {
    SpaceGroup::SpaceGroup(const std::vector<utils::Point> &latticeVectors,
                           const std::vector<utils::Point> &atomCoordinates,
                           const std::vector<std::string> & atomSymbols,
                           const double                     symprec,
                           const std::vector<double> &      atomSpins)
      : d_symprec(symprec)
      , d_numAtoms(atomCoordinates.size())
      , d_symOps(0)
      , d_A(9, 0.0)
      , d_AInverse(0)
      , d_atomCoordinatesFractional(3 * atomCoordinates.size(), 0.0)
      , d_atomPermutation(0)
      , d_atomPermutationInverse(0)
    {
      utils::throwException<utils::InvalidArgument>(
        latticeVectors.size() == 3,
        "SpaceGroup needs exactly 3 lattice vectors.");

      utils::throwException<utils::InvalidArgument>(
        atomCoordinates.size() == atomSymbols.size(),
        "SpaceGroup was given " + std::to_string(atomCoordinates.size()) +
          " atom coordinates but " + std::to_string(atomSymbols.size()) +
          " atom symbols.");

      // columns are the lattice vectors, so cartesian = d_A * fractional
      for (size_type iVec = 0; iVec < 3; iVec++)
        for (size_type jDim = 0; jDim < 3; jDim++)
          d_A[3 * jDim + iVec] = latticeVectors[iVec][jDim];

      // a_i . b_j = 2 pi delta_ij, i.e. A^T B = 2 pi I, so A^{-1} is B^T
      // over 2 pi. This also raises the degenerate cell exception for us.
      const ReciprocalLattice reciprocalLattice(latticeVectors);
      d_AInverse.resize(9, 0.0);
      for (size_type i = 0; i < 3; i++)
        for (size_type j = 0; j < 3; j++)
          d_AInverse[3 * i + j] =
            reciprocalLattice.getReciprocalVectors()[i][j] /
            (2.0 * utils::mathConstants::pi);

      std::vector<utils::Point> fractionalCoords(d_numAtoms,
                                                 utils::Point(3, 0.0));
      for (size_type iAtom = 0; iAtom < d_numAtoms; iAtom++)
        for (size_type iDim = 0; iDim < 3; iDim++)
          {
            double sum = 0.0;
            for (size_type jDim = 0; jDim < 3; jDim++)
              sum += d_AInverse[3 * iDim + jDim] * atomCoordinates[iAtom][jDim];
            // The cell is centred on the origin, so a cartesian coordinate
            // is A (f - 1/2) and the fraction is x/A + 1/2. Wrapped into
            // [0,1), which is the window spglib and the search below use.
            sum += 0.5;
            sum -= std::floor(sum);
            fractionalCoords[iAtom][iDim]                 = sum;
            d_atomCoordinatesFractional[3 * iAtom + iDim] = sum;
          }

      // atoms sharing a symbol are one species to spglib
      std::vector<std::string> distinctSymbols(0);
      std::vector<size_type>   atomTypes(d_numAtoms, 0);
      for (size_type iAtom = 0; iAtom < d_numAtoms; iAtom++)
        {
          auto iter = std::find(distinctSymbols.begin(),
                                distinctSymbols.end(),
                                atomSymbols[iAtom]);
          if (iter == distinctSymbols.end())
            {
              atomTypes[iAtom] = distinctSymbols.size();
              distinctSymbols.resize(distinctSymbols.size() + 1);
              distinctSymbols[distinctSymbols.size() - 1] = atomSymbols[iAtom];
            }
          else
            atomTypes[iAtom] = (size_type)(iter - distinctSymbols.begin());
        }

      std::vector<int>    rotations(0);
      std::vector<double> translations(0);
      const size_type     numSymOps = SpglibWrapper::getSymmetry(latticeVectors,
                                                             fractionalCoords,
                                                             atomTypes,
                                                             symprec,
                                                             rotations,
                                                             translations,
                                                             atomSpins);

      d_symOps.resize(numSymOps);
      for (size_type iOp = 0; iOp < numSymOps; iOp++)
        {
          d_symOps[iOp].U.resize(9, 0);
          d_symOps[iOp].UInverse.resize(9, 0);
          d_symOps[iOp].t.resize(3, 0.0);
          d_symOps[iOp].Scart.resize(9, 0.0);
          for (size_type i = 0; i < 9; i++)
            d_symOps[iOp].U[i] = rotations[9 * iOp + i];
          for (size_type i = 0; i < 3; i++)
            d_symOps[iOp].t[i] = translations[3 * iOp + i];

          // adjugate over the determinant, exact in integers because a
          // space group rotation is unimodular
          const std::vector<int> &U      = d_symOps[iOp].U;
          const int               detInt = U[0] * (U[4] * U[8] - U[5] * U[7]) -
                             U[1] * (U[3] * U[8] - U[5] * U[6]) +
                             U[2] * (U[3] * U[7] - U[4] * U[6]);
          utils::throwException(
            detInt == 1 || detInt == -1,
            "SpaceGroup found a fractional rotation whose determinant is " +
              std::to_string(detInt) +
              " rather than +-1, so it does not map the lattice onto "
              "itself.");
          d_symOps[iOp].UInverse[0] = (U[4] * U[8] - U[5] * U[7]) / detInt;
          d_symOps[iOp].UInverse[1] = (U[2] * U[7] - U[1] * U[8]) / detInt;
          d_symOps[iOp].UInverse[2] = (U[1] * U[5] - U[2] * U[4]) / detInt;
          d_symOps[iOp].UInverse[3] = (U[5] * U[6] - U[3] * U[8]) / detInt;
          d_symOps[iOp].UInverse[4] = (U[0] * U[8] - U[2] * U[6]) / detInt;
          d_symOps[iOp].UInverse[5] = (U[2] * U[3] - U[0] * U[5]) / detInt;
          d_symOps[iOp].UInverse[6] = (U[3] * U[7] - U[4] * U[6]) / detInt;
          d_symOps[iOp].UInverse[7] = (U[1] * U[6] - U[0] * U[7]) / detInt;
          d_symOps[iOp].UInverse[8] = (U[0] * U[4] - U[1] * U[3]) / detInt;

          // Scart = A U A^{-1}
          std::vector<double> AU(9, 0.0);
          for (size_type i = 0; i < 3; i++)
            for (size_type j = 0; j < 3; j++)
              {
                double sum = 0.0;
                for (size_type k = 0; k < 3; k++)
                  sum += d_A[3 * i + k] * (double)d_symOps[iOp].U[3 * k + j];
                AU[3 * i + j] = sum;
              }
          for (size_type i = 0; i < 3; i++)
            for (size_type j = 0; j < 3; j++)
              {
                double sum = 0.0;
                for (size_type k = 0; k < 3; k++)
                  sum += AU[3 * i + k] * d_AInverse[3 * k + j];
                d_symOps[iOp].Scart[3 * i + j] = sum;
              }

          // det(A U A^{-1}) = det(U), already known exactly in integers
          d_symOps[iOp].det = detInt;

          // a crystal rotation is orthogonal in cartesian coordinates; this
          // subsumes |det| = 1 and catches a lattice that does not admit U
          for (size_type i = 0; i < 3; i++)
            for (size_type j = 0; j < 3; j++)
              {
                double sum = 0.0;
                for (size_type k = 0; k < 3; k++)
                  sum += d_symOps[iOp].Scart[3 * k + i] *
                         d_symOps[iOp].Scart[3 * k + j];
                utils::throwException(
                  std::abs(sum - ((i == j) ? 1.0 : 0.0)) < 1e-8,
                  "SpaceGroup found a symmetry operation that is not "
                  "orthogonal in cartesian coordinates, so the lattice "
                  "vectors and the operation disagree.");
              }
        }

      // pi_U(I) = J with x_J = U x_I + t (mod 1), matched within symprec
      d_atomPermutation.resize(numSymOps);
      d_atomPermutationInverse.resize(numSymOps);
      for (size_type iOp = 0; iOp < numSymOps; iOp++)
        {
          d_atomPermutation[iOp].resize(d_numAtoms, 0);
          d_atomPermutationInverse[iOp].resize(d_numAtoms, 0);
          for (size_type iAtom = 0; iAtom < d_numAtoms; iAtom++)
            {
              std::vector<double> imageFrac(3, 0.0);
              for (size_type i = 0; i < 3; i++)
                {
                  double sum = d_symOps[iOp].t[i];
                  for (size_type j = 0; j < 3; j++)
                    sum += (double)d_symOps[iOp].U[3 * i + j] *
                           d_atomCoordinatesFractional[3 * iAtom + j];
                  imageFrac[i] = sum - std::floor(sum);
                }

              bool      found       = false;
              size_type imageAtomId = 0;
              for (size_type jAtom = 0; jAtom < d_numAtoms && !found; jAtom++)
                {
                  if (atomTypes[jAtom] != atomTypes[iAtom])
                    continue;
                  bool match = true;
                  for (size_type i = 0; i < 3 && match; i++)
                    {
                      double diff = imageFrac[i] -
                                    d_atomCoordinatesFractional[3 * jAtom + i];
                      diff -= std::round(diff);
                      if (std::abs(diff) > symprec)
                        match = false;
                    }
                  if (match)
                    {
                      found       = true;
                      imageAtomId = jAtom;
                    }
                }

              utils::throwException(
                found,
                "SpaceGroup could not match atom " + std::to_string(iAtom) +
                  " to any atom under a symmetry operation spglib reported, "
                  "so the operation list and the atom list disagree.");
              d_atomPermutation[iOp][iAtom]              = imageAtomId;
              d_atomPermutationInverse[iOp][imageAtomId] = iAtom;
            }
        }

    }

    size_type
    SpaceGroup::nSymOps() const
    {
      return d_symOps.size();
    }

    const std::vector<SymOp> &
    SpaceGroup::getSymOps() const
    {
      return d_symOps;
    }

    const std::vector<size_type> &
    SpaceGroup::atomPermutation(const size_type symIdx) const
    {
      utils::throwException(
        symIdx < d_symOps.size(),
        "SpaceGroup::atomPermutation was asked for symmetry operation " +
          std::to_string(symIdx) + " of " + std::to_string(d_symOps.size()) +
          ".");
      return d_atomPermutation[symIdx];
    }

    const std::vector<size_type> &
    SpaceGroup::atomPermutationInverse(const size_type symIdx) const
    {
      utils::throwException(
        symIdx < d_symOps.size(),
        "SpaceGroup::atomPermutationInverse was asked for symmetry "
        "operation " +
          std::to_string(symIdx) + " of " + std::to_string(d_symOps.size()) +
          ".");
      return d_atomPermutationInverse[symIdx];
    }

    utils::Point
    SpaceGroup::getImageKPoint(const utils::Point &kPointCartesian,
                               const size_type     symIdx) const
    {
      utils::throwException(
        symIdx < d_symOps.size(),
        "SpaceGroup::getImageKPoint was asked for symmetry operation " +
          std::to_string(symIdx) + " of " + std::to_string(d_symOps.size()) +
          ".");
      utils::throwException<utils::InvalidArgument>(
        kPointCartesian.size() == 3,
        "SpaceGroup::getImageKPoint was given a k-point that is not three "
        "dimensional.");

      utils::Point image(3, 0.0);
      for (size_type i = 0; i < 3; i++)
        {
          double sum = 0.0;
          for (size_type j = 0; j < 3; j++)
            sum += d_symOps[symIdx].Scart[3 * i + j] * kPointCartesian[j];
          image[i] = sum;
        }
      return image;
    }

    utils::Point
    SpaceGroup::getImageKPointFractional(const utils::Point &kPointFractional,
                                         const size_type     symIdx) const
    {
      utils::throwException(
        symIdx < d_symOps.size(),
        "SpaceGroup::getImageKPointFractional was asked for symmetry "
        "operation " +
          std::to_string(symIdx) + " of " + std::to_string(d_symOps.size()) +
          ".");
      utils::throwException<utils::InvalidArgument>(
        kPointFractional.size() == 3,
        "SpaceGroup::getImageKPointFractional was given a k-point that is "
        "not three dimensional.");

      // U^{-T}, so the inverse is indexed transposed
      utils::Point image(3, 0.0);
      for (size_type i = 0; i < 3; i++)
        {
          double sum = 0.0;
          for (size_type j = 0; j < 3; j++)
            sum += (double)d_symOps[symIdx].UInverse[3 * j + i] *
                   kPointFractional[j];
          image[i] = sum;
        }
      return image;
    }

    std::vector<utils::Point>
    SpaceGroup::computePreImages(const std::vector<utils::Point> &sourcePoints,
                                 const size_type                  symIdx) const
    {
      utils::throwException(
        symIdx < d_symOps.size(),
        "SpaceGroup::computePreImages was asked for symmetry operation " +
          std::to_string(symIdx) + " of " + std::to_string(d_symOps.size()) +
          ".");

      const SymOp &             op = d_symOps[symIdx];
      std::vector<utils::Point> preImages(sourcePoints.size(),
                                          utils::Point(3, 0.0));
      std::vector<double>       shiftedFrac(3, 0.0), preImageFrac(3, 0.0);
      for (size_type iPoint = 0; iPoint < sourcePoints.size(); iPoint++)
        {
          utils::throwException<utils::InvalidArgument>(
            sourcePoints[iPoint].size() == 3,
            "SpaceGroup::computePreImages was given a point that is not "
            "three dimensional.");

          // In fractional coordinates the operation is x -> U x + t, so the
          // pre-image is U^{-1}(x - t); U^{-1} is read off Scart, which is
          // orthogonal, as A^{-1} Scart^T A. The fraction is taken in the
          // same [0,1) window the operations were found in.
          for (size_type i = 0; i < 3; i++)
            {
              double sum = 0.0;
              for (size_type j = 0; j < 3; j++)
                sum += d_AInverse[3 * i + j] * sourcePoints[iPoint][j];
              sum += 0.5;
              shiftedFrac[i] = (sum - std::floor(sum)) - op.t[i];
            }

          std::vector<double> shiftedCart(3, 0.0);
          for (size_type i = 0; i < 3; i++)
            {
              double sum = 0.0;
              for (size_type j = 0; j < 3; j++)
                sum += d_A[3 * i + j] * shiftedFrac[j];
              shiftedCart[i] = sum;
            }

          // Scart^T is Scart^{-1}
          std::vector<double> preImageCart(3, 0.0);
          for (size_type i = 0; i < 3; i++)
            {
              double sum = 0.0;
              for (size_type j = 0; j < 3; j++)
                sum += op.Scart[3 * j + i] * shiftedCart[j];
              preImageCart[i] = sum;
            }

          for (size_type i = 0; i < 3; i++)
            {
              double sum = 0.0;
              for (size_type j = 0; j < 3; j++)
                sum += d_AInverse[3 * i + j] * preImageCart[j];
              // back to the centred cell the mesh spans, so that the point
              // lands inside it rather than a half cell away
              preImageFrac[i] = sum - std::floor(sum) - 0.5;
            }

          for (size_type i = 0; i < 3; i++)
            {
              double sum = 0.0;
              for (size_type j = 0; j < 3; j++)
                sum += d_A[3 * i + j] * preImageFrac[j];
              preImages[iPoint][i] = sum;
            }
        }
      return preImages;
    }

  } // end of namespace basis
} // end of namespace dftefe
