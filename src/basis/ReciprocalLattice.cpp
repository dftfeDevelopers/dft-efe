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

#include <basis/ReciprocalLattice.h>
#include <utils/Exceptions.h>
#include <utils/MathConstants.h>
#include <cmath>

namespace dftefe
{
  namespace basis
  {
    namespace
    {
      //
      // Fold a fractional coordinate into [-0.5, 0.5), so that two k-points
      // differing by a reciprocal lattice vector compare equal.
      //
      double
      wrapToFirstCell(const double x)
      {
        return x - std::floor(x + 0.5);
      }
    } // namespace

    namespace kpoint
    {
    std::map<KPointId, KPointData>
    gammaIfEmpty(const std::map<KPointId, KPointData> &kPoints,
                 const size_type                       dimension)
    {
      if (!kPoints.empty())
        return kPoints;
      std::map<KPointId, KPointData> m;
      m.emplace((KPointId)0, KPointData{utils::Point(dimension, 0.0), 1.0});
      return m;
    }
    } // end of namespace kpoint

    ReciprocalLattice::ReciprocalLattice(
      const std::vector<utils::Point> &domainBoundingVectors)
      : d_dim(domainBoundingVectors.size())
    {
      utils::throwException<utils::InvalidArgument>(
        d_dim == 3, "ReciprocalLattice is defined for three dimensions only.");

      for (size_type iDim = 0; iDim < d_dim; iDim++)
        utils::throwException<utils::InvalidArgument>(
          domainBoundingVectors[iDim].size() == d_dim,
          "ReciprocalLattice: each domain bounding vector must have as many "
          "components as there are dimensions.");

      // b_i is built from the cross product of the other two vectors, so the
      // three cross products are formed once here and scaled below
      std::vector<utils::Point> crossProducts(d_dim, utils::Point(d_dim, 0.0));
      for (size_type iDim = 0; iDim < d_dim; iDim++)
        {
          const utils::Point &u  = domainBoundingVectors[(iDim + 1) % d_dim];
          const utils::Point &v  = domainBoundingVectors[(iDim + 2) % d_dim];
          crossProducts[iDim][0] = u[1] * v[2] - u[2] * v[1];
          crossProducts[iDim][1] = u[2] * v[0] - u[0] * v[2];
          crossProducts[iDim][2] = u[0] * v[1] - u[1] * v[0];
        }

      d_cellVolume = 0.0;
      for (size_type iDim = 0; iDim < d_dim; iDim++)
        d_cellVolume += domainBoundingVectors[0][iDim] * crossProducts[0][iDim];

      utils::throwException<utils::InvalidArgument>(
        std::abs(d_cellVolume) > 1e-12,
        "ReciprocalLattice: the domain bounding vectors are linearly "
        "dependent, so the cell has no volume.");

      d_reciprocalVectors.resize(d_dim, utils::Point(d_dim, 0.0));
      const double scale = 2.0 * utils::mathConstants::pi / d_cellVolume;
      for (size_type iDim = 0; iDim < d_dim; iDim++)
        for (size_type jDim = 0; jDim < d_dim; jDim++)
          d_reciprocalVectors[iDim][jDim] = scale * crossProducts[iDim][jDim];
    }

    const std::vector<utils::Point> &
    ReciprocalLattice::getReciprocalVectors() const
    {
      return d_reciprocalVectors;
    }

    double
    ReciprocalLattice::getCellVolume() const
    {
      return d_cellVolume;
    }

    void
    ReciprocalLattice::generateMonkhorstPackGrid(
      const std::vector<size_type> &  nkGrid,
      const std::vector<bool> &       isPeriodicFlags,
      const std::vector<bool> &       isShifted,
      const bool                      useTimeReversalSymmetry,
      std::map<kpoint::KPointId, kpoint::KPointData> &kPoints,
      const SpaceGroup *                              spaceGroup,
      std::map<kpoint::KPointId, std::vector<kpoint::SymImage>>
        *symImagesOfKPoint) const
    {
      utils::throwException<utils::InvalidArgument>(
        nkGrid.size() == d_dim && isPeriodicFlags.size() == d_dim &&
          isShifted.size() == d_dim,
        "ReciprocalLattice::generateMonkhorstPackGrid: nkGrid, "
        "isPeriodicFlags and isShifted must all have one entry per "
        "dimension.");

      // A non-periodic direction carries no Bloch phase, so it contributes
      // its single k = 0 point whatever subdivision was asked for.
      std::vector<size_type> nkEffective(d_dim, 1);
      size_type              nkTotal = 1;
      for (size_type iDim = 0; iDim < d_dim; iDim++)
        {
          utils::throwException<utils::InvalidArgument>(
            nkGrid[iDim] > 0,
            "ReciprocalLattice::generateMonkhorstPackGrid: each grid "
            "subdivision must be at least one.");
          nkEffective[iDim] = isPeriodicFlags[iDim] ? nkGrid[iDim] : 1;
          nkTotal *= nkEffective[iDim];
        }

      //
      // Full grid in fractional coordinates, Gamma-centred u_i = i / n,
      // optionally shifted by half a spacing (dftfe's SAMPLING SHIFT 0 / 1),
      // then folded into [-1/2, 1/2).
      //
      std::vector<double> fractionalCoords(nkTotal * d_dim, 0.0);
      size_type           iPoint = 0;
      for (size_type i0 = 0; i0 < nkEffective[0]; i0++)
        for (size_type i1 = 0; i1 < nkEffective[1]; i1++)
          for (size_type i2 = 0; i2 < nkEffective[2]; i2++)
            {
              const size_type gridIndex[3] = {i0, i1, i2};
              for (size_type iDim = 0; iDim < d_dim; iDim++)
                {
                  const double n = (double)nkEffective[iDim];
                  double       u = (double)gridIndex[iDim] / n;
                  if (isShifted[iDim] && isPeriodicFlags[iDim])
                    u += 1.0 / (2.0 * n);
                  fractionalCoords[iPoint * d_dim + iDim] = wrapToFirstCell(u);
                }
              iPoint++;
            }

      //
      // Fold k and -k when time reversal is used. representative[i] is the
      // index of the point that carries i's weight; it is i for a point kept.
      //
      std::vector<size_type> representative(nkTotal, 0);
      for (size_type i = 0; i < nkTotal; i++)
        representative[i] = i;

      const double tol = 1e-10;

      // symImages[i] holds the pure space group folds onto i. Sized to the
      // most it can hold and trimmed, so nothing grows while folding.
      std::vector<std::vector<std::pair<size_type, size_type>>> symImages(
        nkTotal);

      if (spaceGroup == nullptr)
        {
          if (useTimeReversalSymmetry)
            {
              for (size_type i = 0; i < nkTotal; i++)
                {
                  if (representative[i] != i)
                    continue;
                  for (size_type j = i + 1; j < nkTotal; j++)
                    {
                      if (representative[j] != j)
                        continue;
                      bool isNegative = true;
                      for (size_type iDim = 0; iDim < d_dim; iDim++)
                        {
                          const double sum = wrapToFirstCell(
                            fractionalCoords[i * d_dim + iDim] +
                            fractionalCoords[j * d_dim + iDim]);
                          if (std::abs(sum) > tol)
                            {
                              isNegative = false;
                              break;
                            }
                        }
                      if (isNegative)
                        representative[j] = i;
                    }
                }
            }
        }
      else
        {
          const size_type numSymOps = spaceGroup->nSymOps();

          // the identity leads every list, so a consumer can enumerate all
          // the images of a k from this alone
          size_type identityOp      = numSymOps;
          for (size_type a = 0; a < numSymOps && identityOp == numSymOps; a++)
            {
              bool isIdentity = true;
              for (size_type i = 0; i < 3 && isIdentity; i++)
                {
                  if (std::abs(spaceGroup->getSymOps()[a].t[i]) > tol)
                    isIdentity = false;
                  for (size_type j = 0; j < 3 && isIdentity; j++)
                    if (spaceGroup->getSymOps()[a].U[3 * i + j] !=
                        ((i == j) ? 1 : 0))
                      isIdentity = false;
                }
              if (isIdentity)
                identityOp = a;
            }
          utils::throwException(
            identityOp < numSymOps,
            "ReciprocalLattice::generateMonkhorstPackGrid was given a space "
            "group with no identity operation.");

          for (size_type i = 0; i < nkTotal; i++)
            {
              if (representative[i] != i)
                continue;

              symImages[i].resize(numSymOps,
                                  std::pair<size_type, size_type>(0, 0));
              symImages[i][0]       = std::make_pair(identityOp, i);
              size_type numImages   = 1;

              utils::Point kFractional(d_dim, 0.0);
              for (size_type iDim = 0; iDim < d_dim; iDim++)
                kFractional[iDim] = fractionalCoords[i * d_dim + iDim];

              for (size_type a = 0; a < numSymOps; a++)
                {
                  const utils::Point kImage =
                    spaceGroup->getImageKPointFractional(kFractional, a);

                  for (size_type j = i + 1; j < nkTotal; j++)
                    {
                      if (representative[j] != j)
                        continue;
                      bool isImage = true;
                      for (size_type iDim = 0; iDim < d_dim; iDim++)
                        if (std::abs(wrapToFirstCell(
                              fractionalCoords[j * d_dim + iDim] -
                              kImage[iDim])) > tol)
                          {
                            isImage = false;
                            break;
                          }
                      if (isImage)
                        {
                          representative[j]        = i;
                          symImages[i][numImages] = std::make_pair(a, j);
                          numImages++;
                          break;
                        }
                    }

                  // Time reversal on top of the operation. Deliberately not
                  // recorded: its contribution rides on the weight, so Loop 2
                  // never has to build psi(-k).
                  if (useTimeReversalSymmetry)
                    {
                      for (size_type j = i + 1; j < nkTotal; j++)
                        {
                          if (representative[j] != j)
                            continue;
                          bool isImage = true;
                          for (size_type iDim = 0; iDim < d_dim; iDim++)
                            if (std::abs(wrapToFirstCell(
                                  fractionalCoords[j * d_dim + iDim] +
                                  kImage[iDim])) > tol)
                              {
                                isImage = false;
                                break;
                              }
                          if (isImage)
                            {
                              representative[j] = i;
                              break;
                            }
                        }
                    }
                }
              symImages[i].resize(numImages);
            }
        }

      kPoints.clear();
      if (symImagesOfKPoint != nullptr)
        symImagesOfKPoint->clear();

      // The id is the point's index in the full grid, so a folded set is an
      // irregular subset of the ids and a folded-away point still has the id
      // its representative refers to it by.
      for (size_type i = 0; i < nkTotal; i++)
        {
          if (representative[i] != i)
            continue;

          utils::Point coord(d_dim, 0.0);
          for (size_type iDim = 0; iDim < d_dim; iDim++)
            {
              double kCartesian = 0.0;
              for (size_type jDim = 0; jDim < d_dim; jDim++)
                kCartesian += fractionalCoords[i * d_dim + jDim] *
                              d_reciprocalVectors[jDim][iDim];
              coord[iDim] = kCartesian;
            }
          kPoints.emplace((kpoint::KPointId)i, kpoint::KPointData{coord, 0.0});

          if (symImagesOfKPoint != nullptr && spaceGroup != nullptr)
            {
              std::vector<kpoint::SymImage> images(symImages[i].size());
              for (size_type iImage = 0; iImage < symImages[i].size();
                   iImage++)
                images[iImage] = kpoint::SymImage{
                  symImages[i][iImage].first,
                  (kpoint::KPointId)symImages[i][iImage].second};
              symImagesOfKPoint->emplace((kpoint::KPointId)i, images);
            }
        }

      // Every grid point contributes its share to whichever representative it
      // folded onto, so the weights sum to one whether or not any folding
      // happened.
      const double weightPerGridPoint = 1.0 / (double)nkTotal;
      for (size_type i = 0; i < nkTotal; i++)
        kPoints.at((kpoint::KPointId)representative[i]).weight +=
          weightPerGridPoint;
    }

  } // end of namespace basis
} // end of namespace dftefe
