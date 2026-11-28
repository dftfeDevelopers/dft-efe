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

#ifndef dftefeSpaceGroup_h
#define dftefeSpaceGroup_h

#include <utils/TypeConfig.h>
#include <utils/Point.h>
#include <string>
#include <vector>

namespace dftefe
{
  namespace basis
  {
    /**
     * @brief One space group operation. U and t are fractional, as spglib
     * reports them; Scart is the same rotation in cartesian coordinates,
     * \f$A U A^{-1}\f$, and det is +1 for proper, -1 for improper.
     */
    struct SymOp
    {
      std::vector<int> U;
      // U is unimodular, so its inverse is integer too. Kept because the
      // reciprocal space image of a k-point is U^{-T} k in fractional
      // coordinates; see ReciprocalLattice::generateMonkhorstPackGrid.
      std::vector<int>    UInverse;
      std::vector<double> t;
      std::vector<double> Scart;
      int                 det;
    };

    /**
     * @brief The space group of a periodic cell: its operations, the atom
     * permutations they induce, and the real spherical harmonic rotation
     * tables \f$T^l(U^{-1})\f$ that the enrichment rotation consumes.
     */
    class SpaceGroup
    {
    public:
      /**
       * @brief Finds the operations with spglib and builds every table.
       * Throws if dft-efe was built without spglib.
       *
       * @param[in] latticeVectors  the 3 lattice vectors
       * @param[in] atomCoordinates cartesian atom positions
       * @param[in] atomSymbols     one per atom, shared symbol = one species
       * @param[in] symprec         spglib's tolerance, also the atom match
       * @param[in] atomSpins       collinear moment per atom, or empty for a
       * non magnetic cell. **Pass these for a spin polarized calculation
       * whose moments are not all parallel.** Without them the group is the
       * one of the spatial lattice, which for an antiferromagnet contains
       * operations that map an up atom onto a down one and so are not
       * symmetries of the spin density; the fold would then call k-points
       * equivalent that are not.
       */
      SpaceGroup(const std::vector<utils::Point> &latticeVectors,
                 const std::vector<utils::Point> &atomCoordinates,
                 const std::vector<std::string> & atomSymbols,
                 const double                     symprec = 1e-8,
                 const std::vector<double> &atomSpins = std::vector<double>());

      ~SpaceGroup() = default;

      size_type
      nSymOps() const;

      const std::vector<SymOp> &
      getSymOps() const;

      /**
       * @brief atomPermutation(s)[I] is the atom that I maps to under
       * operation s, i.e. \f$\pi_U(I)\f$.
       */
      const std::vector<size_type> &
      atomPermutation(const size_type symIdx) const;

      const std::vector<size_type> &
      atomPermutationInverse(const size_type symIdx) const;

      /**
       * @brief The image \f$S\mathbf{k}\f$ of a cartesian k-point. A
       * translation does not move a k-point, so only the rotation enters,
       * and k and k+G describe the same Bloch object so this is not wrapped.
       */
      utils::Point
      getImageKPoint(const utils::Point &kPointCartesian,
                     const size_type     symIdx) const;

      /**
       * @brief The same image in fractional reciprocal coordinates, where
       * it is \f$U^{-T}\mathbf{k}\f$, not \f$U\mathbf{k}\f$. Not
       * wrapped, for the same reason as above.
       */
      utils::Point
      getImageKPointFractional(const utils::Point &kPointFractional,
                               const size_type     symIdx) const;

      /**
       * @brief The pre-images \f$g^{-1}\mathbf{r} = U^{-1}(\mathbf{r} -
       * \mathbf{t})\f$ of the given cartesian points, wrapped back into the
       * reference cell.
       */
      std::vector<utils::Point>
      computePreImages(const std::vector<utils::Point> &sourcePoints,
                       const size_type                  symIdx) const;

    private:
      double             d_symprec;
      size_type          d_numAtoms;
      std::vector<SymOp> d_symOps;
      // columns are the lattice vectors, so cartesian = d_A * fractional
      std::vector<double> d_A;
      std::vector<double> d_AInverse;
      std::vector<double> d_atomCoordinatesFractional;

      std::vector<std::vector<size_type>> d_atomPermutation;
      std::vector<std::vector<size_type>> d_atomPermutationInverse;

    }; // end of class SpaceGroup

  } // end of namespace basis
} // end of namespace dftefe
#endif // dftefeSpaceGroup_h
