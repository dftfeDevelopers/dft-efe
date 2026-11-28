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

#ifndef dftefeKPtSymmFieldRotator_h
#define dftefeKPtSymmFieldRotator_h

#include <utils/TypeConfig.h>
#include <basis/ReciprocalLattice.h>
#include <linearAlgebra/MultiVector.h>

namespace dftefe
{
  namespace basis
  {
    /**
     * @brief Rewrites a field given at one k-point as the field at a
     * symmetry image of it. Which discretisation the field uses, and what
     * that costs, is the subclass's business.
     */
    template <typename ValueTypeBasisCoeff,
              typename ValueTypeBasisData,
              utils::MemorySpace memorySpace>
    class KPtSymmFieldRotator
    {
    public:
      virtual ~KPtSymmFieldRotator() = default;

      /**
       * @brief Hands over the field at kSource, in whatever representation
       * the basis there holds it. Any preparation the rotation needs is
       * done once here and reused by every image of that k-point.
       */
      virtual void
      setSourceField(
        const kpoint::KPointId kSource,
        const linearAlgebra::MultiVector<ValueTypeBasisCoeff, memorySpace>
          &inField) const = 0;

      /**
       * @brief outField becomes the field last given to setSourceField,
       * carried over by operation symOpIndex to kImage, and indexed by the
       * basis there.
       */
      virtual void
      rotateToImage(const size_type        symOpIndex,
                    const kpoint::KPointId kImage,
                    linearAlgebra::MultiVector<ValueTypeBasisCoeff, memorySpace>
                      &outField) const = 0;

    }; // end of class KPtSymmFieldRotator
  }    // end of namespace basis
} // end of namespace dftefe
#endif // dftefeKPtSymmFieldRotator_h
