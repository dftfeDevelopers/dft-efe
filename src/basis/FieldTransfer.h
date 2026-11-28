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

#ifndef dftefeFieldTransfer_h
#define dftefeFieldTransfer_h

#include <utils/TypeConfig.h>
#include <utils/MemoryStorage.h>
#include <linearAlgebra/MultiVector.h>
#include <linearAlgebra/BlasLapackTypedef.h>

namespace dftefe
{
  namespace basis
  {
    /**
     * @brief Evaluates a discretised field at a set of points fixed when the
     * object is built. Which discretisation the field uses is the subclass's
     * business; nothing here is aware of why the points were chosen.
     */
    template <typename ValueTypeBasisCoeff,
              typename ValueTypeBasisData,
              utils::MemorySpace memorySpace>
    class FieldTransfer
    {
    public:
      using ValueType =
        linearAlgebra::blasLapack::scalar_type<ValueTypeBasisCoeff,
                                               ValueTypeBasisData>;

      virtual ~FieldTransfer() = default;

      /**
       * @brief Evaluates @p nodalField at the target points.
       *
       * @param[in] nodalField the field's coefficients, one column per
       * component
       * @param[out] valuesAtTargetPoints sized (owned + ghost) target points
       * times the number of components, component fastest
       */
      virtual void
      interpolateAtTargetPoints(
        const linearAlgebra::MultiVector<ValueTypeBasisCoeff, memorySpace>
          &                                           nodalField,
        utils::MemoryStorage<ValueType, memorySpace> &valuesAtTargetPoints)
        const = 0;

      /**
       * @brief The number of target points this rank owns, i.e. the length
       * of the leading block of the output that is complete after the
       * exchange.
       */
      virtual size_type
      nLocallyOwnedTargetPoints() const = 0;

      /**
       * @brief The number of target points found here but owned elsewhere.
       */
      virtual size_type
      nGhostTargetPoints() const = 0;

    }; // end of class FieldTransfer
  }    // end of namespace basis
} // end of namespace dftefe
#endif // dftefeFieldTransfer_h
