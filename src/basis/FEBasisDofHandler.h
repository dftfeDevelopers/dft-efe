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
 * @author Bikash Kanungo, Vishal Subramanian
 */

#ifndef dftefeFEBasisDofHandler_h
#define dftefeFEBasisDofHandler_h

#include <utils/TypeConfig.h>
#include <utils/Point.h>
#include <basis/BasisDofHandler.h>
#include <basis/TriangulationBase.h>
#include <basis/FECellBase.h>
#include <basis/ConstraintsLocal.h>
#include <utils/MPIPatternP2P.h>
#include <utils/MemoryTransfer.h>
#include <utils/Exceptions.h>
#include <linearAlgebra/MultiVector.h>
#include <map>
namespace dftefe
{
  namespace basis
  {
    // add attribute to the classical and enriched ids for locallyOwnedRanges()
    enum class BasisIdAttribute
    {
      CLASSICAL,
      ENRICHED
    };

    // Which representation a set of coefficients is wanted in. PRIMITIVE is
    // the basis as built; ORTHOGONALIZED the variant some bases also carry.
    enum class BasisRep
    {
      PRIMITIVE,
      ORTHOGONALIZED
    };
    /**
     * An abstract class to handle finite element (FE) basis related operations,
     * such as evaluating the value and gradients of any basis function at a
     * point, getting cell and nodal information, etc.
     *
     */
    template <typename ValueTypeBasisCoeff,
              dftefe::utils::MemorySpace memorySpace,
              size_type                  dim>
    class FEBasisDofHandler : public BasisDofHandler
    {
      //
      // Typedefs
      //
    public:
      typedef std::vector<std::shared_ptr<FECellBase>>::iterator FECellIterator;
      typedef std::vector<std::shared_ptr<FECellBase>>::const_iterator
        const_FECellIterator;

      virtual ~FEBasisDofHandler() = default;

      virtual double
      getBasisFunctionValue(const size_type     basisId,
                            const utils::Point &point) const = 0;
      virtual std::vector<double>
      getBasisFunctionDerivative(const size_type     basisId,
                                 const utils::Point &point,
                                 const size_type derivativeOrder = 1) const = 0;

      ////// FE specific virtual member functions /////
      // virtual void
      // reinit(std::shared_ptr<const TriangulationBase> triangulation,
      //        const size_type                          feOrder) = 0;

      virtual std::shared_ptr<const TriangulationBase>
      getTriangulation() const = 0;

      virtual size_type
      nLocalCells() const = 0;
      virtual size_type
      nLocallyOwnedCells() const = 0;
      virtual size_type
      nGlobalCells() const = 0;
      virtual size_type
      getFEOrder(size_type cellId) const = 0;
      virtual size_type
      nCellDofs(size_type cellId) const = 0;
      virtual bool
      isVariableDofsPerCell() const = 0;

      virtual std::vector<std::pair<global_size_type, global_size_type>>
      getLocallyOwnedRanges() const = 0;

      virtual std::vector<std::pair<global_size_type, global_size_type>>
      getGlobalRanges() const = 0;

      virtual std::map<BasisIdAttribute, size_type>
      getBasisAttributeToRangeIdMap() const = 0;

      virtual size_type
      nLocalNodes() const = 0;
      virtual global_size_type
      nGlobalNodes() const = 0;
      virtual std::vector<size_type>
      getLocalNodeIds(size_type cellId) const = 0;
      virtual std::vector<size_type>
      getGlobalNodeIds() const = 0;
      virtual void
      getCellDofsGlobalIds(
        size_type                      cellId,
        std::vector<global_size_type> &vecGlobalNodeId) const = 0;
      virtual const std::vector<global_size_type> &
      getBoundaryIds() const = 0;
      virtual FECellIterator
      beginLocallyOwnedCells() = 0;
      virtual FECellIterator
      endLocallyOwnedCells() = 0;
      virtual const_FECellIterator
      beginLocallyOwnedCells() const = 0;
      virtual const_FECellIterator
      endLocallyOwnedCells() const = 0;
      virtual FECellIterator
      beginLocalCells() = 0;
      virtual FECellIterator
      endLocalCells() = 0;
      virtual const_FECellIterator
      beginLocalCells() const = 0;
      virtual const_FECellIterator
      endLocalCells() const = 0;

      virtual size_type
      nCumulativeLocallyOwnedCellDofs() const = 0;

      virtual size_type
      nCumulativeLocalCellDofs() const = 0;

      // This assumes a linear cell mapping
      virtual void
      getBasisCenters(
        std::map<global_size_type, utils::Point> &dofCoords) const = 0;

      virtual size_type
      totalRanges() const = 0;

      virtual size_type
      getDim() const = 0;

      // Additional functions for getting geometric constriants matrix
      // Additional functions for getting the communication pattern object
      // for MPI case

      virtual std::shared_ptr<
        const ConstraintsLocal<ValueTypeBasisCoeff, memorySpace>>
      getIntrinsicConstraints() const = 0;

      // use this to add extra constraints on top of geometric constraints
      virtual std::shared_ptr<
        ConstraintsLocal<ValueTypeBasisCoeff, memorySpace>>
      createConstraintsStart() const = 0;

      // call this after calling start
      virtual void
      createConstraintsEnd(
        std::shared_ptr<ConstraintsLocal<ValueTypeBasisCoeff, memorySpace>>
          constraintsLocal) const = 0;

      virtual std::shared_ptr<const utils::mpi::MPIPatternP2P<memorySpace>>
      getMPIPatternP2P() const = 0;

      virtual bool
      isDistributed() const = 0;

      /**
       * @brief The locally active dofs, i.e. those on the locally owned cells.
       * Needed to check the constraints for parallel consistency; dealii
       * permits them to differ on relevant but not active dofs.
       */
      virtual void
      getLocallyActiveDofIds(
        std::vector<global_size_type> &locallyActiveDofIds) const = 0;

      /**
       * @brief Which representation this handler's coefficients are in. A
       * basis admitting only one is PRIMITIVE; this is fixed when the
       * handler is built, not a flag that can be flipped.
       */
      virtual BasisRep
      getBasisRep() const
      {
        return BasisRep::PRIMITIVE;
      }

      /**
       * @brief Rewrites field in place into the representation named by
       * target. field is assumed, not checked, to be in this handler's own
       * representation, so it must not be passed through this call twice.
       */
      virtual void
      changeBasisRep(
        linearAlgebra::MultiVector<ValueTypeBasisCoeff, memorySpace> &field,
        const BasisRep target) const
      {
        utils::throwException(
          target == BasisRep::PRIMITIVE,
          "FEBasisDofHandler::changeBasisRep was asked for the orthogonalized "
          "representation from a basis that admits only the primitive one.");

        // compatibility, not the same object: the transform is applied by
        // local index, so a field laid out identically by a sibling
        // handler's partitioner is indexed the same way
        utils::throwException(
          field.getMPIPatternP2P()->isCompatible(*this->getMPIPatternP2P()),
          "FEBasisDofHandler::changeBasisRep was given a MultiVector whose "
          "dof layout differs from this DoF handler's. The field must be "
          "indexed as the handler the call is made on indexes it.");
      }

      /**
       * @brief Writes inField into outField in the representation named by
       * target, leaving inField as it was. Copies, then defers to the
       * in-place form above, so the two cannot disagree.
       */
      void
      changeBasisRep(
        const linearAlgebra::MultiVector<ValueTypeBasisCoeff, memorySpace>
          &inField,
        linearAlgebra::MultiVector<ValueTypeBasisCoeff, memorySpace> &outField,
        const BasisRep target) const
      {
        // both, and before the copy: a partitioner differing only in its
        // ghost tail still gives a shorter localSize, so deferring the
        // outField check to the in-place call would overrun it first
        utils::throwException(
          inField.getMPIPatternP2P()->isCompatible(
            *this->getMPIPatternP2P()) &&
            outField.getMPIPatternP2P()->isCompatible(
              *this->getMPIPatternP2P()),
          "FEBasisDofHandler::changeBasisRep was given a MultiVector whose "
          "dof layout differs from this DoF handler's. Both fields must be "
          "indexed as the handler the call is made on indexes them.");

        utils::throwException(
          inField.getNumberComponents() == outField.getNumberComponents(),
          "FEBasisDofHandler::changeBasisRep was given fields with different "
          "numbers of components, so the copy would run past outField.");

        utils::MemoryTransfer<memorySpace, memorySpace>::copy(
          inField.localSize() * inField.getNumberComponents(),
          outField.begin(),
          inField.begin());

        this->changeBasisRep(outField, target);
      }

    }; // end of FEBasisDofHandler
  }    // end of namespace basis
} // end of namespace dftefe
#endif // dftefeFEBasisDofHandler_h
