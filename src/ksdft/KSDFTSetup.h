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

#ifndef dftefeKSDFTSetup_h
#define dftefeKSDFTSetup_h

#include <ksdft/KSDFTParameters.h>
#include <ksdft/KSAttributes.h>
#include <ksdft/KohnShamDFT.h>
#include <electrostatics/PoissonParameters.h>
#include <atoms/AtomicSystemSetup.h>
#include <atoms/AtomSuperpositionFunction.h>
#include <utils/ScalarSpatialFunction.h>
#include <vector>
#include <basis/BasisParameters.h>
#include <basis/BasisSetup.h>
#include <basis/ReciprocalLattice.h>
#include <linearAlgebra/LinAlgOpContext.h>
#include <utils/MemorySpaceType.h>
#include <utils/TypeConfig.h>
#include <map>
#include <memory>
#include <string>

namespace dftefe
{
  namespace ksdft
  {
    /**
     * @brief The Kohn-Sham problem built on a basis: the overlap operator,
     * the one its inverse is built from, and that inverse, one of each per
     * k-point. Defined in KSDFTSetup.cpp, so deal.II stays out of here.
     */
    template <typename ValueTypeElectrostaticsCoeff,
              typename ValueTypeElectrostaticsBasis,
              typename ValueTypeWaveFunctionCoeff,
              typename ValueTypeWaveFunctionBasis,
              utils::MemorySpace memorySpace,
              size_type          dim>
    class KSDFTSetup
    {
    public:
      /**
       * @brief Builds the Kohn-Sham problem on @p basisSetup, which must
       * have been reinit'd.
       */
      KSDFTSetup(const SCFParameters &                    scfParams,
                 const EigenSolverParameters &            eigenSolverParams,
                 const XCParameters &                     xcParams,
                 const electrostatics::PoissonParameters &poissonParams,
                 const bool                               isPseudopotential,
                 const SpinMode                           spinMode,
                 const atoms::AtomicSystemSetup &         atomicSystem,
                 const basis::BasisSetup<ValueTypeElectrostaticsCoeff,
                                         ValueTypeElectrostaticsBasis,
                                         ValueTypeWaveFunctionCoeff,
                                         ValueTypeWaveFunctionBasis,
                                         memorySpace,
                                         dim> &           basisSetup,
                 std::shared_ptr<linearAlgebra::LinAlgOpContext<memorySpace>>
                   linAlgOpContext);

      ~KSDFTSetup() = default;

      /**
       * @brief The Kohn-Sham problem, ready to be solved.
       */
      KohnShamDFT<ValueTypeElectrostaticsCoeff,
                  ValueTypeElectrostaticsBasis,
                  ValueTypeWaveFunctionCoeff,
                  ValueTypeWaveFunctionBasis,
                  memorySpace,
                  dim> &
      getKohnShamDFT() const;

    private:
      // these outlive the constructor, since KohnShamDFT holds references
      // to them rather than copies
      std::shared_ptr<const atoms::AtomSuperpositionFunction<memorySpace>>
        d_electronicChargeDensityFunction;
      std::shared_ptr<const atoms::AtomSuperpositionFunction<memorySpace>>
        d_totalElectroPotentialFunction;
      std::shared_ptr<const utils::ScalarSpatialFunctionReal>
        d_externalPotentialFunction;

      std::shared_ptr<KohnShamDFT<ValueTypeElectrostaticsCoeff,
                                  ValueTypeElectrostaticsBasis,
                                  ValueTypeWaveFunctionCoeff,
                                  ValueTypeWaveFunctionBasis,
                                  memorySpace,
                                  dim>>
        d_kohnShamDFT;
    };

  } // end of namespace ksdft
} // end of namespace dftefe

#endif // dftefeKSDFTSetup_h
