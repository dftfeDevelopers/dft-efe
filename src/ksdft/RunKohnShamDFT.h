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


#ifndef dftefeRunKohnShamDFT_h
#define dftefeRunKohnShamDFT_h

#include <ksdft/KSAttributes.h>
#include <utils/JsonReader.h>
#include <utils/MPITypes.h>
#include <utils/MemorySpaceType.h>
#include <utils/TypeConfig.h>
#include <string>

namespace dftefe
{
  namespace ksdft
  {
    /**
     * @brief Read every parameter group of @p json, build the atomic
     * system, the basis and the Kohn-Sham problem on it, and solve. The
     * three arguments beside @p json are the "Mode" group, which src/
     * main.cpp reads to pick this instantiation.
     *
     * @param baseDirectory the directory holding the parameter file, which
     * a relative path in it resolves against.
     */
    template <typename ValueTypeElectrostaticsCoeff,
              typename ValueTypeElectrostaticsBasis,
              typename ValueTypeWaveFunctionCoeff,
              typename ValueTypeWaveFunctionBasis,
              utils::MemorySpace memorySpace,
              size_type          dim>
    void
    runKohnShamDFT(const utils::JsonReader &  json,
                   const std::string &        baseDirectory,
                   const bool                 isPseudopotential,
                   const SpinMode             spinMode,
                   const utils::mpi::MPIComm &comm);

  } // end of namespace ksdft
} // end of namespace dftefe

#endif // dftefeRunKohnShamDFT_h
