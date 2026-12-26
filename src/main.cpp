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


#include <deal.II/base/multithread_info.h>
#include <basis/BasisParameters.h>
#include <ksdft/KSAttributes.h>
#include <ksdft/RunKohnShamDFT.h>
#include <utils/ConditionalOStream.h>
#include <utils/Exceptions.h>
#include <utils/JsonReader.h>
#include <utils/MPITypes.h>
#include <utils/MPIWrapper.h>
#include <utils/MemorySpaceType.h>
#include <utils/TypeConfig.h>
#include <complex>
#include <cstdlib>
#include <iostream>
#include <string>

#ifdef DFTEFE_WITH_DEVICE
#  include <utils/DeviceUtils.h>
#endif

namespace
{
  const dftefe::size_type dim = 3;
} // end of anonymous namespace

int
main(int argc, char **argv)
{
  // one thread per MPI rank inside deal.II, as DFT-FE does: with no TBB
  // it would otherwise size its pool to every core of the node
  dealii::MultithreadInfo::set_thread_limit(1);
  using namespace dftefe;

  int mpiInitFlag = 0;
  utils::mpi::MPIInitialized(&mpiInitFlag);
  if (!mpiInitFlag)
    utils::mpi::MPIInit(NULL, NULL);

  utils::mpi::MPIComm comm = utils::mpi::MPICommWorld;

  int rank;
  utils::mpi::MPICommRank(comm, &rank);
  int numProcs;
  utils::mpi::MPICommSize(comm, &numProcs);

  utils::ConditionalOStream rootCout(std::cout);
  rootCout.setCondition(rank == 0);

#ifdef DFTEFE_WITH_DEVICE
  rootCout << "DFT-EFE with GPU support, " << std::flush;
#  ifdef DFTEFE_WITH_DEVICE_LANG_CUDA
  rootCout << "using CUDA, " << std::flush;
#  elif DFTEFE_WITH_DEVICE_LANG_HIP
  rootCout << "using HIP, " << std::flush;
#  endif
#  ifdef DFTEFE_WITH_DEVICE_AWARE_MPI
  rootCout << "with device-aware MPI support, " << std::flush;
#  endif
  rootCout << "\n";
#endif

  utils::throwException(argc == 2,
                        "dft-efe takes one argument, the parameter file: "
                        "dft-efe param.json");

  utils::throwException(getenv("DFTEFE_PATH") != nullptr,
                        "DFTEFE_PATH is not set in the environment. Set it "
                        "to the root of the dft-efe source tree.");

  const std::string parameterFileName = argv[1];
  rootCout << "Reading parameter file: " << parameterFileName << "\n";
  rootCout << "Number of processes: " << numProcs << "\n";

  // a relative path in the file resolves against the directory holding
  // it, so a case directory is self contained and movable
  const size_type   lastSlash     = parameterFileName.find_last_of('/');
  const std::string baseDirectory = lastSlash == std::string::npos ?
                                      "" :
                                      parameterFileName.substr(0, lastSlash);

  const utils::JsonReader json(parameterFileName);

  const std::string dataType        = json.getString("Mode/dataType");
  const std::string calculationType = json.getString("Mode/calculationType");
  const std::string spinModeName    = json.getString("Mode/spinMode");
  const std::string memorySpaceName = json.getString("Mode/memorySpace");

  utils::throwException(dataType == "real" || dataType == "complex",
                        "Unknown \"Mode/dataType\" \"" + dataType +
                          "\". Expected real or complex.");

  utils::throwException(calculationType == "ae" || calculationType == "psp",
                        "Unknown \"Mode/calculationType\" \"" +
                          calculationType + "\". Expected ae or psp.");

  utils::throwException(memorySpaceName == "host" ||
                          memorySpaceName == "device",
                        "Unknown \"Mode/memorySpace\" \"" + memorySpaceName +
                          "\". Expected host or device.");

  const bool isDevice = memorySpaceName == "device";

#ifndef DFTEFE_WITH_DEVICE
  utils::throwException(!isDevice,
                        "\"Mode/memorySpace\" is device, but this build has "
                        "no GPU support. Rebuild with ENABLE_GPU=ON, or set "
                        "it to host.");
#endif

  ksdft::SpinMode spinMode = ksdft::SpinMode::Unpolarized;
  if (spinModeName == "Collinear")
    spinMode = ksdft::SpinMode::Collinear;
  else if (spinModeName == "NonCollinear")
    spinMode = ksdft::SpinMode::NonCollinear;
  else
    utils::throwException(spinModeName == "Unpolarized",
                          "Unknown \"Mode/spinMode\" \"" + spinModeName +
                            "\". Expected Unpolarized, Collinear or "
                            "NonCollinear.");

  const bool isPseudopotential = calculationType == "psp";

  // The classical shape functions are real whatever the coefficients are,
  // while an enriched basis carries the phase and so follows them.
  basis::BasisParameters basisParams;
  basis::readBasisParameters(json, basisParams);

  if (isDevice)
    {
#ifdef DFTEFE_WITH_DEVICE
      // the device is set up here rather than at startup, so that a host
      // run from a GPU build needs no GPU on the node
      utils::DeviceUtils::setupDevice(rank);

      if (dataType == "real")
        ksdft::runKohnShamDFT<double,
                              double,
                              double,
                              double,
                              utils::MemorySpace::DEVICE,
                              dim>(
          json, baseDirectory, isPseudopotential, spinMode, comm);
      else if (basisParams.basisType == basis::BasisType::CFE)
        ksdft::runKohnShamDFT<double,
                              double,
                              std::complex<double>,
                              double,
                              utils::MemorySpace::DEVICE,
                              dim>(
          json, baseDirectory, isPseudopotential, spinMode, comm);
      else
        ksdft::runKohnShamDFT<double,
                              double,
                              std::complex<double>,
                              std::complex<double>,
                              utils::MemorySpace::DEVICE,
                              dim>(
          json, baseDirectory, isPseudopotential, spinMode, comm);
#endif
    }
  else
    {
      if (dataType == "real")
        ksdft::runKohnShamDFT<double,
                              double,
                              double,
                              double,
                              utils::MemorySpace::HOST,
                              dim>(
          json, baseDirectory, isPseudopotential, spinMode, comm);
      else if (basisParams.basisType == basis::BasisType::CFE)
        ksdft::runKohnShamDFT<double,
                              double,
                              std::complex<double>,
                              double,
                              utils::MemorySpace::HOST,
                              dim>(
          json, baseDirectory, isPseudopotential, spinMode, comm);
      else
        ksdft::runKohnShamDFT<double,
                              double,
                              std::complex<double>,
                              std::complex<double>,
                              utils::MemorySpace::HOST,
                              dim>(
          json, baseDirectory, isPseudopotential, spinMode, comm);
    }

  int mpiFinalFlag = 0;
  utils::mpi::MPIFinalized(&mpiFinalFlag);
  if (!mpiFinalFlag)
    utils::mpi::MPIFinalize();

  return 0;
}
