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
 * @author Sambit Das.
 */

#include <utils/MPICommunicatorP2P.h>
#include <utils/DiscontiguousDataOperations.h>
#include <utils/Exceptions.h>
#include <utils/MPIErrorCodeHandler.h>
#include <iostream>


namespace dftefe
{
  namespace utils
  {
    namespace mpi
    {
      template <typename ValueType, dftefe::utils::MemorySpace memorySpace>
      void
      MPICommunicatorP2P<ValueType, memorySpace>::reclaimPendingRequests(
        bool &                   inFlight,
        std::vector<MPIRequest> &requests,
        const std::string &      opName)
      {
        if (!inFlight)
          return;

        inFlight = false;

        std::string errMsg =
          "An MPICommunicatorP2P was destroyed with an outstanding " + opName +
          " operation: " + opName + "Begin() was called without a matching " +
          opName +
          "End(). An unmatched Begin() leaks its MPI_Request objects, which "
          "are drawn from a finite pool inside the MPI implementation.";

#ifdef DFTEFE_WITH_MPI
        // Nothing can be done through MPI once it has been torn down.
        int mpiFinalized = 0;
        MPIFinalized(&mpiFinalized);
        if (mpiFinalized == 0)
          {
            int rank = -1;
            MPICommRank(d_mpiCommunicator, &rank);
            errMsg = "Rank " + std::to_string(rank) + ": " + errMsg;

            // complete the requests before reporting, so that they are handed
            // back to the MPI implementation rather than leaked
            if (requests.size() > 0)
              MPIWaitall(requests.size(), requests.data(), MPIStatusesIgnore);
          }
        else
          errMsg += " MPI was already finalized, so the pending requests could "
                    "not be completed.";
#endif // DFTEFE_WITH_MPI

        // Reported and not thrown: a destructor is implicitly noexcept, and it
        // is routinely run while another exception is unwinding the stack,
        // where throwing would call std::terminate and discard the original
        // error. The unmatched Begin()/End() is caught by the checks in those
        // functions; this is only the backstop for an object that is destroyed
        // between the two.
        std::cerr << "[dftefe] " << errMsg << std::endl;
      }

      template <typename ValueType, dftefe::utils::MemorySpace memorySpace>
      MPICommunicatorP2P<ValueType, memorySpace>::~MPICommunicatorP2P()
      {
        // Note: completing the requests here can block if the peer never posts
        // the matching operation. That is preferable to the alternatives:
        // MPIRequestFree on an active receive would leave MPI writing into
        // buffers that are about to be destroyed, and abandoning the requests
        // exhausts the MPI implementation's request pool over time.
        reclaimPendingRequests(d_updateGhostValuesInFlight,
                               d_requestsUpdateGhostValues,
                               "updateGhostValues");
        reclaimPendingRequests(d_accumulateAddLocallyOwnedInFlight,
                               d_requestsAccumulateAddLocallyOwned,
                               "accumulateAddLocallyOwned");
        reclaimPendingRequests(d_accumulateInsertLocallyOwnedInFlight,
                               d_requestsAccumulateInsertLocallyOwned,
                               "accumulateInsertLocallyOwned");
      }

      template <typename ValueType, dftefe::utils::MemorySpace memorySpace>
      MPICommunicatorP2P<ValueType, memorySpace>::MPICommunicatorP2P(
        std::shared_ptr<const MPIPatternP2P<memorySpace>> mpiPatternP2P,
        const size_type                                   blockSize,
        std::function<utils::deviceStream_t()>            getStream)
        : d_mpiPatternP2P(mpiPatternP2P)
        , d_blockSize(blockSize)
        , d_getStream(getStream)
        , d_commPrecision(communicationPrecision::standard)
        , d_updateGhostValuesInFlight(false)
        , d_accumulateAddLocallyOwnedInFlight(false)
        , d_accumulateInsertLocallyOwnedInFlight(false)
      {
        d_commProtocol    = communicationProtocol::mpiHost;
        d_mpiCommunicator = d_mpiPatternP2P->mpiCommunicator();
#if defined(DFTEFE_WITH_DEVICE) && defined(DFTEFE_WITH_DEVICE_AWARE_MPI)
        if (memorySpace == MemorySpace::DEVICE)
          d_commProtocol = communicationProtocol::mpiDevice;
#endif
        d_targetDataBuffer.resize(
          d_mpiPatternP2P->getOwnedLocalIndicesForTargetProcs().size() *
            blockSize,
          0.0);
        d_ghostDataBuffer.resize((d_mpiPatternP2P->localGhostSize()) *
                                   blockSize,
                                 0.0);
        d_requestsUpdateGhostValues.resize(
          d_mpiPatternP2P->getGhostProcIds().size() +
          d_mpiPatternP2P->getTargetProcIds().size());
        d_requestsAccumulateAddLocallyOwned.resize(
          d_mpiPatternP2P->getGhostProcIds().size() +
          d_mpiPatternP2P->getTargetProcIds().size());
        d_requestsAccumulateInsertLocallyOwned.resize(
          d_mpiPatternP2P->getGhostProcIds().size() +
          d_mpiPatternP2P->getTargetProcIds().size());

#if defined(DFTEFE_WITH_DEVICE)
        if constexpr (memorySpace == MemorySpace::DEVICE)
          if (d_commProtocol == communicationProtocol::mpiHost)
            {
              d_ghostDataCopyHostPinned.resize(
                d_mpiPatternP2P->localGhostSize() * blockSize, 0.0);
              d_sendRecvBufferHostPinned.resize(
                d_mpiPatternP2P->getOwnedLocalIndicesForTargetProcs().size() *
                  blockSize,
                0.0);
            }
#endif // defined(DFTEFE_WITH_DEVICE)
      }

      template <typename ValueType, dftefe::utils::MemorySpace memorySpace>
      void
      MPICommunicatorP2P<ValueType, memorySpace>::setCommunicationPrecision(
        communicationPrecision precision)
      {
        // Prevents explicit reduction of precision to FP32 or BF16 when running
        // on CPUs
        if constexpr (memorySpace == MemorySpace::HOST)
          return;
        if (d_commPrecision == precision)
          return;
        d_commPrecision = precision;
        if (precision == communicationPrecision::standard)
          {
            if (d_targetDataBuffer.size() !=
                d_mpiPatternP2P->getOwnedLocalIndicesForTargetProcs().size() *
                  d_blockSize)
              d_targetDataBuffer.resize(
                d_mpiPatternP2P->getOwnedLocalIndicesForTargetProcs().size() *
                  d_blockSize,
                0.0);

#ifdef DFTEFE_WITH_DEVICE
            if constexpr (memorySpace == MemorySpace::DEVICE)
              if (d_commProtocol == communicationProtocol::mpiHost)
                {
                  if (d_ghostDataCopyHostPinned.size() !=
                      d_mpiPatternP2P->localGhostSize() * d_blockSize)
                    d_ghostDataCopyHostPinned.resize(
                      d_mpiPatternP2P->localGhostSize() * d_blockSize, 0.0);

                  if (d_sendRecvBufferHostPinned.size() !=
                      d_mpiPatternP2P->getOwnedLocalIndicesForTargetProcs()
                          .size() *
                        d_blockSize)
                    d_sendRecvBufferHostPinned.resize(
                      d_mpiPatternP2P->getOwnedLocalIndicesForTargetProcs()
                          .size() *
                        d_blockSize,
                      0.0);
                }
#endif
          }
        else
          {
            throwException(
              false,
              "Only Standard Precision Communication Implemented in DFTEFE.");
          }
      }

      template <typename ValueType, dftefe::utils::MemorySpace memorySpace>
      void
      MPICommunicatorP2P<ValueType, memorySpace>::updateGhostValues(
        MemoryStorage<ValueType, memorySpace> &dataArray,
        const size_type                        communicationChannel)
      {
#ifdef DFTEFE_WITH_MPI
        updateGhostValuesBegin(dataArray, communicationChannel);
        updateGhostValuesEnd(dataArray);
#endif // DFTEFE_WITH_MPI
      }

      template <typename ValueType, dftefe::utils::MemorySpace memorySpace>
      void
      MPICommunicatorP2P<ValueType, memorySpace>::updateGhostValuesBegin(
        MemoryStorage<ValueType, memorySpace> &dataArray,
        const size_type                        communicationChannel)
      {
#ifdef DFTEFE_WITH_MPI
        throwException<LogicError>(
          !d_updateGhostValuesInFlight,
          "updateGhostValuesBegin() was called on an MPICommunicatorP2P that "
          "already has an outstanding updateGhostValues operation. The two "
          "calls share the same set of MPI_Request handles, so the requests "
          "of the earlier call would be overwritten and leaked. Call "
          "updateGhostValuesEnd() before starting the next one.");

        d_updateGhostValuesInFlight = true;

        // initiate non-blocking receives from ghost processors
        if (d_commPrecision == communicationPrecision::standard)
          {
            ValueType *recvArrayStartPtr = d_ghostDataBuffer.begin();

#  ifdef DFTEFE_WITH_DEVICE
            if constexpr (memorySpace == MemorySpace::DEVICE)
              {
                if (d_commProtocol == communicationProtocol::mpiHost)
                  recvArrayStartPtr = d_ghostDataCopyHostPinned.begin();
                deviceError_t err = dftefe::utils::deviceSynchronize();
                DEVICE_API_CHECK(err);
              }
#  endif // defined(DFTEFE_WITH_DEVICE)

            for (size_type i = 0;
                 i < (d_mpiPatternP2P->getGhostProcIds()).size();
                 ++i)
              {
#  if defined(DFTEFE_WITH_DEVICE) && !defined(DFTEFE_WITH_DEVICE_AWARE_MPI)
                const int err = MPIIrecv<MemorySpace::HOST_PINNED>(
                  recvArrayStartPtr,
                  (d_mpiPatternP2P->getGhostLocalIndicesRanges()
                     .data()[2 * i + 1] -
                   d_mpiPatternP2P->getGhostLocalIndicesRanges()
                     .data()[2 * i]) *
                    d_blockSize * sizeof(ValueType),
                  MPIByte,
                  d_mpiPatternP2P->getGhostProcIds().data()[i],
                  static_cast<size_type>(
                    MPITags::MPI_P2P_COMMUNICATOR_SCATTER_TAG) +
                    communicationChannel,
                  d_mpiCommunicator,
                  &d_requestsUpdateGhostValues[i]);
#  else
                const int err = MPIIrecv<memorySpace>(
                  recvArrayStartPtr,
                  (d_mpiPatternP2P->getGhostLocalIndicesRanges()
                     .data()[2 * i + 1] -
                   d_mpiPatternP2P->getGhostLocalIndicesRanges()
                     .data()[2 * i]) *
                    d_blockSize * sizeof(ValueType),
                  MPIByte,
                  d_mpiPatternP2P->getGhostProcIds().data()[i],
                  static_cast<size_type>(
                    MPITags::MPI_P2P_COMMUNICATOR_SCATTER_TAG) +
                    communicationChannel,
                  d_mpiCommunicator,
                  &d_requestsUpdateGhostValues[i]);
#  endif


                const std::pair<bool, std::string> isSuccessAndMessage =
                  MPIErrorCodeHandler::getIsSuccessAndMessage(err);
                throwException(isSuccessAndMessage.first,
                               isSuccessAndMessage.second);

                recvArrayStartPtr +=
                  (d_mpiPatternP2P->getGhostLocalIndicesRanges()
                     .data()[2 * i + 1] -
                   d_mpiPatternP2P->getGhostLocalIndicesRanges()
                     .data()[2 * i]) *
                  d_blockSize;
              }

            // gather locally owned entries into a contiguous send buffer
            const size_type *ownedLocalIndicesForTargetProcsPtr =
              (d_mpiPatternP2P->getOwnedLocalIndicesForTargetProcs()).data();

            const size_type numTotalOwnedIndicesForTargetProcs =
              d_mpiPatternP2P->getTotalOwnedIndicesForTargetProcs();

            DiscontiguousDataOperations<ValueType, memorySpace>::
              copyFromDiscontiguousMemory(dataArray.data(),
                                          d_targetDataBuffer.data(),
                                          ownedLocalIndicesForTargetProcsPtr,
                                          numTotalOwnedIndicesForTargetProcs,
                                          d_blockSize,
                                          d_getStream());

            // initiate non-blocking sends to target processors
            ValueType *sendArrayStartPtr = d_targetDataBuffer.begin();

#  ifdef DFTEFE_WITH_DEVICE
            if constexpr (memorySpace == MemorySpace::DEVICE)
              {
                deviceError_t err = dftefe::utils::deviceSynchronize();
                DEVICE_API_CHECK(err);
                if (d_commProtocol == communicationProtocol::mpiHost)
                  {
                    MemoryTransfer<MemorySpace::HOST_PINNED, memorySpace>
                      memoryTransfer;
                    memoryTransfer.copy(d_sendRecvBufferHostPinned.size(),
                                        d_sendRecvBufferHostPinned.begin(),
                                        d_targetDataBuffer.begin());

                    sendArrayStartPtr = d_sendRecvBufferHostPinned.begin();
                  }
              }
#  endif // defined(DFTEFE_WITH_DEVICE)

            for (size_type i = 0;
                 i < (d_mpiPatternP2P->getTargetProcIds()).size();
                 ++i)
              {
#  if defined(DFTEFE_WITH_DEVICE) && !defined(DFTEFE_WITH_DEVICE_AWARE_MPI)
                const int err = MPIIsend<MemorySpace::HOST_PINNED>(
                  sendArrayStartPtr,
                  d_mpiPatternP2P->getNumOwnedIndicesForTargetProcs()
                      .data()[i] *
                    d_blockSize * sizeof(ValueType),
                  MPIByte,
                  d_mpiPatternP2P->getTargetProcIds().data()[i],
                  static_cast<size_type>(
                    MPITags::MPI_P2P_COMMUNICATOR_SCATTER_TAG) +
                    communicationChannel,

                  d_mpiCommunicator,
                  &d_requestsUpdateGhostValues
                    [d_mpiPatternP2P->getGhostProcIds().size() + i]);
#  else
                const int err = MPIIsend<memorySpace>(
                  sendArrayStartPtr,
                  d_mpiPatternP2P->getNumOwnedIndicesForTargetProcs()
                      .data()[i] *
                    d_blockSize * sizeof(ValueType),
                  MPIByte,
                  d_mpiPatternP2P->getTargetProcIds().data()[i],
                  static_cast<size_type>(
                    MPITags::MPI_P2P_COMMUNICATOR_SCATTER_TAG) +
                    communicationChannel,

                  d_mpiCommunicator,
                  &d_requestsUpdateGhostValues
                    [d_mpiPatternP2P->getGhostProcIds().size() + i]);
#  endif


                const std::pair<bool, std::string> isSuccessAndMessage =
                  MPIErrorCodeHandler::getIsSuccessAndMessage(err);
                throwException(isSuccessAndMessage.first,
                               isSuccessAndMessage.second);

                sendArrayStartPtr +=
                  d_mpiPatternP2P->getNumOwnedIndicesForTargetProcs()
                    .data()[i] *
                  d_blockSize;
              }
          }
        else
          {
            throwException(
              false,
              "Only Standard Precision Communication Implemented in DFTEFE.");
          }
#endif // DFTEFE_WITH_MPI
      }


      template <typename ValueType, dftefe::utils::MemorySpace memorySpace>
      void
      MPICommunicatorP2P<ValueType, memorySpace>::updateGhostValuesEnd(
        MemoryStorage<ValueType, memorySpace> &dataArray)
      {
#ifdef DFTEFE_WITH_MPI
        throwException<LogicError>(
          d_updateGhostValuesInFlight,
          "updateGhostValuesEnd() was called without a matching "
          "updateGhostValuesBegin().");

        // wait for all send and recv requests to be completed
        if (d_requestsUpdateGhostValues.size() > 0)
          {
            const int err = MPIWaitall(d_requestsUpdateGhostValues.size(),
                                       d_requestsUpdateGhostValues.data(),
                                       MPIStatusesIgnore);
            const std::pair<bool, std::string> isSuccessAndMessage =
              MPIErrorCodeHandler::getIsSuccessAndMessage(err);
            throwException(isSuccessAndMessage.first,
                           isSuccessAndMessage.second);
          }
        if (d_commPrecision == communicationPrecision::standard)
          {
#  ifdef DFTEFE_WITH_DEVICE
            if constexpr (memorySpace == MemorySpace::DEVICE)
              {
                if (d_commProtocol == communicationProtocol::mpiHost)
                  {
                    MemoryTransfer<memorySpace, MemorySpace::HOST_PINNED>
                      memoryTransfer;
                    memoryTransfer.copy(d_ghostDataCopyHostPinned.size(),
                                        d_ghostDataBuffer.data(),
                                        d_ghostDataCopyHostPinned.data());
                  }
              }
#  endif // defined(DFTEFE_WITH_DEVICE)

            // Copy ghost buffer receieved to the ghost part of the data.
            // Set the starting reference of the destination to the ghost part
            // of the data. NOTE: It assumes that the ghost part of data follows
            // the owned part
            ValueType *dataGhostPtr =
              dataArray.data() +
              d_mpiPatternP2P->localOwnedSize() * d_blockSize;
            const size_type *ghostLocalIndicesForGhostProcsPtr =
              (d_mpiPatternP2P->getGhostLocalIndicesForGhostProcs()).data();

            const size_type numGhostIndices = d_mpiPatternP2P->localGhostSize();

            DiscontiguousDataOperations<ValueType, memorySpace>::
              copyToDiscontiguousMemory(d_ghostDataBuffer.data(),
                                        dataGhostPtr,
                                        ghostLocalIndicesForGhostProcsPtr,
                                        numGhostIndices,
                                        d_blockSize,
                                        d_getStream());
          }
        else
          {
            throwException(
              false,
              "Only Standard Precision Communication Implemented in DFTEFE.");
          }
// #  ifdef DFTEFE_WITH_DEVICE
//         if constexpr (memorySpace == MemorySpace::DEVICE)
//           dftefe::utils::deviceSynchronize();
// #  endif
        d_updateGhostValuesInFlight = false;
#endif // DFTEFE_WITH_MPI
      }


      template <typename ValueType, dftefe::utils::MemorySpace memorySpace>
      void
      MPICommunicatorP2P<ValueType, memorySpace>::accumulateAddLocallyOwned(
        MemoryStorage<ValueType, memorySpace> &dataArray,
        const size_type                        communicationChannel)
      {
        accumulateAddLocallyOwnedBegin(dataArray, communicationChannel);
        accumulateAddLocallyOwnedEnd(dataArray);
      }

      template <typename ValueType, dftefe::utils::MemorySpace memorySpace>
      void
      MPICommunicatorP2P<ValueType, memorySpace>::
        accumulateAddLocallyOwnedBegin(
          MemoryStorage<ValueType, memorySpace> &dataArray,
          const size_type                        communicationChannel)
      {
#ifdef DFTEFE_WITH_MPI
        throwException<LogicError>(
          !d_accumulateAddLocallyOwnedInFlight,
          "accumulateAddLocallyOwnedBegin() was called on an "
          "MPICommunicatorP2P that already has an outstanding "
          "accumulateAddLocallyOwned operation. The two calls share the same "
          "set of MPI_Request handles, so the requests of the earlier call "
          "would be overwritten and leaked. Call "
          "accumulateAddLocallyOwnedEnd() before starting the next one.");

        d_accumulateAddLocallyOwnedInFlight = true;

        // initiate non-blocking receives from target processors
        if (d_commPrecision == communicationPrecision::standard)
          {
            ValueType *recvArrayStartPtr = d_targetDataBuffer.begin();
#  ifdef DFTEFE_WITH_DEVICE
            if constexpr (memorySpace == MemorySpace::DEVICE)
              {
                if (d_commProtocol == communicationProtocol::mpiHost)
                  recvArrayStartPtr = d_sendRecvBufferHostPinned.begin();
                deviceError_t err = dftefe::utils::deviceSynchronize();
                DEVICE_API_CHECK(err);
              }
#  endif // defined(DFTEFE_WITH_DEVICE)

            for (size_type i = 0;
                 i < (d_mpiPatternP2P->getTargetProcIds()).size();
                 ++i)
              {
#  if defined(DFTEFE_WITH_DEVICE) && !defined(DFTEFE_WITH_DEVICE_AWARE_MPI)
                const int err = MPIIrecv<MemorySpace::HOST_PINNED>(
                  recvArrayStartPtr,
                  d_mpiPatternP2P->getNumOwnedIndicesForTargetProcs()
                      .data()[i] *
                    d_blockSize * sizeof(ValueType),
                  MPIByte,
                  d_mpiPatternP2P->getTargetProcIds().data()[i],
                  static_cast<size_type>(
                    MPITags::MPI_P2P_COMMUNICATOR_GATHER_TAG) +
                    communicationChannel,
                  d_mpiCommunicator,
                  &d_requestsAccumulateAddLocallyOwned[i]);
#  else
                const int err = MPIIrecv<memorySpace>(
                  recvArrayStartPtr,
                  d_mpiPatternP2P->getNumOwnedIndicesForTargetProcs()
                      .data()[i] *
                    d_blockSize * sizeof(ValueType),
                  MPIByte,
                  d_mpiPatternP2P->getTargetProcIds().data()[i],
                  static_cast<size_type>(
                    MPITags::MPI_P2P_COMMUNICATOR_GATHER_TAG) +
                    communicationChannel,
                  d_mpiCommunicator,
                  &d_requestsAccumulateAddLocallyOwned[i]);
#  endif

                const std::pair<bool, std::string> isSuccessAndMessage =
                  MPIErrorCodeHandler::getIsSuccessAndMessage(err);
                throwException(isSuccessAndMessage.first,
                               isSuccessAndMessage.second);


                recvArrayStartPtr +=
                  d_mpiPatternP2P->getNumOwnedIndicesForTargetProcs()
                    .data()[i] *
                  d_blockSize;
              }


            // Gather ghost data into send buffer,
            // Set the starting reference of the source data to the ghost part
            // of the data. NOTE: It assumes that the ghost part of data follows
            // the owned part.
            const ValueType *dataGhostPtr =
              dataArray.data() +
              d_mpiPatternP2P->localOwnedSize() * d_blockSize;

            const size_type *ghostLocalIndicesForGhostProcsPtr =
              (d_mpiPatternP2P->getGhostLocalIndicesForGhostProcs()).data();

            const size_type numGhostIndices = d_mpiPatternP2P->localGhostSize();

            DiscontiguousDataOperations<ValueType, memorySpace>::
              copyFromDiscontiguousMemory(dataGhostPtr,
                                          d_ghostDataBuffer.data(),
                                          ghostLocalIndicesForGhostProcsPtr,
                                          numGhostIndices,
                                          d_blockSize,
                                          d_getStream());

            // initiate non-blocking sends to ghost processors
            ValueType *sendArrayStartPtr = d_ghostDataBuffer.data();

#  ifdef DFTEFE_WITH_DEVICE
            if constexpr (memorySpace == MemorySpace::DEVICE)
              {
                if (d_commProtocol == communicationProtocol::mpiHost)
                  {
                    MemoryTransfer<MemorySpace::HOST_PINNED, memorySpace>
                      memoryTransfer;
                    memoryTransfer.copy(d_ghostDataCopyHostPinned.size(),
                                        d_ghostDataCopyHostPinned.begin(),
                                        d_ghostDataBuffer.begin());

                    sendArrayStartPtr = d_ghostDataCopyHostPinned.begin();
                  }
              }
#  endif // defined(DFTEFE_WITH_DEVICE)

            for (size_type i = 0;
                 i < (d_mpiPatternP2P->getGhostProcIds()).size();
                 ++i)
              {
#  if defined(DFTEFE_WITH_DEVICE) && !defined(DFTEFE_WITH_DEVICE_AWARE_MPI)
                const int err = MPIIsend<MemorySpace::HOST_PINNED>(
                  sendArrayStartPtr,
                  (d_mpiPatternP2P->getGhostLocalIndicesRanges()
                     .data()[2 * i + 1] -
                   d_mpiPatternP2P->getGhostLocalIndicesRanges()
                     .data()[2 * i]) *
                    d_blockSize * sizeof(ValueType),
                  MPIByte,
                  d_mpiPatternP2P->getGhostProcIds().data()[i],
                  static_cast<size_type>(
                    MPITags::MPI_P2P_COMMUNICATOR_GATHER_TAG) +
                    communicationChannel,
                  d_mpiCommunicator,
                  &d_requestsAccumulateAddLocallyOwned
                    [(d_mpiPatternP2P->getTargetProcIds()).size() + i]);
#  else
                const int err = MPIIsend<memorySpace>(
                  sendArrayStartPtr,
                  (d_mpiPatternP2P->getGhostLocalIndicesRanges()
                     .data()[2 * i + 1] -
                   d_mpiPatternP2P->getGhostLocalIndicesRanges()
                     .data()[2 * i]) *
                    d_blockSize * sizeof(ValueType),
                  MPIByte,
                  d_mpiPatternP2P->getGhostProcIds().data()[i],
                  static_cast<size_type>(
                    MPITags::MPI_P2P_COMMUNICATOR_GATHER_TAG) +
                    communicationChannel,
                  d_mpiCommunicator,
                  &d_requestsAccumulateAddLocallyOwned
                    [(d_mpiPatternP2P->getTargetProcIds()).size() + i]);
#  endif


                const std::pair<bool, std::string> isSuccessAndMessage =
                  MPIErrorCodeHandler::getIsSuccessAndMessage(err);
                throwException(isSuccessAndMessage.first,
                               isSuccessAndMessage.second);

                sendArrayStartPtr +=
                  (d_mpiPatternP2P->getGhostLocalIndicesRanges()
                     .data()[2 * i + 1] -
                   d_mpiPatternP2P->getGhostLocalIndicesRanges()
                     .data()[2 * i]) *
                  d_blockSize;
              }
          }
        else
          {
            throwException(
              false,
              "Only Standard Precision Communication Implemented in DFTEFE.");
          }
#endif // DFTEFE_WITH_MPI
      }


      template <typename ValueType, dftefe::utils::MemorySpace memorySpace>
      void
      MPICommunicatorP2P<ValueType, memorySpace>::accumulateAddLocallyOwnedEnd(
        MemoryStorage<ValueType, memorySpace> &dataArray)
      {
#ifdef DFTEFE_WITH_MPI
        throwException<LogicError>(
          d_accumulateAddLocallyOwnedInFlight,
          "accumulateAddLocallyOwnedEnd() was called without a matching "
          "accumulateAddLocallyOwnedBegin().");

        // wait for all send and recv requests to be completed
        if (d_requestsAccumulateAddLocallyOwned.size() > 0)
          {
            const int err =
              MPIWaitall(d_requestsAccumulateAddLocallyOwned.size(),
                         d_requestsAccumulateAddLocallyOwned.data(),
                         MPIStatusesIgnore);

            const std::pair<bool, std::string> isSuccessAndMessage =
              MPIErrorCodeHandler::getIsSuccessAndMessage(err);
            throwException(isSuccessAndMessage.first,
                           isSuccessAndMessage.second);
          }
        if (d_commPrecision == communicationPrecision::standard)
          {
#  ifdef DFTEFE_WITH_DEVICE
            if constexpr (memorySpace == MemorySpace::DEVICE)
              if (d_commProtocol == communicationProtocol::mpiHost)
                {
                  MemoryTransfer<memorySpace, MemorySpace::HOST_PINNED>
                    memoryTransfer;
                  memoryTransfer.copy(d_sendRecvBufferHostPinned.size(),
                                      d_targetDataBuffer.data(),
                                      d_sendRecvBufferHostPinned.data());
                }
#  endif // defined(DFTEFE_WITH_DEVICE)

            // accumulate add into locally owned entries from recv buffer
            const size_type *ownedLocalIndicesForTargetProcsPtr =
              (d_mpiPatternP2P->getOwnedLocalIndicesForTargetProcs()).data();

            const size_type numTotalOwnedIndicesForTargetProcs =
              d_mpiPatternP2P->getTotalOwnedIndicesForTargetProcs();

            DiscontiguousDataOperations<ValueType, memorySpace>::
              addToDiscontiguousMemory(d_targetDataBuffer.data(),
                                       dataArray.data(),
                                       ownedLocalIndicesForTargetProcsPtr,
                                       numTotalOwnedIndicesForTargetProcs,
                                       d_blockSize,
                                       d_getStream());
          }
        else
          {
            throwException(
              false,
              "Only Standard Precision Communication Implemented in DFTEFE.");
          }
#  ifdef DFTEFE_WITH_DEVICE
        if constexpr (memorySpace == MemorySpace::DEVICE)
          {
            deviceError_t err = dftefe::utils::deviceSynchronize();
            DEVICE_API_CHECK(err);
          }
#  endif
        d_accumulateAddLocallyOwnedInFlight = false;
#endif // DFTEFE_WITH_MPI
      }

      template <typename ValueType, dftefe::utils::MemorySpace memorySpace>
      void
      MPICommunicatorP2P<ValueType, memorySpace>::accumulateInsertLocallyOwned(
        MemoryStorage<ValueType, memorySpace> &dataArray,
        const size_type                        communicationChannel)
      {
        accumulateInsertLocallyOwnedBegin(dataArray, communicationChannel);
        accumulateInsertLocallyOwnedEnd(dataArray);
      }

      template <typename ValueType, dftefe::utils::MemorySpace memorySpace>
      void
      MPICommunicatorP2P<ValueType, memorySpace>::
        accumulateInsertLocallyOwnedBegin(
          MemoryStorage<ValueType, memorySpace> &dataArray,
          const size_type                        communicationChannel)
      {
#ifdef DFTEFE_WITH_MPI
        throwException<LogicError>(
          !d_accumulateInsertLocallyOwnedInFlight,
          "accumulateInsertLocallyOwnedBegin() was called on an "
          "MPICommunicatorP2P that already has an outstanding "
          "accumulateInsertLocallyOwned operation. The two calls share the "
          "same set of MPI_Request handles, so the requests of the earlier "
          "call "
          "would be overwritten and leaked. Call "
          "accumulateInsertLocallyOwnedEnd() before starting the next one.");

        d_accumulateInsertLocallyOwnedInFlight = true;

        // initiate non-blocking receives from target processors
        if (d_commPrecision == communicationPrecision::standard)
          {
            ValueType *recvArrayStartPtr = d_targetDataBuffer.begin();
#  ifdef DFTEFE_WITH_DEVICE
            if constexpr (memorySpace == MemorySpace::DEVICE)
              {
                if (d_commProtocol == communicationProtocol::mpiHost)
                  recvArrayStartPtr = d_sendRecvBufferHostPinned.begin();
                deviceError_t err = dftefe::utils::deviceSynchronize();
                DEVICE_API_CHECK(err);
              }
#  endif // defined(DFTEFE_WITH_DEVICE)

            for (size_type i = 0;
                 i < (d_mpiPatternP2P->getTargetProcIds()).size();
                 ++i)
              {
#  if defined(DFTEFE_WITH_DEVICE) && !defined(DFTEFE_WITH_DEVICE_AWARE_MPI)
                const int err = MPIIrecv<MemorySpace::HOST_PINNED>(
                  recvArrayStartPtr,
                  d_mpiPatternP2P->getNumOwnedIndicesForTargetProcs()
                      .data()[i] *
                    d_blockSize * sizeof(ValueType),
                  MPIByte,
                  d_mpiPatternP2P->getTargetProcIds().data()[i],
                  static_cast<size_type>(
                    MPITags::MPI_P2P_COMMUNICATOR_GATHER_TAG) +
                    communicationChannel,
                  d_mpiCommunicator,
                  &d_requestsAccumulateInsertLocallyOwned[i]);
#  else
                const int err = MPIIrecv<memorySpace>(
                  recvArrayStartPtr,
                  d_mpiPatternP2P->getNumOwnedIndicesForTargetProcs()
                      .data()[i] *
                    d_blockSize * sizeof(ValueType),
                  MPIByte,
                  d_mpiPatternP2P->getTargetProcIds().data()[i],
                  static_cast<size_type>(
                    MPITags::MPI_P2P_COMMUNICATOR_GATHER_TAG) +
                    communicationChannel,
                  d_mpiCommunicator,
                  &d_requestsAccumulateInsertLocallyOwned[i]);
#  endif

                const std::pair<bool, std::string> isSuccessAndMessage =
                  MPIErrorCodeHandler::getIsSuccessAndMessage(err);
                throwException(isSuccessAndMessage.first,
                               isSuccessAndMessage.second);


                recvArrayStartPtr +=
                  d_mpiPatternP2P->getNumOwnedIndicesForTargetProcs()
                    .data()[i] *
                  d_blockSize;
              }


            // Gather ghost data into send buffer,
            // Set the starting reference of the source data to the ghost part
            // of the data. NOTE: It assumes that the ghost part of data follows
            // the owned part.
            const ValueType *dataGhostPtr =
              dataArray.data() +
              d_mpiPatternP2P->localOwnedSize() * d_blockSize;

            const size_type *ghostLocalIndicesForGhostProcsPtr =
              (d_mpiPatternP2P->getGhostLocalIndicesForGhostProcs()).data();

            const size_type numGhostIndices = d_mpiPatternP2P->localGhostSize();

            DiscontiguousDataOperations<ValueType, memorySpace>::
              copyFromDiscontiguousMemory(dataGhostPtr,
                                          d_ghostDataBuffer.data(),
                                          ghostLocalIndicesForGhostProcsPtr,
                                          numGhostIndices,
                                          d_blockSize,
                                          d_getStream());

            // initiate non-blocking sends to ghost processors
            ValueType *sendArrayStartPtr = d_ghostDataBuffer.data();

#  ifdef DFTEFE_WITH_DEVICE
            if constexpr (memorySpace == MemorySpace::DEVICE)
              {
                if (d_commProtocol == communicationProtocol::mpiHost)
                  {
                    MemoryTransfer<MemorySpace::HOST_PINNED, memorySpace>
                      memoryTransfer;
                    memoryTransfer.copy(d_ghostDataCopyHostPinned.size(),
                                        d_ghostDataCopyHostPinned.begin(),
                                        d_ghostDataBuffer.begin());

                    sendArrayStartPtr = d_ghostDataCopyHostPinned.begin();
                  }
              }
#  endif // defined(DFTEFE_WITH_DEVICE)

            for (size_type i = 0;
                 i < (d_mpiPatternP2P->getGhostProcIds()).size();
                 ++i)
              {
#  if defined(DFTEFE_WITH_DEVICE) && !defined(DFTEFE_WITH_DEVICE_AWARE_MPI)
                const int err = MPIIsend<MemorySpace::HOST_PINNED>(
                  sendArrayStartPtr,
                  (d_mpiPatternP2P->getGhostLocalIndicesRanges()
                     .data()[2 * i + 1] -
                   d_mpiPatternP2P->getGhostLocalIndicesRanges()
                     .data()[2 * i]) *
                    d_blockSize * sizeof(ValueType),
                  MPIByte,
                  d_mpiPatternP2P->getGhostProcIds().data()[i],
                  static_cast<size_type>(
                    MPITags::MPI_P2P_COMMUNICATOR_GATHER_TAG) +
                    communicationChannel,
                  d_mpiCommunicator,
                  &d_requestsAccumulateInsertLocallyOwned
                    [(d_mpiPatternP2P->getTargetProcIds()).size() + i]);
#  else
                const int err = MPIIsend<memorySpace>(
                  sendArrayStartPtr,
                  (d_mpiPatternP2P->getGhostLocalIndicesRanges()
                     .data()[2 * i + 1] -
                   d_mpiPatternP2P->getGhostLocalIndicesRanges()
                     .data()[2 * i]) *
                    d_blockSize * sizeof(ValueType),
                  MPIByte,
                  d_mpiPatternP2P->getGhostProcIds().data()[i],
                  static_cast<size_type>(
                    MPITags::MPI_P2P_COMMUNICATOR_GATHER_TAG) +
                    communicationChannel,
                  d_mpiCommunicator,
                  &d_requestsAccumulateInsertLocallyOwned
                    [(d_mpiPatternP2P->getTargetProcIds()).size() + i]);
#  endif


                const std::pair<bool, std::string> isSuccessAndMessage =
                  MPIErrorCodeHandler::getIsSuccessAndMessage(err);
                throwException(isSuccessAndMessage.first,
                               isSuccessAndMessage.second);

                sendArrayStartPtr +=
                  (d_mpiPatternP2P->getGhostLocalIndicesRanges()
                     .data()[2 * i + 1] -
                   d_mpiPatternP2P->getGhostLocalIndicesRanges()
                     .data()[2 * i]) *
                  d_blockSize;
              }
          }
        else
          {
            throwException(
              false,
              "Only Standard Precision Communication Implemented in DFTEFE.");
          }
#endif // DFTEFE_WITH_MPI
      }


      template <typename ValueType, dftefe::utils::MemorySpace memorySpace>
      void
      MPICommunicatorP2P<ValueType, memorySpace>::
        accumulateInsertLocallyOwnedEnd(
          MemoryStorage<ValueType, memorySpace> &dataArray)
      {
#ifdef DFTEFE_WITH_MPI
        throwException<LogicError>(
          d_accumulateInsertLocallyOwnedInFlight,
          "accumulateInsertLocallyOwnedEnd() was called without a matching "
          "accumulateInsertLocallyOwnedBegin().");

        // wait for all send and recv requests to be completed
        if (d_requestsAccumulateInsertLocallyOwned.size() > 0)
          {
            const int err =
              MPIWaitall(d_requestsAccumulateInsertLocallyOwned.size(),
                         d_requestsAccumulateInsertLocallyOwned.data(),
                         MPIStatusesIgnore);

            const std::pair<bool, std::string> isSuccessAndMessage =
              MPIErrorCodeHandler::getIsSuccessAndMessage(err);
            throwException(isSuccessAndMessage.first,
                           isSuccessAndMessage.second);
          }
        if (d_commPrecision == communicationPrecision::standard)
          {
#  ifdef DFTEFE_WITH_DEVICE
            if constexpr (memorySpace == MemorySpace::DEVICE)
              if (d_commProtocol == communicationProtocol::mpiHost)
                {
                  MemoryTransfer<memorySpace, MemorySpace::HOST_PINNED>
                    memoryTransfer;
                  memoryTransfer.copy(d_sendRecvBufferHostPinned.size(),
                                      d_targetDataBuffer.data(),
                                      d_sendRecvBufferHostPinned.data());
                }
#  endif // defined(DFTEFE_WITH_DEVICE)

            // insert into locally owned entries from recv buffer; exactly
            // one contributor per owned slot is the caller's guarantee
            const size_type *ownedLocalIndicesForTargetProcsPtr =
              (d_mpiPatternP2P->getOwnedLocalIndicesForTargetProcs()).data();

            const size_type numTotalOwnedIndicesForTargetProcs =
              d_mpiPatternP2P->getTotalOwnedIndicesForTargetProcs();

            DiscontiguousDataOperations<ValueType, memorySpace>::
              copyToDiscontiguousMemory(d_targetDataBuffer.data(),
                                        dataArray.data(),
                                        ownedLocalIndicesForTargetProcsPtr,
                                        numTotalOwnedIndicesForTargetProcs,
                                        d_blockSize,
                                        d_getStream());
          }
        else
          {
            throwException(
              false,
              "Only Standard Precision Communication Implemented in DFTEFE.");
          }
#  ifdef DFTEFE_WITH_DEVICE
        if constexpr (memorySpace == MemorySpace::DEVICE)
          {
            deviceError_t err = dftefe::utils::deviceSynchronize();
            DEVICE_API_CHECK(err);
          }
#  endif
        d_accumulateInsertLocallyOwnedInFlight = false;
#endif // DFTEFE_WITH_MPI
      }

      template <typename ValueType, dftefe::utils::MemorySpace memorySpace>
      std::shared_ptr<const MPIPatternP2P<memorySpace>>
      MPICommunicatorP2P<ValueType, memorySpace>::getMPIPatternP2P() const
      {
        return d_mpiPatternP2P;
      }

      template <typename ValueType, dftefe::utils::MemorySpace memorySpace>
      int
      MPICommunicatorP2P<ValueType, memorySpace>::getBlockSize() const
      {
        return d_blockSize;
      }

    } // namespace mpi
  }   // namespace utils
} // namespace dftefe
