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

#include <utils/RTreePoint.h>
#include <utils/MPIWrapper.h>
#include <utils/MPITags.h>
#include <utils/MPIRequestersBase.h>
#include <utils/MPIRequestersNBX.h>
#include <utils/OptimizedIndexSet.h>
#include <utils/Exceptions.h>
#include <algorithm>
#include <numeric>
#include <set>

namespace dftefe
{
  namespace basis
  {
    namespace MapPointsToCellsInternal
    {
      // spglib free, but the R-tree is, so three dimensions throughout
      const size_type dim = 3;

      // Point ids are global and contiguous by rank, so a rank's slice is
      // the prefix sum of the counts before it.
      std::pair<global_size_type, global_size_type>
      getLocallyOwnedRange(const utils::mpi::MPIComm &mpiComm,
                           const size_type            myProcRank,
                           const size_type            nProcs,
                           const size_type            nLocalPoints)
      {
        std::vector<global_size_type> numPointsInProcs(nProcs, 0);
        numPointsInProcs[myProcRank] = nLocalPoints;
        int err = utils::mpi::MPIAllreduce<utils::MemorySpace::HOST>(
          utils::mpi::MPIInPlace,
          numPointsInProcs.data(),
          nProcs,
          utils::mpi::Types<global_size_type>::getMPIDatatype(),
          utils::mpi::MPISum,
          mpiComm);
        std::pair<bool, std::string> mpiIsSuccessAndMsg =
          utils::mpi::MPIErrIsSuccessAndMsg(err);
        utils::throwException(mpiIsSuccessAndMsg.first,
                              "MPI Error:" + mpiIsSuccessAndMsg.second);

        global_size_type locallyOwnedStart = 0;
        for (size_type iProc = 0; iProc < myProcRank; iProc++)
          locallyOwnedStart += numPointsInProcs[iProc];
        return std::make_pair(locallyOwnedStart,
                              locallyOwnedStart + nLocalPoints);
      }

      // The cell's axis aligned box. Its vertices bound it exactly for the
      // (bi-, tri-)linear cells the inside test also assumes.
      void
      getCellBoundingBox(const TriangulationCellBase &cell,
                         std::vector<double> &        lowerLeft,
                         std::vector<double> &        upperRight)
      {
        std::vector<utils::Point> vertices(0, utils::Point(dim, 0.0));
        cell.getVertices(vertices);
        utils::throwException(
          !vertices.empty(),
          "MapPointsToCells was given a cell with no vertices.");
        lowerLeft.resize(dim, 0.0);
        upperRight.resize(dim, 0.0);
        for (size_type iDim = 0; iDim < dim; iDim++)
          {
            lowerLeft[iDim]  = vertices[0][iDim];
            upperRight[iDim] = vertices[0][iDim];
          }
        for (size_type iVertex = 1; iVertex < vertices.size(); iVertex++)
          for (size_type iDim = 0; iDim < dim; iDim++)
            {
              lowerLeft[iDim] =
                std::min(lowerLeft[iDim], vertices[iVertex][iDim]);
              upperRight[iDim] =
                std::max(upperRight[iDim], vertices[iVertex][iDim]);
            }
      }

      void
      getProcBoundingBox(
        const std::vector<std::shared_ptr<const TriangulationCellBase>> &cells,
        std::vector<double> &lowerLeft,
        std::vector<double> &upperRight)
      {
        lowerLeft.resize(dim, 0.0);
        upperRight.resize(dim, 0.0);
        std::vector<double> cellLowerLeft(0), cellUpperRight(0);
        for (size_type iCell = 0; iCell < cells.size(); iCell++)
          {
            getCellBoundingBox(*cells[iCell], cellLowerLeft, cellUpperRight);
            for (size_type iDim = 0; iDim < dim; iDim++)
              {
                if (iCell == 0)
                  {
                    lowerLeft[iDim]  = cellLowerLeft[iDim];
                    upperRight[iDim] = cellUpperRight[iDim];
                  }
                else
                  {
                    lowerLeft[iDim] =
                      std::min(lowerLeft[iDim], cellLowerLeft[iDim]);
                    upperRight[iDim] =
                      std::max(upperRight[iDim], cellUpperRight[iDim]);
                  }
              }
          }
      }

      // Every rank's box, laid out as [ll(dim), ur(dim)] per rank. A sum
      // reduction over slots only this rank wrote gathers them.
      void
      getAllProcsBoundingBoxes(const std::vector<double> &procLowerLeft,
                               const std::vector<double> &procUpperRight,
                               const size_type            myProcRank,
                               const size_type            nProcs,
                               const utils::mpi::MPIComm &mpiComm,
                               std::vector<double> &      allProcsBoundingBoxes)
      {
        allProcsBoundingBoxes.resize(2 * dim * nProcs, 0.0);
        for (size_type iDim = 0; iDim < dim; iDim++)
          {
            allProcsBoundingBoxes[2 * dim * myProcRank + iDim] =
              procLowerLeft[iDim];
            allProcsBoundingBoxes[2 * dim * myProcRank + dim + iDim] =
              procUpperRight[iDim];
          }

        int err = utils::mpi::MPIAllreduce<utils::MemorySpace::HOST>(
          utils::mpi::MPIInPlace,
          allProcsBoundingBoxes.data(),
          2 * dim * nProcs,
          utils::mpi::Types<double>::getMPIDatatype(),
          utils::mpi::MPISum,
          mpiComm);
        std::pair<bool, std::string> mpiIsSuccessAndMsg =
          utils::mpi::MPIErrIsSuccessAndMsg(err);
        utils::throwException(mpiIsSuccessAndMsg.first,
                              "MPI Error:" + mpiIsSuccessAndMsg.second);
      }

      // Which of targetPts lies in which cell. A point is claimed once, by
      // whichever cell reaches it first, so cells sharing a face do not
      // both take a point lying on it.
      template <size_type M>
      void
      pointsToCell(
        const std::vector<std::shared_ptr<const TriangulationCellBase>>
          &                                     srcCells,
        const CellMappingBase &                 cellMapping,
        const std::vector<utils::Point> &       targetPts,
        std::vector<std::vector<size_type>> &   cellFoundIds,
        std::vector<std::vector<utils::Point>> &cellFoundRealCoords,
        std::vector<bool> &                     pointsFound,
        const double                            paramCoordsTol)
      {
        const size_type numCells = srcCells.size();
        pointsFound.resize(targetPts.size());
        std::fill(pointsFound.begin(), pointsFound.end(), false);
        cellFoundIds.resize(numCells, std::vector<size_type>(0));
        cellFoundRealCoords.resize(numCells, std::vector<utils::Point>());
        if (targetPts.empty())
          return;

        utils::RTreePoint<dim, M> rTreePoint(targetPts);
        std::vector<double>       lowerLeft(0), upperRight(0);
        for (size_type iCell = 0; iCell < numCells; iCell++)
          {
            getCellBoundingBox(*srcCells[iCell], lowerLeft, upperRight);
            const std::vector<size_type> candidates =
              rTreePoint.getPointIdsInsideBox(lowerLeft, upperRight);

            // sized to the candidates and trimmed, so nothing grows here
            cellFoundIds[iCell].resize(candidates.size(), 0);
            cellFoundRealCoords[iCell].resize(candidates.size(),
                                              utils::Point(dim, 0.0));
            size_type numFound = 0;
            for (size_type iCandidate = 0; iCandidate < candidates.size();
                 iCandidate++)
              {
                const size_type pointIndex = candidates[iCandidate];
                if (pointsFound[pointIndex])
                  continue;
                if (!srcCells[iCell]->isPointInside(targetPts[pointIndex],
                                                    cellMapping,
                                                    paramCoordsTol))
                  continue;
                pointsFound[pointIndex]              = true;
                cellFoundIds[iCell][numFound]        = pointIndex;
                cellFoundRealCoords[iCell][numFound] = targetPts[pointIndex];
                numFound++;
              }
            cellFoundIds[iCell].resize(numFound);
            cellFoundRealCoords[iCell].resize(numFound, utils::Point(dim, 0.0));
          }
      }


      // Points this rank could not place are offered to every rank whose
      // bounding box contains them. A box may hold a point that its owner's
      // cells do not, so this over-sends rather than under-sends.
      template <size_type M>
      void
      getTargetPointsToSend(
        const std::vector<size_type> &              nonLocalPointLocalIds,
        const std::vector<utils::Point> &           nonLocalPointCoordinates,
        const std::vector<double> &                 allProcsBoundingBoxes,
        const global_size_type                      locallyOwnedStart,
        const size_type                             myProcRank,
        const size_type                             nProcs,
        std::vector<size_type> &                    sendToProcIds,
        std::vector<std::vector<global_size_type>> &sendToPointsGlobalIds,
        std::vector<std::vector<utils::Point>> &    sendToPointsCoords)
      {
        sendToProcIds.resize(0);
        sendToPointsGlobalIds.resize(0);
        sendToPointsCoords.resize(0);
        if (nonLocalPointCoordinates.empty())
          return;

        utils::RTreePoint<dim, M> rTreePoint(nonLocalPointCoordinates);
        std::vector<double>       lowerLeft(dim, 0.0), upperRight(dim, 0.0);

        // sized to the worst case, every other rank, then trimmed
        sendToProcIds.resize(nProcs, 0);
        sendToPointsGlobalIds.resize(nProcs, std::vector<global_size_type>(0));
        sendToPointsCoords.resize(nProcs, std::vector<utils::Point>());
        size_type numSendToProcs = 0;
        for (size_type iProc = 0; iProc < nProcs; iProc++)
          {
            if (iProc == myProcRank)
              continue;
            for (size_type iDim = 0; iDim < dim; iDim++)
              {
                lowerLeft[iDim] = allProcsBoundingBoxes[2 * dim * iProc + iDim];
                upperRight[iDim] =
                  allProcsBoundingBoxes[2 * dim * iProc + dim + iDim];
              }
            const std::vector<size_type> pointsInBox =
              rTreePoint.getPointIdsInsideBox(lowerLeft, upperRight);
            if (pointsInBox.empty())
              continue;

            sendToProcIds[numSendToProcs] = iProc;
            sendToPointsGlobalIds[numSendToProcs].resize(pointsInBox.size(), 0);
            sendToPointsCoords[numSendToProcs].resize(pointsInBox.size(),
                                                      utils::Point(dim, 0.0));
            for (size_type iPoint = 0; iPoint < pointsInBox.size(); iPoint++)
              {
                const size_type pointIndex = pointsInBox[iPoint];
                sendToPointsGlobalIds[numSendToProcs][iPoint] =
                  locallyOwnedStart + nonLocalPointLocalIds[pointIndex];
                sendToPointsCoords[numSendToProcs][iPoint] =
                  nonLocalPointCoordinates[pointIndex];
              }
            numSendToProcs++;
          }
        sendToProcIds.resize(numSendToProcs);
        sendToPointsGlobalIds.resize(numSendToProcs);
        sendToPointsCoords.resize(numSendToProcs);
      }

      // Who sends to this rank is discovered with NBX; then counts, global
      // ids and coordinates are exchanged in that order.
      void
      receivePoints(
        const std::vector<size_type> &                    sendToProcIds,
        const std::vector<std::vector<global_size_type>> &sendToPointsGlobalIds,
        const std::vector<std::vector<utils::Point>> &    sendToPointsCoords,
        std::vector<global_size_type> &receivedPointsGlobalIds,
        std::vector<utils::Point> &    receivedPointsCoords,
        const utils::mpi::MPIComm &    mpiComm)
      {
        int thisRank = 0;
        utils::mpi::MPICommRank(mpiComm, &thisRank);
        std::shared_ptr<utils::mpi::MPIRequestersBase> mpiRequesters =
          std::make_shared<utils::mpi::MPIRequestersNBX>(sendToProcIds,
                                                         mpiComm);
        const std::vector<size_type> receiveFromProcIds =
          mpiRequesters->getRequestingRankIds();

        const int tag =
          static_cast<int>(utils::mpi::MPITags::MPI_P2P_PATTERN_TAG);
        std::vector<size_type> numPointsToSend(sendToProcIds.size(), 0);
        std::vector<size_type> numPointsReceived(receiveFromProcIds.size(), 0);
        std::vector<utils::mpi::MPIRequest> sendRequests(sendToProcIds.size());
        std::vector<utils::mpi::MPIStatus>  sendStatuses(sendToProcIds.size());
        std::vector<utils::mpi::MPIRequest> recvRequests(
          receiveFromProcIds.size());
        std::vector<utils::mpi::MPIStatus> recvStatuses(
          receiveFromProcIds.size());

        for (size_type i = 0; i < sendToProcIds.size(); i++)
          {
            numPointsToSend[i] = sendToPointsGlobalIds[i].size();
            utils::mpi::MPIIsend<utils::MemorySpace::HOST>(
              &numPointsToSend[i],
              1,
              utils::mpi::Types<size_type>::getMPIDatatype(),
              sendToProcIds[i],
              tag,
              mpiComm,
              &sendRequests[i]);
          }
        for (size_type i = 0; i < receiveFromProcIds.size(); i++)
          utils::mpi::MPIIrecv<utils::MemorySpace::HOST>(
            &numPointsReceived[i],
            1,
            utils::mpi::Types<size_type>::getMPIDatatype(),
            receiveFromProcIds[i],
            tag,
            mpiComm,
            &recvRequests[i]);
        if (!sendRequests.empty())
          utils::mpi::MPIWaitall(sendRequests.size(),
                                 sendRequests.data(),
                                 sendStatuses.data());
        if (!recvRequests.empty())
          utils::mpi::MPIWaitall(recvRequests.size(),
                                 recvRequests.data(),
                                 recvStatuses.data());

        size_type numTotalPointsReceived = 0;
        for (size_type i = 0; i < numPointsReceived.size(); i++)
          numTotalPointsReceived += numPointsReceived[i];
        receivedPointsGlobalIds.resize(numTotalPointsReceived, 0);

        for (size_type i = 0; i < sendToProcIds.size(); i++)
          utils::mpi::MPIIsend<utils::MemorySpace::HOST>(
            sendToPointsGlobalIds[i].data(),
            sendToPointsGlobalIds[i].size(),
            utils::mpi::Types<global_size_type>::getMPIDatatype(),
            sendToProcIds[i],
            tag,
            mpiComm,
            &sendRequests[i]);
        size_type offset = 0;
        for (size_type i = 0; i < receiveFromProcIds.size(); i++)
          {
            utils::mpi::MPIIrecv<utils::MemorySpace::HOST>(
              &receivedPointsGlobalIds[offset],
              numPointsReceived[i],
              utils::mpi::Types<global_size_type>::getMPIDatatype(),
              receiveFromProcIds[i],
              tag,
              mpiComm,
              &recvRequests[i]);
            offset += numPointsReceived[i];
          }
        if (!sendRequests.empty())
          utils::mpi::MPIWaitall(sendRequests.size(),
                                 sendRequests.data(),
                                 sendStatuses.data());
        if (!recvRequests.empty())
          utils::mpi::MPIWaitall(recvRequests.size(),
                                 recvRequests.data(),
                                 recvStatuses.data());

        // Point is not a contiguous POD, so coordinates travel flattened
        std::vector<std::vector<double>> sendCoordsFlat(sendToProcIds.size(),
                                                        std::vector<double>(0));
        for (size_type i = 0; i < sendToProcIds.size(); i++)
          {
            sendCoordsFlat[i].resize(dim * sendToPointsCoords[i].size(), 0.0);
            for (size_type iPoint = 0; iPoint < sendToPointsCoords[i].size();
                 iPoint++)
              for (size_type iDim = 0; iDim < dim; iDim++)
                sendCoordsFlat[i][iPoint * dim + iDim] =
                  sendToPointsCoords[i][iPoint][iDim];
            utils::mpi::MPIIsend<utils::MemorySpace::HOST>(
              sendCoordsFlat[i].data(),
              sendCoordsFlat[i].size(),
              utils::mpi::Types<double>::getMPIDatatype(),
              sendToProcIds[i],
              tag,
              mpiComm,
              &sendRequests[i]);
          }

        std::vector<double> receivedCoordsFlat(dim * numTotalPointsReceived,
                                               0.0);
        offset = 0;
        for (size_type i = 0; i < receiveFromProcIds.size(); i++)
          {
            utils::mpi::MPIIrecv<utils::MemorySpace::HOST>(
              &receivedCoordsFlat[dim * offset],
              dim * numPointsReceived[i],
              utils::mpi::Types<double>::getMPIDatatype(),
              receiveFromProcIds[i],
              tag,
              mpiComm,
              &recvRequests[i]);
            offset += numPointsReceived[i];
          }
        if (!sendRequests.empty())
          utils::mpi::MPIWaitall(sendRequests.size(),
                                 sendRequests.data(),
                                 sendStatuses.data());
        if (!recvRequests.empty())
          utils::mpi::MPIWaitall(recvRequests.size(),
                                 recvRequests.data(),
                                 recvStatuses.data());

        receivedPointsCoords.resize(numTotalPointsReceived,
                                    utils::Point(dim, 0.0));
        for (size_type iPoint = 0; iPoint < numTotalPointsReceived; iPoint++)
          for (size_type iDim = 0; iDim < dim; iDim++)
            receivedPointsCoords[iPoint][iDim] =
              receivedCoordsFlat[iPoint * dim + iDim];
      }

    } // end of namespace MapPointsToCellsInternal

    template <size_type M>
    MapPointsToCells<M>::MapPointsToCells(const size_type            verbosity,
                                          const utils::mpi::MPIComm &mpiComm)
      : d_mpiComm(mpiComm)
      , d_numMPIRank(0)
      , d_thisRank(0)
      , d_verbosity(verbosity)
    {
      utils::mpi::MPICommRank(d_mpiComm, &d_thisRank);
      utils::mpi::MPICommSize(d_mpiComm, &d_numMPIRank);
    }

    template <size_type M>
    void
    MapPointsToCells<M>::init(
      const std::vector<std::shared_ptr<const TriangulationCellBase>> &srcCells,
      const CellMappingBase &                        cellMapping,
      const std::vector<utils::Point> &              targetPts,
      std::vector<std::vector<utils::Point>> &       mapCellsToRealCoordinates,
      std::vector<std::vector<size_type>> &          mapCellLocalToProcLocal,
      std::pair<global_size_type, global_size_type> &locallyOwnedRange,
      std::vector<global_size_type> &                ghostGlobalIds,
      const double                                   paramCoordsTol)
    {
      const size_type numCells  = srcCells.size();
      const size_type numPoints = targetPts.size();
      const size_type dim       = MapPointsToCellsInternal::dim;

      for (size_type iCell = 0; iCell < numCells; iCell++)
        utils::throwException<utils::InvalidArgument>(
          srcCells[iCell]->getDim() == dim,
          "MapPointsToCells is three dimensional, but was given a cell of "
          "dimension " +
            std::to_string(srcCells[iCell]->getDim()) + ".");
      for (size_type iPoint = 0; iPoint < numPoints; iPoint++)
        utils::throwException<utils::InvalidArgument>(
          targetPts[iPoint].size() == dim,
          "MapPointsToCells is three dimensional, but was given a point of "
          "dimension " +
            std::to_string(targetPts[iPoint].size()) + ".");

      mapCellLocalToProcLocal.resize(numCells, std::vector<size_type>(0));
      mapCellsToRealCoordinates.resize(numCells, std::vector<utils::Point>());

      std::vector<double> procLowerLeft(dim, 0.0), procUpperRight(dim, 0.0);
      if (numCells > 0)
        MapPointsToCellsInternal::getProcBoundingBox(srcCells,
                                                     procLowerLeft,
                                                     procUpperRight);

      std::vector<double> allProcsBoundingBoxes(0);
      MapPointsToCellsInternal::getAllProcsBoundingBoxes(procLowerLeft,
                                                         procUpperRight,
                                                         d_thisRank,
                                                         d_numMPIRank,
                                                         d_mpiComm,
                                                         allProcsBoundingBoxes);

      locallyOwnedRange = MapPointsToCellsInternal::getLocallyOwnedRange(
        d_mpiComm, d_thisRank, d_numMPIRank, numPoints);
      const global_size_type locallyOwnedStart = locallyOwnedRange.first;

      // the points this rank owns and can place in its own cells
      std::vector<bool>                      pointsFoundLocally(0);
      std::vector<std::vector<size_type>>    cellLocalFoundIds;
      std::vector<std::vector<utils::Point>> cellLocalFoundRealCoords;
      MapPointsToCellsInternal::pointsToCell<M>(srcCells,
                                                cellMapping,
                                                targetPts,
                                                cellLocalFoundIds,
                                                cellLocalFoundRealCoords,
                                                pointsFoundLocally,
                                                paramCoordsTol);

      std::vector<std::vector<global_size_type>> mapCellLocalToGlobal(
        numCells, std::vector<global_size_type>(0));
      std::vector<size_type> numLocalPointsInCell(numCells, 0);
      for (size_type iCell = 0; iCell < numCells; iCell++)
        {
          const size_type numFound         = cellLocalFoundIds[iCell].size();
          numLocalPointsInCell[iCell]      = numFound;
          mapCellLocalToProcLocal[iCell]   = cellLocalFoundIds[iCell];
          mapCellsToRealCoordinates[iCell] = cellLocalFoundRealCoords[iCell];
          mapCellLocalToGlobal[iCell].resize(numFound, 0);
          for (size_type i = 0; i < numFound; i++)
            mapCellLocalToGlobal[iCell][i] =
              locallyOwnedStart + cellLocalFoundIds[iCell][i];
        }

      // whatever is left belongs to someone else's cells
      size_type numNonLocal = 0;
      for (size_type iPoint = 0; iPoint < numPoints; iPoint++)
        if (!pointsFoundLocally[iPoint])
          numNonLocal++;
      std::vector<size_type>    nonLocalPointLocalIds(numNonLocal, 0);
      std::vector<utils::Point> nonLocalPointCoordinates(numNonLocal,
                                                         utils::Point(dim,
                                                                      0.0));
      size_type                 iNonLocal = 0;
      for (size_type iPoint = 0; iPoint < numPoints; iPoint++)
        if (!pointsFoundLocally[iPoint])
          {
            nonLocalPointLocalIds[iNonLocal]    = iPoint;
            nonLocalPointCoordinates[iNonLocal] = targetPts[iPoint];
            iNonLocal++;
          }

      std::vector<size_type>                     sendToProcIds(0);
      std::vector<std::vector<global_size_type>> sendToPointsGlobalIds(0);
      std::vector<std::vector<utils::Point>>     sendToPointsCoords;
      MapPointsToCellsInternal::getTargetPointsToSend<M>(
        nonLocalPointLocalIds,
        nonLocalPointCoordinates,
        allProcsBoundingBoxes,
        locallyOwnedStart,
        d_thisRank,
        d_numMPIRank,
        sendToProcIds,
        sendToPointsGlobalIds,
        sendToPointsCoords);

      std::vector<global_size_type> receivedPointsGlobalIds(0);
      std::vector<utils::Point>     receivedPointsCoords;
      MapPointsToCellsInternal::receivePoints(sendToProcIds,
                                              sendToPointsGlobalIds,
                                              sendToPointsCoords,
                                              receivedPointsGlobalIds,
                                              receivedPointsCoords,
                                              d_mpiComm);

      // the same search again, now over what the others sent
      std::vector<bool>                      receivedPointsFound(0);
      std::vector<std::vector<size_type>>    cellReceivedFoundIds;
      std::vector<std::vector<utils::Point>> cellReceivedFoundRealCoords;
      MapPointsToCellsInternal::pointsToCell<M>(srcCells,
                                                cellMapping,
                                                receivedPointsCoords,
                                                cellReceivedFoundIds,
                                                cellReceivedFoundRealCoords,
                                                receivedPointsFound,
                                                paramCoordsTol);

      // a received point found here is a ghost: owned elsewhere, needed here
      std::set<global_size_type> ghostGlobalIdsSet;
      for (size_type iCell = 0; iCell < numCells; iCell++)
        {
          const size_type numFound  = cellReceivedFoundIds[iCell].size();
          const size_type numBefore = mapCellLocalToGlobal[iCell].size();
          mapCellLocalToGlobal[iCell].resize(numBefore + numFound, 0);
          for (size_type i = 0; i < numFound; i++)
            {
              const global_size_type globalId =
                receivedPointsGlobalIds[cellReceivedFoundIds[iCell][i]];
              mapCellLocalToGlobal[iCell][numBefore + i] = globalId;
              ghostGlobalIdsSet.insert(globalId);
            }

          const size_type numCoordsBefore =
            mapCellsToRealCoordinates[iCell].size();
          mapCellsToRealCoordinates[iCell].resize(numCoordsBefore + numFound,
                                                  utils::Point(dim, 0.0));
          for (size_type i = 0; i < numFound; i++)
            mapCellsToRealCoordinates[iCell][numCoordsBefore + i] =
              cellReceivedFoundRealCoords[iCell][i];
        }

      ghostGlobalIds.resize(ghostGlobalIdsSet.size(), 0);
      size_type iGhost = 0;
      for (auto it = ghostGlobalIdsSet.begin(); it != ghostGlobalIdsSet.end();
           it++)
        {
          ghostGlobalIds[iGhost] = *it;
          iGhost++;
        }

      // ghosts are numbered after this rank's own points, in the order the
      // set gives, which is the order ghostGlobalIds is in
      utils::OptimizedIndexSet<global_size_type> ghostGlobalIdsOptIndexSet(
        ghostGlobalIdsSet);
      for (size_type iCell = 0; iCell < numCells; iCell++)
        {
          const size_type numOwned = numLocalPointsInCell[iCell];
          const size_type numTotal = mapCellLocalToGlobal[iCell].size();
          mapCellLocalToProcLocal[iCell].resize(numTotal, 0);
          for (size_type i = numOwned; i < numTotal; i++)
            {
              size_type pos   = 0;
              bool      found = false;
              ghostGlobalIdsOptIndexSet.getPosition(
                mapCellLocalToGlobal[iCell][i], pos, found);
              utils::throwException(
                found,
                "MapPointsToCells could not place a ghost point in its own "
                "index set.");
              mapCellLocalToProcLocal[iCell][i] = numPoints + pos;
            }
        }
    }

  } // end of namespace basis
} // end of namespace dftefe
