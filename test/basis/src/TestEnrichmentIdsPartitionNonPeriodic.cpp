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

/*
 * Parallel test of EnrichmentIdsPartition without periodicity. The periodic
 * path is covered by TestEnrichmentIdsPartitionPeriodic, so that a break in
 * one of the two says which.
 *
 * Without periodicity an enrichment ball may not spill out of the domain, so
 * the box is four reaches wide and the atoms are pulled into the middle of
 * it, every ball clearing the boundary by more than a full reach. The origin
 * list of every cell enrichment must then be the master atom alone: one
 * origin, itself. That is what the periodic additions must have left alone.
 *
 * The overlap list is recomputed from the atom coordinates and the per orbital
 * cutoffs and required to match entry by entry, which is what anchors the
 * ghost checks: a ghost set derived from an unvalidated overlap list would be
 * consistent with it and wrong in the same way. Ownership is pinned the same
 * way, against the atom partition rather than against itself.
 */

// What is tested: EnrichmentIdsPartition on a non periodic box, where every
// enrichment has exactly one origin. The overlap list is recomputed in the
// test from the atom coordinates and cutoffs, so the ghost set below is
// checked against the geometry and not merely against another accessor.

// Passes if: no processor reports an origin list that is anything other than
// the master atom alone, the owned id ranges tile contiguously and disjointly,
// each processor's ghost set is exactly the ids its cells overlap and it does
// not own, every ghost has exactly one owner, every owned id belongs to an
// atom this processor owns, the recomputed overlap list matches entry by
// entry, and the enrichments actually reach cells, so that an empty overlap
// list cannot pass.

#include <basis/TriangulationBase.h>
#include <basis/TriangulationDealiiParallel.h>
#include <basis/TriangulationCellBase.h>
#include <basis/AtomIdsPartition.h>
#include <basis/EnrichmentIdsPartition.h>
#include <basis/PeriodicImageAtomGenerator.h>
#include <atoms/AtomSphericalDataContainer.h>

// Header for the utils class
#include <utils/PointImpl.h>
#include <utils/Point.h>
#include <utils/TypeConfig.h>
#include <utils/Exceptions.h>
#include <utils/MPITypes.h>
#include <utils/MPIWrapper.h>

#include <iostream>
#include <sstream>
#include <string>
#include <vector>
#include <memory>
#include <map>
#include <set>
#include <algorithm>
#include <cmath>
#include <cfloat>

namespace
{
  const unsigned int dim = 3;

  using dftefe::global_size_type;
  using dftefe::size_type;
  using dftefe::utils::Point;

  // The overlap test of EnrichmentIdsPartition, reproduced so the oracle
  // admits exactly what the class admits: an axis aligned box of half width
  // cutoff about origin, against the cell bounding box.
  bool
  ballOverlapsBox(const Point &              origin,
                  const double               cutoff,
                  const std::vector<double> &boxMin,
                  const std::vector<double> &boxMax)
  {
    for (size_type k = 0; k < dim; k++)
      {
        const double a = boxMin[k];
        const double b = boxMax[k];
        const double c = origin[k] - cutoff;
        const double d = origin[k] + cutoff;
        if ((c < a && d < a) || (c > b && d > b))
          return false;
      }
    return true;
  }

  void
  boundingBox(const std::vector<Point> &vertices,
              std::vector<double> &     boxMin,
              std::vector<double> &     boxMax)
  {
    boxMin.resize(dim);
    boxMax.resize(dim);
    for (size_type k = 0; k < dim; k++)
      {
        double minTmp = DBL_MAX, maxTmp = -DBL_MAX;
        for (auto &vertex : vertices)
          {
            minTmp = std::min(minTmp, vertex[k]);
            maxTmp = std::max(maxTmp, vertex[k]);
          }
        boxMin[k] = minTmp;
        boxMax[k] = maxTmp;
      }
  }

  // The per orbital reach of an enrichment, as EnrichmentIdsPartition computes
  // it. Any divergence here would make the oracle agree with a wrong
  // implementation, so it is written once and used everywhere in this file.
  double
  enrichmentReach(const std::shared_ptr<const dftefe::atoms::SphericalData> &sd,
                  const double additionalCutoff)
  {
    return sd->getCutoff() + sd->getCutoff() / sd->getSmoothness() +
           additionalCutoff;
  }

  // Distance to an atom, wrapped across whichever directions are periodic, so
  // that a refinement region around an atom sitting next to a face closes up
  // on the other side the way a real periodic mesh does.
  double
  minimumImageDistance(const Point &             a,
                       const Point &             b,
                       const std::vector<Point> &domainVectors,
                       const std::vector<bool> & isPeriodicFlags)
  {
    double distanceSquared = 0.0;
    for (size_type k = 0; k < dim; k++)
      {
        double delta = a[k] - b[k];
        if (isPeriodicFlags[k])
          {
            const double edge = domainVectors[k][k];
            delta -= edge * std::round(delta / edge);
          }
        distanceSquared += delta * delta;
      }
    return std::sqrt(distanceSquared);
  }

  // A parallelepiped refined in shrinking shells around the atoms, its locally
  // owned cell vertices and the processor bounding box those cells span, which
  // is what both partition classes take.
  //
  // The refinement is what makes the overlap checks worth running: a uniform
  // mesh gives every cell the same size and the same relation to the cutoff
  // balls, whereas here the cells nearest the atoms are a quarter of the
  // coarse size and hang off their neighbours, and because the atoms sit next
  // to the faces the fine cells straddle the periodic boundary, which is
  // exactly where an image reaches a cell its master cannot.
  //
  // refineRadii holds one radius per refinement sweep, applied in order; a
  // cell is flagged when its centre is within the radius of any atom.
  std::shared_ptr<dftefe::basis::TriangulationBase>
  buildMesh(const dftefe::utils::mpi::MPIComm &comm,
            const std::vector<size_type> &     subdivisions,
            const std::vector<Point> &         domainVectors,
            const std::vector<bool> &          isPeriodicFlags,
            const std::vector<Point> &         atomCoordinates,
            const std::vector<double> &        refineRadii,
            std::vector<std::vector<Point>> &  cellVerticesVector,
            std::vector<double> &              minbound,
            std::vector<double> &              maxbound)
  {
    std::shared_ptr<dftefe::basis::TriangulationBase> triangulation =
      std::make_shared<dftefe::basis::TriangulationDealiiParallel<dim>>(comm);

    triangulation->initializeTriangulationConstruction();
    triangulation->createUniformParallelepiped(subdivisions,
                                               domainVectors,
                                               isPeriodicFlags);

    // Translate the main grid so that midpoint is at center. The partition
    // classes and the image generator work in that centred frame, so the mesh
    // has to be moved into it before the faces are marked, which is the call
    // order GenerateMesh uses.
    Point translation(dim, 0.0);
    for (auto &i : domainVectors)
      translation += 0.5 * i;
    triangulation->shiftTriangulation(-1.0 * translation);
    // A no-op when nothing is flagged periodic, and it has to happen on the
    // coarsest level, before any refinement.
    triangulation->markPeriodicFaces(isPeriodicFlags, domainVectors);
    triangulation->finalizeTriangulationConstruction();

    // The flagging criterion is purely geometric, so every processor makes the
    // same decision about the cells it owns and the refined mesh does not
    // depend on how the cells were distributed.
    for (auto radius : refineRadii)
      {
        for (auto cellIter = triangulation->beginLocal();
             cellIter != triangulation->endLocal();
             ++cellIter)
          {
            Point center(dim, 0.0);
            (*cellIter)->center(center);
            for (auto &atom : atomCoordinates)
              if (minimumImageDistance(center,
                                       atom,
                                       domainVectors,
                                       isPeriodicFlags) < radius)
                {
                  (*cellIter)->setRefineFlag();
                  break;
                }
          }
        triangulation->executeCoarseningAndRefinement();
        triangulation->finalizeTriangulationConstruction();
      }

    cellVerticesVector.resize(0);
    std::vector<Point> cellVertices;
    for (auto cellIter = triangulation->beginLocal();
         cellIter != triangulation->endLocal();
         ++cellIter)
      {
        (*cellIter)->getVertices(cellVertices);
        cellVerticesVector.push_back(cellVertices);
      }

    minbound.assign(dim, 0.0);
    maxbound.assign(dim, 0.0);
    bool first = true;
    for (auto &vertices : cellVerticesVector)
      {
        std::vector<double> cellMin, cellMax;
        boundingBox(vertices, cellMin, cellMax);
        for (size_type k = 0; k < dim; k++)
          {
            minbound[k] = first ? cellMin[k] : std::min(minbound[k], cellMin[k]);
            maxbound[k] = first ? cellMax[k] : std::max(maxbound[k], cellMax[k]);
          }
        first = false;
      }

    return triangulation;
  }

  std::string
  pointToString(const Point &p)
  {
    std::stringstream ss;
    ss << "(" << p[0] << ", " << p[1] << ", " << p[2] << ")";
    return ss.str();
  }
} // namespace

int
main()
{
#ifdef DFTEFE_WITH_MPI

  dftefe::utils::mpi::MPIComm comm = dftefe::utils::mpi::MPICommWorld;

  dftefe::utils::mpi::MPIInit(NULL, NULL);

  int numProcs, rank;
  dftefe::utils::mpi::MPICommSize(comm, &numProcs);
  dftefe::utils::mpi::MPICommRank(comm, &rank);

  //
  // Atom data. The enrichment cutoffs come out of the file and both domains
  // are then sized from them, so the test does not silently stop exercising
  // the image path if the data file is regenerated with different cutoffs.
  //
  const std::string        atomDataFile = "pseudodojo.C.json";
  const std::string        fieldName    = "orbital";
  std::vector<std::string> fieldNames{fieldName};
  std::vector<std::string> metadataNames{"symbol", "Z", "charge", "NR"};

  std::shared_ptr<const dftefe::atoms::AtomSphericalDataContainer>
    atomSphericalDataContainer =
      std::make_shared<const dftefe::atoms::AtomSphericalDataContainer>(
        dftefe::atoms::AtomSphericalDataType::ENRICHMENT,
        std::map<std::string, std::string>{{"C", atomDataFile}},
        fieldNames,
        metadataNames,
        std::map<std::string, std::string>{{"PSP/AE", "PSP"}});

  const double additionalCutoff = 0.0;

  double maxEnrichmentReach = 0.0;
  for (auto &sd : atomSphericalDataContainer->getSphericalData("C", fieldName))
    maxEnrichmentReach =
      std::max(maxEnrichmentReach, enrichmentReach(sd, additionalCutoff));

  // Where the atoms sit, as a fraction of the box edge. Near the faces and
  // corners, so that images wrap in every direction, while staying strictly
  // inside the box, which AtomIdsPartition needs in order to give each atom an
  // owner.
  const double atomFractions[4][dim] = {{0.20, 0.20, 0.20},
                                        {0.90, 0.50, 0.50},
                                        {0.50, 0.05, 0.80},
                                        {0.97, 0.97, 0.03}};
  const size_type          nAtoms = 4;
  std::vector<std::string> atomSymbolVec(nAtoms, "C");
  std::vector<double>      atomChargesVec(nAtoms, 4.0);

  // A coarse mesh plus two refinement sweeps around the atoms, so the cells
  // that matter come in three sizes and carry hanging nodes.
  std::vector<size_type> subdivisions(dim, 4);
  const std::vector<double> refineRadiusFractions{0.35, 0.18};
  const double              tolerance = 1e-6;

  if (rank == 0)
    {
      std::cout << "Enrichment cutoffs for C, field " << fieldName << ":\n";
      for (auto &sd :
           atomSphericalDataContainer->getSphericalData("C", fieldName))
        std::cout << "  cutoff " << sd->getCutoff() << ", smoothness "
                  << sd->getSmoothness() << ", reach "
                  << enrichmentReach(sd, additionalCutoff) << "\n";
      std::cout << "Largest reach: " << maxEnrichmentReach
                << ", processors: " << numProcs << "\n"
                << std::flush;
    }


  // Each failure appends to failureMsg and bumps nFailures, which is summed
  // over the processors below, so one processor failing fails the run.
  size_type         nFailures = 0;
  std::stringstream failureMsg;
  //
  // ---------------------------------------------------------------------
  // Non periodic case, on its own larger box
  // ---------------------------------------------------------------------
  //
  // Without periodicity an enrichment ball may not spill out of the domain, so
  // this box is four reaches wide and the atoms are pulled into the middle
  // fifth to fourth of it. Every ball then clears the boundary by more than a
  // full reach. The run confirms the periodic additions left this path alone:
  // one origin per enrichment, the master itself.
  //
  const double       domainLengthNonPeriodic = 4.0 * maxEnrichmentReach;
  std::vector<bool>  noPeriodicFlags(dim, false);
  std::vector<Point> domainVectorsNonPeriodic(dim, Point(dim, 0.0));
  for (size_type k = 0; k < dim; k++)
    domainVectorsNonPeriodic[k][k] = domainLengthNonPeriodic;

  // The same relative arrangement, squeezed into [0.3, 0.7] of the edge.
  std::vector<Point> atomCoordinatesNonPeriodic(nAtoms, Point(dim, 0.0));
  for (size_type i = 0; i < nAtoms; i++)
    for (size_type k = 0; k < dim; k++)
      atomCoordinatesNonPeriodic[i][k] =
        (0.3 + 0.4 * atomFractions[i][k] - 0.5) * domainLengthNonPeriodic;

  std::vector<double> refineRadiiNonPeriodic;
  refineRadiiNonPeriodic.resize(refineRadiusFractions.size(), 0.0);
  for (size_type i = 0; i < refineRadiusFractions.size(); i++)
    refineRadiiNonPeriodic[i] =
      refineRadiusFractions[i] * domainLengthNonPeriodic;

  std::vector<std::vector<Point>> cellVerticesVectorNonPeriodic;
  std::vector<double>             minboundNonPeriodic, maxboundNonPeriodic;
  std::shared_ptr<dftefe::basis::TriangulationBase> triangulationNonPeriodic =
    buildMesh(comm,
              subdivisions,
              domainVectorsNonPeriodic,
              noPeriodicFlags,
              atomCoordinatesNonPeriodic,
              refineRadiiNonPeriodic,
              cellVerticesVectorNonPeriodic,
              minboundNonPeriodic,
              maxboundNonPeriodic);

  const size_type nGlobalCellsNonPeriodic =
    triangulationNonPeriodic->nGlobalCells();
  const double minElementLengthNonPeriodic =
    triangulationNonPeriodic->minElementLength();
  const double maxElementLengthNonPeriodic =
    triangulationNonPeriodic->maxElementLength();
  if (rank == 0)
    std::cout << "Non periodic mesh: " << nGlobalCellsNonPeriodic
              << " cells, element length from "
              << minElementLengthNonPeriodic << " to "
              << maxElementLengthNonPeriodic << "\n"
              << std::flush;

  std::shared_ptr<const dftefe::basis::AtomIdsPartition<dim>>
    atomIdsPartitionNonPeriodic =
      std::make_shared<dftefe::basis::AtomIdsPartition<dim>>(
        atomCoordinatesNonPeriodic,
        minboundNonPeriodic,
        maxboundNonPeriodic,
        cellVerticesVectorNonPeriodic,
        tolerance,
        comm);

  std::shared_ptr<const dftefe::basis::EnrichmentIdsPartition<dim>>
    enrichmentIdsPartitionNonPeriodic =
      std::make_shared<dftefe::basis::EnrichmentIdsPartition<dim>>(
        atomSphericalDataContainer,
        atomIdsPartitionNonPeriodic,
        atomSymbolVec,
        atomCoordinatesNonPeriodic,
        fieldName,
        minboundNonPeriodic,
        maxboundNonPeriodic,
        additionalCutoff,
        domainVectorsNonPeriodic,
        noPeriodicFlags,
        cellVerticesVectorNonPeriodic,
        comm);

  const std::vector<std::vector<global_size_type>> overlapIdsNonPeriodic =
    enrichmentIdsPartitionNonPeriodic->overlappingEnrichmentIdsInCells();

  const std::vector<size_type> newAtomIdsNonPeriodic =
    atomIdsPartitionNonPeriodic->newAtomIds();
  const std::vector<global_size_type> offsetsNonPeriodic =
    enrichmentIdsPartitionNonPeriodic->newAtomIdToEnrichmentIdOffset();

  // An upper bound on how many enrichments one cell can carry, so the
  // recomputed list below is sized once instead of grown.
  size_type nTotalOrbitals = 0;
  for (size_type iAtom = 0; iAtom < nAtoms; iAtom++)
    nTotalOrbitals +=
      atomSphericalDataContainer->getQNumbers(atomSymbolVec[iAtom], fieldName)
        .size();

  size_type nCellEnrichNonPeriodic = 0;
  for (size_type iCell = 0; iCell < overlapIdsNonPeriodic.size(); iCell++)
    {
      std::vector<double> cellMin, cellMax;
      boundingBox(cellVerticesVectorNonPeriodic[iCell], cellMin, cellMax);

      //
      // Oracle A: recompute which enrichments overlap this cell, from the
      // atom coordinates and the per orbital cutoff, so the list is checked
      // against the geometry rather than taken at face value. Without images
      // an enrichment is in the list exactly when its master atom's ball
      // reaches the cell.
      //
      std::vector<global_size_type> expectedIdsNonPeriodic(nTotalOrbitals, 0);
      size_type                     nExpected = 0;
      for (size_type iAtom = 0; iAtom < nAtoms; iAtom++)
        {
          const std::vector<std::vector<int>> qNumbers =
            atomSphericalDataContainer->getQNumbers(atomSymbolVec[iAtom],
                                                    fieldName);
          for (size_type iOrbital = 0; iOrbital < qNumbers.size(); iOrbital++)
            {
              const double cutoff = enrichmentReach(
                atomSphericalDataContainer->getSphericalData(
                  atomSymbolVec[iAtom], fieldName, qNumbers[iOrbital]),
                additionalCutoff);

              if (!ballOverlapsBox(atomCoordinatesNonPeriodic[iAtom],
                                   cutoff,
                                   cellMin,
                                   cellMax))
                continue;

              expectedIdsNonPeriodic[nExpected] =
                (newAtomIdsNonPeriodic[iAtom] != 0) ?
                  offsetsNonPeriodic[newAtomIdsNonPeriodic[iAtom] - 1] +
                    iOrbital :
                  iOrbital;
              nExpected++;
            }
        }
      expectedIdsNonPeriodic.resize(nExpected);

      if (overlapIdsNonPeriodic[iCell] != expectedIdsNonPeriodic)
        {
          nFailures++;
          failureMsg << "rank " << rank << ", non periodic cell " << iCell
                     << ": overlapping enrichment ids differ from the "
                        "recomputed list, got "
                     << overlapIdsNonPeriodic[iCell].size() << " entries, "
                     << "expected " << nExpected << "\n";
        }

      nCellEnrichNonPeriodic += overlapIdsNonPeriodic[iCell].size();
      for (size_type enrichIdInCell = 0;
           enrichIdInCell < overlapIdsNonPeriodic[iCell].size();
           enrichIdInCell++)
        {
          const std::vector<size_type> origins =
            enrichmentIdsPartitionNonPeriodic->getExtendedAtomIdsForCellEnrich(
              iCell, enrichIdInCell);
          const size_type master =
            enrichmentIdsPartitionNonPeriodic->getAtomId(
              overlapIdsNonPeriodic[iCell][enrichIdInCell]);
          if (origins.size() != 1 || origins[0] != master)
            {
              nFailures++;
              failureMsg << "rank " << rank << ", non periodic cell " << iCell
                         << ", enrichment " << enrichIdInCell
                         << " of the cell: without periodicity the origin "
                            "list must be the master alone, got "
                         << origins.size() << " entries\n";
            }
        }
    }


  //
  // Ownership of the enrichment ids across the processors. This is the
  // baseline the periodic run is compared against: with one origin per
  // enrichment the tiling and the ghost set have no images in them.
  //
  const std::pair<global_size_type, global_size_type> ownedRange =
    enrichmentIdsPartitionNonPeriodic->locallyOwnedEnrichmentIds();
  const std::vector<global_size_type> ghostIds =
    enrichmentIdsPartitionNonPeriodic->ghostEnrichmentIds();
  const global_size_type nTotalEnrichmentIds =
    enrichmentIdsPartitionNonPeriodic->nTotalEnrichmentIds();

  std::vector<global_size_type> sendRange{ownedRange.first, ownedRange.second};
  std::vector<global_size_type> allRanges(2 * numProcs, 0);
  dftefe::utils::mpi::MPIAllgather<dftefe::utils::MemorySpace::HOST>(
    sendRange.data(),
    2,
    dftefe::utils::mpi::MPIUnsignedLong,
    allRanges.data(),
    2,
    dftefe::utils::mpi::MPIUnsignedLong,
    comm);

  if (rank == 0)
    {
      global_size_type expectedStart = 0;
      for (int iProc = 0; iProc < numProcs; iProc++)
        {
          const global_size_type first = allRanges[2 * iProc];
          const global_size_type last  = allRanges[2 * iProc + 1];

          // A processor that owns no atom owns no enrichment either, and the
          // class leaves its pair at the default [0, 0) rather than at an
          // empty range positioned after its predecessor. Such a processor
          // contributes nothing to the tiling, so step over it.
          if (first == last)
            continue;

          if (first != expectedStart || last < first)
            {
              nFailures++;
              failureMsg << "the locally owned enrichment id ranges do not "
                            "tile contiguously: processor "
                         << iProc << " owns [" << first << ", " << last
                         << ") after " << expectedStart << "\n";
            }
          expectedStart = last;
        }
      if (expectedStart != nTotalEnrichmentIds)
        {
          nFailures++;
          failureMsg << "the owned ranges cover " << expectedStart
                     << " enrichment ids but there are " << nTotalEnrichmentIds
                     << " in total\n";
        }
    }

  // Which ids a processor owns, not merely that the ranges tile. A tiling can
  // be structurally perfect and still hand a processor ids belonging to atoms
  // it does not own, which the contiguity check above cannot see.
  {
    const std::vector<size_type> ownedAtomIds =
      atomIdsPartitionNonPeriodic->locallyOwnedAtomIds();
    std::set<size_type> ownedAtomSet(ownedAtomIds.begin(), ownedAtomIds.end());

    for (global_size_type id = ownedRange.first; id < ownedRange.second; id++)
      {
        const size_type atomId =
          enrichmentIdsPartitionNonPeriodic->getAtomId(id);
        if (ownedAtomSet.count(atomId) == 0)
          {
            nFailures++;
            failureMsg << "rank " << rank << ": enrichment id " << id
                       << " is owned here but its atom " << atomId
                       << " is not\n";
          }
      }
  }

  // The ghost list has to be sorted, free of repeats, disjoint from the owned
  // range, and inside the global id space.
  for (size_type i = 0; i < ghostIds.size(); i++)
    {
      if (i > 0 && ghostIds[i] <= ghostIds[i - 1])
        {
          nFailures++;
          failureMsg << "rank " << rank
                     << ": the ghost enrichment ids are not strictly "
                        "increasing at position "
                     << i << "\n";
        }
      if (ghostIds[i] >= nTotalEnrichmentIds)
        {
          nFailures++;
          failureMsg << "rank " << rank << ": ghost enrichment id "
                     << ghostIds[i] << " is outside the global id space\n";
        }
      if (ghostIds[i] >= ownedRange.first && ghostIds[i] < ownedRange.second)
        {
          nFailures++;
          failureMsg << "rank " << rank << ": enrichment id " << ghostIds[i]
                     << " is both owned and ghost\n";
        }
    }

  // The ghost set is pinned exactly, in both directions, since the two fail
  // differently. Too few is a correctness failure: a processor cannot
  // evaluate an enrichment its own cells overlap. Too many is a cost failure
  // that stays silent, inflating the halo payload without anything ever
  // going wrong, which a subset test would never catch.
  {
    std::set<global_size_type> ghostSet(ghostIds.begin(), ghostIds.end());

    std::set<global_size_type> expectedGhostSet;
    for (size_type iCell = 0; iCell < overlapIdsNonPeriodic.size(); iCell++)
      for (auto id : overlapIdsNonPeriodic[iCell])
        if (!(id >= ownedRange.first && id < ownedRange.second))
          expectedGhostSet.insert(id);

    for (auto id : expectedGhostSet)
      if (ghostSet.count(id) == 0)
        {
          nFailures++;
          failureMsg << "rank " << rank << ": enrichment id " << id
                     << " overlaps a local cell and is not owned here, but is "
                        "missing from the ghost list\n";
        }

    for (auto id : ghostSet)
      if (expectedGhostSet.count(id) == 0)
        {
          nFailures++;
          failureMsg << "rank " << rank << ": enrichment id " << id
                     << " is listed as ghost but no local cell needs it\n";
        }

    // A ghost has to be owned by exactly one other processor, or the halo
    // exchange has no one to fetch it from. allRanges came from the gather
    // above, which every processor took part in.
    for (auto id : ghostSet)
      {
        int nOwners = 0;
        for (int iProc = 0; iProc < numProcs; iProc++)
          if (id >= allRanges[2 * iProc] && id < allRanges[2 * iProc + 1])
            nOwners++;
        if (nOwners != 1)
          {
            nFailures++;
            failureMsg << "rank " << rank << ": ghost enrichment id " << id
                       << " is owned by " << nOwners
                       << " processors, expected exactly one\n";
          }
      }
  }

  //
  // Reductions: the run fails if any processor failed, and it also fails if
  // no enrichment reached a cell anywhere, which would pass on an empty list.
  //
  std::vector<size_type> localCounts{nFailures,
                                     nCellEnrichNonPeriodic,
                                     (size_type)ghostIds.size()};
  std::vector<size_type> globalCounts(localCounts.size(), 0);
  dftefe::utils::mpi::MPIAllreduce<dftefe::utils::MemorySpace::HOST>(
    localCounts.data(),
    globalCounts.data(),
    (int)localCounts.size(),
    dftefe::utils::mpi::MPIUnsignedLong,
    dftefe::utils::mpi::MPISum,
    comm);

  // Flushed explicitly: an uncaught exception terminates without flushing the
  // streams, which would lose exactly the diagnostics that say what failed.
  if (nFailures > 0)
    std::cout << failureMsg.str() << std::flush;

  // run test
  bool testPass = false;
  {
    // the counts are already reduced over every processor, so each one
    // decides the same way without a further reduction
    const dftefe::global_size_type mismatchesExpected = 0;

    bool noMismatches          = (globalCounts[0] == mismatchesExpected);
    bool enrichmentsReachCells = (globalCounts[1] > 0);

    if (rank == 0)
      std::cout << "mismatches " << globalCounts[0] << " expected "
                << mismatchesExpected << ", cell-enrichment pairs over all "
                << "cells " << globalCounts[1]
                << ", ghost enrichment ids summed over processors "
                << globalCounts[2] << "\n";

    if (noMismatches && enrichmentsReachCells)
      testPass = true;
    else
      testPass = false;
  }

  if (rank == 0)
    std::cout << " test status = " << testPass << "\n" << std::flush;



  dftefe::utils::mpi::MPIFinalize();
  return testPass ? 0 : 1;
#else
  return 0;
#endif
}
