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
* @author 
*/

// For the Base class
// What is tested: AtomIdsPartition over the atoms in AtomData.in, run on
// 2 ranks.

// Passes if: the per processor counts sum to the number of atoms read;
// the cumulative vector is their inclusive prefix sum and ends at that
// total; oldAtomIds and newAtomIds are mutual inverses; the locally owned
// list matches this rank's count and stays in range; and all ranks hold
// the same replicated vectors, which is checked by reducing them with both
// MIN and MAX and requiring the two agree. All integer, so no tolerance.

#include <basis/TriangulationBase.h>
#include <basis/TriangulationDealiiSerial.h>
#include <basis/AtomIdsPartition.h>

// Header for the utils class
#include <utils/PointImpl.h>
#include <utils/Point.h>
#include <utils/TypeConfig.h>
#include <utils/Exceptions.h>
#include <utils/MPITypes.h>
#include <utils/MPIWrapper.h>

// Header for the dealii
#include <deal.II/grid/tria.h>
#include <deal.II/grid/grid_generator.h>

#include <iostream>
#include <string>
#include <vector>
#include <fstream>
#include <memory>

int main()
{
    const unsigned int dim = 3;

    dftefe::utils::mpi::MPIComm mpi_communicator = dftefe::utils::mpi::MPICommWorld;

    // initialize the MPI environment
    dftefe::utils::mpi::MPIInit(NULL, NULL);

    // Get the number of processes
    int numProcs;
    dftefe::utils::mpi::MPICommSize(mpi_communicator, &numProcs);

    // Get the rank of the process
    int rank;
    dftefe::utils::mpi::MPICommRank(mpi_communicator, &rank);

    std::vector<std::vector<dftefe::utils::Point>> cellVerticesVector;
    std::vector<dftefe::utils::Point> cellVertices;
    std::vector<double> maxbound(dim,0.);
    std::vector<double> minbound(dim,0.);

    // Set up Triangulation
    std::shared_ptr<dftefe::basis::TriangulationBase> triangulationBase =
        std::make_shared<dftefe::basis::TriangulationDealiiSerial<dim>>();
    std::vector<dftefe::size_type>         subdivisions = {5, 5, 5};
    std::vector<bool>                 isPeriodicFlags(dim, false);
    std::vector<dftefe::utils::Point> domainVectors(dim, dftefe::utils::Point(dim, 0.));

    double xmin = 10.0;
    double ymin = 10.0;
    double zmin = 10.0;

    domainVectors[0][0] = xmin;
    domainVectors[1][1] = ymin;
    domainVectors[2][2] = zmin;
    // initialize the vector domain

    // Initialize the triangulation
    triangulationBase->initializeTriangulationConstruction();
    triangulationBase->createUniformParallelepiped(subdivisions, domainVectors, isPeriodicFlags);
    triangulationBase->finalizeTriangulationConstruction();

    dftefe::size_type numLocallyOwnedCells  = triangulationBase->nLocallyOwnedCells();

    auto triaCellIter = triangulationBase->beginLocal();

    //get the cellvertices vector
    for( ; triaCellIter != triangulationBase->endLocal(); triaCellIter++)
    {
        (*triaCellIter)->getVertices(cellVertices);
        cellVerticesVector.push_back(cellVertices);
    }

    auto cellIter = cellVerticesVector.begin();
    double maxtmp = -DBL_MAX , mintmp = DBL_MAX;
    for( unsigned int k=0;k<dim;k++)
    {
        for ( ; cellIter != cellVerticesVector.end(); ++cellIter)
        {
            auto cellVerticesIter = cellIter->begin();
                for( ; cellVerticesIter != cellIter->end(); ++cellVerticesIter)
                {
                    if(maxtmp<*(cellVerticesIter->begin()+k)) maxtmp = *(cellVerticesIter->begin()+k);
                    if(mintmp>*(cellVerticesIter->begin()+k)) mintmp = *(cellVerticesIter->begin()+k);
                }
        }
        maxbound[k]=maxtmp;
        minbound[k]=mintmp;
    }

    // read the input file and create atomsymbol vector and atom coordinates vector.
    std::vector<dftefe::utils::Point> atomCoordinatesVec;
    std::string inputFileName = "AtomData.in";
    std::ifstream fstream;
    fstream.open(inputFileName);
    std::vector<double> coordinates;
    coordinates.resize(dim,0.);
    std::vector<std::string> atomSymbol;
    std::string symbol;
    atomSymbol.resize(0);
    std::string line;
    while (std::getline(fstream, line)){
        std::stringstream ss(line);
        ss >> symbol; 
        for(unsigned int i=0 ; i<dim ; i++){
            ss >> coordinates[i]; 
        }
        atomCoordinatesVec.push_back(coordinates);
        atomSymbol.push_back(symbol);
    }

    // assume the tolerance value
    double tolerance = 1e-6;

    // Use the atomidsPartition object

    std::vector<dftefe::size_type> nAtoms;

    std::shared_ptr<dftefe::basis::AtomIdsPartition<dim>> atomIdsPartition =
        std::make_shared<dftefe::basis::AtomIdsPartition<dim>>(atomCoordinatesVec,
                                                        minbound,
                                                        maxbound,
                                                        cellVerticesVector,
                                                        tolerance,
                                                        mpi_communicator);
    std::cout<<"--------------Hello Tester from rank"<<rank<<"-----------------";
    std::cout<<"\n--------------Welcome to TestAtomPartitionSerial-------------------\n";

    for( auto i:atomIdsPartition->oldAtomIds())
        std::cout<<i<<",";
    std::cout<<"\n";
    for( auto i:atomIdsPartition->newAtomIds())
        std::cout<<i<<",";
    std::cout<<"\n";
    for( auto i:atomIdsPartition->nAtomIdsInProcessorCumulative())
        std::cout<<i<<",";
    std::cout<<"\n";
    for( auto i:atomIdsPartition->nAtomIdsInProcessor())
        std::cout<<i<<",";
    std::cout<<"\n";
    for( auto i:atomIdsPartition->locallyOwnedAtomIds())
        std::cout<<i<<",";


  // run test
  bool testPass = false;
  {
    const dftefe::size_type nAtomsExpected = atomCoordinatesVec.size();

    const std::vector<dftefe::size_type> &nAtomIdsInProcessor =
      atomIdsPartition->nAtomIdsInProcessor();
    const std::vector<dftefe::size_type> &nAtomIdsInProcessorCumulative =
      atomIdsPartition->nAtomIdsInProcessorCumulative();
    const std::vector<dftefe::size_type> &oldAtomIds =
      atomIdsPartition->oldAtomIds();
    const std::vector<dftefe::size_type> &newAtomIds =
      atomIdsPartition->newAtomIds();
    const std::vector<dftefe::size_type> &locallyOwnedAtomIds =
      atomIdsPartition->locallyOwnedAtomIds();

    // the atoms must be conserved: one entry per processor, summing to the
    // number of atoms read from the input file
    bool countsConserved =
      (nAtomIdsInProcessor.size() == (dftefe::size_type)numProcs);
    dftefe::size_type nAtomsOverProcessors = 0;
    for (dftefe::size_type i = 0; i < nAtomIdsInProcessor.size(); i++)
      nAtomsOverProcessors = nAtomsOverProcessors + nAtomIdsInProcessor[i];
    if (nAtomsOverProcessors != nAtomsExpected)
      countsConserved = false;

    // the cumulative vector is the inclusive prefix sum of the counts
    bool cumulativeMatches =
      (nAtomIdsInProcessorCumulative.size() == nAtomIdsInProcessor.size());
    dftefe::size_type runningSum = 0;
    for (dftefe::size_type i = 0;
         i < nAtomIdsInProcessor.size() &&
         i < nAtomIdsInProcessorCumulative.size(); i++)
    {
      runningSum = runningSum + nAtomIdsInProcessor[i];
      if (nAtomIdsInProcessorCumulative[i] != runningSum)
        cumulativeMatches = false;
    }
    if (nAtomIdsInProcessorCumulative.empty() ||
        nAtomIdsInProcessorCumulative.back() != nAtomsExpected)
      cumulativeMatches = false;

    // old and new ids are mutual inverses, so composing them is identity
    bool idsBiject = (oldAtomIds.size() == nAtomsExpected &&
                      newAtomIds.size() == nAtomsExpected);
    for (dftefe::size_type i = 0;
         i < nAtomsExpected && idsBiject; i++)
    {
      if (oldAtomIds[i] >= nAtomsExpected ||
          newAtomIds[i] >= nAtomsExpected ||
          newAtomIds[oldAtomIds[i]] != i)
        idsBiject = false;
    }

    bool ownershipMatches =
      (locallyOwnedAtomIds.size() == nAtomIdsInProcessor[rank]);
    for (dftefe::size_type i = 0; i < locallyOwnedAtomIds.size(); i++)
    {
      if (locallyOwnedAtomIds[i] >= nAtomsExpected)
        ownershipMatches = false;
    }

    // every vector above is replicated on all ranks, so a rank checking its
    // own copy alone cannot see the ranks disagreeing. Reducing with MIN
    // and with MAX and requiring they match is what catches that.
    std::vector<dftefe::size_type> replicated(0);
    replicated.resize(nAtomIdsInProcessor.size() + 2 * nAtomsExpected, 0);
    for (dftefe::size_type i = 0; i < nAtomIdsInProcessor.size(); i++)
      replicated[i] = nAtomIdsInProcessor[i];
    for (dftefe::size_type i = 0; i < nAtomsExpected; i++)
    {
      replicated[nAtomIdsInProcessor.size() + i] = oldAtomIds[i];
      replicated[nAtomIdsInProcessor.size() + nAtomsExpected + i] =
        newAtomIds[i];
    }

    std::vector<dftefe::size_type> replicatedMin(0);
    replicatedMin.resize(replicated.size(), 0);
    std::vector<dftefe::size_type> replicatedMax(0);
    replicatedMax.resize(replicated.size(), 0);

    dftefe::utils::mpi::MPIAllreduce<dftefe::utils::MemorySpace::HOST>(
      replicated.data(),
      replicatedMin.data(),
      replicated.size(),
      dftefe::utils::mpi::MPIUnsignedLong,
      dftefe::utils::mpi::MPIMin,
      mpi_communicator);

    dftefe::utils::mpi::MPIAllreduce<dftefe::utils::MemorySpace::HOST>(
      replicated.data(),
      replicatedMax.data(),
      replicated.size(),
      dftefe::utils::mpi::MPIUnsignedLong,
      dftefe::utils::mpi::MPIMax,
      mpi_communicator);

    bool ranksAgree = true;
    for (dftefe::size_type i = 0; i < replicated.size(); i++)
    {
      if (replicatedMin[i] != replicatedMax[i])
        ranksAgree = false;
    }

    bool totalMatches =
      (atomIdsPartition->nTotalAtomIds() == nAtomsExpected);

    std::cout << "\natoms " << nAtomsExpected << ", counts conserved "
              << countsConserved << ", cumulative matches "
              << cumulativeMatches << ", ids biject " << idsBiject
              << ", ownership matches " << ownershipMatches
              << ", ranks agree " << ranksAgree << ", total matches "
              << totalMatches << "\n";

    if (countsConserved && cumulativeMatches && idsBiject &&
        ownershipMatches && ranksAgree && totalMatches)
      testPass = true;
    else
      testPass = false;
  }

  std::cout << " test status = " << testPass << "\n" << std::flush;


  return testPass ? 0 : 1;
}
