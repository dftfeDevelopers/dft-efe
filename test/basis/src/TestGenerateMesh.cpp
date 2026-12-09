// What is tested: GenerateMesh, which refines a 24 cubed domain around the
// atoms in the data file down to 0.1 near an atom and 0.5 within a radius
// of 2 of one.

// Passes if: the mesh is non empty, genuinely graded, its finest cells
// reach the size asked for at an atom, and no cell exceeds the domain. The
// grading is the load bearing one: a mesh that refined nowhere would still
// be a valid triangulation and would otherwise pass. The extremes are
// reduced across ranks, since each rank holds only part of the mesh.

#include <iomanip>
#include <cmath>
#include <basis/TriangulationBase.h>
#include <basis/TriangulationDealiiParallel.h>
#include <basis/CellMappingBase.h>
#include <basis/LinearCellMappingDealii.h>
#include <vector>
#include <cmath>
#include <memory>
#include <basis/GenerateMesh.h>
#include <iostream>
#include <fstream>

using namespace dftefe;

int main()
{
  std::cout<<" Entering test generate Mesh \n";
  //initialize MPI

  int mpiInitFlag = 0;
  utils::mpi::MPIInitialized(&mpiInitFlag);
  if(!mpiInitFlag)
  {
    utils::mpi::MPIInit(NULL, NULL);
  }

  utils::mpi::MPIComm comm = utils::mpi::MPICommWorld;

    // Get the rank of the process
  int rank;
  utils::mpi::MPICommRank(comm, &rank);

    // Get nProcs
    int numProcs;
    utils::mpi::MPICommSize(comm, &numProcs);

  // Set up Triangulation
  const unsigned int dim = 3;
  double xmax = 24.0;
  double ymax = 24.0;
  double zmax = 24.0;
  double radiusAtAtom = 0.5;
  double meshSizeAtAtom = 0.1;
  double radiusAroundAtom = 2.0;
  double meshSizeAroundAtom = 0.5;
  
  // Set up Triangulation
    std::shared_ptr<basis::TriangulationBase> triangulationBase =
        std::make_shared<basis::TriangulationDealiiParallel<dim>>(comm);
  std::vector<bool>                 isPeriodicFlags(dim, false);
  std::vector<utils::Point> domainVectors(dim, utils::Point(dim, 0.0));

  domainVectors[0][0] = xmax;
  domainVectors[1][1] = ymax;
  domainVectors[2][2] = zmax;

    char* dftefe_path = getenv("DFTEFE_PATH");
    std::string sourceDir;
    // if executes if a non null value is returned
    // otherwise else executes
    if (dftefe_path != NULL) 
    {
      sourceDir = (std::string)dftefe_path + "/test/basis/src/";
    }
    else
    {
      utils::throwException(false,
                            "dftefe_path does not exist!");
    }
    std::string atomDataFile = "AtomClusterData.in";
    std::string inputFileName = sourceDir + atomDataFile;

  std::fstream fstream;
  fstream.open(inputFileName, std::fstream::in);
  
  // read the input file and create atomsymbol vector and atom coordinates vector.
  std::vector<utils::Point> atomCoordinatesVec(0,utils::Point(dim, 0.0));
    std::vector<double> coordinates;
  coordinates.resize(dim,0.);
  std::vector<std::string> atomSymbolVec;
  std::string symbol;
  atomSymbolVec.resize(0);
  std::string line;
  while (std::getline(fstream, line)){
      std::stringstream ss(line);
      ss >> symbol; 
      for(unsigned int i=0 ; i<dim ; i++){
          ss >> coordinates[i]; 
      }
      atomCoordinatesVec.push_back(coordinates);
      atomSymbolVec.push_back(symbol);
  }
  utils::mpi::MPIBarrier(comm);
  fstream.close();

   std::shared_ptr<basis::CellMappingBase> cellMapping = std::make_shared<basis::LinearCellMappingDealii<dim>>();

  basis::GenerateMesh adaptiveMesh(atomCoordinatesVec, 
                            domainVectors,
                            radiusAtAtom,
                            meshSizeAtAtom,
                            radiusAroundAtom,
                            meshSizeAroundAtom,
                            isPeriodicFlags,
                            *cellMapping,
                            comm);

  adaptiveMesh.createMesh(*triangulationBase);                        

  // std::fstream out;  
  // out.open("grid.vtk", std::fstream::out);
  // if (out.is_open()) { 
  //   utils::mpi::MPIBarrier(comm);
  //   triangulationBase->writeToVtkFile(out);
  //   utils::mpi::MPIBarrier(comm);
  //   out.close(); 
  //   std::cout << "Data was written to grid.vtk\n";
  // }
  // else {
  //   std::cout << "Error opening file\n";
  // }

  // run test
  bool testPass = false;
  {
    // the finest cells must reach the size asked for around an atom; a
    // cube of side h has diameter h*sqrt(3)
    const double finestDiameterExpected = meshSizeAtAtom * std::sqrt(3.0);
    const double coarsestDiameterBound  = xmax * std::sqrt(3.0);

    double minDiameterLocal = coarsestDiameterBound;
    double maxDiameterLocal = 0.0;
    basis::TriangulationBase::TriangulationCellIterator it =
      triangulationBase->beginLocal();
    for (; it != triangulationBase->endLocal(); ++it)
      {
        double cellDiameter = (*it)->diameter();
        if (cellDiameter < minDiameterLocal)
          minDiameterLocal = cellDiameter;
        if (cellDiameter > maxDiameterLocal)
          maxDiameterLocal = cellDiameter;
      }

    // each rank holds only part of the mesh, so the extremes are reduced
    double minDiameter = 0.0;
    double maxDiameter = 0.0;
    utils::mpi::MPIAllreduce<utils::MemorySpace::HOST>(
      &minDiameterLocal, &minDiameter, 1,
      utils::mpi::MPIDouble, utils::mpi::MPIMin, comm);
    utils::mpi::MPIAllreduce<utils::MemorySpace::HOST>(
      &maxDiameterLocal, &maxDiameter, 1,
      utils::mpi::MPIDouble, utils::mpi::MPIMax, comm);

    // a mesh that refined nowhere would have every cell the same size, so
    // the grading is what says the adaptive path ran at all
    bool meshIsGraded   = (minDiameter < maxDiameter);
    bool reachedFinest  =
      (minDiameter <= finestDiameterExpected * (1.0 + 1e-9));
    bool withinDomain   = (maxDiameter <= coarsestDiameterBound);
    bool meshIsNonEmpty = (triangulationBase->nGlobalCells() > 0);

    if (rank == 0)
      std::cout << std::setprecision(16) << "global cells "
                << triangulationBase->nGlobalCells() << ", smallest diameter "
                << minDiameter << " (asked for at most "
                << finestDiameterExpected << "), largest diameter "
                << maxDiameter << "\n";

    if (meshIsNonEmpty && meshIsGraded && reachedFinest && withinDomain)
      testPass = true;
    else
      testPass = false;
  }

  if (rank == 0)
    std::cout << " test status = " << testPass << "\n" << std::flush;

  int mpiFinalFlag = 0;
  utils::mpi::MPIFinalized(&mpiFinalFlag);
  if(!mpiFinalFlag)
  {
    utils::mpi::MPIFinalize();
  }

  return testPass ? 0 : 1;
}
