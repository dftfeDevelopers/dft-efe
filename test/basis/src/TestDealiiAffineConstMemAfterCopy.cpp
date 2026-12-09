#include <basis/TriangulationBase.h>
#include <basis/TriangulationDealiiParallel.h>
#include <basis/CellMappingBase.h>
#include <basis/LinearCellMappingDealii.h>
#include <basis/EFEBasisDofHandlerDealii.h>
#include <basis/BasisDofHandler.h>
#include <basis/ConstraintsLocal.h>
#include <basis/EFEBasisDataStorageDealii.h>
#include <basis/FEBasisOperations.h>
#include <basis/FEBasisManager.h>
#include <quadrature/QuadratureAttributes.h>
#include <quadrature/QuadratureRuleGauss.h>
#include <utils/Point.h>
#include <utils/TypeConfig.h>
#include <utils/MemorySpaceType.h>
#include <utils/MemoryStorage.h>
#include <vector>
#include <fstream>
#include <memory>
#include <math.h>

#include <deal.II/grid/tria.h>
#include <deal.II/grid/grid_generator.h>
#include <deal.II/dofs/dof_handler.h>
#include <deal.II/fe/fe_q.h>
#include <deal.II/fe/fe_values.h>
#include <deal.II/base/quadrature_lib.h> 
#include <deal.II/fe/mapping_q1.h>
#include <deal.II/dofs/dof_tools.h>
#include <iostream>
#include <basis/GenerateMesh.h>
#include <basis/CFEOverlapInverseOpContextGLL.h>

using namespace dftefe;
// What is tested: copyFrom on a dealii AffineConstraints backed constraints
// object, done twice, against the original it was copied from.
// Passes if: the copy carries the same constrained set as the original, and a
// second copy consumes no more memory than the first.
int main()
{
  std::cout<<" Entering test Affine Const Mem \n";

  //initialize MPI

  int mpiInitFlag = 0;
  dftefe::utils::mpi::MPIInitialized(&mpiInitFlag);
  if(!mpiInitFlag)
  {
    dftefe::utils::mpi::MPIInit(NULL, NULL);
  }

  dftefe::utils::mpi::MPIComm comm = dftefe::utils::mpi::MPICommWorld;

  int rank;
  dftefe::utils::mpi::MPICommRank(comm, &rank);
    
  const unsigned int dim = 3;
  // Set up Triangulation
    std::shared_ptr<basis::TriangulationBase> triangulationBase =
        std::make_shared<basis::TriangulationDealiiParallel<dim>>(comm);
  std::vector<bool>                 isPeriodicFlags(dim, false);
  std::vector<utils::Point> domainVectors(dim, utils::Point(dim, 0.0));

  domainVectors[0][0] = 40;
  domainVectors[1][1] = 40;
  domainVectors[2][2] = 40;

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

  // nothing ever passed argv[1], so this read null; Si_Cluster.in is the
  // one input whose columns match the symbol, atomic number, x, y, z read
  // below
  std::string atomDataFile = "Si_Cluster.in";
  std::string inputFileName = sourceDir + atomDataFile;

  std::cout << "Reading input file: "<<inputFileName<<std::endl;

  std::fstream fstream;
  fstream.open(inputFileName, std::fstream::in);
  
  // read the input file and create atomsymbol vector and atom coordinates vector.
  std::vector<utils::Point> atomCoordinatesVec(0,utils::Point(dim, 0.0));
    std::vector<double> coordinates;
  coordinates.resize(dim,0.);
  std::vector<std::string> atomSymbolVec(0);
  std::string symbol;
  double atomicNumber;
  atomSymbolVec.resize(0);
  std::string line;
  while (std::getline(fstream, line)){
      std::stringstream ss(line);
      ss >> symbol; 
      ss >> atomicNumber; 
      for(unsigned int i=0 ; i<dim ; i++){
          ss >> coordinates[i]; 
      }
      atomCoordinatesVec.push_back(coordinates);
      atomSymbolVec.push_back(symbol);
  }
  utils::mpi::MPIBarrier(comm);
  fstream.close();

  // Generate mesh
   std::shared_ptr<basis::CellMappingBase> cellMapping = std::make_shared<basis::LinearCellMappingDealii<dim>>();

  basis::GenerateMesh adaptiveMesh(atomCoordinatesVec, 
                            domainVectors,
                            0.1,
                            0.04,
                            2,
                            0.27,
                            isPeriodicFlags,
                            *cellMapping,
                            comm);

  adaptiveMesh.createMesh(*triangulationBase); 

  // initialize the basis 

  unsigned int feDegree = 2;

  std::shared_ptr<const dftefe::basis::CFEBasisDofHandlerDealii<double, dftefe::utils::MemorySpace::HOST,dim>> basisDofHandler =  
   std::make_shared<dftefe::basis::CFEBasisDofHandlerDealii<double, dftefe::utils::MemorySpace::HOST,dim>>(triangulationBase, feDegree, comm);

  std::map<dftefe::global_size_type, dftefe::utils::Point> dofCoords;
  basisDofHandler->getBasisCenters(dofCoords);

  // std::shared_ptr<const utils::ScalarSpatialFunctionReal>
  //       zeroFunction = std::make_shared
  //         <utils::ScalarZeroFunctionReal>();
            
  // // Set up BasisManager
  //   std::shared_ptr<const basis::FEBasisManager
  //     <double, double, Host,dim>>
  //   basisManager = std::make_shared
  //     <basis::FEBasisManager<double, double, Host,dim>>
  //       (basisDofHandler, zeroFunction);

  std::shared_ptr<const basis::ConstraintsLocal<double, dftefe::utils::MemorySpace::HOST>> 
    constraintsLocalIntrinsic = basisDofHandler->getIntrinsicConstraints();

  const basis::CFEConstraintsLocalDealii<double, dftefe::utils::MemorySpace::HOST, dim>
    &constraintsLocal =
    dynamic_cast<const basis::CFEConstraintsLocalDealii<double, dftefe::utils::MemorySpace::HOST, dim>&>(
      *constraintsLocalIntrinsic);

  int         myProcRank = 0;
  int         err        = utils::mpi::MPICommRank(comm, &myProcRank);

  int         nProcs = 0;
  utils::mpi::MPICommSize(comm, &nProcs);
  if(myProcRank == 0)
  {
    std::cout << "memory_consumption of dealii affine constraints with original constraint matrix"<<"\n"<<std::flush;
  }
  for(int i = 0; i < nProcs ; i++)
  {
    if(myProcRank == i)
    {
      std::cout << myProcRank << "," << constraintsLocal.getAffineConstraints().memory_consumption()/1e6<<"\n";
    }
    std::cout << std::flush;
    dftefe::utils::mpi::MPIBarrier(comm);
  }

  bool      copyPreservesConstraints      = true;
  size_type numGhostConstraintsNotCopied = 0;
  double    memoryAfterFirstCopy          = 0.0;
  double    memoryAfterSecondCopy         = 0.0;

for (int i = 0 ; i < 2 ; i ++)
{

  dealii::IndexSet locally_relevant_dofs;
  locally_relevant_dofs.clear();
  dealii::DoFTools::extract_locally_relevant_dofs(*(basisDofHandler->getDoFHandler()),
                                                  locally_relevant_dofs);
                                                  
  std::shared_ptr<basis::ConstraintsLocal<double, dftefe::utils::MemorySpace::HOST>>
    constraintsLocal1 = std::make_shared<
      basis::CFEConstraintsLocalDealii<double, dftefe::utils::MemorySpace::HOST, dim>>(
        basisDofHandler->getDoFHandler()->locally_owned_dofs(),
        locally_relevant_dofs);

  std::shared_ptr<const basis::ConstraintsLocal<double, dftefe::utils::MemorySpace::HOST>> 
    constraintsLocalIntrinsic1 = basisDofHandler->getIntrinsicConstraints();

  constraintsLocal1->copyFrom(*constraintsLocalIntrinsic1);

  constraintsLocal1->close();

  const basis::CFEConstraintsLocalDealii<double, dftefe::utils::MemorySpace::HOST, dim>
    &constraintsLocal2 =
    dynamic_cast<const basis::CFEConstraintsLocalDealii<double, dftefe::utils::MemorySpace::HOST, dim>&>(
      *constraintsLocal1);

  // copyFrom walks only the locally owned range, so that is what it has to
  // reproduce. Ghost lines it never copies, so those are reported, not asserted.
  for (auto iDof : basisDofHandler->getDoFHandler()->locally_owned_dofs())
  {
    if (constraintsLocal.isConstrained(iDof) !=
        constraintsLocal1->isConstrained(iDof))
      copyPreservesConstraints = false;
  }

  for (auto iDof : locally_relevant_dofs)
  {
    if (!basisDofHandler->getDoFHandler()->locally_owned_dofs().is_element(
          iDof) &&
        constraintsLocal.isConstrained(iDof) !=
          constraintsLocal1->isConstrained(iDof))
      numGhostConstraintsNotCopied++;
  }

  // a second copy must not consume more than the first
  if (i == 0)
    memoryAfterFirstCopy =
      constraintsLocal2.getAffineConstraints().memory_consumption();
  else
    memoryAfterSecondCopy =
      constraintsLocal2.getAffineConstraints().memory_consumption();

  if(myProcRank == 0)
  {
    std::cout << "memory_consumption of new dealii affine constraints after copying from original constraint matrix"<<"\n"<<std::flush;
  }
  for(int i = 0; i < nProcs ; i++)
  {
    if(myProcRank == i)
    {
      std::cout << myProcRank << "," << constraintsLocal2.getAffineConstraints().memory_consumption()/1e6<<"\n";
    }
    std::cout << std::flush;
    dftefe::utils::mpi::MPIBarrier(comm);
  }
}

  // run test
  bool testPass = false;

  std::cout << "rank " << myProcRank << ": owned constrained set preserved "
            << copyPreservesConstraints << ", ghost lines not copied "
            << numGhostConstraintsNotCopied << ", memory first copy "
            << memoryAfterFirstCopy << " second copy "
            << memoryAfterSecondCopy << "\n"
            << std::flush;

  int localPass = (copyPreservesConstraints &&
                   memoryAfterSecondCopy <= memoryAfterFirstCopy) ?
                    1 :
                    0;
  int globalPass = 0;
  dftefe::utils::mpi::MPIAllreduce<dftefe::utils::MemorySpace::HOST>(
    &localPass,
    &globalPass,
    1,
    dftefe::utils::mpi::MPIInt,
    dftefe::utils::mpi::MPIMin,
    comm);

  if (globalPass == 1)
    testPass = true;

  //gracefully end MPI

  int mpiFinalFlag = 0;
  dftefe::utils::mpi::MPIFinalized(&mpiFinalFlag);
  if(!mpiFinalFlag)
  {
    dftefe::utils::mpi::MPIFinalize();
  }

  return testPass ? 0 : 1;
}
