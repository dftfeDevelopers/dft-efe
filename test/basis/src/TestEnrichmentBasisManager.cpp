#include <basis/TriangulationBase.h>
#include <basis/TriangulationDealiiParallel.h>
#include <basis/CellMappingBase.h>
#include <basis/LinearCellMappingDealii.h>
#include <basis/EFEBasisDofHandlerDealii.h>
#include <basis/BasisDofHandler.h>
#include <basis/ConstraintsLocal.h>
#include <basis/EFEBasisDataStorageDealii.h>
#include <basis/CFEBasisDataStorageDealii.h>
#include <basis/FEBasisOperations.h>
#include <quadrature/QuadratureAttributes.h>
#include <quadrature/QuadratureRuleGauss.h>
#include <utils/Point.h>
#include <utils/TypeConfig.h>
#include <utils/Exceptions.h>
#include <cstdlib>
#include <utils/MemorySpaceType.h>
#include <utils/MemoryStorage.h>
#include <vector>
#include <fstream>
#include <memory>

#include <deal.II/grid/tria.h>
#include <deal.II/grid/grid_generator.h>
#include <deal.II/dofs/dof_handler.h>
#include <deal.II/fe/fe_q.h>
#include <deal.II/fe/fe_values.h>
#include <deal.II/base/quadrature_lib.h>
#include <deal.II/fe/mapping_q1.h>
#include <deal.II/dofs/dof_tools.h>

#include <iostream>
#include <cmath>

// What is tested: the enriched FE dof handler and basis data storage built on
// an enrichment classical interface, over a uniform parallelepiped.
// Passes if: the locally owned classical and enriched ranges account for every
// global dof exactly once, and the quadrature integrates the domain volume.
int main()
{

  std::cout<<" Entering test enrichment basis manager\n";
  // Set up linAlgcontext

  // initialize the MPI environment
  dftefe::utils::mpi::MPIInit(NULL, NULL);

  dftefe::utils::mpi::MPIComm comm = dftefe::utils::mpi::MPICommWorld;

  std::shared_ptr<dftefe::linearAlgebra::LinAlgOpContext
    <dftefe::utils::MemorySpace::HOST>> linAlgOpContext =
    std::make_shared<dftefe::linearAlgebra::LinAlgOpContext
    <dftefe::utils::MemorySpace::HOST>>(0);
    
  // Set up Triangulation
  const unsigned int dim = 3;
  std::shared_ptr<dftefe::basis::TriangulationBase> triangulationBase =
    std::make_shared<dftefe::basis::TriangulationDealiiParallel<dim>>(comm);
  std::vector<dftefe::size_type>         subdivisions = {5, 5, 5};
  std::vector<bool>                 isPeriodicFlags(dim, false);
  std::vector<dftefe::utils::Point> domainVectors(dim,
                                                  dftefe::utils::Point(dim, 0.0));


  double xmax = 10.0;
  double ymax = 10.0;
  double zmax = 10.0;

  domainVectors[0][0] = xmax;
  domainVectors[1][1] = ymax;
  domainVectors[2][2] = zmax;

  // initialize the triangulation
  triangulationBase->initializeTriangulationConstruction();
  triangulationBase->createUniformParallelepiped(subdivisions,
                                                 domainVectors,
                                                 isPeriodicFlags);
  triangulationBase->finalizeTriangulationConstruction();
 
  triangulationBase->executeCoarseningAndRefinement();
  triangulationBase->finalizeTriangulationConstruction();

  // Enrichment data file consisting of g(r,\theta,\phi) = f(r)*Y_lm(\theta, \phi)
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
    dftefe::utils::throwException(false,
                          "dftefe_path does not exist!");
  }
  std::string atomDataFile = "AtomData.in";
  std::string inputFileName = sourceDir + atomDataFile;
  std::fstream fstream;

  fstream.open(inputFileName, std::fstream::in);
  
  // read the input file and create atomsymbol vector and atom coordinates vector.
  std::vector<dftefe::utils::Point> atomCoordinatesVec;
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
  dftefe::utils::mpi::MPIBarrier(comm);
      
  std::map<std::string, std::string> atomSymbolToFilename;
  for (auto i:atomSymbol )
  {
      atomSymbolToFilename[i] = sourceDir + i + ".json";
  }

  std::vector<std::string> fieldNames{"vtotal"};
  std::vector<std::string> metadataNames{ "symbol", "Z", "charge", "NR" };
  std::map<std::string, std::string> additionalParams{
    {"rcsmear", "0.5"},
    {"vTotCutOffSmoothness", "0.25,1.0"}};

  std::shared_ptr<dftefe::atoms::AtomSphericalDataContainer>  atomSphericalDataContainer = 
      std::make_shared<dftefe::atoms::AtomSphericalDataContainer>(
      dftefe::atoms::AtomSphericalDataType::ENRICHMENT,
      atomSymbolToFilename,
                                                      fieldNames,
                                                      metadataNames,
                                                      additionalParams);

  std::string fieldName = "vtotal";
  double atomPartitionTolerance = 1e-6;

  // Make pristine EFE basis

  // 1. Make EnrichmentClassicalInterface object for Pristine enrichment
  // 2. Input to the EFEBasisDofHandler(eci, feOrder) 
  // 3. Make EFEBasisDataStorage with input as quadratureContainer.

  unsigned int feOrder = 2;
  std::shared_ptr<const dftefe::basis::FEBasisDofHandler
    <double, dftefe::utils::MemorySpace::HOST, dim>>
    cfeBasisDofHandlerForECI = std::make_shared<
    dftefe::basis::CFEBasisDofHandlerDealii
    <double, dftefe::utils::MemorySpace::HOST, dim>>
    (triangulationBase, feOrder, comm);

  std::shared_ptr<dftefe::basis::EnrichmentClassicalInterfaceSpherical
                          <double,
                                                                       double,
                                                                       dftefe::utils::MemorySpace::HOST,
                                                                       dim>>
                          enrichClassIntfce = std::make_shared<dftefe::basis::EnrichmentClassicalInterfaceSpherical
                          <double,
                                                                                                                    double,
                                                                                                                    dftefe::utils::MemorySpace::HOST,
                                                                                                                    dim>>
                          (cfeBasisDofHandlerForECI,
                          atomSphericalDataContainer,
                          atomPartitionTolerance,
                          atomSymbol,
                          atomCoordinatesVec,
                          fieldName,
                          comm);

  // initialize the basis
  std::shared_ptr<dftefe::basis::FEBasisDofHandler<double, dftefe::utils::MemorySpace::HOST,dim>> basisDofHandler =  
    std::make_shared<dftefe::basis::EFEBasisDofHandlerDealii<double, double,dftefe::utils::MemorySpace::HOST,dim>>(
      enrichClassIntfce, comm);
  std::map<dftefe::global_size_type, dftefe::utils::Point> dofCoords;
  basisDofHandler->getBasisCenters(dofCoords);

  std::cout << "Locally owned cells : " << basisDofHandler->nLocallyOwnedCells() << "\n";
  std::cout << "Total Number of dofs : " << basisDofHandler->nGlobalNodes() << "\n";

  std::cout << (basisDofHandler->getLocallyOwnedRanges()[0]).first << 
    "," << (basisDofHandler->getLocallyOwnedRanges()[0]).second << ";" << 
    (basisDofHandler->getLocallyOwnedRanges()[1]).first << "," << 
    (basisDofHandler->getLocallyOwnedRanges()[1]).second;

  // Set up the quadrature rule
  unsigned int num1DGaussSize =4;

  dftefe::quadrature::QuadratureRuleAttributes quadAttr(dftefe::quadrature::QuadratureFamily::GAUSS,true,num1DGaussSize);

  dftefe::basis::BasisStorageAttributesBoolMap basisAttrMap;
  basisAttrMap[dftefe::basis::BasisStorageAttributes::StoreValues] = true;
  basisAttrMap[dftefe::basis::BasisStorageAttributes::StoreGradient] = true;
  basisAttrMap[dftefe::basis::BasisStorageAttributes::StoreHessian] = true;
  basisAttrMap[dftefe::basis::BasisStorageAttributes::StoreOverlap] = true;
  basisAttrMap[dftefe::basis::BasisStorageAttributes::StoreGradNiGradNj] = true;
  basisAttrMap[dftefe::basis::BasisStorageAttributes::StoreJxW] = true;

  // Set up the FE Basis Data Storage
  std::shared_ptr<dftefe::basis::BasisDataStorage<double, dftefe::utils::MemorySpace::HOST>> feBasisData =
    std::make_shared<dftefe::basis::EFEBasisDataStorageDealii<double, double, dftefe::utils::MemorySpace::HOST,dim>>
    (basisDofHandler, quadAttr, basisAttrMap, *linAlgOpContext);

  // evaluate basis data
  feBasisData->evaluateBasisData(quadAttr, basisAttrMap);

  // run test
  bool testPass = false;

  const double domainVolume      = xmax * ymax * zmax;
  const double volumeTolerance   = 1e-8;

  // the locally owned ranges of the classical and the enriched blocks must
  // together account for every global dof exactly once
  dftefe::global_size_type localOwnedDofs = 0;
  for (auto i : basisDofHandler->getLocallyOwnedRanges())
    localOwnedDofs += (i.second - i.first);

  dftefe::global_size_type globalOwnedDofs = 0;
  dftefe::utils::mpi::MPIAllreduce<dftefe::utils::MemorySpace::HOST>(
    &localOwnedDofs,
    &globalOwnedDofs,
    1,
    dftefe::utils::mpi::MPIUnsignedLong,
    dftefe::utils::mpi::MPISum,
    comm);

  double localQuadratureVolume = 0.0;
  for (auto i : feBasisData->getQuadratureRuleContainer()->getJxW())
    localQuadratureVolume += i;

  double globalQuadratureVolume = 0.0;
  dftefe::utils::mpi::MPIAllreduce<dftefe::utils::MemorySpace::HOST>(
    &localQuadratureVolume,
    &globalQuadratureVolume,
    1,
    dftefe::utils::mpi::MPIDouble,
    dftefe::utils::mpi::MPISum,
    comm);

  std::cout << "global owned dofs: " << globalOwnedDofs << " of "
            << basisDofHandler->nGlobalNodes() << "\n";
  std::cout << "quadrature volume: " << globalQuadratureVolume << " of "
            << domainVolume << "\n";

  if (globalOwnedDofs == basisDofHandler->nGlobalNodes() &&
      std::abs(globalQuadratureVolume - domainVolume) <
        volumeTolerance * domainVolume)
    testPass = true;

  std::shared_ptr<const dftefe::utils::ScalarSpatialFunctionReal>
    zeroFunction = std::make_shared<
      dftefe::utils::ScalarZeroFunctionReal>();

  // // Set up BasisManager
  std::shared_ptr<const dftefe::basis::BasisManager<double, dftefe::utils::MemorySpace::HOST>> basisManager =
    std::make_shared<dftefe::basis::FEBasisManager<double, double, dftefe::utils::MemorySpace::HOST,dim>>
    (basisDofHandler, zeroFunction);

  // std::vector<std::pair<dftefe::global_size_type, dftefe::global_size_type>> vec = basisManager->getLocallyOwnedRanges();
  // for (auto i:vec )
  // {
  //   std::cout<< i.first << "," << i.second << "\n" ;
  // }

  // // // Set up basis Operations
  // // dftefe::basis::FEBasisOperations<double, double, dftefe::utils::MemorySpace::HOST,dim> feBasisOp(feBasisData,50);


  // // std::shared_ptr<dftefe::basis::FEBasisDofHandler> basisDofHandlerCFE =   std::make_shared<dftefe::basis::FEBasisDofHandlerDealii<dim>>(triangulationBase, feOrder);
  // // std::shared_ptr<dftefe::basis::BasisDataStorage<double, dftefe::utils::MemorySpace::HOST>> feBasisDataCFE =
  // //   std::make_shared<dftefe::basis::FEBasisDataStorageDealii<double, dftefe::utils::MemorySpace::HOST,dim>>
  // //   (basisDofHandlerCFE, quadAttr, basisAttrMap, *linAlgOpContext);
  // // feBasisDataCFE->evaluateBasisData(quadAttr, basisAttrMap);

  dftefe::utils::mpi::MPIFinalize();

  return testPass ? 0 : 1;
}
