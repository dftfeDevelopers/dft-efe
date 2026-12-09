// What is tested: FEBasisOperations::computeFEMatrices against the matrices
// the basis data storage already holds, for two forms. The grad dot grad
// form must reproduce getBasisGradNiGradNjInAllCells, and the identity
// form weighted by a field set to the constant 3 must reproduce three
// times getBasisOverlapInAllCells.

// Passes if: every entry of both agrees to 1e-12. Both sides are assembled
// from the same quadrature and basis, so they agree to roundoff rather
// than approximately. The two comparisons were already written here; they
// printed their mismatches and let the test pass anyway.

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
#include <atoms/AtomSevereFunction.h>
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

int main()
{

  std::cout<<" Entering test Compute FE Matrices\n";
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
  dftefe::size_type numComponents = 1;
  std::shared_ptr<dftefe::basis::TriangulationBase> triangulationBase =
    std::make_shared<dftefe::basis::TriangulationDealiiParallel<dim>>(comm);
  std::vector<dftefe::size_type>         subdivisions = {10, 10, 10};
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

  unsigned int feOrder = 3;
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

    // Set up the vector of scalarSpatialRealFunctions for adaptive quadrature
    // no smearing radius existed here; the adaptive refinement
    // criterion now needs one
    double rc = 0.5;

    // charge per atom from the enrichment data's atomic number,
    // negated for the electron convention these functions take
    std::vector<double> atomChargesVec(atomCoordinatesVec.size());
    for (dftefe::size_type i = 0; i < atomCoordinatesVec.size(); i++)
      atomChargesVec[i] = (-1.0) * std::stod(
        atomSphericalDataContainer->getMetadata(atomSymbol[i], "Z"));

    std::vector<std::shared_ptr<const dftefe::utils::ScalarSpatialFunctionReal>> functionsVec(0);
    unsigned int numfun = 1;
    functionsVec.resize(numfun); // Enrichment Functions
    std::vector<double> absoluteTolerances(numfun), relativeTolerances(numfun);
    std::vector<double> integralThresholds(numfun);
    for ( unsigned int i=0 ;i < functionsVec.size() ; i++ )
    {
        functionsVec[i] = std::make_shared<dftefe::atoms::AtomSevereFunction<
          dftefe::utils::MemorySpace::HOST>>(
          atomCoordinatesVec,
          atomChargesVec,
          rc,
          dftefe::atoms::AtomSevereFuncType::Atomic::vSmearSq,
          1.0,
          linAlgOpContext.get());
        absoluteTolerances[i] = 1e-3;
        relativeTolerances[i] = 1e-3;
        integralThresholds[i] = 1e-3;
    }

    double smallestCellVolume = 1e-12;
    unsigned int maxRecursion = 1000;

    //Set up quadAttr for Rhs and OverlapMatrix

    dftefe::quadrature::QuadratureRuleAttributes quadAttrAdaptive(dftefe::quadrature::QuadratureFamily::ADAPTIVE,false);

    // Set up base quadrature rule for adaptive quadrature 

    unsigned int num1DGaussSize =4;
    std::shared_ptr<dftefe::quadrature::QuadratureRule> baseQuadRule =
    std::make_shared<dftefe::quadrature::QuadratureRuleGauss>(dim, num1DGaussSize);

    std::shared_ptr<dftefe::basis::CellMappingBase> cellMapping = std::make_shared<dftefe::basis::LinearCellMappingDealii<dim>>();
    std::shared_ptr<dftefe::basis::ParentToChildCellsManagerBase> parentToChildCellsManager = std::make_shared<dftefe::basis::ParentToChildCellsManagerDealii<dim>>();

    std::shared_ptr<dftefe::quadrature::QuadratureRuleContainer> quadRuleContainerAdaptive =
      std::make_shared<dftefe::quadrature::QuadratureRuleContainer>
      (quadAttrAdaptive, 
      baseQuadRule, 
      triangulationBase, 
      *cellMapping, 
      *parentToChildCellsManager,
      functionsVec,
      absoluteTolerances,
      relativeTolerances,
      integralThresholds,
      smallestCellVolume,
      maxRecursion);

  // initialize the basis
  std::shared_ptr<dftefe::basis::FEBasisDofHandler<double, dftefe::utils::MemorySpace::HOST,dim>> basisDofHandler =  
    std::make_shared<dftefe::basis::EFEBasisDofHandlerDealii<double, double,dftefe::utils::MemorySpace::HOST,dim>>(
      enrichClassIntfce, comm);
  std::map<dftefe::global_size_type, dftefe::utils::Point> dofCoords;
  basisDofHandler->getBasisCenters(dofCoords);

  std::cout << "Locally owned cells : " << basisDofHandler->nLocallyOwnedCells() << "\n";
  std::cout << "Total Number of dofs : " << basisDofHandler->nGlobalNodes() << "\n";

  dftefe::basis::BasisStorageAttributesBoolMap basisAttrMap;
  basisAttrMap[dftefe::basis::BasisStorageAttributes::StoreValues] = true;
  basisAttrMap[dftefe::basis::BasisStorageAttributes::StoreGradient] = true;
  basisAttrMap[dftefe::basis::BasisStorageAttributes::StoreHessian] = false;
  basisAttrMap[dftefe::basis::BasisStorageAttributes::StoreOverlap] = true;
  basisAttrMap[dftefe::basis::BasisStorageAttributes::StoreGradNiGradNj] = true;
  basisAttrMap[dftefe::basis::BasisStorageAttributes::StoreJxW] = true;

  // Set up the FE Basis Data Storage
  std::shared_ptr<dftefe::basis::FEBasisDataStorage<double, dftefe::utils::MemorySpace::HOST>> feBasisData =
    std::make_shared<dftefe::basis::EFEBasisDataStorageDealii<double, double, dftefe::utils::MemorySpace::HOST,dim>>
    (basisDofHandler, quadAttrAdaptive, basisAttrMap, *linAlgOpContext);

  // evaluate basis data
  feBasisData->evaluateBasisData(quadAttrAdaptive, quadRuleContainerAdaptive, basisAttrMap);

  // Set up BasisManager
  std::shared_ptr<const dftefe::basis::BasisManager<double, dftefe::utils::MemorySpace::HOST>> basisManager =
    std::make_shared<dftefe::basis::FEBasisManager<double, double, dftefe::utils::MemorySpace::HOST,dim>>
    (basisDofHandler);

  // Set up basis Operations
  dftefe::basis::FEBasisOperations<double, double, dftefe::utils::MemorySpace::HOST,dim> feBasisOp(feBasisData,50);

  dftefe::quadrature::QuadratureValuesContainer<double, dftefe::utils::MemorySpace::HOST> f(quadRuleContainerAdaptive, numComponents);

  for (dftefe::size_type iCell = 0; iCell < quadRuleContainerAdaptive->nCells();
        iCell++)
    {
      for (dftefe::size_type iComp = 0; iComp < numComponents; iComp++)
        {
          dftefe::size_type             quadId = 0;
          std::vector<double> a(
            quadRuleContainerAdaptive->nCellQuadraturePoints(iCell));
          for (auto j : quadRuleContainerAdaptive->getCellRealPoints(iCell))
            {
              a[quadId] = 3.0;
              quadId    = quadId + 1;
            }
          double *b = a.data();
          f.setCellValues<dftefe::utils::MemorySpace::HOST>(iCell, b);
        }
    }

  dftefe::utils::MemoryStorage<double, dftefe::utils::MemorySpace::HOST>
    cellWiseFEData(0);

  feBasisOp.computeFEMatrices(dftefe::basis::realspace::LinearLocalOp::GRAD, 
    dftefe::basis::realspace::VectorMathOp::DOT, dftefe::basis::realspace::
      LinearLocalOp::GRAD, cellWiseFEData, *linAlgOpContext);

  // run test
  const double feMatrixTolerance = 1e-12;

  bool gradNiGradNjMatches = true;
  for(dftefe::size_type i = 0 ; i < cellWiseFEData.size() ; i++)
  {
    if(std::abs (*(cellWiseFEData.data() + i ) - *(feBasisData->getBasisGradNiGradNjInAllCells().data() + i)) > feMatrixTolerance)
    {
      std::cout << *(cellWiseFEData.data() + i ) << " , " << *(feBasisData->getBasisGradNiGradNjInAllCells().data() + i) <<"\n";
      gradNiGradNjMatches = false;
    }
  }

  cellWiseFEData.resize(0);
  std::vector<dftefe::quadrature::QuadratureValuesContainer
    <double, dftefe::utils::MemorySpace::HOST>> fVec(1, f);
  feBasisOp.computeFEMatrices
      (dftefe::basis::realspace::LinearLocalOp::IDENTITY, 
    dftefe::basis::realspace::VectorMathOp::MULT, fVec,
      dftefe::basis::realspace::
      VectorMathOp::MULT, dftefe::basis::realspace::LinearLocalOp::IDENTITY,
      cellWiseFEData, *linAlgOpContext);

  bool weightedOverlapMatches = true;
  for(dftefe::size_type i = 0 ; i < cellWiseFEData.size() ; i++)
  {
    if(std::abs (*(cellWiseFEData.data() + i ) - 3 * *(feBasisData->getBasisOverlapInAllCells().data() + i)) > feMatrixTolerance)
    {
      std::cout << *(cellWiseFEData.data() + i ) << " , " << 3 * *(feBasisData->getBasisOverlapInAllCells().data() + i) <<"\n";
      weightedOverlapMatches = false;
    }
  }

  bool testPass = false;
  {
    std::cout << "grad Ni grad Nj matches " << gradNiGradNjMatches
              << ", weighted overlap matches " << weightedOverlapMatches
              << ", tolerance " << feMatrixTolerance << "\n";

    if (gradNiGradNjMatches && weightedOverlapMatches)
      testPass = true;
    else
      testPass = false;
  }

  std::cout << " test status = " << testPass << "\n" << std::flush;

  dftefe::utils::mpi::MPIFinalize();


  return testPass ? 0 : 1;
}
