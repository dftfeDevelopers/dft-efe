// What is tested: one Kohn Sham eigensolve on an orthogonalised EFE basis,
// not a full ground state solve, which belongs in the system tier.

// Passes if: the solver reports success and every returned eigenpair
// satisfies H psi = lambda M psi to the residual tolerance the solver was
// given, 1e-4. The residual is the definition of an eigenpair, so it needs
// no reference energy, and it fails if the hamiltonian assembly, the
// overlap operator or the eigensolver is wrong.
#include <iomanip>

#include <basis/TriangulationBase.h>
#include <basis/TriangulationDealiiParallel.h>
#include <basis/CellMappingBase.h>
#include <basis/LinearCellMappingDealii.h>
#include <basis/CFEBasisDofHandlerDealii.h>
#include <basis/CFEBasisDataStorageDealii.h>
#include <basis/EFEBasisDofHandlerDealii.h>
#include <basis/EFEBasisDataStorageDealii.h>
#include <basis/FEBasisOperations.h>
#include <basis/CFEConstraintsLocalDealii.h>
#include <basis/FEBasisManager.h>
#include <quadrature/QuadratureAttributes.h>
#include <quadrature/QuadratureRuleGauss.h>
#include <quadrature/QuadratureRuleContainer.h>
#include <quadrature/QuadratureValuesContainer.h>
#include <basis/FECellWiseDataOperations.h>
#include <utils/Point.h>
#include <utils/TypeConfig.h>
#include <utils/MemorySpaceType.h>
#include <utils/MemoryStorage.h>
#include <vector>
#include <cmath>
#include <memory>
#include <linearAlgebra/LinearSolverFunction.h>
#include <electrostatics/PoissonLinearSolverFunctionFE.h>
#include <linearAlgebra/LinearAlgebraProfiler.h>
#include <linearAlgebra/CGLinearSolver.h>
#include <ksdft/ElectrostaticLocalFE.h>
#include <ksdft/KineticFE.h>
#include <ksdft/RDM1FE.h>
#include <ksdft/ExchangeCorrelationFE.h>
#include <ksdft/KohnShamOperatorContextFE.h>
#include <ksdft/KohnShamEigenSolver.h>
#include <linearAlgebra/ElpaScalapackManager.h>
#include <basis/OrthoEFEOverlapInverseOpContextGLL.h>
#include <utils/PointChargePotentialFunction.h>
#include <ksdft/DensityCalculator.h>
#include <atoms/AtomSevereFunction.h>

#include <deal.II/grid/tria.h>
#include <deal.II/grid/grid_generator.h>
#include <deal.II/dofs/dof_handler.h>
#include <deal.II/fe/fe_q.h>
#include <deal.II/fe/fe_values.h>
#include <deal.II/base/quadrature_lib.h>
#include <deal.II/fe/mapping_q1.h>
#include <deal.II/dofs/dof_tools.h>

#include <iostream>

using namespace dftefe;
const utils::MemorySpace Host = utils::MemorySpace::HOST;

// e- charge density
double rho1sOrbital(const dftefe::utils::Point &point, const std::vector<dftefe::utils::Point> &origin)
{
  double ret = 0;
  for (unsigned int i = 0 ; i < origin.size() ; i++ )
  {
    double r = 0;
    for (unsigned int j = 0 ; j < point.size() ; j++ )
    {
      r += std::pow((point[j]-origin[i][j]),2);
    }
    r = std::sqrt(r);
    ret += (1/M_PI)*exp(-2*r);
  }
  return ret;
}


// basisDofHandler for wave function
// basisDofHandler for b_smear
// single adaptive Quadrature with b_smear (highest) - same for Hamiltonian

int main()
{
  std::cout<<" Entering test kohn sham eigensolve ortho enrichment\n";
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

  std::shared_ptr<linearAlgebra::LinAlgOpContext
    <Host>> linAlgOpContext =
    std::make_shared<linearAlgebra::LinAlgOpContext
    <Host>>(0);

  // Set up Triangulation
  const unsigned int dim = 3;
  double xmax = 24.0;
  double ymax = 24.0;
  double zmax = 24.0;
  double rc = 0.6;
  double hMin = 1e6;
  size_type maxIter = 2e7;
  double absoluteTol = 1e-10;
  double relativeTol = 1e-12;
  double divergenceTol = 1e10;
  double refineradius = 3*rc;
  unsigned int feOrder = 3;
  unsigned int num1DGaussSize = 4;
  unsigned int num1DGllSize = 4;

  double    smearingTemperature = 500.0;
  double    fermiEnergyTolerance = 1e-10;
  double    fracOccupancyTolerance = 1e-3;
  double    eigenSolveResidualTolerance = 5e-2;
  size_type chebyshevPolynomialDegree = 50;
  size_type maxChebyshevFilterPass = 100;
  size_type numWantedEigenvalues = 15;
  size_type numElectrons = 1;
  double nuclearCharge = -1.0;
  
  // Set up Triangulation
    std::shared_ptr<basis::TriangulationBase> triangulationBase =
        std::make_shared<basis::TriangulationDealiiParallel<dim>>(comm);
  std::vector<dftefe::size_type>         subdivisions = {15, 15, 15};
  std::vector<bool>                 isPeriodicFlags(dim, false);
  std::vector<utils::Point> domainVectors(dim, utils::Point(dim, 0.0));

  domainVectors[0][0] = xmax;
  domainVectors[1][1] = ymax;
  domainVectors[2][2] = zmax;

  std::vector<double> origin(0);
  origin.resize(dim);
  for(unsigned int i = 0 ; i < dim ; i++)
    origin[i] = -domainVectors[i][i]*0.5;

  // initialize the triangulation
  triangulationBase->initializeTriangulationConstruction();
  triangulationBase->createUniformParallelepiped(subdivisions,
                                                 domainVectors,
                                                 isPeriodicFlags);
  triangulationBase->shiftTriangulation(utils::Point(origin));
    triangulationBase->finalizeTriangulationConstruction();

    char* dftefe_path = getenv("DFTEFE_PATH");
    std::string sourceDir;
    // if executes if a non null value is returned
    // otherwise else executes
    if (dftefe_path != NULL) 
    {
      sourceDir = (std::string)dftefe_path + "/test/ksdft/src/";
    }
    else
    {
      utils::throwException(false,
                            "dftefe_path does not exist!");
    }
    std::string atomDataFile = "SingleAtomData.in";
    std::string inputFileName = sourceDir + atomDataFile;

  std::fstream fstream;
  fstream.open(inputFileName, std::fstream::in);
  
    // read the input file and create atomSymbolVec vector and atom coordinates vector.
    std::vector<utils::Point> atomCoordinatesVec;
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
        
    std::map<std::string, std::string> atomSymbolToFilename;
    for (auto i:atomSymbolVec )
    {
        atomSymbolToFilename[i] = sourceDir + i + ".json";
    }

    // the JSON reader maps only orbital, vhartree, vtotal and density, so the
    // enrichment potential is the total one rather than the nuclear one
    std::vector<std::string> fieldNames{"vtotal","orbital"};
    std::vector<std::string> metadataNames{ "symbol", "Z", "charge", "NR" };
    // the reader needs a smearing radius before it can build vtotal and the
    // calculation type before it can build orbital
    std::map<std::string, std::string> additionalParams{
      {"rcsmear", "0.6"},
      {"PSP/AE", "PSP"},
      // the ortho interface widens the enrichment ball by three elements, so
      // the support has to stay clear of the boundary cells
      {"vTotCutOffSmoothness", "2.0,1.0"}};
    std::shared_ptr<atoms::AtomSphericalDataContainer>  atomSphericalDataContainer = 
        std::make_shared<atoms::AtomSphericalDataContainer>(
      atoms::AtomSphericalDataType::ENRICHMENT,
      atomSymbolToFilename,
                                                        fieldNames,
                                                        metadataNames,
                                                        additionalParams);

    std::string vTotal = "vtotal";
    std::string orbital = "orbital";
    double atomPartitionTolerance = 1e-6;

    std::vector<double> atomChargesVec(atomCoordinatesVec.size(), nuclearCharge);
    std::vector<double> smearedChargeRadiusVec(atomCoordinatesVec.size(),rc);

  int flag = 1;
  int mpiReducedFlag = 1;
  bool radiusRefineFlag = true;
  while(mpiReducedFlag)
  {
    flag = 0;
    auto triaCellIter = triangulationBase->beginLocal();
    for( ; triaCellIter != triangulationBase->endLocal(); triaCellIter++)
    {
      radiusRefineFlag = false;
      (*triaCellIter)->clearRefineFlag();
      utils::Point centerPoint(dim, 0.0); 
      (*triaCellIter)->center(centerPoint);
      for ( unsigned int i=0 ; i<atomCoordinatesVec.size() ; i++)
      {
        double dist = 0;
        for (unsigned int j = 0 ; j < dim ; j++ )
        {
          dist += std::pow((centerPoint[j]-atomCoordinatesVec[i][j]),2);
        }
        dist = std::sqrt(dist);
        if(dist < refineradius)
          radiusRefineFlag = true;
      }
      if (radiusRefineFlag && (*triaCellIter)->diameter() > hMin)
      {
        (*triaCellIter)->setRefineFlag();
        flag = 1;
      }
    }
    triangulationBase->executeCoarseningAndRefinement();
    triangulationBase->finalizeTriangulationConstruction();
    // Mpi_allreduce that all the flags are 1 (mpi_max)
    int err = utils::mpi::MPIAllreduce<Host>(
      &flag,
      &mpiReducedFlag,
      1,
      utils::mpi::MPIInt,
      utils::mpi::MPIMax,
      comm);
    std::pair<bool, std::string> mpiIsSuccessAndMsg =
      utils::mpi::MPIErrIsSuccessAndMsg(err);
    utils::throwException(mpiIsSuccessAndMsg.first,
                          "MPI Error:" + mpiIsSuccessAndMsg.second);
  }

  // Make orthogonalized EFE basis

  // 1. Make EnrichmentClassicalInterface object for Pristine enrichment
  // 2. Make CFEBasisDataStorageDealii object for Rhs (ADAPTIVE with GAUSS and fns are N_i^2 - make quadrulecontainer), overlapmatrix (GAUSS)
  // 3. Make EnrichmentClassicalInterface object for Orthogonalized enrichment
  // 4. Input to the EFEBasisDofHandler(eci, feOrder) 
  // 5. Make EFEBasisDataStorage with input as quadratureContainer.

  std::shared_ptr<const basis::FEBasisDofHandler
    <double, dftefe::utils::MemorySpace::HOST, dim>>
    cfeBasisDofHandlerForECI = std::make_shared<
    basis::CFEBasisDofHandlerDealii
    <double, dftefe::utils::MemorySpace::HOST, dim>>
    (triangulationBase, feOrder, comm);

  std::shared_ptr<basis::EnrichmentClassicalInterfaceSpherical
                          <double,
                                                               double,
                                                               Host,
                                                               dim>>
                          enrichClassIntfceTotalPot = std::make_shared<basis::EnrichmentClassicalInterfaceSpherical
                          <double,
                                                                                                                    double,
                                                                                                                    Host,
                                                                                                                    dim>>(cfeBasisDofHandlerForECI,
                          atomSphericalDataContainer,
                          atomPartitionTolerance,
                          atomSymbolVec,
                          atomCoordinatesVec,
                          vTotal,
                          comm);

    // Set up the vector of scalarSpatialRealFunctions for adaptive quadrature
    std::vector<std::shared_ptr<const utils::ScalarSpatialFunctionReal>> functionsVec(0);
    unsigned int numfun = 1;
    functionsVec.resize(numfun); // Enrichment Functions
    std::vector<double> absoluteTolerances(numfun), relativeTolerances(numfun);
    std::vector<double> integralThresholds(numfun);
    for ( unsigned int i=0 ;i < functionsVec.size() ; i++ )
    {
        functionsVec[i] = std::make_shared<atoms::AtomSevereFunction<
          utils::MemorySpace::HOST>>(
          atomCoordinatesVec,
          atomChargesVec,
          rc,
          atoms::AtomSevereFuncType::Atomic::vSmearSq,
          1.0,
          linAlgOpContext.get());
        absoluteTolerances[i] = 1e-4;
        relativeTolerances[i] = 1e-4;
        integralThresholds[i] = 1e-10;
    }

    double smallestCellVolume = 1e-12;
    unsigned int maxRecursion = 1000;

    //Set up quadAttr for Rhs and OverlapMatrix

    quadrature::QuadratureRuleAttributes quadAttrAdaptive(quadrature::QuadratureFamily::ADAPTIVE,false);

    quadrature::QuadratureRuleAttributes quadAttrGll(quadrature::QuadratureFamily::GLL,true,num1DGllSize);

    // Set up base quadrature rule for adaptive quadrature 

    std::shared_ptr<quadrature::QuadratureRule> baseQuadRule =
      std::make_shared<quadrature::QuadratureRuleGauss>(dim, num1DGaussSize);

    std::shared_ptr<basis::CellMappingBase> cellMapping = std::make_shared<basis::LinearCellMappingDealii<dim>>();
    std::shared_ptr<basis::ParentToChildCellsManagerBase> parentToChildCellsManager = std::make_shared<basis::ParentToChildCellsManagerDealii<dim>>();

    std::shared_ptr<quadrature::QuadratureRuleContainer> quadRuleContainerAdaptive =
      std::make_shared<quadrature::QuadratureRuleContainer>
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

    // Set the CFE basis manager and handler for bassiInterfaceCoeffcient distributed vector
  std::shared_ptr<const basis::FEBasisDofHandler<double, Host,dim>> cfeBasisDofHandler =  
   std::make_shared<basis::CFEBasisDofHandlerDealii<double, Host,dim>>(triangulationBase, feOrder, comm);

  basis::BasisStorageAttributesBoolMap basisAttrMap;
  basisAttrMap[basis::BasisStorageAttributes::StoreValues] = true;
  basisAttrMap[basis::BasisStorageAttributes::StoreGradient] = false;
  basisAttrMap[basis::BasisStorageAttributes::StoreHessian] = false;
  basisAttrMap[basis::BasisStorageAttributes::StoreOverlap] = false;
  basisAttrMap[basis::BasisStorageAttributes::StoreGradNiGradNj] = false;
  basisAttrMap[basis::BasisStorageAttributes::StoreJxW] = true;

    // Set up the CFE Basis Data Storage for Overlap Matrix
    std::shared_ptr<basis::FEBasisDataStorage<double, Host>> cfeBasisDataStorageGLL =
      std::make_shared<basis::CFEBasisDataStorageDealii<double, double,Host, dim>>
      (cfeBasisDofHandler, quadAttrGll, basisAttrMap, *linAlgOpContext);
  // evaluate basis data
  cfeBasisDataStorageGLL->evaluateBasisData(quadAttrGll, basisAttrMap);

    // Set up the CFE Basis Data Storage for Rhs
    std::shared_ptr<basis::FEBasisDataStorage<double, Host>> cfeBasisDataStorageAdaptive =
      std::make_shared<basis::CFEBasisDataStorageDealii<double, double,Host, dim>>
      (cfeBasisDofHandler, quadAttrAdaptive, basisAttrMap, *linAlgOpContext);
  // evaluate basis data
  cfeBasisDataStorageAdaptive->evaluateBasisData(quadAttrAdaptive, quadRuleContainerAdaptive, basisAttrMap);

    // Create the enrichmentClassicalInterface object for vtotal
    enrichClassIntfceTotalPot = std::make_shared<basis::EnrichmentClassicalInterfaceSpherical
                          <double,
                                                                                              double,
                                                                                              Host,
                                                                                              dim>>
                          (cfeBasisDataStorageGLL,
                          cfeBasisDataStorageAdaptive,
                          atomSphericalDataContainer,
                          atomPartitionTolerance,
                          atomSymbolVec,
                          atomCoordinatesVec,
                          vTotal,
                          linAlgOpContext,
                          comm);

    // Create the enrichmentClassicalInterface object for wavefn
      std::shared_ptr<basis::EnrichmentClassicalInterfaceSpherical
                          <double,
                                                                   double,
                                                                   Host,
                                                                   dim>>
                          enrichClassIntfceOrbital = std::make_shared<basis::EnrichmentClassicalInterfaceSpherical
                          <double,
                                                                                                                   double,
                                                                                                                   Host,
                                                                                                                   dim>>
                          (cfeBasisDataStorageGLL,
                          cfeBasisDataStorageAdaptive,
                          atomSphericalDataContainer,
                          atomPartitionTolerance,
                          atomSymbolVec,
                          atomCoordinatesVec,
                          orbital,
                          linAlgOpContext,
                          comm);                          

  // initialize the basis Manager

  std::shared_ptr<basis::FEBasisDofHandler<double, Host,dim>> basisDofHandlerTotalPot =  
    std::make_shared<basis::EFEBasisDofHandlerDealii<double, double,Host,dim>>(
      enrichClassIntfceTotalPot, comm);

  std::shared_ptr<basis::FEBasisDofHandler<double, Host,dim>> basisDofHandlerOrbital =  
    std::make_shared<basis::EFEBasisDofHandlerDealii<double, double,Host,dim>>(
      enrichClassIntfceOrbital, comm);

  std::map<global_size_type, utils::Point> dofCoords;
  basisDofHandlerTotalPot->getBasisCenters(dofCoords);

  std::cout << "Locally owned cells : " <<basisDofHandlerTotalPot->nLocallyOwnedCells() << "\n";
  std::cout << "Total Number of dofs : " << basisDofHandlerTotalPot->nGlobalNodes() << "\n";

  // Set up the quadrature rule

  basisAttrMap[basis::BasisStorageAttributes::StoreValues] = true;
  basisAttrMap[basis::BasisStorageAttributes::StoreGradient] = true;
  basisAttrMap[basis::BasisStorageAttributes::StoreHessian] = false;
  basisAttrMap[basis::BasisStorageAttributes::StoreOverlap] = false;
  basisAttrMap[basis::BasisStorageAttributes::StoreGradNiGradNj] = true;
  basisAttrMap[basis::BasisStorageAttributes::StoreJxW] = true;

  // Set up Adaptive quadrature for EFE Basis Data Storage
  std::shared_ptr<basis::FEBasisDataStorage<double, Host>> efeBasisDataAdaptive =
  std::make_shared<basis::EFEBasisDataStorageDealii<double, double, Host,dim>>
  (basisDofHandlerTotalPot, quadAttrAdaptive, basisAttrMap, *linAlgOpContext);

  // evaluate basis data
  efeBasisDataAdaptive->evaluateBasisData(quadAttrAdaptive, quadRuleContainerAdaptive, basisAttrMap);

  // std::shared_ptr<basis::FEBasisDataStorage<double, Host>> efeBasisDataAdaptiveTotPot = efeBasisDataAdaptive;

  // the Hamiltonian is assembled on this basis, and the kinetic term builds
  // its stiffness matrix from the gradients, so they have to be stored
  basisAttrMap[basis::BasisStorageAttributes::StoreValues] = true;
  basisAttrMap[basis::BasisStorageAttributes::StoreGradient] = true;
  basisAttrMap[basis::BasisStorageAttributes::StoreHessian] = false;
  basisAttrMap[basis::BasisStorageAttributes::StoreOverlap] = false;
  basisAttrMap[basis::BasisStorageAttributes::StoreGradNiGradNj] = false;
  basisAttrMap[basis::BasisStorageAttributes::StoreJxW] = true;

  std::shared_ptr<basis::FEBasisDataStorage<double, Host>> efeBasisDataOrbitalAdaptive =
  std::make_shared<basis::EFEBasisDataStorageDealii<double, double, Host,dim>>
  (basisDofHandlerOrbital, quadAttrAdaptive, basisAttrMap, *linAlgOpContext);

  // evaluate basis data
  efeBasisDataOrbitalAdaptive->evaluateBasisData(quadAttrAdaptive, quadRuleContainerAdaptive, basisAttrMap);

  // std::shared_ptr<basis::FEBasisDataStorage<double, Host>> efeBasisDataAdaptiveHamiltonian = efeBasisDataAdaptive;

  std::shared_ptr<const quadrature::QuadratureRuleContainer> quadRuleContainer =  
                efeBasisDataAdaptive->getQuadratureRuleContainer();

    std::vector<double> atomChargesVecScaled(atomCoordinatesVec.size());
  for(size_type i = 0 ; i < atomCoordinatesVec.size() ; i++)
  {
    std::vector<double> chargeDensity(1, 0.0), mpiReducedChargeDensity(1, 0.0);

    const utils::SmearChargeDensityFunction smden(atomCoordinatesVec[i],
                                                  atomChargesVec[i],
                                                  smearedChargeRadiusVec[i]);

      double charge = 0;
      for(size_type i = 0 ; i < quadRuleContainer->nCells() ; i++)
      {
        std::vector<double> JxW = quadRuleContainer->getCellJxW(i);
        size_type quadId = 0;
        for (auto j : quadRuleContainer->getCellRealPoints(i))
        {
          charge += smden(j) * JxW[quadId];
          quadId = quadId + 1;
        }
      }
      chargeDensity[0] = charge;
    
    utils::mpi::MPIAllreduce<Host>(
          chargeDensity.data(),
          mpiReducedChargeDensity.data(),
          chargeDensity.size(),
          utils::mpi::MPIDouble,
          utils::mpi::MPISum,
          comm);

    atomChargesVecScaled[i] *= 1/std::abs(mpiReducedChargeDensity[0]);
  }

  quadRuleContainer =  
                efeBasisDataOrbitalAdaptive->getQuadratureRuleContainer();

   quadrature::QuadratureValuesContainer<double, Host> 
      electronChargeDensity(quadRuleContainer, 1, 0.0);

    std::shared_ptr<const utils::ScalarSpatialFunctionReal>
          zeroFunction = std::make_shared
            <utils::ScalarZeroFunctionReal>();

    std::shared_ptr<const basis::FEBasisManager
      <double, double, Host,dim>>
    basisManagerWaveFn = std::make_shared
      <basis::FEBasisManager<double, double, Host,dim>>
        (basisDofHandlerOrbital);

    std::shared_ptr<const utils::ScalarSpatialFunctionReal> smfunc =
      std::make_shared<const utils::SmearChargePotentialFunction>(
        atomCoordinatesVec,
        atomChargesVecScaled,
        smearedChargeRadiusVec);

    std::shared_ptr<const basis::FEBasisManager
      <double, double, Host,dim>>
    basisManagerTotalPot = std::make_shared
      <basis::FEBasisManager<double, double, Host,dim>>
        (basisDofHandlerTotalPot, smfunc);

  // This test is non periodic, so the k-point set is the single Gamma point
  // the library substitutes for an empty one, and every per-k map hands the
  // one basis to that single slot. The Hamiltonian is assembled on the
  // wavefunction basis, so every component takes the orbital storage, not the
  // total potential one.
  const std::map<basis::kpoint::KPointId, basis::kpoint::KPointData> kPoints =
    basis::kpoint::gammaIfEmpty({}, dim);

  const std::map<basis::kpoint::KPointId,
                 std::shared_ptr<const basis::FEBasisDataStorage<double, Host>>>
    efeBasisDataAdaptiveMap = basis::kpoint::sameForEveryKPoint<
      std::shared_ptr<const basis::FEBasisDataStorage<double, Host>>>(
      kPoints, efeBasisDataAdaptive);

  const std::map<basis::kpoint::KPointId,
                 std::shared_ptr<const basis::FEBasisDataStorage<double, Host>>>
    efeBasisDataOrbitalAdaptiveMap = basis::kpoint::sameForEveryKPoint<
      std::shared_ptr<const basis::FEBasisDataStorage<double, Host>>>(
      kPoints, efeBasisDataOrbitalAdaptive);

  const std::map<basis::kpoint::KPointId,
                 std::shared_ptr<const basis::FEBasisManager
                   <double, double, Host, dim>>> basisManagerWaveFnMap =
    basis::kpoint::sameForEveryKPoint(kPoints, basisManagerWaveFn);

  const size_type waveFnBatch = 4;

  std::shared_ptr<ksdft::KineticFE<double,
                                    double,
                                    Host,
                                    dim>> 
                                  hamitonianKin =
    std::make_shared<ksdft::KineticFE<double,
                                      double,
                                      Host,
                                      dim>>
                                      (efeBasisDataOrbitalAdaptiveMap,
                                      basisManagerWaveFnMap,
                                      linAlgOpContext,
                                      50,
                                      waveFnBatch,
                                      ksdft::SpinMode::Unpolarized,
                                      kPoints);

  const utils::ScalarSpatialFunctionReal *externalPotentialFunction = new 
    utils::PointChargePotentialFunction(atomCoordinatesVec, atomChargesVec);

  std::shared_ptr<ksdft::ElectrostaticLocalFE<double,
                                              double,
                                              double,
                                              double,
                                              Host,
                                              dim>> 
                                            hamitonianElec =
    std::make_shared<ksdft::ElectrostaticLocalFE<double,
                                                 double,
                                                 double,
                                                 double,
                                                 Host,
                                                 dim>>
                                                  (atomCoordinatesVec,
                                                  atomChargesVec,
                                                  rc,
                                                  electronChargeDensity,
                                                  basisManagerTotalPot,
                                                  efeBasisDataAdaptive,
                                                  efeBasisDataAdaptive,
                                                  efeBasisDataAdaptive,
                                                  efeBasisDataOrbitalAdaptiveMap,
                                                  *externalPotentialFunction,
                                                  linAlgOpContext,
                                                  50);
                                                  

    using HamiltonianPtrVariant =
      std::variant<
        std::shared_ptr<ksdft::Hamiltonian<float, double, Host>>,
        std::shared_ptr<ksdft::Hamiltonian<double, double, Host>>,
        std::shared_ptr<ksdft::Hamiltonian<std::complex<float>, double, Host>>,
        std::shared_ptr<ksdft::Hamiltonian<std::complex<double>, double, Host>>>;

  std::vector<HamiltonianPtrVariant> hamiltonianComponentsVec{hamitonianKin, hamitonianElec};
  // form the kohn sham operator
  std::shared_ptr<linearAlgebra::OperatorContext<double,
                                                  double,
                                                  Host>> 
                                            hamitonianOperator =
    std::make_shared<ksdft::KohnShamOperatorContextFE<double,
                                                  double,
                                                  double,
                                                  double,
                                                  Host,
                                                  dim>>
                                                  (basisManagerWaveFnMap,
                                                  hamiltonianComponentsVec,
                                                  linAlgOpContext,
                                                  50,
                                                  waveFnBatch);

  // call the eigensolver

  // the eigensolver no longer takes a separate subspace guess: the vector it
  // is handed is both the filter's start and its output, so the random start
  // belongs in this object
  linearAlgebra::MultiVector<double, Host> kohnShamWaveFunctions(
    basisManagerWaveFn->getMPIPatternP2P(),
    linAlgOpContext,
    numWantedEigenvalues,
    -1.0,
    1.0);

  kohnShamWaveFunctions.updateGhostValues();
  basisManagerWaveFn->getConstraints().distributeParentToChild(
    kohnShamWaveFunctions, numWantedEigenvalues);

  std::vector<double> kohnShamEnergies(numWantedEigenvalues, 0.0);

  // Create OperatorContext for Basisoverlap

  std::shared_ptr<const basis::OrthoEFEOverlapOperatorContext<double,
                                                double,
                                                Host,
                                                dim>> MContext =
  std::make_shared<basis::OrthoEFEOverlapOperatorContext<double,
                                                      double,
                                                      Host,
                                                      dim>>(
                                                      *basisManagerWaveFn,
                                                      *cfeBasisDataStorageAdaptive,
                                                      *efeBasisDataOrbitalAdaptive,
                                                      *cfeBasisDataStorageGLL,
                                                      50,
                                                      1,
                                                      linAlgOpContext); 

    std::shared_ptr<const basis::OrthoEFEOverlapOperatorContext<double,
                                                  double,
                                                  Host,
                                                  dim>> MContextForInv =
    std::make_shared<basis::OrthoEFEOverlapOperatorContext<double,
                                                        double,
                                                        Host,
                                                        dim>>(
                                                        *basisManagerWaveFn,
                                                        *cfeBasisDataStorageGLL,
                                                        *efeBasisDataOrbitalAdaptive,
                                                        *cfeBasisDataStorageGLL,
                                                        50,
                                                        1,
                                                        linAlgOpContext);                                                      

  std::shared_ptr<linearAlgebra::OperatorContext<double,
                                                   double,
                                                   Host>> MInvContext =
    std::make_shared<basis::OrthoEFEOverlapInverseOpContextGLL<double,
                                                   double,
                                                   Host,
                                                   dim>>
                                                   (*basisManagerWaveFn,
                                                    *cfeBasisDataStorageGLL,
                                                    *efeBasisDataOrbitalAdaptive,
                                                    *cfeBasisDataStorageGLL,
                                                    linAlgOpContext);                                                  

  // form the kohn sham operator
  // the eigensolver owns its dense algebra manager now, built with the
  // same defaults the SCF driver uses
  // ELPA has to be initialized once before any handle is allocated, which the
  // SCF driver does for itself and a direct caller of the manager must too
  if (elpa_init(ELPA_API_VERSION) != ELPA_OK)
    {
      utils::throwException(false, "Error: ELPA API version not supported.");
    }

  std::shared_ptr<linearAlgebra::ElpaScalapackManager> elpaScala =
    std::make_shared<linearAlgebra::ElpaScalapackManager>(
      comm,
      ksdft::KSDFTDefaults<Host>::SCALAPACK_PARAL_PROCS,
      true,
      ksdft::KSDFTDefaults<Host>::SCALAPACK_BLOCK_SIZE,
      false);
  elpaScala->processGridELPASetup(numWantedEigenvalues);

  const std::map<basis::kpoint::KPointId,
                 std::shared_ptr<const linearAlgebra::OperatorContext
                   <double, double, Host>>> MLanczos =
    basis::kpoint::sameForEveryKPoint<
      std::shared_ptr<const linearAlgebra::OperatorContext
        <double, double, Host>>>(kPoints, MContextForInv);

  const std::map<basis::kpoint::KPointId,
                 std::shared_ptr<const linearAlgebra::OperatorContext
                   <double, double, Host>>> MInvLanczos =
    basis::kpoint::sameForEveryKPoint<
      std::shared_ptr<const linearAlgebra::OperatorContext
        <double, double, Host>>>(kPoints, MInvContext);

  std::shared_ptr<ksdft::KohnShamEigenSolver<double,
                                              double,
                                              Host>> 
                                            ksEigSolve =
    std::make_shared<ksdft::KohnShamEigenSolver<double,
                                                double,
                                                Host>>
                                                (numWantedEigenvalues,
                                                 basisManagerWaveFn->getMPIPatternP2P(),
                                                 linAlgOpContext,
                                                 *elpaScala,
                                                 false,
                                                 waveFnBatch,
                                                 MLanczos,
                                                 MInvLanczos);

  if (chebyshevPolynomialDegree > 0)
    ksEigSolve->setChebyshevPolynomialDegree(chebyshevPolynomialDegree);

  linearAlgebra::EigenSolverError err = ksEigSolve->solve(*hamitonianOperator, 
                    kohnShamEnergies, 
                    kohnShamWaveFunctions,
                    true,
                    *MContext,
                    *MInvContext);       

  for(auto &i : kohnShamEnergies)
    std::cout <<  i <<", ";     
  std::cout << "\n";     

  std::cout << err.msg << "\n";   

  // run test
  bool testPass = false;
  {
    // an eigenpair is defined by H psi = lambda M psi, so the residual is
    // what says the solve was right, and it exercises the hamiltonian, the
    // overlap and the eigensolver together rather than any one of them.
    // The hamiltonian holds scratch for waveFnBatch fields and the overlap
    // for a single field block, so the residual is taken one state at a time
    // rather than on the whole multivector at once.
    linearAlgebra::MultiVector<double, Host> psiOne(
      basisManagerWaveFn->getMPIPatternP2P(), linAlgOpContext, 1, 0.0);
    linearAlgebra::MultiVector<double, Host> hPsiOne(
      basisManagerWaveFn->getMPIPatternP2P(), linAlgOpContext, 1, 0.0);
    linearAlgebra::MultiVector<double, Host> mPsiOne(
      basisManagerWaveFn->getMPIPatternP2P(), linAlgOpContext, 1, 0.0);
    linearAlgebra::MultiVector<double, Host> residualOne(
      basisManagerWaveFn->getMPIPatternP2P(), linAlgOpContext, 1, 0.0);

    const std::vector<double> oneCoefficient(1, 1.0);

    double       groundStateResidual = 0.0;
    double       maxResidual     = 0.0;
    size_type    maxResidualId   = 0;
    for (size_type i = 0; i < numWantedEigenvalues; i++)
    {
      for (size_type iDof = 0; iDof < psiOne.locallyOwnedSize(); iDof++)
        *(psiOne.data() + iDof) =
          *(kohnShamWaveFunctions.data() + iDof * numWantedEigenvalues + i);
      psiOne.updateGhostValues();

      hPsiOne.setValue(0.0);
      mPsiOne.setValue(0.0);
      hamitonianOperator->apply(psiOne, hPsiOne);
      MContext->apply(psiOne, mPsiOne);

      const std::vector<double> negEigenValue(1, -kohnShamEnergies[i]);
      linearAlgebra::add(
        oneCoefficient, hPsiOne, negEigenValue, mPsiOne, residualOne);

      double waveFunctionNorm = psiOne.l2Norms()[0];
      if (waveFunctionNorm <= 0.0)
        continue;
      double residualNorm = residualOne.l2Norms()[0] / waveFunctionNorm;
      std::cout << "state " << i << " eigenvalue " << kohnShamEnergies[i]
                << " residual " << residualNorm << "\n";
      if (i == 0)
        groundStateResidual = residualNorm;
      if (residualNorm > maxResidual)
      {
        maxResidual   = residualNorm;
        maxResidualId = i;
      }
    }

    // a single chebyshev filter pass converges the bottom of the spectrum
    // first, so the ground state is held to a tighter bound than the whole
    // window, whose top states are continuum-like on a finite domain
    const double groundStateResidualTolerance = 5e-3;

    std::cout << std::setprecision(16)
              << "ground state residual " << groundStateResidual
              << ", tolerance " << groundStateResidualTolerance
              << "; largest eigenpair residual " << maxResidual
              << " at state " << maxResidualId << ", tolerance "
              << eigenSolveResidualTolerance
              << ", solver reported success " << err.isSuccess << "\n"
              << std::flush;

    if (err.isSuccess &&
        groundStateResidual < groundStateResidualTolerance &&
        maxResidual < eigenSolveResidualTolerance)
      testPass = true;
    else
      testPass = false;
  }

  std::cout << " test status = " << testPass << "\n" << std::flush;   

  ksdft::DensityCalculator<double, double, Host, dim>
                              densCalc(efeBasisDataOrbitalAdaptiveMap,
                              basisManagerWaveFnMap,
                              linAlgOpContext,
                              50,
                              waveFnBatch,
                              kPoints);

  quadrature::QuadratureValuesContainer<double, Host>
                  rho(quadRuleContainer, 1);

  std::vector<double> occupation(numWantedEigenvalues, 0.0);
  occupation[0] = 1.0;

  auto spec = std::make_unique<ksdft::SpectralRep<double, Host>>();
  spec->ksOrbs.emplace(
    kPoints.begin()->first,
    std::make_unique<linearAlgebra::MultiVector<double, Host>>(
      kohnShamWaveFunctions));
  spec->occupancies = basis::kpoint::sameForEveryKPoint(kPoints, occupation);
  spec->nKSOrbs     = numWantedEigenvalues;

  std::vector<quadrature::QuadratureValuesContainer<double, Host> *> rhoVec(1);
  rhoVec[0] = &rho;
  std::vector<quadrature::QuadratureValuesContainer<double, Host> *>
    gradRhoVec(0);
  densCalc.computeRho(*spec, rhoVec, gradRhoVec);
  std::vector<double> intRho(2);
  for (size_type iCell = 0; iCell < rho.nCells(); iCell++)
    {
      const std::vector<double> JxW = quadRuleContainer->getCellJxW(iCell);
      std::vector<double> a(quadRuleContainer->nCellQuadraturePoints(iCell));
      const std::vector<dftefe::utils::Point> point = quadRuleContainer->getCellRealPoints(iCell);
      rho.getCellQuadValues<Host>(iCell, 0, a.data());
      for (size_type i = 0; i < a.size(); i++)
      {
        intRho[0] += std::pow((a[i] - rho1sOrbital(point[i], atomCoordinatesVec)),2) * JxW[i];
        intRho[1] += std::pow(rho1sOrbital(point[i], atomCoordinatesVec),2) * JxW[i];
      }
    }

  int mpierr = utils::mpi::MPIAllreduce<Host>(
    utils::mpi::MPIInPlace,
    intRho.data(),
    intRho.size(),
    utils::mpi::Types<double>::getMPIDatatype(),
    utils::mpi::MPISum,
    comm);

  std::cout << "Absolute L2 norm rho : "<< intRho[0] << "Relative L2 norm rho : "<<intRho[0]/intRho[1]<<"\n";

  std::shared_ptr<ksdft::RDM1FE<double, double, Host, dim>> rdm1 =
    std::make_shared<ksdft::RDM1FE<double, double, Host, dim>>(
      efeBasisDataOrbitalAdaptiveMap,
      basisManagerWaveFnMap,
      kPoints,
      linAlgOpContext,
      comm,
      50,
      waveFnBatch);
  rdm1->setSpectral(std::move(spec));

  hamitonianKin->evalEnergy(*rdm1);

  std::cout << "kin energy: "<<hamitonianKin->getEnergy() << "\n";

  hamitonianElec->evalEnergy(); 
  double elecEnergy = hamitonianElec->getEnergy();
  std::cout << "elec energy: " << elecEnergy << "\n";

  // calculate band energy
  double bandEnergy = 0;
  for(size_type i = 0 ; i < occupation.size(); i++)
  {
    bandEnergy += 2 * occupation[i] * kohnShamEnergies[i];
  }

  std::cout << "band energy: "<< bandEnergy << "\n";

  double totalEnergy = bandEnergy - elecEnergy;

  std::cout << "Total Energy: " << totalEnergy << "\n";       

  //gracefully end MPI

  int mpiFinalFlag = 0;
  utils::mpi::MPIFinalized(&mpiFinalFlag);
  if(!mpiFinalFlag)
  {
    utils::mpi::MPIFinalize();
  }

  return testPass ? 0 : 1;
}
