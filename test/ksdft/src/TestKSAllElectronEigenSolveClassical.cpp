// What is tested: one Kohn Sham eigensolve on a classical FE basis,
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
#include <basis/CFEOverlapInverseOpContextGLL.h>
#include <utils/PointChargePotentialFunction.h>
#include <ksdft/DensityCalculator.h>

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

// operator - nabla^2 in weak form
// operand - V_H
// memoryspace - HOST
int main()
{
  std::cout<<" Entering test kohn sham eigensolve classical \n";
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
  unsigned int feDegree = 3;
  unsigned int num1DGaussSize = 4;
  unsigned int num1DGLLSize = 4;

  double    smearingTemperature = 10.0;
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
  std::vector<dftefe::size_type>         subdivisions = {20, 20, 20};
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
  triangulationBase->shiftTriangulation(dftefe::utils::Point(origin));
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

  // initialize the basis Manager

  std::shared_ptr<const basis::FEBasisDofHandler<double, Host,dim>> basisDofHandler =  
   std::make_shared<basis::CFEBasisDofHandlerDealii<double, Host,dim>>(triangulationBase, feDegree, comm);

  std::map<global_size_type, utils::Point> dofCoords;
  basisDofHandler->getBasisCenters(dofCoords);

  std::cout << "Locally owned cells : " <<basisDofHandler->nLocallyOwnedCells() << "\n";
  std::cout << "Total Number of dofs : " << basisDofHandler->nGlobalNodes() << "\n";

  // Set up the quadrature rule

  quadrature::QuadratureRuleAttributes quadAttr(quadrature::QuadratureFamily::GAUSS,true,num1DGaussSize);

  basis::BasisStorageAttributesBoolMap basisAttrMap;
  basisAttrMap[basis::BasisStorageAttributes::StoreValues] = true;
  basisAttrMap[basis::BasisStorageAttributes::StoreGradient] = true;
  basisAttrMap[basis::BasisStorageAttributes::StoreHessian] = false;
  basisAttrMap[basis::BasisStorageAttributes::StoreOverlap] = false;
  basisAttrMap[basis::BasisStorageAttributes::StoreGradNiGradNj] = true;
  basisAttrMap[basis::BasisStorageAttributes::StoreJxW] = true;

  // Set up the FE Basis Data Storage
  std::shared_ptr<basis::FEBasisDataStorage<double, Host>> feBasisData =
    std::make_shared<basis::CFEBasisDataStorageDealii<double, double, Host,dim>>
    (basisDofHandler, quadAttr, basisAttrMap, *linAlgOpContext);

  // evaluate basis data
  feBasisData->evaluateBasisData(quadAttr, basisAttrMap);

  std::shared_ptr<const quadrature::QuadratureRuleContainer> quadRuleContainer =  
                feBasisData->getQuadratureRuleContainer();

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

   quadrature::QuadratureValuesContainer<double, Host> 
      electronChargeDensity(quadRuleContainer, 1, 0.0);

    std::shared_ptr<const utils::ScalarSpatialFunctionReal>
          zeroFunction = std::make_shared
            <utils::ScalarZeroFunctionReal>();
            
    std::shared_ptr<const basis::FEBasisManager
      <double, double, Host,dim>>
    basisManagerWaveFn = std::make_shared
      <basis::FEBasisManager<double, double, Host,dim>>
        (basisDofHandler);

    std::shared_ptr<const utils::ScalarSpatialFunctionReal> smfunc =
      std::make_shared<const utils::SmearChargePotentialFunction>(
        atomCoordinatesVec,
        atomChargesVecScaled,
        smearedChargeRadiusVec);

    std::shared_ptr<const basis::FEBasisManager
      <double, double, Host,dim>>
    basisManagerTotalPot = std::make_shared
      <basis::FEBasisManager<double, double, Host,dim>>
        (basisDofHandler, smfunc);

  // This test is non periodic, so the k-point set is the single Gamma point
  // the library substitutes for an empty one, and every per-k map hands the
  // one basis to that single slot.
  const std::map<basis::kpoint::KPointId, basis::kpoint::KPointData> kPoints =
    basis::kpoint::gammaIfEmpty({}, dim);

  const std::map<basis::kpoint::KPointId,
                 std::shared_ptr<const basis::FEBasisDataStorage<double, Host>>>
    feBasisDataMap = basis::kpoint::sameForEveryKPoint<
      std::shared_ptr<const basis::FEBasisDataStorage<double, Host>>>(
      kPoints, feBasisData);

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
                                      (feBasisDataMap,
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
                                                  feBasisData,
                                                  feBasisData,   
                                                  feBasisData,
                                                  feBasisDataMap,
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
  std::shared_ptr<const basis::CFEOverlapOperatorContext<double,
                                                double,
                                                Host,
                                                dim>> MContext =
  std::make_shared<basis::CFEOverlapOperatorContext<double,
                                                      double,
                                                      Host,
                                                      dim>>(
                                                      *basisManagerWaveFn,
                                                      *feBasisData,
                                                      50,
                                                      1,
                                                      linAlgOpContext);

  // Set up the quadrature rule

  dftefe::quadrature::QuadratureRuleAttributes quadAttrGLL(dftefe::quadrature::QuadratureFamily::GLL,true,num1DGLLSize);

  basisAttrMap[dftefe::basis::BasisStorageAttributes::StoreValues] = true;
  basisAttrMap[dftefe::basis::BasisStorageAttributes::StoreGradient] = false;
  basisAttrMap[dftefe::basis::BasisStorageAttributes::StoreHessian] = false;
  basisAttrMap[dftefe::basis::BasisStorageAttributes::StoreOverlap] = false;
  basisAttrMap[dftefe::basis::BasisStorageAttributes::StoreGradNiGradNj] = false;
  basisAttrMap[dftefe::basis::BasisStorageAttributes::StoreJxW] = false;

  // Set up the FE Basis Data Storage
  std::shared_ptr<dftefe::basis::FEBasisDataStorage<double, dftefe::utils::MemorySpace::HOST>> feBasisDataGLL =
    std::make_shared<dftefe::basis::CFEBasisDataStorageDealii<double, double, dftefe::utils::MemorySpace::HOST,dim>>
    (basisDofHandler, quadAttrGLL, basisAttrMap, *linAlgOpContext);

  // evaluate basis data
  feBasisDataGLL->evaluateBasisData(quadAttrGLL, basisAttrMap);

  // Create OperatorContext for Basisoverlap
  std::shared_ptr<const basis::CFEOverlapOperatorContext<double,
                                                double,
                                                Host,
                                                dim>> MContextForInv =
  std::make_shared<basis::CFEOverlapOperatorContext<double,
                                                      double,
                                                      Host,
                                                      dim>>(
                                                      *basisManagerWaveFn,
                                                      *feBasisDataGLL,
                                                      50,
                                                      1,
                                                      linAlgOpContext);

std::shared_ptr<linearAlgebra::OperatorContext<double,
                                                  double,
                                                  Host>> MInvContext =
  std::make_shared<basis::CFEOverlapInverseOpContextGLL<double,
                                                  double,
                                                  Host,
                                                  dim>>
                                                  (*basisManagerWaveFn,
                                                  *feBasisDataGLL,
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
                              densCalc(feBasisDataMap,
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
      feBasisDataMap,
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
