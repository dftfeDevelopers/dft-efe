#include <algorithm>
#include <basis/PeriodicImageAtomGenerator.h>
#include <basis/SpaceGroup.h>
#include <basis/SpglibWrapper.h>
#include <basis/TriangulationBase.h>
#include <basis/TriangulationDealiiParallel.h>
#include <basis/CellMappingBase.h>
#include <basis/LinearCellMappingDealii.h>
#include <basis/CFEBasisDofHandlerDealii.h>
#include <basis/CFEBDSOnTheFlyComputeDealii.h>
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
#include <utils/MemoryTransfer.h>
#include <vector>
#include <cmath>
#include <memory>
#include <linearAlgebra/LinearSolverFunction.h>
#include <electrostatics/PoissonLinearSolverFunctionFE.h>
#include <linearAlgebra/LinearAlgebraProfiler.h>
#include <linearAlgebra/CGLinearSolver.h>
#include <ksdft/ElectrostaticLocalFE.h>
#include <ksdft/KineticFE.h>
#include <ksdft/ExchangeCorrelationFE.h>
#include <ksdft/KohnShamOperatorContextFE.h>
#include <ksdft/KohnShamEigenSolver.h>
#include <basis/CFEOverlapInverseOpContextGLL.h>
#include <utils/PointChargePotentialFunction.h>
#include <ksdft/DensityCalculator.h>
#include <ksdft/KohnShamDFT.h>
#include <basis/ReciprocalLattice.h>
#include <basis/GenerateMesh.h>
#include <utils/ConditionalOStream.h>
#include <atoms/AtomSphericalDataContainer.h>
#include <atoms/SphericalHarmonics.h>
#include <filesystem>
#include <iostream>
#include <complex>

using namespace dftefe;
const utils::MemorySpace memorySpace = utils::MemorySpace::DEVICE;
const utils::MemorySpace Host = utils::MemorySpace::HOST;

// Set the wavefunction coefficient to std::complex<double> for a k-point or a
// Gamma-complex run; the classical basis stays real, as does electrostatics.
using ValueTypeElectrostaticsCoeff = double;
using ValueTypeElectrostaticsBasis = double;
using ValueTypeWaveFunctionCoeff   = std::complex<double>;
using ValueTypeWaveFunctionBasis   = double;

template<typename T>
T readParameter(const std::string &ParamFile,
                const std::string &param,
                utils::ConditionalOStream &rootCout,
                bool throwIfEmpty   = true,
                bool throwIfMissing = true,
                T defaultValue      = T{})
{
  T t = defaultValue;
  std::string line;
  std::fstream fstream(ParamFile, std::fstream::in);
  bool found = false;

  while (std::getline(fstream, line))
  {
    auto pos = line.find('=');
    if (pos == std::string::npos) continue;

    std::string key = line.substr(0, pos);
    // trim spaces
    key.erase(std::remove_if(key.begin(), key.end(), ::isspace), key.end());

    if (key == param)
    {
      found = true;
      std::string value = line.substr(pos + 1);
      // trim leading spaces
      value.erase(value.begin(),
                  std::find_if(value.begin(), value.end(),
                               [](unsigned char ch){ return !std::isspace(ch); }));

      if (value.empty()) {
        if (throwIfEmpty) {
          utils::throwException(false, "Parameter found but empty: " + param);
        }
        t = defaultValue;
      } else {
        if constexpr (std::is_same<T, std::string>::value) {
          t = value;
        } else {
          std::istringstream iss(value);
          iss >> t;
        }
      }
      break;
    }
  }

  if (!found) {
    if (throwIfMissing) {
      utils::throwException(false, "The parameter is not found: " + param);
    }
    t = defaultValue;
  }

  fstream.close();
  rootCout << "Reading parameter -- " << param << " = " << t << std::endl;
  return t;
}

class RhoFunction : public utils::ScalarSpatialFunctionReal
{
private:
    std::shared_ptr<const atoms::AtomSphericalDataContainer>
                              d_atomSphericalDataContainer;
    std::vector<std::string>  d_atomSymbolVec;
    std::vector<utils::Point> d_atomCoordinatesVec;
    std::vector<double> d_atomChargesVec;
    double d_ylm00;

public:
  RhoFunction(
    std::shared_ptr<const atoms::AtomSphericalDataContainer>
                                        atomSphericalDataContainer,
      const std::vector<std::string> & atomSymbol,
      const std::vector<double> &      atomCharges,
      const std::vector<utils::Point> &atomCoordinates)
    : d_atomSphericalDataContainer(atomSphericalDataContainer)
    , d_atomSymbolVec(atomSymbol)
    , d_atomCoordinatesVec(atomCoordinates)
    , d_atomChargesVec(atomCharges)
    , d_ylm00(atoms::Clm(0, 0) * atoms::Dm(0) * atoms::Qm(0, 0))
    {}

  double
  operator()(const utils::Point &point) const
  {
    double   retValue = 0;
    for (size_type atomId = 0 ; atomId < d_atomCoordinatesVec.size() ; atomId++)
      {
        utils::Point origin(d_atomCoordinatesVec[atomId]);
        for(auto &enrichmentObjId : 
          d_atomSphericalDataContainer->getSphericalData(d_atomSymbolVec[atomId], "density"))
        {
          retValue = retValue + std::abs(enrichmentObjId->getValue(point, origin) * (1/d_ylm00));
        }
      }
    return retValue;
  }
  std::vector<double>
  operator()(const std::vector<utils::Point> &points) const
  {
    std::vector<double> ret(0);
    ret.resize(points.size());
    for (size_type atomId = 0 ; atomId < d_atomCoordinatesVec.size() ; atomId++)
      {
        utils::Point origin(d_atomCoordinatesVec[atomId]);
        auto vec = d_atomSphericalDataContainer->getSphericalData(d_atomSymbolVec[atomId], "density");
        for(auto &enrichmentObjId : vec)
        for (unsigned int i = 0 ; i < points.size() ; i++)            
        {
          ret[i] = ret[i] + std::abs(enrichmentObjId->getValue(points[i], origin) * (1/d_ylm00));
        }
      }
    return ret;
  }
};

class AtomicTotalElectrostaticPotentialFunction : public utils::ScalarSpatialFunctionReal
{
private:
    std::shared_ptr<const atoms::AtomSphericalDataContainer>
                              d_atomSphericalDataContainer;
    std::vector<std::string>  d_atomSymbolVec;
    std::vector<utils::Point> d_atomCoordinatesVec;
    double d_ylm00;

public:
  AtomicTotalElectrostaticPotentialFunction(
    std::shared_ptr<const atoms::AtomSphericalDataContainer>
                                      atomSphericalDataContainer,
      const std::vector<std::string> & atomSymbol,
      const std::vector<utils::Point> &atomCoordinates)
    : d_atomSphericalDataContainer(atomSphericalDataContainer)
    , d_atomSymbolVec(atomSymbol)
    , d_atomCoordinatesVec(atomCoordinates)
    , d_ylm00(atoms::Clm(0, 0) * atoms::Dm(0) * atoms::Qm(0, 0))
    {}

  double
  operator()(const utils::Point &point) const
  {
    double   retValue = 0;
    for (size_type atomId = 0 ; atomId < d_atomCoordinatesVec.size() ; atomId++)
      {
        utils::Point origin(d_atomCoordinatesVec[atomId]);
        for(auto &enrichmentObjId : 
          d_atomSphericalDataContainer->getSphericalData(d_atomSymbolVec[atomId], "vtotal"))
        {
          retValue = retValue + enrichmentObjId->getValue(point, origin) * (1/d_ylm00);
        }
      }
    return retValue;
  }
  std::vector<double>
  operator()(const std::vector<utils::Point> &points) const
  {
    std::vector<double> ret(0);
    ret.resize(points.size());
    for (size_type atomId = 0 ; atomId < d_atomCoordinatesVec.size() ; atomId++)
      {
        utils::Point origin(d_atomCoordinatesVec[atomId]);
        auto vec = d_atomSphericalDataContainer->getSphericalData(d_atomSymbolVec[atomId], "vtotal");
        for(auto &enrichmentObjId : vec)
        for (unsigned int i = 0 ; i < points.size() ; i++)            
        {
          ret[i] = ret[i] + enrichmentObjId->getValue(points[i], origin) * (1/d_ylm00);
        }
      }
    return ret;
  }
};

  template <typename ValueTypeBasisData,
            utils::MemorySpace memorySpace,
            size_type          dim>
  size_type getNumClassicalDofsInSystemExcludingVacuum(const std::vector<utils::Point> &atomCoordinates,
                                                      const basis::FEBasisDofHandler<ValueTypeBasisData,
                                                                                      memorySpace,
                                                                                      dim> &basisDofHandler,
                                                      utils::mpi::MPIComm comm)
  {
    const std::vector<std::pair<global_size_type, global_size_type>> &numLocallyOwnedRanges  = basisDofHandler.getLocallyOwnedRanges();
    size_type dofs = 0;
    double domainSizeExcludingVacuum = 0;

    std::vector<double> maxAtomCoordinates(dim, 0);
    std::vector<double> minAtomCoordinates(dim, 0);

    for (int j = 0; j < dim; j++)
      {
        for (int i = 0; i < atomCoordinates.size(); i++)
          {
            if (maxAtomCoordinates[j] < atomCoordinates[i][j])
              maxAtomCoordinates[j] = atomCoordinates[i][j];
            if (minAtomCoordinates[j] > atomCoordinates[i][j])
              minAtomCoordinates[j] = atomCoordinates[i][j];
          }
      }

    for (int i = 0; i < dim; i++)
      {
        double axesLen = std::max(std::abs(maxAtomCoordinates[i]),
                                  std::abs(minAtomCoordinates[i])) + 8.0;
        if (domainSizeExcludingVacuum < axesLen)
          domainSizeExcludingVacuum = axesLen;
      }

    std::map<global_size_type, utils::Point> dofCoords;
    basisDofHandler.getBasisCenters(dofCoords);
    dftefe::utils::Point nodeLoc(dim,0.0);
    for (dftefe::global_size_type iDof = numLocallyOwnedRanges[0].first; iDof < numLocallyOwnedRanges[0].second ; iDof++)
      {
        nodeLoc = dofCoords.find(iDof)->second;
        double dist = 0;
        for( int j = 0 ; j < dim ; j++)
        {
          dist += nodeLoc[j]* nodeLoc[j];
        }
        dist = std::sqrt(dist);
        if(dist <= domainSizeExcludingVacuum)
          dofs += 1;
      }
      int mpierr = utils::mpi::MPIAllreduce<Host>(
        utils::mpi::MPIInPlace,
        &dofs,
        1,
        utils::mpi::Types<size_type>::getMPIDatatype(),
        utils::mpi::MPISum,
        comm);
      return dofs;
  }

// operand - V_H
// memoryspace - HOST
int main(int argc, char** argv)
{
  // argv[1] = "H_Atom.in"
  // argv[2] = "KSDFTClassical/param.in"
  //initialize MPI

  // freopen(argv[3],"w",stdout);
  
  int mpiInitFlag = 0;
  utils::mpi::MPIInitialized(&mpiInitFlag);
  if(!mpiInitFlag)
  {
    utils::mpi::MPIInit(NULL, NULL);
  }

  utils::mpi::MPIComm comm = utils::mpi::MPICommWorld;

  utils::Profiler<memorySpace> pTot(comm, "Total Statistics");
  utils::Profiler<memorySpace> p(comm, "Initilization Breakdown Statistics");
  pTot.registerStart("Initilization");
  
    // Get the rank of the process
  int rank;
  utils::mpi::MPICommRank(comm, &rank);

  utils::ConditionalOStream rootCout(std::cout);
  rootCout.setCondition(rank == 0);

  if constexpr (memorySpace == dftefe::utils::MemorySpace::DEVICE)
  {
  #  ifdef DFTEFE_WITH_DEVICE
        rootCout << "\nDFTEFE with GPU support, " << std::flush;
  #    ifdef DFTEFE_WITH_DEVICE_LANG_CUDA
        rootCout << "using CUDA, "<< std::flush;
  #    elif DFTEFE_WITH_DEVICE_LANG_HIP
        rootCout << "using HIP, "<< std::flush;
  #    endif
  #    endif
  #    ifdef DFTEFE_WITH_DEVICE_AWARE_MPI
        rootCout << "DFTEFE with device-aware MPI support, \n"<< std::flush;
  #    endif
  }

    // Get nProcs
    int numProcs;
    utils::mpi::MPICommSize(comm, &numProcs);

  int blasQueue = 0;
  int lapackQueue = 0;
  std::shared_ptr<linearAlgebra::LinAlgOpContext
    <memorySpace>> linAlgOpContext = 
    std::make_shared<linearAlgebra::LinAlgOpContext
    <memorySpace>>(10);

  std::shared_ptr<linearAlgebra::LinAlgOpContext
    <Host>> linAlgOpContextHost = 
    linearAlgebra::LinAlgOpContextDefaults::LINALG_OP_CONTXT_HOST;

  p.registerStart("Reading Parameter file data");
  rootCout<<" Entering test kohn sham dft ortho enrichment \n";
  rootCout << "Number of processes: "<<numProcs<<"\n";

  //char* dftefe_path = getenv("DFTEFE_PATH");
  std::string sourceDir;
  // if executes if a non null value is returned
  // otherwise else executes

  try {
      // Get the current working directory
      std::filesystem::path currentPath = std::filesystem::current_path();
      sourceDir = currentPath.string();
  } catch (std::filesystem::filesystem_error const& ex) {
      std::cout << "Error: " << ex.what() << std::endl;
  }

  // if (dftefe_path != NULL) 
  // {
  //   sourceDir = (std::string)dftefe_path + "/analysis/classicalEnrichmentComparison/";
  // }
  // else
  // {
  //   utils::throwException(false,
  //                         "dftefe_path does not exist!");
  // }
  std::string paramDataFile = argv[1];
  std::string parameterInputFileName = sourceDir + paramDataFile;

  rootCout << "Reading parameter file: "<<parameterInputFileName<<std::endl;  

  // Read parameters
  double xmax = readParameter<double>(parameterInputFileName, "xmax", rootCout);
  double ymax = readParameter<double>(parameterInputFileName, "ymax", rootCout);
  double zmax = readParameter<double>(parameterInputFileName, "zmax", rootCout);
  double radiusAtAtom = readParameter<double>(parameterInputFileName, "radiusAtAtom", rootCout);
  double meshSizeAtAtom = readParameter<double>(parameterInputFileName, "meshSizeAtAtom", rootCout);
  double radiusAroundAtom = readParameter<double>(parameterInputFileName, "radiusAroundAtom", rootCout);
  double meshSizeAroundAtom = readParameter<double>(parameterInputFileName, "meshSizeAroundAtom", rootCout);
  double rc = readParameter<double>(parameterInputFileName, "rc", rootCout);
  unsigned int feOrderElec = readParameter<unsigned int>(parameterInputFileName, "feOrderElectrostatics", rootCout);
  unsigned int feOrderEigen = readParameter<unsigned int>(parameterInputFileName, "feOrderEigenSolve", rootCout); 
  double    smearingTemperature = readParameter<double>(parameterInputFileName, "smearingTemperature", rootCout);
  double    fermiEnergyTolerance = readParameter<double>(parameterInputFileName, "fermiEnergyTolerance", rootCout);
  double    fracOccupancyTolerance = readParameter<double>(parameterInputFileName, "fracOccupancyTolerance", rootCout);
  double    eigenSolveResidualTolerance = readParameter<double>(parameterInputFileName, "eigenSolveResidualTolerance", rootCout);
  size_type maxChebyshevFilterPass = readParameter<size_type>(parameterInputFileName, "maxChebyshevFilterPass", rootCout);
  size_type numWantedEigenvalues = readParameter<size_type>(parameterInputFileName, "numWantedEigenvalues", rootCout);
  double scfDensityResidualNormTolerance = readParameter<double>(parameterInputFileName, "scfDensityResidualNormTolerance", rootCout);
  size_type maxSCFIter = readParameter<size_type>(parameterInputFileName, "maxSCFIter", rootCout);
  size_type mixingHistory = readParameter<size_type>(parameterInputFileName, "mixingHistory", rootCout);
  double mixingParameter = readParameter<double>(parameterInputFileName, "mixingParameter", rootCout);
  bool isAdaptiveAndersonMixingParameter = readParameter<bool>(parameterInputFileName, "isAdaptiveAndersonMixingParameter", rootCout);
  bool evaluateEnergyEverySCF = readParameter<bool>(parameterInputFileName, "evaluateEnergyEverySCF", rootCout);
  const size_type dim = 3;

  unsigned int num1DGaussSubdividedSizeElec = readParameter<unsigned int>(parameterInputFileName, "num1DGaussSubdividedSizeElec", rootCout);
  unsigned int gaussSubdividedCopiesElec = readParameter<unsigned int>(parameterInputFileName, "gaussSubdividedCopiesElec", rootCout);
  
  unsigned int num1DGaussSubdividedSizeEigen = readParameter<unsigned int>(parameterInputFileName, "num1DGaussSubdividedSizeEigen", rootCout);
  unsigned int gaussSubdividedCopiesEigen = readParameter<unsigned int>(parameterInputFileName, "gaussSubdividedCopiesEigen", rootCout);
  
  dftefe::size_type num1DGaussSubdividedSizeNonLocOperator = readParameter<dftefe::size_type>(parameterInputFileName, "num1DGaussSubdividedSizeNonLocOperator", rootCout, false, false, 20);
  dftefe::size_type gaussSubdividedCopiesNonLocOperator = readParameter<dftefe::size_type>(parameterInputFileName, "gaussSubdividedCopiesNonLocOperator", rootCout, false, false, 1);

  bool isNumericalNuclearSolve = readParameter<bool>(parameterInputFileName, "isNumericalNuclearSolve", rootCout);
  bool isDeltaRhoPoissonSolve = readParameter<bool>(parameterInputFileName, "isDeltaRhoPoissonSolve", rootCout);

  unsigned int num1DGaussSubdividedSizeGrad = readParameter<unsigned int>(parameterInputFileName, "num1DGaussSubdividedSizeGrad", rootCout);
  unsigned int gaussSubdividedCopiesGrad = readParameter<unsigned int>(parameterInputFileName, "gaussSubdividedCopiesGrad", rootCout);
  std::string coordinatesDataFile = readParameter<std::string>(parameterInputFileName, "coordinatesDataFile", rootCout , false , false);
  std::string basisDataFile = readParameter<std::string>(parameterInputFileName, "basisDataFile", rootCout , false , false);
  std::string PSPDataFile = readParameter<std::string>(parameterInputFileName, "PSPDataFile", rootCout , false , false);

  std::string tciaFolder = readParameter<std::string>(parameterInputFileName, "tciaFolder", rootCout , false , false);
  std::string tciaOutFilePrefix = readParameter<std::string>(parameterInputFileName, "tciaOutFilePrefix", rootCout , false , false);

  const atoms::TCIADataParams  tciaparams{tciaFolder , tciaOutFilePrefix};

  std::string xcFunctional = readParameter<std::string>(parameterInputFileName, "xc", rootCout, false, false, std::string("GGA-PBE"));
  std::string spinModeStr = readParameter<std::string>(parameterInputFileName, "spintype", rootCout, false, false, std::string("Unpolarized"));
  ksdft::SpinMode spinMode = ksdft::SpinMode::Unpolarized;
  if (spinModeStr == "Collinear")
    spinMode = ksdft::SpinMode::Collinear;
  else if (spinModeStr == "NonCollinear")
    spinMode = ksdft::SpinMode::NonCollinear;

  // Set up Triangulation
    std::shared_ptr<basis::TriangulationBase> triangulationBase =
        std::make_shared<basis::TriangulationDealiiParallel<dim>>(comm);
  const int periodicX = readParameter<int>(
    parameterInputFileName, "periodicX", rootCout, true, false, 1);
  const int periodicY = readParameter<int>(
    parameterInputFileName, "periodicY", rootCout, true, false, 1);
  const int periodicZ = readParameter<int>(
    parameterInputFileName, "periodicZ", rootCout, true, false, 1);

  std::vector<bool> isPeriodicFlags(dim, true);
  isPeriodicFlags[0] = (periodicX != 0);
  isPeriodicFlags[1] = (periodicY != 0);
  isPeriodicFlags[2] = (periodicZ != 0);

  std::vector<utils::Point> domainVectors(dim, utils::Point(dim, 0.0));

  domainVectors[0][0] = xmax;
  domainVectors[1][1] = ymax;
  domainVectors[2][2] = zmax;

  const bool anyDirectionPeriodic = std::any_of(isPeriodicFlags.begin(),
                                                isPeriodicFlags.end(),
                                                [](bool v) { return v; });

  // dftfe asserts right-handedness at the domain read (dft.cc:533-547).
  // dftefe's own check sits in markPeriodicFaces, which returns early when
  // nothing is periodic, so assert it here too, where the vectors are built.
  {
    const utils::Point &a1 = domainVectors[0];
    const utils::Point &a2 = domainVectors[1];
    const utils::Point &a3 = domainVectors[2];
    const double        handedness =
      (a1[1] * a2[2] - a1[2] * a2[1]) * a3[0] +
      (a1[2] * a2[0] - a1[0] * a2[2]) * a3[1] +
      (a1[0] * a2[1] - a1[1] * a2[0]) * a3[2];
    utils::throwException(
      handedness > 0.0,
      "The domain bounding vectors must form a right-handed system, i.e. "
      "(a1 x a2).a3 > 0.");
  }

  // Brillouin zone sampling; every parameter is optional and the defaults
  // give the single Gamma point. A non-periodic direction gets k = 0 only.
  const int useGroupSymmetry = readParameter<int>(
    parameterInputFileName, "useGroupSymmetry", rootCout, true, false, 0);
  const int useTimeReversalSymmetry = readParameter<int>(
    parameterInputFileName, "useTimeReversalSymmetry", rootCout, true, false, 0);
  const std::string kPointRuleFile = readParameter<std::string>(
    parameterInputFileName, "kPointRuleFile", rootCout, false, false, std::string(""));
  std::vector<size_type> samplingPoints(dim, 1);
  samplingPoints[0] = readParameter<size_type>(
    parameterInputFileName, "samplingPointsX", rootCout, true, false, 1);
  samplingPoints[1] = readParameter<size_type>(
    parameterInputFileName, "samplingPointsY", rootCout, true, false, 1);
  samplingPoints[2] = readParameter<size_type>(
    parameterInputFileName, "samplingPointsZ", rootCout, true, false, 1);
  std::vector<bool> samplingShift(dim, false);
  samplingShift[0] = (readParameter<int>(
    parameterInputFileName, "samplingShiftX", rootCout, true, false, 0) != 0);
  samplingShift[1] = (readParameter<int>(
    parameterInputFileName, "samplingShiftY", rootCout, true, false, 0) != 0);
  samplingShift[2] = (readParameter<int>(
    parameterInputFileName, "samplingShiftZ", rootCout, true, false, 0) != 0);

  utils::throwException(
    kPointRuleFile.empty(),
    "kPointRuleFile: reading the k-points from a file is not implemented; use "
    "the Monkhorst-Pack parameters samplingPoints* and samplingShift*.");

  std::fstream fstream;
  
  // read the input file and create atomsymbol vector and atom coordinates vector.
  std::vector<utils::Point> atomCoordinatesVec(0,utils::Point(dim, 0.0));
    std::vector<double> coordinates;
  coordinates.resize(dim,0.);
  std::vector<std::string> atomSymbolVec(0);
  std::vector<double> atomChargesVec(0);
  std::vector<double> atomMagMomentsVec(0);
  std::string symbol , basisFilePath, pspFilePath;
  std::map<std::string, double> atomSymbolToChargeMap;
  double valanceNumber;
  atomSymbolVec.resize(0);
  std::string line;

  std::map<std::string, std::string> atomSymbolToBasisFileName;
  std::vector<std::string> matchString(0);
  fstream.open(basisDataFile, std::fstream::in);
  while (std::getline(fstream, line)){
      std::stringstream ss(line);
      ss >> symbol; 
      ss >> basisFilePath; 
      atomSymbolToBasisFileName[symbol] = basisFilePath;
      if(std::find(matchString.begin(), matchString.end(), symbol) == matchString.end())
        matchString.push_back(symbol);
      else
        utils::throwException(false, "The atom Symbols were repeated for PSP filenames. ");       
  }
  utils::mpi::MPIBarrier(comm);
  fstream.close();

  std::map<std::string, std::string> atomSymbolToPSPFileName;
  matchString.clear();
  fstream.open(PSPDataFile, std::fstream::in);
  while (std::getline(fstream, line)){
      std::stringstream ss(line);
      ss >> symbol;
      ss >> pspFilePath;
      atomSymbolToPSPFileName[symbol] = pspFilePath;
      if(std::find(matchString.begin(), matchString.end(), symbol) == matchString.end())
        matchString.push_back(symbol);
      else
        utils::throwException(false, "The atom Symbols were repeated for PSP filenames. ");               
  }
  utils::mpi::MPIBarrier(comm);
  fstream.close();

  fstream.open(coordinatesDataFile, std::fstream::in);
  while (std::getline(fstream, line)){
      std::stringstream ss(line);
      ss >> symbol; 
      ss >> valanceNumber; 
      for(unsigned int i=0 ; i<dim ; i++){
          ss >> coordinates[i];
      }
      double magMoment = 0.0;
      ss >> magMoment;
      atomMagMomentsVec.push_back(magMoment);

      // dftfe reads FRACTIONAL coordinates whenever any direction is periodic
      // and converts to centred Cartesian before meshing (dft.cc:405-490,
      // :290). A fully non periodic file is Cartesian already, so left alone.
      if (anyDirectionPeriodic)
        {
          utils::Point cartesian(dim, 0.0);
          for (dftefe::size_type c = 0; c < dim; c++)
            {
              double value = 0.0;
              for (dftefe::size_type j = 0; j < dim; j++)
                value += coordinates[j] * domainVectors[j][c] -
                         0.5 * domainVectors[j][c];
              cartesian[c] = value;
            }
          for (dftefe::size_type c = 0; c < dim; c++)
            coordinates[c] = cartesian[c];
        }

      atomCoordinatesVec.push_back(coordinates);
      atomSymbolVec.push_back(symbol);
      if(atomSymbolToPSPFileName.find(symbol) == atomSymbolToPSPFileName.end())
      {
        utils::throwException(false, "PSP filename does not have the same atom symbol as Coordinate filename.");  
      }
      if(atomSymbolToBasisFileName.find(symbol) == atomSymbolToBasisFileName.end())
      {
        utils::throwException(false, "Basis filename does not have the same atom symbol as Coordinate filename."); 
      }
      atomChargesVec.push_back((-1.0)*valanceNumber);
      if(atomSymbolToChargeMap.find(symbol) == atomSymbolToChargeMap.end())
        atomSymbolToChargeMap[symbol] = valanceNumber;
  }
  utils::mpi::MPIBarrier(comm);
  fstream.close();

  // The space group is what reduces the k-points, and it needs the atoms,
  // so both come after the coordinate file has been read. Magnetic moments
  // are passed only for a spin polarised run, where a spin arrangement can
  // break a symmetry the positions alone would allow.
  std::shared_ptr<const basis::SpaceGroup> spaceGroup = nullptr;
  std::map<basis::kpoint::KPointId, std::vector<basis::kpoint::SymImage>>
    symImagesOfKPoint;
  if (useGroupSymmetry != 0)
    {
      utils::throwException(
        basis::SpglibWrapper::isAvailable(),
        "useGroupSymmetry needs spglib, which this build of dft-efe does "
        "not have. Configure with --SPGLIB_DIR, or set "
        "useGroupSymmetry = 0.");
      spaceGroup = std::make_shared<const basis::SpaceGroup>(
        domainVectors,
        atomCoordinatesVec,
        atomSymbolVec,
        1e-8,
        spinMode == ksdft::SpinMode::Unpolarized ? std::vector<double>() :
                                                   atomMagMomentsVec);
      rootCout << "Space group operations found: " << spaceGroup->nSymOps()
               << "\n";
    }

  std::map<basis::kpoint::KPointId, basis::kpoint::KPointData> kPoints;
  basis::ReciprocalLattice(domainVectors)
    .generateMonkhorstPackGrid(samplingPoints,
                               isPeriodicFlags,
                               samplingShift,
                               useTimeReversalSymmetry != 0,
                               kPoints,
                               spaceGroup.get(),
                               spaceGroup == nullptr ? nullptr :
                                                       &symImagesOfKPoint);
  // a non-periodic direction has k = 0 only, whatever was asked for
  for (size_type iDim = 0; iDim < dim; iDim++)
    if (!isPeriodicFlags[iDim] &&
        (samplingPoints[iDim] > 1 || samplingShift[iDim]))
      rootCout << "Warning: direction " << iDim
               << " is not periodic, so its k-point sampling is ignored.\n";
  rootCout << "Number of k-points: " << kPoints.size() << "\n";
  for (const auto &kPoint : kPoints)
    rootCout << "k-point " << (size_type)kPoint.first << ": ("
             << kPoint.second.coord[0] << ", " << kPoint.second.coord[1]
             << ", " << kPoint.second.coord[2] << "), weight "
             << kPoint.second.weight << "\n";
  if (spaceGroup != nullptr)
    {
      size_type numImagesToUnfold = 0;
      for (const auto &keyAndImages : symImagesOfKPoint)
        numImagesToUnfold += keyAndImages.second.size() - 1;
      rootCout << "Symmetry images to unfold: " << numImagesToUnfold << "\n";
    }

  // One PeriodicImageAtomGenerator for the whole run, built here as the only
  // place upstream of every consumer. Null when nothing is periodic, which
  // every consumer treats as "master atoms only".
  std::shared_ptr<const basis::PeriodicImageAtomGenerator> imageAtomGenerator =
    nullptr;
  if (std::any_of(isPeriodicFlags.begin(),
                  isPeriodicFlags.end(),
                  [](bool v) { return v; }))
    imageAtomGenerator =
      std::make_shared<const basis::PeriodicImageAtomGenerator>(
        atomCoordinatesVec, atomChargesVec, domainVectors, isPeriodicFlags);

  // AtomSuperpositionFunction is built here, not in the library, so its atom
  // list is this caller's responsibility: rho_at and phi_at need the extended
  // lists, full and not truncated, being the electrostatic envelope.
  std::vector<utils::Point> extendedAtomCoordinatesVec = atomCoordinatesVec;
  std::vector<std::string>  extendedAtomSymbolVec      = atomSymbolVec;
  if (imageAtomGenerator != nullptr)
    {
      std::vector<double> extendedAtomChargesVec(0);
      imageAtomGenerator->getExtendedAtoms(atomCoordinatesVec,
                                           extendedAtomCoordinatesVec,
                                           extendedAtomChargesVec);

      const std::vector<dftefe::size_type> &imageIds =
        imageAtomGenerator->getImageIds();
      extendedAtomSymbolVec.resize(atomSymbolVec.size() + imageIds.size());
      for (dftefe::size_type j = 0; j < imageIds.size(); j++)
        extendedAtomSymbolVec[atomSymbolVec.size() + j] =
          atomSymbolVec[imageIds[j]];
    }

  // atomChargesVec[i] = -valanceNumber, so n_val = -atomChargesVec[i]
  // atomMagZFactors is empty when no magnetic moments are specified
  std::vector<double> atomMagZFactors;
  {
    bool anyNonZero = false;
    for (const auto &m : atomMagMomentsVec)
      if (std::abs(m) > 1e-12)
        {
          anyNonZero = true;
          break;
        }
    if (anyNonZero)
      {
        atomMagZFactors.resize(atomMagMomentsVec.size());
        for (dftefe::size_type i = 0; i < atomMagMomentsVec.size(); ++i)
          atomMagZFactors[i] = atomMagMomentsVec[i] / (-atomChargesVec[i]);
      }
  }

  // The superposition reads a per-atom weight by the same atom id it reads
  // the coordinates by, and it is built on the extended list, so the moments
  // have to cover the image atoms as well.
  std::vector<double> extendedAtomMagZFactors = atomMagZFactors;
  if (imageAtomGenerator != nullptr && !atomMagZFactors.empty())
    {
      const std::vector<dftefe::size_type> &imageIds =
        imageAtomGenerator->getImageIds();
      extendedAtomMagZFactors.resize(atomMagZFactors.size() + imageIds.size());
      for (dftefe::size_type j = 0; j < imageIds.size(); j++)
        extendedAtomMagZFactors[atomMagZFactors.size() + j] =
          atomMagZFactors[imageIds[j]];
    }

  size_type numElectrons = 0;
  for(auto &i : atomChargesVec)
  {
    numElectrons += (size_type)(std::abs(i));
  }

  if (numWantedEigenvalues <= numElectrons / 2.0 ||
             numWantedEigenvalues == 0)
  {
    rootCout << " Warning: User has requested the number of Kohn-Sham wavefunctions to be less than or"
          "equal to half the number of electrons in the system. Setting the Kohn-Sham wavefunctions"
          "to half the number of electrons with a 20 percent buffer to avoid convergence issues in"
          "SCF iterations" << std::endl;
    numWantedEigenvalues = (numElectrons / 2.0) + std::max((0.2) * (numElectrons / 2.0), 20.0);

    // start with 17-20% buffer in GPUs to leave room for additional modifications
    // due to block size restrictions

    rootCout << " Setting the number of Kohn-Sham wave functions to be " << numWantedEigenvalues << std::endl;
  }
  
  std::vector<std::string> fieldNames{"density", "vtotal"};
  std::vector<std::string> metadataNames{"symbol", "Z", "charge", "NR"};
  std::shared_ptr<atoms::AtomSphericalDataContainer> atomSphericalDataContainer =
    std::make_shared<atoms::AtomSphericalDataContainer>(
      atoms::AtomSphericalDataType::ENRICHMENT,
      atomSymbolToBasisFileName,
      fieldNames,
      metadataNames,
      std::map<std::string, std::string>({{"rcsmear", std::to_string(rc)}, {"PSP/AE", "PSP"}}));

  for (auto i:atomSymbolToBasisFileName )
  {
    rootCout << "For atom symbol: "<<i.first<<std::endl;
    rootCout << "Reading basis file: "<<i.second<<std::endl;
    rootCout << "Cutoff and smoothness for "<<i.first<<std::endl;
    for(auto j:fieldNames)
    {
      rootCout << " for "<<j<<" : "; 
      for(auto &enrichmentObjId : 
        atomSphericalDataContainer->getSphericalData(i.first, j))
      {
        rootCout << enrichmentObjId->getCutoff() << ","<<enrichmentObjId->getSmoothness()<<"\t";
      }
      rootCout << std::endl;
    }
    if(std::abs(std::stod(atomSphericalDataContainer->getMetadata(i.first, "Z"))) - std::abs(atomSymbolToChargeMap[i.first]) > 1e-12)
    {
      utils::throwException(false, "The input basis file Z does not match with that given in input.");       
    }
  }

  // Generate mesh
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

  std::shared_ptr<basis::ParentToChildCellsManagerBase> parentToChildCellsManager = std::make_shared<basis::ParentToChildCellsManagerDealii<dim>>();

  // initialize the basis DofHandler

  std::shared_ptr<const basis::FEBasisDofHandler<ValueTypeElectrostaticsCoeff, Host,dim>> basisDofHandlerTotalPot =  
   std::make_shared<basis::CFEBasisDofHandlerDealii<ValueTypeElectrostaticsCoeff, Host,dim>>(triangulationBase, feOrderElec, comm);

  std::shared_ptr<basis::FEBasisDofHandler<ValueTypeWaveFunctionCoeff, memorySpace,dim>> basisDofHandlerWaveFn =  
   std::make_shared<basis::CFEBasisDofHandlerDealii<ValueTypeWaveFunctionCoeff, memorySpace,dim>>(triangulationBase, feOrderEigen, comm);

  rootCout << "Total Number of dofs electrostatics: " << basisDofHandlerTotalPot->nGlobalNodes() << "\n";
  rootCout << "Total Number of dofs eigensolve: " << basisDofHandlerWaveFn->nGlobalNodes() << "\n";

  rootCout << "The Number of classical dofs electrostatics excluding Vacuum: " << 
    getNumClassicalDofsInSystemExcludingVacuum<ValueTypeElectrostaticsCoeff, Host, dim>(atomCoordinatesVec,
      *basisDofHandlerTotalPot,
      comm) << "\n";
  // rootCout << "The Number of classical dofs eigenSolve excluding Vacuum: " << 
  //   getNumClassicalDofsInSystemExcludingVacuum<ValueTypeWaveFunctionCoeff, memorySpace, dim>(atomCoordinatesVec,
  //     *basisDofHandlerWaveFn,
  //     comm) << "\n";

  p.registerStart("Basis Creation and Basis Data Storages Evaluation");
  quadrature::QuadratureRuleAttributes quadAttrElec(quadrature::QuadratureFamily::GAUSS,true,feOrderElec+1);

  basis::BasisStorageAttributesBoolMap basisAttrMap;
  // StoreValues is on because the periodic mean-value constraint is built from
  // the basis values on this storage; with it off, enableMeanValueConstraint
  // has nothing to integrate.
  basisAttrMap[basis::BasisStorageAttributes::StoreValues] = true;
  basisAttrMap[basis::BasisStorageAttributes::StoreGradient] = true;
  basisAttrMap[basis::BasisStorageAttributes::StoreHessian] = false;
  basisAttrMap[basis::BasisStorageAttributes::StoreOverlap] = false;
  basisAttrMap[basis::BasisStorageAttributes::StoreGradNiGradNj] = false;
  basisAttrMap[basis::BasisStorageAttributes::StoreJxW] = true;

  // Set up the FE Basis Data Storage
  std::shared_ptr<basis::FEBasisDataStorage<ValueTypeElectrostaticsBasis, Host>> feBDTotalChargeStiffnessMatrix =
    std::make_shared<basis::CFEBDSOnTheFlyComputeDealii<ValueTypeElectrostaticsCoeff, ValueTypeElectrostaticsBasis, Host,dim>>
    (basisDofHandlerTotalPot, quadAttrElec, basisAttrMap, ksdft::KSDFTDefaults<Host>::CELL_BATCH_SIZE_GRAD_EVAL, *linAlgOpContextHost);

  // evaluate basis data
  feBDTotalChargeStiffnessMatrix->evaluateBasisData(quadAttrElec, basisAttrMap);

    std::shared_ptr<const utils::ScalarSpatialFunctionReal>
          zeroFunction = std::make_shared
            <utils::ScalarZeroFunctionReal>();
            
    std::shared_ptr<const basis::FEBasisManager
      <ValueTypeWaveFunctionCoeff, ValueTypeWaveFunctionBasis, memorySpace,dim>>
    basisManagerWaveFn = std::make_shared
      <basis::FEBasisManager<ValueTypeWaveFunctionCoeff, ValueTypeWaveFunctionBasis, memorySpace,dim>>
        (basisDofHandlerWaveFn);

    std::shared_ptr<const basis::FEBasisManager
      <ValueTypeElectrostaticsCoeff, ValueTypeElectrostaticsBasis, Host,dim>>
    basisManagerTotalPot = std::make_shared
      <basis::FEBasisManager<ValueTypeElectrostaticsCoeff, ValueTypeElectrostaticsBasis, Host,dim>>
        (basisDofHandlerTotalPot, zeroFunction);

  // Set up the quadrature rule

  quadrature::QuadratureRuleAttributes quadAttrGLLEigen(quadrature::QuadratureFamily::GLL,true,feOrderEigen + 1);

  basisAttrMap[basis::BasisStorageAttributes::StoreValues] = true;
  basisAttrMap[basis::BasisStorageAttributes::StoreGradient] = false;
  basisAttrMap[basis::BasisStorageAttributes::StoreHessian] = false;
  basisAttrMap[basis::BasisStorageAttributes::StoreOverlap] = false;
  basisAttrMap[basis::BasisStorageAttributes::StoreGradNiGradNj] = false;
  basisAttrMap[basis::BasisStorageAttributes::StoreJxW] = false;

  // Set up the FE Basis Data Storage
  std::shared_ptr<basis::FEBasisDataStorage<ValueTypeWaveFunctionBasis, memorySpace>> feBasisDataGLLEigen =
    std::make_shared<basis::CFEBDSOnTheFlyComputeDealii<ValueTypeWaveFunctionCoeff, ValueTypeWaveFunctionBasis, memorySpace,dim>>
    (basisDofHandlerWaveFn, quadAttrGLLEigen, basisAttrMap, ksdft::KSDFTDefaults<memorySpace>::CELL_BATCH_SIZE_GRAD_EVAL, *linAlgOpContext);

  // evaluate basis data
  feBasisDataGLLEigen->evaluateBasisData(quadAttrGLLEigen, basisAttrMap);

  // Create OperatorContext for Basisoverlap
  std::shared_ptr<const linearAlgebra::OperatorContext<ValueTypeWaveFunctionBasis,
                                                ValueTypeWaveFunctionCoeff,
                                                memorySpace>> MContextForInv =
  std::make_shared<basis::CFEOverlapOperatorContext<ValueTypeWaveFunctionBasis,
                                                      ValueTypeWaveFunctionCoeff,
                                                      memorySpace,
                                                      dim>>(
                                                      *basisManagerWaveFn,
                                                      *feBasisDataGLLEigen,
                                                      linAlgOpContext);

std::shared_ptr<const linearAlgebra::OperatorContext<ValueTypeWaveFunctionBasis,
                                                  ValueTypeWaveFunctionCoeff,
                                                  memorySpace>> MInvContext =
  std::make_shared<basis::CFEOverlapInverseOpContextGLL<ValueTypeWaveFunctionBasis,
                                                  ValueTypeWaveFunctionCoeff,
                                                  memorySpace,
                                                  dim>>
                                                  (*basisManagerWaveFn,
                                                  *feBasisDataGLLEigen,
                                                  linAlgOpContext);
  
    std::shared_ptr<quadrature::QuadratureRule> gaussSubdivQuadRuleElec =
      std::make_shared<quadrature::QuadratureRuleGaussIterated>(dim, num1DGaussSubdividedSizeElec, gaussSubdividedCopiesElec);

    std::shared_ptr<quadrature::QuadratureRule> gaussSubdivQuadRuleEigen =
      std::make_shared<quadrature::QuadratureRuleGaussIterated>(dim, num1DGaussSubdividedSizeEigen, gaussSubdividedCopiesEigen);

    quadrature::QuadratureRuleAttributes quadAttrGaussSubdivided(quadrature::QuadratureFamily::GAUSS_SUBDIVIDED,true);

    std::shared_ptr<quadrature::QuadratureRuleContainer> quadRuleContainerGaussSubdividedElec =
      std::make_shared<quadrature::QuadratureRuleContainer>
      (quadAttrGaussSubdivided, 
      gaussSubdivQuadRuleElec, 
      triangulationBase, 
      *cellMapping); 

    size_type nQuad = quadRuleContainerGaussSubdividedElec->nQuadraturePoints();
    size_type nQuadMax = nQuad;
    int mpierr = utils::mpi::MPIAllreduce<Host>(
      utils::mpi::MPIInPlace,
      &nQuad,
      1,
      utils::mpi::Types<size_type>::getMPIDatatype(),
      utils::mpi::MPISum,
      comm);

    mpierr = utils::mpi::MPIAllreduce<Host>(
      utils::mpi::MPIInPlace,
      &nQuadMax,
      1,
      utils::mpi::Types<size_type>::getMPIDatatype(),
      utils::mpi::MPIMax,
      comm);
    rootCout << "Maximum Number of quadrature points in a processor elec: "<< nQuadMax<<"\n";
  rootCout << "Number of quadrature points in gauss subdivided quadrature elec: "<< nQuad<<"\n";

    std::shared_ptr<quadrature::QuadratureRuleContainer> quadRuleContainerGaussSubdividedEigen =
      std::make_shared<quadrature::QuadratureRuleContainer>
      (quadAttrGaussSubdivided, 
      gaussSubdivQuadRuleEigen, 
      triangulationBase, 
      *cellMapping); 

    nQuad = quadRuleContainerGaussSubdividedEigen->nQuadraturePoints();
    nQuadMax = nQuad;
    mpierr = utils::mpi::MPIAllreduce<Host>(
      utils::mpi::MPIInPlace,
      &nQuad,
      1,
      utils::mpi::Types<size_type>::getMPIDatatype(),
      utils::mpi::MPISum,
      comm);

    mpierr = utils::mpi::MPIAllreduce<Host>(
      utils::mpi::MPIInPlace,
      &nQuadMax,
      1,
      utils::mpi::Types<size_type>::getMPIDatatype(),
      utils::mpi::MPIMax,
      comm);
    rootCout << "Maximum Number of quadrature points in a processor eigen: "<< nQuadMax<<"\n";
  rootCout << "Number of quadrature points in gauss subdivided quadrature eigen: "<< nQuad<<"\n";

  std::shared_ptr<quadrature::QuadratureRule> gaussSubdivQuadRuleNonLocOperator =
    std::make_shared<quadrature::QuadratureRuleGaussIterated>(dim, num1DGaussSubdividedSizeNonLocOperator, 
      gaussSubdividedCopiesNonLocOperator);

  std::shared_ptr<quadrature::QuadratureRuleContainer>  quadRuleContainerGaussSubdividedAtomNonLocOp = 
    std::make_shared<quadrature::QuadratureRuleContainer>
    (quadAttrGaussSubdivided, 
    gaussSubdivQuadRuleNonLocOperator, 
    triangulationBase, 
    *cellMapping); 

  basisAttrMap[basis::BasisStorageAttributes::StoreValues] = true;
  basisAttrMap[basis::BasisStorageAttributes::StoreGradient] = true;
  basisAttrMap[basis::BasisStorageAttributes::StoreHessian] = false;
  basisAttrMap[basis::BasisStorageAttributes::StoreOverlap] = false;
  basisAttrMap[basis::BasisStorageAttributes::StoreGradNiGradNj] = false;
  basisAttrMap[basis::BasisStorageAttributes::StoreJxW] = true;

  std::shared_ptr<basis::FEBasisDataStorage<ValueTypeWaveFunctionBasis, memorySpace>> feBDElectrostaticsHamiltonian = 
    std::make_shared<basis::CFEBDSOnTheFlyComputeDealii<ValueTypeWaveFunctionCoeff, ValueTypeWaveFunctionBasis, memorySpace,dim>>
      (basisDofHandlerWaveFn, quadAttrGaussSubdivided, basisAttrMap, ksdft::KSDFTDefaults<memorySpace>::CELL_BATCH_SIZE_GRAD_EVAL, *linAlgOpContext);
  feBDElectrostaticsHamiltonian->evaluateBasisData(quadAttrGaussSubdivided, quadRuleContainerGaussSubdividedEigen, basisAttrMap);

  std::shared_ptr<basis::FEBasisDataStorage<ValueTypeElectrostaticsBasis, Host>> feBDElecChargeRhs = 
    std::make_shared<basis::CFEBDSOnTheFlyComputeDealii<ValueTypeElectrostaticsCoeff, ValueTypeElectrostaticsBasis, Host,dim>>
      (basisDofHandlerTotalPot, quadAttrGaussSubdivided, basisAttrMap, ksdft::KSDFTDefaults<memorySpace>::CELL_BATCH_SIZE_GRAD_EVAL, *linAlgOpContextHost);
  feBDElecChargeRhs->evaluateBasisData(quadAttrGaussSubdivided, quadRuleContainerGaussSubdividedEigen, basisAttrMap);
                
  std::shared_ptr<basis::FEBasisDataStorage<ValueTypeWaveFunctionBasis, memorySpace>> feBDAtomCenterNonLocalOperator = 
    std::make_shared<basis::CFEBDSOnTheFlyComputeDealii<ValueTypeWaveFunctionCoeff, ValueTypeWaveFunctionBasis, memorySpace,dim>>
      (basisDofHandlerWaveFn, quadAttrGaussSubdivided, basisAttrMap, ksdft::KSDFTDefaults<memorySpace>::CELL_BATCH_SIZE_GRAD_EVAL, *linAlgOpContext);
  feBDAtomCenterNonLocalOperator->evaluateBasisData(quadAttrGaussSubdivided, quadRuleContainerGaussSubdividedAtomNonLocOp, basisAttrMap);
                
  std::shared_ptr<quadrature::QuadratureRule> gaussSubdivQuadRuleGrad =
    std::make_shared<quadrature::QuadratureRuleGaussIterated>(dim, num1DGaussSubdividedSizeGrad, gaussSubdividedCopiesGrad);

  std::shared_ptr<quadrature::QuadratureRuleContainer> quadRuleContainerAdaptiveGrad =  
    std::make_shared<quadrature::QuadratureRuleContainer>
    (quadAttrGaussSubdivided, 
    gaussSubdivQuadRuleGrad, 
    triangulationBase, 
    *cellMapping); 

  // values too: away from Gamma the kinetic term also needs M and the k.A
  // cross term, both built from values on this quadrature
  basisAttrMap[basis::BasisStorageAttributes::StoreValues] = true;
  basisAttrMap[basis::BasisStorageAttributes::StoreGradient] = true;
  basisAttrMap[basis::BasisStorageAttributes::StoreHessian] = false;
  basisAttrMap[basis::BasisStorageAttributes::StoreOverlap] = false;
  basisAttrMap[basis::BasisStorageAttributes::StoreGradNiGradNj] = false;
  basisAttrMap[basis::BasisStorageAttributes::StoreJxW] = true;

  // Set up the FE Basis Data Storage
  std::shared_ptr<basis::FEBasisDataStorage<ValueTypeWaveFunctionBasis, memorySpace>> feBDHamStiffnessMatrix =
    std::make_shared<basis::CFEBDSOnTheFlyComputeDealii<ValueTypeWaveFunctionCoeff, ValueTypeWaveFunctionBasis, memorySpace,dim>>
    (basisDofHandlerWaveFn, quadAttrGaussSubdivided, basisAttrMap, ksdft::KSDFTDefaults<memorySpace>::CELL_BATCH_SIZE_GRAD_EVAL, *linAlgOpContext);

  // evaluate basis data
  feBDHamStiffnessMatrix->evaluateBasisData(quadAttrGaussSubdivided, quadRuleContainerAdaptiveGrad, basisAttrMap);
                
  std::shared_ptr<const basis::FEBasisDataStorage<ValueTypeWaveFunctionBasis,memorySpace>> feBDKineticHamiltonian =  feBDHamStiffnessMatrix;
  std::shared_ptr<const basis::FEBasisDataStorage<ValueTypeWaveFunctionBasis, memorySpace>> feBDEXCHamiltonian = feBDElectrostaticsHamiltonian;

  // Create OperatorContext for Basisoverlap
  std::shared_ptr<const linearAlgebra::OperatorContext<ValueTypeWaveFunctionBasis,
                                                ValueTypeWaveFunctionCoeff,
                                                memorySpace>> MContext =
  std::make_shared<basis::CFEOverlapOperatorContext<ValueTypeWaveFunctionBasis,
                                                      ValueTypeWaveFunctionCoeff,
                                                      memorySpace,
                                                      dim>>(
                                                      *basisManagerWaveFn,
                                                      *feBDElectrostaticsHamiltonian,
                                                      ksdft::KSDFTDefaults<memorySpace>::CELL_BATCH_SIZE,
                                                      numWantedEigenvalues,
                                                      linAlgOpContext);

  basisAttrMap[basis::BasisStorageAttributes::StoreValues] = true;
  basisAttrMap[basis::BasisStorageAttributes::StoreGradient] = false;
  basisAttrMap[basis::BasisStorageAttributes::StoreHessian] = false;
  basisAttrMap[basis::BasisStorageAttributes::StoreOverlap] = false;
  basisAttrMap[basis::BasisStorageAttributes::StoreGradNiGradNj] = false;
  basisAttrMap[basis::BasisStorageAttributes::StoreJxW] = true;

  std::shared_ptr<basis::FEBasisDataStorage<ValueTypeElectrostaticsBasis, Host>> feBDNucChargeRhs =
    std::make_shared<basis::CFEBDSOnTheFlyComputeDealii<ValueTypeElectrostaticsCoeff, ValueTypeElectrostaticsBasis, Host,dim>>
      (basisDofHandlerTotalPot, quadAttrGaussSubdivided, basisAttrMap, ksdft::KSDFTDefaults<Host>::CELL_BATCH_SIZE_GRAD_EVAL, *linAlgOpContextHost);
  feBDNucChargeRhs->evaluateBasisData(quadAttrGaussSubdivided, quadRuleContainerGaussSubdividedElec, basisAttrMap);

  p.registerEnd("Basis Creation and Basis Data Storages Evaluation");

  rootCout << "Entering KohnSham DFT Class....\n\n";

  p.registerStart("Kohn Sham DFT Class Init");
  std::shared_ptr<ksdft::KohnShamDFT<ValueTypeElectrostaticsCoeff,
                                        ValueTypeElectrostaticsBasis,
                                        ValueTypeWaveFunctionCoeff,
                                        ValueTypeWaveFunctionBasis,
                                        memorySpace,
                                        dim>> dftefeSolve = nullptr;

  utils::printCurrentMemoryUsage<memorySpace>(comm, "Before Kohn Sham DFT Class Init");

  // left empty when useGroupSymmetry is off, which makes the solver build
  // an ordinary density matrix over the k-points as given. The classical
  // basis does not depend on k, so every image reuses the one basis.
  ksdft::KPointSymmetrizationInfo<ValueTypeWaveFunctionCoeff,
                                  ValueTypeWaveFunctionBasis,
                                  memorySpace,
                                  dim>
    kPointSymmetrization;
  if (spaceGroup != nullptr)
    {
      kPointSymmetrization.spaceGroup        = spaceGroup;
      kPointSymmetrization.symImagesOfKPoint = symImagesOfKPoint;
      for (const auto &keyAndImages : symImagesOfKPoint)
        for (size_type iImage = 1; iImage < keyAndImages.second.size();
             iImage++)
          {
            const basis::kpoint::KPointId kImage =
              keyAndImages.second[iImage].kPointId;
            kPointSymmetrization.febdsAtSymImage[kImage] = feBDEXCHamiltonian;
            kPointSymmetrization.febmAtSymImage[kImage]  = basisManagerWaveFn;
          }
      rootCout << "Symmetry image bases built: "
               << kPointSymmetrization.febmAtSymImage.size() << "\n";
    }

  std::shared_ptr<atoms::AtomSuperpositionFunction<memorySpace>> elecChargeDens =
    std::make_shared<atoms::AtomSuperpositionFunction<memorySpace>>(
      atomSphericalDataContainer,
      extendedAtomSymbolVec,
      extendedAtomCoordinatesVec,
      "density",
      linAlgOpContext.get());

  if(isNumericalNuclearSolve && !isDeltaRhoPoissonSolve)
  {
    utils::throwException(false, "Option not there for KohnShamDFT class creation.");                        
  }
  else if (!isNumericalNuclearSolve && !isDeltaRhoPoissonSolve)
  {
    dftefeSolve =
    std::make_shared<ksdft::KohnShamDFT<ValueTypeElectrostaticsCoeff,
                                          ValueTypeElectrostaticsBasis,
                                          ValueTypeWaveFunctionCoeff,
                                          ValueTypeWaveFunctionBasis,
                                          memorySpace,
                                          dim>>(
                                          atomCoordinatesVec,
                                          atomChargesVec,
                                          atomSymbolVec,
                                          rc,
                                          numElectrons,
                                          numWantedEigenvalues,
                                          smearingTemperature,
                                          fermiEnergyTolerance,
                                          fracOccupancyTolerance,
                                          eigenSolveResidualTolerance,
                                          scfDensityResidualNormTolerance,
                                          maxChebyshevFilterPass,
                                          maxSCFIter,
                                          evaluateEnergyEverySCF,
                                          mixingHistory,
                                          mixingParameter,
                                          isAdaptiveAndersonMixingParameter,
                                          *elecChargeDens,
                                          basisManagerTotalPot,
                                          // the classical basis is the same at every k
                                          basis::kpoint::sameForEveryKPoint(kPoints, basisManagerWaveFn),
                                          kPoints,
                                          feBDTotalChargeStiffnessMatrix,
                                          feBDNucChargeRhs,
                                          feBDElecChargeRhs,
                                          basis::kpoint::sameForEveryKPoint(kPoints, feBDKineticHamiltonian),
                                          basis::kpoint::sameForEveryKPoint<std::shared_ptr<const basis::FEBasisDataStorage<ValueTypeWaveFunctionBasis, memorySpace>>>(kPoints, feBDElectrostaticsHamiltonian),
                                          basis::kpoint::sameForEveryKPoint(kPoints, feBDEXCHamiltonian),
                                          basis::kpoint::sameForEveryKPoint<std::shared_ptr<const basis::FEBasisDataStorage<ValueTypeWaveFunctionBasis, memorySpace>>>(kPoints, feBDAtomCenterNonLocalOperator),
                                          atomSymbolToPSPFileName,
                                          xcFunctional,
                                          linAlgOpContext,
                                          basis::kpoint::sameForEveryKPoint(kPoints, MContextForInv),
                                          /**MContextForInv,*/
                                          basis::kpoint::sameForEveryKPoint(kPoints, MContext),
                                          basis::kpoint::sameForEveryKPoint(kPoints, MInvContext),
                                          true,
                                          extendedAtomMagZFactors,
                                          spinMode,
                                          0,
                                          ksdft::MixingDefaults::SPIN_MIXING_ENHANCEMENT_FACTOR,
                                          imageAtomGenerator,
                                          kPointSymmetrization);
  }
  else if (!isNumericalNuclearSolve && isDeltaRhoPoissonSolve)
  {
    std::shared_ptr<atoms::AtomSuperpositionFunction<memorySpace>> smfuncAtTotPot =
      std::make_shared<atoms::AtomSuperpositionFunction<memorySpace>>(
        atomSphericalDataContainer,
        extendedAtomSymbolVec,
        extendedAtomCoordinatesVec,
        "vtotal",
        linAlgOpContext.get());

    dftefeSolve =
    std::make_shared<ksdft::KohnShamDFT<ValueTypeElectrostaticsCoeff,
                                          ValueTypeElectrostaticsBasis,
                                          ValueTypeWaveFunctionCoeff,
                                          ValueTypeWaveFunctionBasis,
                                          memorySpace,
                                          dim>>(
                                          atomCoordinatesVec,
                                          atomChargesVec,
                                          atomSymbolVec,
                                          rc,
                                          numElectrons,
                                          numWantedEigenvalues,
                                          smearingTemperature,
                                          fermiEnergyTolerance,
                                          fracOccupancyTolerance,
                                          eigenSolveResidualTolerance,
                                          scfDensityResidualNormTolerance,
                                          maxChebyshevFilterPass,
                                          maxSCFIter,
                                          evaluateEnergyEverySCF,
                                          mixingHistory,
                                          mixingParameter,
                                          isAdaptiveAndersonMixingParameter,
                                          *smfuncAtTotPot,
                                          *elecChargeDens,
                                          basisManagerTotalPot,
                                          // the classical basis is the same at every k
                                          basis::kpoint::sameForEveryKPoint(kPoints, basisManagerWaveFn),
                                          kPoints,
                                          feBDTotalChargeStiffnessMatrix,
                                          feBDNucChargeRhs,
                                          feBDElecChargeRhs,
                                          basis::kpoint::sameForEveryKPoint(kPoints, feBDKineticHamiltonian),
                                          basis::kpoint::sameForEveryKPoint<std::shared_ptr<const basis::FEBasisDataStorage<ValueTypeWaveFunctionBasis, memorySpace>>>(kPoints, feBDElectrostaticsHamiltonian),
                                          basis::kpoint::sameForEveryKPoint(kPoints, feBDEXCHamiltonian),
                                          basis::kpoint::sameForEveryKPoint<std::shared_ptr<const basis::FEBasisDataStorage<ValueTypeWaveFunctionBasis, memorySpace>>>(kPoints, feBDAtomCenterNonLocalOperator),
                                          atomSymbolToPSPFileName,
                                          xcFunctional,
                                          linAlgOpContext,
                                          basis::kpoint::sameForEveryKPoint(kPoints, MContextForInv),
                                          /**MContextForInv,*/
                                          basis::kpoint::sameForEveryKPoint(kPoints, MContext),
                                          basis::kpoint::sameForEveryKPoint(kPoints, MInvContext),
                                          true,
                                          tciaparams,
                                          extendedAtomMagZFactors,
                                          spinMode,
                                          0,
                                          ksdft::MixingDefaults::SPIN_MIXING_ENHANCEMENT_FACTOR,
                                          imageAtomGenerator,
                                          kPointSymmetrization);
  }
  else
  {
    utils::throwException(false, "Option not there for KohnShamDFT class creation.");
  }
  p.registerEnd("Kohn Sham DFT Class Init"); 
  p.print();

  pTot.registerEnd("Initilization");   
  pTot.registerStart("Kohn Sham DFT Solve");

  dftefeSolve->solve();

  pTot.registerEnd("Kohn Sham DFT Solve");
  pTot.print();

  //gracefully end MPI

  int mpiFinalFlag = 0;
  utils::mpi::MPIFinalized(&mpiFinalFlag);
  if(!mpiFinalFlag)
  {
    utils::mpi::MPIFinalize();
  }
}
