#include <algorithm>
#include <basis/PeriodicImageAtomGenerator.h>
#include <basis/TriangulationBase.h>
#include <basis/TriangulationDealiiParallel.h>
#include <basis/CellMappingBase.h>
#include <basis/LinearCellMappingDealii.h>
#include <basis/SpaceGroup.h>
#include <basis/SpglibWrapper.h>
#include <basis/EFEBasisDofHandlerDealii.h>
#include <basis/EFEBDSOnTheFlyComputeDealii.h>
#include <basis/FEBasisOperations.h>
#include <basis/EFEConstraintsLocalDealii.h>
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
#include <utils/DeviceUtils.h>
#include <vector>
#include <cmath>
#include <filesystem>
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
#include <basis/OrthoEFEOverlapInverseOpContextGLL.h>
#include <basis/OEFEAtomBlockOverlapInvOpContextGLL.h>
#include <utils/PointChargePotentialFunction.h>
#include <ksdft/DensityCalculator.h>
#include <ksdft/KohnShamDFT.h>
#include <basis/ReciprocalLattice.h>
#include <basis/GenerateMesh.h>
#include <utils/ConditionalOStream.h>
#include <atoms/AtomSevereFunction.h>
#include <atoms/SphericalHarmonics.h>

#include <iostream>

#include <chrono>
#include <complex>
using namespace std::chrono;

using namespace dftefe;
const utils::MemorySpace memorySpace = utils::MemorySpace::DEVICE;
const utils::MemorySpace Host = utils::MemorySpace::HOST;

// Set the wavefunction pair to std::complex<double> for a k-point or a
// Gamma-complex run; the electrostatics pair is real in every case.
using ValueTypeElectrostaticsCoeff = double;
using ValueTypeElectrostaticsBasis = double;
using ValueTypeWaveFunctionCoeff   = std::complex<double>;
using ValueTypeWaveFunctionBasis   = std::complex<double>;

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
  utils::throwException(fstream.is_open(),
                        "Could not open the parameter file '" +
                          ParamFile + "'.");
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
      // the leading trim has no trailing counterpart, so a trailing space
      // or CR in the parameter file used to be kept and broke file paths
      value.erase(std::find_if(value.rbegin(), value.rend(),
                               [](unsigned char ch){ return !std::isspace(ch); })
                    .base(),
                  value.end());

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

// class RhoFunction : public utils::ScalarSpatialFunctionReal
// {
// private:
//     std::shared_ptr<const atoms::AtomSphericalDataContainer>
//                               d_atomSphericalDataContainer;
//     std::vector<std::string>  d_atomSymbolVec;
//     std::vector<utils::Point> d_atomCoordinatesVec;
//     std::vector<double> d_atomChargesVec;
//     double d_ylm00;

// public:
//   RhoFunction(
//     std::shared_ptr<const atoms::AtomSphericalDataContainer>
//                                         atomSphericalDataContainer,
//       const std::vector<std::string> & atomSymbol,
//       const std::vector<double> &      atomCharges,
//       const std::vector<utils::Point> &atomCoordinates)
//     : d_atomSphericalDataContainer(atomSphericalDataContainer)
//     , d_atomSymbolVec(atomSymbol)
//     , d_atomCoordinatesVec(atomCoordinates)
//     , d_atomChargesVec(atomCharges)
//     , d_ylm00(atoms::Clm(0, 0) * atoms::Dm(0) * atoms::Qm(0, 0))
//     {}

//   double
//   operator()(const utils::Point &point) const
//   {
//     double   retValue = 0;
//     for (size_type atomId = 0 ; atomId < d_atomCoordinatesVec.size() ; atomId++)
//       {
//         utils::Point origin(d_atomCoordinatesVec[atomId]);
//         for(auto &enrichmentObjId : 
//           d_atomSphericalDataContainer->getSphericalData(d_atomSymbolVec[atomId], "density"))
//         {
//           retValue = retValue + std::abs(enrichmentObjId->getValue(point, origin) * (1/d_ylm00));
//         }
//       }
//     return retValue;
//   }
//   std::vector<double>
//   operator()(const std::vector<utils::Point> &points) const
//   {
//     std::vector<double> ret(0);
//     ret.resize(points.size());
//     for (size_type atomId = 0 ; atomId < d_atomCoordinatesVec.size() ; atomId++)
//       {
//         utils::Point origin(d_atomCoordinatesVec[atomId]);
//         auto vec = d_atomSphericalDataContainer->getSphericalData(d_atomSymbolVec[atomId], "density");
//         for(auto &enrichmentObjId : vec)
//         for (dftefe::size_type i = 0 ; i < points.size() ; i++)            
//         {
//           ret[i] = ret[i] + std::abs(enrichmentObjId->getValue(points[i], origin) * (1/d_ylm00));
//         }
//       }
//     return ret;
//   }
// };

// class AtomicTotalElectrostaticPotentialFunction : public utils::ScalarSpatialFunctionReal
// {
// private:
//     std::shared_ptr<const atoms::AtomSphericalDataContainer>
//                               d_atomSphericalDataContainer;
//     std::vector<std::string>  d_atomSymbolVec;
//     std::vector<utils::Point> d_atomCoordinatesVec;
//     double d_ylm00;

// public:
//   AtomicTotalElectrostaticPotentialFunction(
//     std::shared_ptr<const atoms::AtomSphericalDataContainer>
//                                       atomSphericalDataContainer,
//       const std::vector<std::string> & atomSymbol,
//       const std::vector<utils::Point> &atomCoordinates)
//     : d_atomSphericalDataContainer(atomSphericalDataContainer)
//     , d_atomSymbolVec(atomSymbol)
//     , d_atomCoordinatesVec(atomCoordinates)
//     , d_ylm00(atoms::Clm(0, 0) * atoms::Dm(0) * atoms::Qm(0, 0))
//     {}

//   double
//   operator()(const utils::Point &point) const
//   {
//     double   retValue = 0;
//     for (size_type atomId = 0 ; atomId < d_atomCoordinatesVec.size() ; atomId++)
//       {
//         utils::Point origin(d_atomCoordinatesVec[atomId]);
//         for(auto &enrichmentObjId : 
//           d_atomSphericalDataContainer->getSphericalData(d_atomSymbolVec[atomId], "vtotal"))
//         {
//           retValue = retValue + enrichmentObjId->getValue(point, origin) * (1/d_ylm00);
//         }
//       }
//     return retValue;
//   }
//   std::vector<double>
//   operator()(const std::vector<utils::Point> &points) const
//   {
//     std::vector<double> ret(0);
//     ret.resize(points.size());
//     for (size_type atomId = 0 ; atomId < d_atomCoordinatesVec.size() ; atomId++)
//       {
//         utils::Point origin(d_atomCoordinatesVec[atomId]);
//         auto vec = d_atomSphericalDataContainer->getSphericalData(d_atomSymbolVec[atomId], "vtotal");
//         for(auto &enrichmentObjId : vec)
//         for (dftefe::size_type i = 0 ; i < points.size() ; i++)            
//         {
//           ret[i] = ret[i] + enrichmentObjId->getValue(points[i], origin) * (1/d_ylm00);
//         }
//       }
//     return ret;
//   }
// };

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
        utils::DeviceUtils::setupDevice(rank);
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

  p.registerStart("Setting LinAlgOpContext");
  int blasQueue = 0;
  int lapackQueue = 0;
  std::shared_ptr<linearAlgebra::LinAlgOpContext
    <memorySpace>> linAlgOpContext = 
    std::make_shared<linearAlgebra::LinAlgOpContext
    <memorySpace>>(50);

  std::shared_ptr<linearAlgebra::LinAlgOpContext
    <Host>> linAlgOpContextHost = 
    linearAlgebra::LinAlgOpContextDefaults::LINALG_OP_CONTXT_HOST;
  p.registerEnd("Setting LinAlgOpContext");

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
  double radiusAtAtom = readParameter<double>(parameterInputFileName, "radiusAtAtom", rootCout);;
  double meshSizeAtAtom = readParameter<double>(parameterInputFileName, "meshSizeAtAtom", rootCout);;
  double radiusAroundAtom = readParameter<double>(parameterInputFileName, "radiusAroundAtom", rootCout);;
  double meshSizeAroundAtom = readParameter<double>(parameterInputFileName, "meshSizeAroundAtom", rootCout);;
  double rc = readParameter<double>(parameterInputFileName, "rc", rootCout);
  dftefe::size_type feOrderElec = readParameter<dftefe::size_type>(parameterInputFileName, "feOrderElectrostatics", rootCout);
  dftefe::size_type feOrderEigen = readParameter<dftefe::size_type>(parameterInputFileName, "feOrderEigenSolve", rootCout); 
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

  double atomPartitionTolerance = readParameter<double>(parameterInputFileName, "atomPartitionTolerance", rootCout);
  dftefe::size_type num1DGaussSubdividedSizeElec = readParameter<dftefe::size_type>(parameterInputFileName, "num1DGaussSubdividedSizeElec", rootCout);
  dftefe::size_type gaussSubdividedCopiesElec = readParameter<dftefe::size_type>(parameterInputFileName, "gaussSubdividedCopiesElec", rootCout);
  
  dftefe::size_type num1DGaussSubdividedSizeEigen = readParameter<dftefe::size_type>(parameterInputFileName, "num1DGaussSubdividedSizeEigen", rootCout);
  dftefe::size_type gaussSubdividedCopiesEigen = readParameter<dftefe::size_type>(parameterInputFileName, "gaussSubdividedCopiesEigen", rootCout);
  
  dftefe::size_type num1DGaussSubdividedSizeGrad = readParameter<dftefe::size_type>(parameterInputFileName, "num1DGaussSubdividedSizeGrad", rootCout);
  dftefe::size_type gaussSubdividedCopiesGrad = readParameter<dftefe::size_type>(parameterInputFileName, "gaussSubdividedCopiesGrad", rootCout);
  
  dftefe::size_type num1DGaussSubdividedSizeNonLocOperator = readParameter<dftefe::size_type>(parameterInputFileName, "num1DGaussSubdividedSizeNonLocOperator", rootCout, false, false, 20);
  dftefe::size_type gaussSubdividedCopiesNonLocOperator = readParameter<dftefe::size_type>(parameterInputFileName, "gaussSubdividedCopiesNonLocOperator", rootCout, false, false, 1);

  bool isNumericalNuclearSolve = readParameter<bool>(parameterInputFileName, "isNumericalNuclearSolve", rootCout);
  bool isDeltaRhoPoissonSolve = readParameter<bool>(parameterInputFileName, "isDeltaRhoPoissonSolve", rootCout);

  std::string coordinatesDataFile = readParameter<std::string>(parameterInputFileName, "coordinatesDataFile", rootCout , false , false);
  std::string basisDataFile = readParameter<std::string>(parameterInputFileName, "basisDataFile", rootCout , false , false);
  // optional: read density and vtotal (rho_at, phi_at) from a different
  // atomic reference. Empty means take them from basisDataFile.
  std::string basisDataFileRhoVtot = readParameter<std::string>(parameterInputFileName, "basisDataFileRhoVtot", rootCout , false , false, std::string(""));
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

  // The k-points are generated once the atoms are known, since reducing
  // them to the irreducible wedge needs the space group.
  std::map<basis::kpoint::KPointId, basis::kpoint::KPointData> kPoints;

  // //Uniform mesh creation
  // std::vector<dftefe::size_type>         subdivisions = {10, 10, 10};
  // std::vector<double> origin(0);
  // origin.resize(dim);
  // for(dftefe::size_type i = 0 ; i < dim ; i++)
  //   origin[i] = -domainVectors[i][i]*0.5;

  // // initialize the triangulation
  // triangulationBase->initializeTriangulationConstruction();
  // triangulationBase->createUniformParallelepiped(subdivisions,
  //                                                domainVectors,
  //                                                isPeriodicFlags);
  // triangulationBase->shiftTriangulation(utils::Point(origin));
  // triangulationBase->finalizeTriangulationConstruction();

  p.registerEnd("Reading Parameter file data");
  p.registerStart("Reading Other Input data");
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
  if (!fstream.is_open()) {
      utils::throwException(false,
                            "Parameter 'basisDataFile' names a file that could "
                            "not be opened: '" + basisDataFile + "'");
  }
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

  // same "symbol path" format as basisDataFile; stays empty when the field
  // data is taken from basisDataFile itself
  std::map<std::string, std::string> atomSymbolToBasisFileNameRhoVtot;
  if (!basisDataFileRhoVtot.empty())
  {
    fstream.open(basisDataFileRhoVtot, std::fstream::in);
    utils::throwException(fstream.is_open(),
                          "Parameter 'basisDataFileRhoVtot' names a file that "
                          "could not be opened: '" + basisDataFileRhoVtot + "'");
    while (std::getline(fstream, line))
    {
      std::stringstream ss(line);
      symbol.clear();
      basisFilePath.clear();
      ss >> symbol;
      ss >> basisFilePath;
      if (symbol.empty())
        continue;
      utils::throwException(!basisFilePath.empty(),
                            "Parameter 'basisDataFileRhoVtot' has no path for "
                            "atom symbol '" + symbol + "'.");
      atomSymbolToBasisFileNameRhoVtot[symbol] = basisFilePath;
    }
    utils::mpi::MPIBarrier(comm);
    fstream.close();

    for (auto &i : atomSymbolToBasisFileName)
      utils::throwException(
        atomSymbolToBasisFileNameRhoVtot.count(i.first) == 1,
        "The file named by 'basisDataFileRhoVtot' has no entry for atom "
        "symbol '" + i.first + "', which is needed for rho_at and phi_at.");
  }

  std::map<std::string, std::string> atomSymbolToPSPFileName;
  matchString.clear();
  fstream.open(PSPDataFile, std::fstream::in);
  if (!fstream.is_open()) {
      utils::throwException(false,
                            "Parameter 'PSPDataFile' names a file that could "
                            "not be opened: '" + PSPDataFile + "'");
  }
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
  if (!fstream.is_open()) {
      utils::throwException(false,
                            "Parameter 'coordinatesDataFile' names a file that could "
                            "not be opened: '" + coordinatesDataFile + "'");
  }
  while (std::getline(fstream, line)){
      std::stringstream ss(line);
      ss >> symbol; 
      ss >> valanceNumber; 
      for(dftefe::size_type i=0 ; i<dim ; i++){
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

  // orbital always. vtotal and density are read here too unless they were
  // given their own file; vtotal stays regardless outside the delta-rho
  // route, where the total potential enrichment basis reads it from here.
  const bool rhoVtotFromOwnFile = !basisDataFileRhoVtot.empty();
  const bool vtotalFromThisFile = !rhoVtotFromOwnFile || !isDeltaRhoPoissonSolve;
  std::vector<std::string> fieldNames(1 + (vtotalFromThisFile ? 1 : 0) +
                                      (rhoVtotFromOwnFile ? 0 : 1));
  {
    dftefe::size_type iField = 0;
    fieldNames[iField++]     = "orbital";
    if (vtotalFromThisFile)
      fieldNames[iField++] = "vtotal";
    if (!rhoVtotFromOwnFile)
      fieldNames[iField++] = "density";
  }
  std::vector<std::string> metadataNames{ "symbol", "Z", "charge", "NR" };
  std::map<std::string, std::string> enrichmentAdditionalParams({{"rcsmear", std::to_string(rc)}, {"PSP/AE", "PSP"}});
  // vtotal specific, so it belongs to whichever container carries vtotal; the
  // long tail is only needed by the delta-rho solve
  std::map<std::string, std::string> enrichmentAdditionalParamsVtot =
    enrichmentAdditionalParams;
  if (!isDeltaRhoPoissonSolve)
    enrichmentAdditionalParamsVtot["vTotCutOffSmoothness"] = "3.01,0.5";
  std::shared_ptr<atoms::AtomSphericalDataContainer>  atomSphericalDataContainer =
      std::make_shared<atoms::AtomSphericalDataContainer>(
                                                      atoms::AtomSphericalDataType::ENRICHMENT,
                                                      atomSymbolToBasisFileName,
                                                      fieldNames,
                                                      metadataNames,
                                                      vtotalFromThisFile ?
                                                        enrichmentAdditionalParamsVtot :
                                                        enrichmentAdditionalParams);

  // The space group is what reduces the k-points, and it needs the atoms,
  // so both come after the coordinate file has been read. Magnetic moments
  // are passed only for a spin polarised run, where a spin arrangement can
  // break a symmetry the positions alone would allow; in an unpolarised one
  // the moments play no part and would reduce the group for nothing.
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
      spaceGroup =
        std::make_shared<const basis::SpaceGroup>(domainVectors,
                                                  atomCoordinatesVec,
                                                  atomSymbolVec,
                                                  1e-8,
                                                  spinMode ==
                                                      ksdft::SpinMode::
                                                        Unpolarized ?
                                                    std::vector<double>() :
                                                    atomMagMomentsVec);
      rootCout << "Space group operations found: " << spaceGroup->nSymOps()
               << "\n";
    }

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

  // rho_at and phi_at may come from their own atomic reference. A high
  // temperature reference leaves fractional occupancy in diffuse states, so
  // its rho_at carries charge far past any usable enrichment cutoff.
  std::vector<std::string> fieldNamesRhoVtot{"vtotal", "density"};

  // every rho_at / phi_at consumer goes through this one handle; without the
  // optional file it is the container built from basisDataFile
  std::shared_ptr<atoms::AtomSphericalDataContainer>
    atomSphericalDataContainerRhoVtot = atomSphericalDataContainer;
  if (!atomSymbolToBasisFileNameRhoVtot.empty())
    atomSphericalDataContainerRhoVtot =
      std::make_shared<atoms::AtomSphericalDataContainer>(
        atoms::AtomSphericalDataType::ENRICHMENT,
        atomSymbolToBasisFileNameRhoVtot,
        fieldNamesRhoVtot,
        metadataNames,
        enrichmentAdditionalParamsVtot);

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
    if (!atomSymbolToBasisFileNameRhoVtot.empty())
    {
      rootCout << "Reading rho_at/phi_at basis file: "
               << atomSymbolToBasisFileNameRhoVtot[i.first] << std::endl;
      for (auto j : fieldNamesRhoVtot)
      {
        rootCout << " for " << j << " : ";
        for (auto &enrichmentObjId :
             atomSphericalDataContainerRhoVtot->getSphericalData(i.first, j))
          rootCout << enrichmentObjId->getCutoff() << ","
                   << enrichmentObjId->getSmoothness() << "\t";
        rootCout << std::endl;
      }
      utils::throwException<utils::InvalidArgument>(
        std::abs(
          std::stod(
            atomSphericalDataContainerRhoVtot->getMetadata(i.first, "Z")) -
          std::stod(atomSphericalDataContainer->getMetadata(i.first, "Z"))) <
          1e-12,
        "The rho_at/phi_at basis file for '" + i.first + "' has a different Z "
        "than the orbital basis file; they must describe the same atom.");
    }
  }

  // Two envelopes are enough, and the generator provides exactly two. The
  // truncated one stays at the default and serves the orbital enrichments;
  // the full one covers the longest reaching field of any kind. Built here,
  // after the containers, because the cutoffs come from the field data.
  double imageCutOff      = basis::PeriodicImageAtomGeneratorDefaults::CUTOFF;
  double imageCutOffTrunc = basis::PeriodicImageAtomGeneratorDefaults::CUTOFF_TRUNC;
  if (anyDirectionPeriodic)
    {
      // an image is admitted on its centre distance, so a field of reach R
      // must be admitted out to R plus the cell centre to corner distance
      double cellCentreToCorner = 0.0;
      for (int sx = -1; sx <= 1; sx += 2)
        for (int sy = -1; sy <= 1; sy += 2)
          for (int sz = -1; sz <= 1; sz += 2)
            {
              double nrm = 0.0;
              for (dftefe::size_type c = 0; c < dim; c++)
                {
                  double v = 0.5 * (sx * domainVectors[0][c] +
                                    sy * domainVectors[1][c] +
                                    sz * domainVectors[2][c]);
                  nrm += v * v;
                }
              cellCentreToCorner = std::max(cellCentreToCorner, std::sqrt(nrm));
            }

      // an enrichment is exactly zero past cutoff + cutoff/smoothness
      auto reachOf = [](const auto &sd) {
        return sd->getCutoff() + sd->getCutoff() / sd->getSmoothness();
      };

      double needOrbital = 0.0, needRhoVtot = 0.0;
      for (auto &i : atomSymbolToBasisFileName)
        {
          for (auto &enrichmentObjId :
               atomSphericalDataContainer->getSphericalData(i.first, "orbital"))
            needOrbital = std::max(needOrbital, reachOf(enrichmentObjId));

          for (auto &j : fieldNamesRhoVtot)
            for (auto &enrichmentObjId :
                 atomSphericalDataContainerRhoVtot->getSphericalData(i.first,
                                                                     j))
              needRhoVtot = std::max(needRhoVtot, reachOf(enrichmentObjId));
        }

      // The default is a floor, not a preference: KohnShamDFT builds the PSP
      // container itself, so vlocal and the projectors reach distances this
      // driver cannot read, and the library sizes nothing for them.
      imageCutOff = std::max(imageCutOff,
                             std::max(needOrbital, needRhoVtot) +
                               cellCentreToCorner);

      rootCout << "Image cutoff: full " << imageCutOff << " (max field reach "
               << std::max(needOrbital, needRhoVtot) << " + corner "
               << cellCentreToCorner << ", floored at "
               << basis::PeriodicImageAtomGeneratorDefaults::CUTOFF
               << " for the PSP fields), truncated " << imageCutOffTrunc
               << "; reaches: orbital " << needOrbital << ", rho_at/phi_at "
               << needRhoVtot << "\n";
    }

  // One PeriodicImageAtomGenerator for the whole run, the only place upstream
  // of both the enrichment partition and KohnShamDFT. Null when nothing is
  // periodic, which every consumer treats as "master atoms only".
  std::shared_ptr<const basis::PeriodicImageAtomGenerator> imageAtomGenerator =
    nullptr;
  if (anyDirectionPeriodic)
    imageAtomGenerator =
      std::make_shared<const basis::PeriodicImageAtomGenerator>(
        atomCoordinatesVec,
        atomChargesVec,
        domainVectors,
        isPeriodicFlags,
        imageCutOff,
        imageCutOffTrunc);

  // AtomSuperpositionFunction is built here, not in the library, so its atom
  // list is this caller's responsibility: rho_at and phi_at take the full
  // list, which the electrostatics operator also reads via getExtendedAtoms.
  std::vector<utils::Point> extendedAtomCoordinatesVec = atomCoordinatesVec;
  std::vector<std::string>  extendedAtomSymbolVec      = atomSymbolVec;
  std::vector<double>       extendedAtomChargesVec     = atomChargesVec;
  std::vector<double>       extendedAtomMagZFactors    = atomMagZFactors;
  if (imageAtomGenerator != nullptr)
    {
      imageAtomGenerator->getExtendedAtoms(atomCoordinatesVec,
                                           extendedAtomCoordinatesVec,
                                           extendedAtomChargesVec);

      const std::vector<dftefe::size_type> &imageIds =
        imageAtomGenerator->getImageIds();
      extendedAtomSymbolVec.resize(atomSymbolVec.size() + imageIds.size());
      for (dftefe::size_type j = 0; j < imageIds.size(); j++)
        extendedAtomSymbolVec[atomSymbolVec.size() + j] =
          atomSymbolVec[imageIds[j]];

      // the superposition reads a per-atom weight by the same atom id it
      // reads the coordinates by, so the magnetic moments have to cover the
      // image atoms as well
      if (!atomMagZFactors.empty())
        {
          extendedAtomMagZFactors.resize(atomMagZFactors.size() +
                                         imageIds.size());
          for (dftefe::size_type j = 0; j < imageIds.size(); j++)
            extendedAtomMagZFactors[atomMagZFactors.size() + j] =
              atomMagZFactors[imageIds[j]];
        }

      rootCout << "Extended atoms: full " << extendedAtomCoordinatesVec.size()
               << " (rho_at, phi_at)\n";
    }
  p.registerEnd("Reading Other Input data");

  // Generate mesh
   std::shared_ptr<basis::CellMappingBase> cellMapping = std::make_shared<basis::LinearCellMappingDealii<dim>>();

  p.registerStart("Create Mesh");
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
    p.registerEnd("Create Mesh");

  utils::printCurrentMemoryUsage<memorySpace>(comm, "Create Mesh");

    p.registerStart("Quadrature Rule Creation");
    //quadrature::QuadratureRuleAttributes quadAttrAdaptive(quadrature::QuadratureFamily::ADAPTIVE,false);

    quadrature::QuadratureRuleAttributes quadAttrGllElec(quadrature::QuadratureFamily::GLL,true,feOrderElec + 1);
  
    std::shared_ptr<quadrature::QuadratureRule> gaussSubdivQuadRuleElec =
      std::make_shared<quadrature::QuadratureRuleGaussIterated>(dim, num1DGaussSubdividedSizeElec, gaussSubdividedCopiesElec);

    quadrature::QuadratureRuleAttributes quadAttrGaussSubdivided(quadrature::QuadratureFamily::GAUSS_SUBDIVIDED,true);

    std::shared_ptr<quadrature::QuadratureRuleContainer> quadRuleContainerGaussSubdividedElec =
      std::make_shared<quadrature::QuadratureRuleContainer>
      (quadAttrGaussSubdivided, 
      gaussSubdivQuadRuleElec, 
      triangulationBase, 
      *cellMapping); 

    dftefe::size_type nQuad = quadRuleContainerGaussSubdividedElec->nQuadraturePoints();
    dftefe::size_type nQuadMax = nQuad;
    auto mpierr = utils::mpi::MPIAllreduce<Host>(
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
    rootCout << "Maximum Number of quadrature points in a processor: "<< nQuadMax<<"\n";
    rootCout << "Number of quadrature points in gauss subdivided quadrature: "<< nQuad<<"\n";

  //Set up quadAttr for Rhs and OverlapMatrix
  
  quadrature::QuadratureRuleAttributes quadAttrGllEigen(quadrature::QuadratureFamily::GLL,true,feOrderEigen + 1);

  // Set up base quadrature rule for adaptive quadrature 

  std::shared_ptr<quadrature::QuadratureRule> baseQuadRuleEigen = std::make_shared<quadrature::QuadratureRuleGauss>(dim, feOrderEigen + 1);
    // feOrderEigen > feOrderElec ? std::make_shared<quadrature::QuadratureRuleGauss>(dim, feOrderEigen + 1) : 
    //   std::make_shared<quadrature::QuadratureRuleGauss>(dim, feOrderElec + 1);

  std::shared_ptr<quadrature::QuadratureRule> gaussSubdivQuadRuleEigen =
    std::make_shared<quadrature::QuadratureRuleGaussIterated>(dim, num1DGaussSubdividedSizeEigen, gaussSubdividedCopiesEigen);

  std::shared_ptr<quadrature::QuadratureRuleContainer> quadRuleContainerAdaptiveOrbital =  /*quadRuleContainerGaussSubdividedElec;*/
    std::make_shared<quadrature::QuadratureRuleContainer>
    (quadAttrGaussSubdivided, 
    gaussSubdivQuadRuleEigen, 
    triangulationBase, 
    *cellMapping); 

  std::shared_ptr<quadrature::QuadratureRule> gaussSubdivQuadRuleNonLocOperator =
    std::make_shared<quadrature::QuadratureRuleGaussIterated>(dim, num1DGaussSubdividedSizeNonLocOperator, 
      gaussSubdividedCopiesNonLocOperator);

  std::shared_ptr<quadrature::QuadratureRuleContainer>  quadRuleContainerAdaptiveAtomCenterNonLocalOperator = 
    std::make_shared<quadrature::QuadratureRuleContainer>
    (quadAttrGaussSubdivided, 
    gaussSubdivQuadRuleNonLocOperator, 
    triangulationBase, 
    *cellMapping); 

  std::shared_ptr<quadrature::QuadratureRule> gaussSubdivQuadRuleGrad =
    std::make_shared<quadrature::QuadratureRuleGaussIterated>(dim, num1DGaussSubdividedSizeGrad, gaussSubdividedCopiesGrad);

  std::shared_ptr<quadrature::QuadratureRuleContainer> quadRuleContainerAdaptiveGrad =  
    std::make_shared<quadrature::QuadratureRuleContainer>
    (quadAttrGaussSubdivided, 
    gaussSubdivQuadRuleGrad, 
    triangulationBase, 
    *cellMapping); 

  nQuad = quadRuleContainerAdaptiveOrbital->nQuadraturePoints();
  mpierr = utils::mpi::MPIAllreduce<Host>(
    utils::mpi::MPIInPlace,
    &nQuad,
    1,
      utils::mpi::Types<size_type>::getMPIDatatype(),
    utils::mpi::MPISum,
    comm);

  rootCout << "Number of quadrature points in wave function adaptive quadrature: "<<nQuad<<"\n";

  p.registerEnd("Quadrature Rule Creation");
    utils::printCurrentMemoryUsage<memorySpace>(comm, "Quadrature Rule Creation");
  p.registerStart("Classical DoFHandler and datastorage creation");

  // Make orthogonalized EFE basis for all the fields

  // 1. Make CFEBDSOnTheFlyComputeDealii object for Rhs (ADAPTIVE with GAUSS and fns are N_i^2 - make quadrulecontainer), overlapmatrix (GLL).
  // 2. Make EnrichmentClassicalInterface object for Orthogonalized enrichment.
  // 3. Input to the EFEBasisDofHandler(eci, feOrder).
  // 4. Make EFEBasisDataStorage with input as quadratureContainer.

    // Set the CFE basis manager and handler for bassiInterfaceCoeffcient distributed vector
  std::shared_ptr<basis::FEBasisDofHandler<ValueTypeElectrostaticsCoeff, Host,dim>> cfeBasisDofHandlerElec =  
   std::make_shared<basis::CFEBasisDofHandlerDealii<ValueTypeElectrostaticsCoeff, Host,dim>>(triangulationBase, feOrderElec, comm);

  std::shared_ptr<basis::FEBasisDofHandler<ValueTypeWaveFunctionCoeff, memorySpace,dim>> cfeBasisDofHandlerEigen =  
   std::make_shared<basis::CFEBasisDofHandlerDealii<ValueTypeWaveFunctionCoeff, memorySpace,dim>>(triangulationBase, feOrderEigen, comm);

  rootCout << "Total Number of classical dofs electrostatics: " << cfeBasisDofHandlerElec->nGlobalNodes() << "\n";
  rootCout << "Total Number of classical dofs eigensolve: " << cfeBasisDofHandlerEigen->nGlobalNodes() << "\n";

  rootCout << "The Number of classical dofs electrostatics excluding Vacuum: " << 
    getNumClassicalDofsInSystemExcludingVacuum<ValueTypeElectrostaticsCoeff, Host, dim>(atomCoordinatesVec,
      *cfeBasisDofHandlerElec,
      comm) << "\n";

  rootCout << "The Number of classical dofs eigenSolve excluding Vacuum: " << 
    getNumClassicalDofsInSystemExcludingVacuum<ValueTypeWaveFunctionCoeff, memorySpace, dim>(atomCoordinatesVec,
      *cfeBasisDofHandlerEigen,
      comm) << "\n";

  basis::BasisStorageAttributesBoolMap basisAttrMap;
  basisAttrMap[basis::BasisStorageAttributes::StoreValues] = true;
  basisAttrMap[basis::BasisStorageAttributes::StoreGradient] = false;
  basisAttrMap[basis::BasisStorageAttributes::StoreHessian] = false;
  basisAttrMap[basis::BasisStorageAttributes::StoreOverlap] = false;
  basisAttrMap[basis::BasisStorageAttributes::StoreGradNiGradNj] = false;
  basisAttrMap[basis::BasisStorageAttributes::StoreJxW] = true;

    // Set up the CFE Basis Data Storage for Overlap Matrix
    std::shared_ptr<basis::FEBasisDataStorage<ValueTypeElectrostaticsBasis, Host>> cfeBasisDataStorageGLLElec =
      std::make_shared<basis::CFEBDSOnTheFlyComputeDealii<ValueTypeElectrostaticsCoeff, ValueTypeElectrostaticsBasis,Host, dim>>
      (cfeBasisDofHandlerElec, quadAttrGllElec, basisAttrMap, ksdft::KSDFTDefaults<Host>::CELL_BATCH_SIZE_GRAD_EVAL, *linAlgOpContextHost);

    std::shared_ptr<basis::FEBasisDataStorage<ValueTypeWaveFunctionBasis, memorySpace>> cfeBasisDataStorageGLLEigen =
      std::make_shared<basis::CFEBDSOnTheFlyComputeDealii<ValueTypeWaveFunctionCoeff, ValueTypeWaveFunctionBasis,memorySpace, dim>>
      (cfeBasisDofHandlerEigen, quadAttrGllEigen, basisAttrMap, ksdft::KSDFTDefaults<memorySpace>::CELL_BATCH_SIZE_GRAD_EVAL, *linAlgOpContext);

  // evaluate basis data
  cfeBasisDataStorageGLLElec->evaluateBasisData(quadAttrGllElec, basisAttrMap);
  cfeBasisDataStorageGLLEigen->evaluateBasisData(quadAttrGllEigen, basisAttrMap);

    // Set up the CFE Basis Data Storage for Rhs
    std::shared_ptr<basis::FEBasisDataStorage<ValueTypeElectrostaticsBasis, Host>> cfeBasisDataStorageGaussSubdividedElec =
      std::make_shared<basis::CFEBDSOnTheFlyComputeDealii<ValueTypeElectrostaticsCoeff, ValueTypeElectrostaticsBasis,Host, dim>>
      (cfeBasisDofHandlerElec, quadAttrGaussSubdivided, basisAttrMap, ksdft::KSDFTDefaults<Host>::CELL_BATCH_SIZE_GRAD_EVAL, *linAlgOpContextHost);
  // evaluate basis data
  cfeBasisDataStorageGaussSubdividedElec->evaluateBasisData(quadAttrGaussSubdivided, quadRuleContainerGaussSubdividedElec, basisAttrMap);

    // Set the CFE basis manager and handler for bassiInterfaceCoeffcient distributed vector

  // the classical halves of the per k-point EFE storages below are taken from
  // these, so each carries what its EFE storage stores, on the same quadrature
  basisAttrMap[basis::BasisStorageAttributes::StoreValues] = true;
  basisAttrMap[basis::BasisStorageAttributes::StoreGradient] = true;
  basisAttrMap[basis::BasisStorageAttributes::StoreHessian] = false;
  basisAttrMap[basis::BasisStorageAttributes::StoreOverlap] = false;
  basisAttrMap[basis::BasisStorageAttributes::StoreGradNiGradNj] = false;
  basisAttrMap[basis::BasisStorageAttributes::StoreJxW] = true;

    // Set up the CFE Basis Data Storage for Rhs
    std::shared_ptr<basis::FEBasisDataStorage<ValueTypeWaveFunctionBasis, memorySpace>> cfeBasisDataStorageAdaptiveOrbital =
      std::make_shared<basis::CFEBDSOnTheFlyComputeDealii<ValueTypeWaveFunctionCoeff, ValueTypeWaveFunctionBasis,memorySpace, dim>>
      (cfeBasisDofHandlerEigen, quadAttrGaussSubdivided, basisAttrMap, ksdft::KSDFTDefaults<memorySpace>::CELL_BATCH_SIZE_GRAD_EVAL, *linAlgOpContext);
  // evaluate basis data
  cfeBasisDataStorageAdaptiveOrbital->evaluateBasisData(quadAttrGaussSubdivided, quadRuleContainerAdaptiveOrbital, basisAttrMap);

  basisAttrMap[basis::BasisStorageAttributes::StoreValues] = true;
  basisAttrMap[basis::BasisStorageAttributes::StoreGradient] = false;

    std::shared_ptr<basis::FEBasisDataStorage<ValueTypeWaveFunctionBasis, memorySpace>> cfeBasisDataStorageAdaptiveAtomCenterNonLocalOperator =
      std::make_shared<basis::CFEBDSOnTheFlyComputeDealii<ValueTypeWaveFunctionCoeff, ValueTypeWaveFunctionBasis,memorySpace, dim>>
      (cfeBasisDofHandlerEigen, quadAttrGaussSubdivided, basisAttrMap, ksdft::KSDFTDefaults<memorySpace>::CELL_BATCH_SIZE_GRAD_EVAL, *linAlgOpContext);
  cfeBasisDataStorageAdaptiveAtomCenterNonLocalOperator->evaluateBasisData(quadAttrGaussSubdivided, quadRuleContainerAdaptiveAtomCenterNonLocalOperator, basisAttrMap);

  // values too: away from Gamma the kinetic term also needs M and the k.A
  // cross term, both built from values on this quadrature
  basisAttrMap[basis::BasisStorageAttributes::StoreValues] = true;
  basisAttrMap[basis::BasisStorageAttributes::StoreGradient] = true;

    std::shared_ptr<basis::FEBasisDataStorage<ValueTypeWaveFunctionBasis, memorySpace>> cfeBasisDataStorageAdaptiveGrad =
      std::make_shared<basis::CFEBDSOnTheFlyComputeDealii<ValueTypeWaveFunctionCoeff, ValueTypeWaveFunctionBasis,memorySpace, dim>>
      (cfeBasisDofHandlerEigen, quadAttrGaussSubdivided, basisAttrMap, ksdft::KSDFTDefaults<memorySpace>::CELL_BATCH_SIZE_GRAD_EVAL, *linAlgOpContext);
  cfeBasisDataStorageAdaptiveGrad->evaluateBasisData(quadAttrGaussSubdivided, quadRuleContainerAdaptiveGrad, basisAttrMap);

  p.registerEnd("Classical DoFHandler and datastorage creation");
  p.registerStart("Orbital partitioning and orthogonalization");

  std::shared_ptr<basis::EnrichmentClassicalInterfaceSpherical
                          <ValueTypeElectrostaticsCoeff,
                                                               ValueTypeElectrostaticsBasis,
                                                               Host,
                                                               dim>>
        enrichClassIntfceTotalPot = nullptr;

    // Create the enrichmentClassicalInterface object for wavefn, one per
    // k-point with that k's Bloch phase, all on one common dof layout
  std::map<basis::kpoint::KPointId,
           std::shared_ptr<const basis::EnrichmentClassicalInterfaceSpherical
                          <ValueTypeWaveFunctionCoeff,
                            ValueTypeWaveFunctionBasis,
                            memorySpace,
                            dim>>>
    enrichClassIntfceOrbital = basis::EnrichmentClassicalInterfaceSpherical
                          <ValueTypeWaveFunctionCoeff,
                          ValueTypeWaveFunctionBasis,
                          memorySpace,
                          dim>::createECIObjectsForKPoints
                          (cfeBasisDataStorageGLLEigen,
                          cfeBasisDataStorageAdaptiveOrbital,
                          atomSphericalDataContainer,
                          atomPartitionTolerance,
                          atomSymbolVec,
                          atomCoordinatesVec,
                          "orbital",
                          linAlgOpContext,
                          comm,
                          basis::ECIDefaults::ENRICHMENT_BATCH_SIZE,
                          basis::BasisDataStorageDefaults<memorySpace>::CELL_BATCH_SIZE,
                          imageAtomGenerator,
                          kPoints);
  p.registerEnd("Orbital partitioning and orthogonalization");
  // std::vector<double> quadValuesInAllCellsEnrichment, quadGradientsInAllCellsEnrichment;
  // enrichClassIntfceOrbital->getEnrichmentDataInAllCellsAtQuadPts(
  //   true,
  //   true,
  //   *quadRuleContainerAdaptiveOrbital,
  //   quadValuesInAllCellsEnrichment,
  //   quadGradientsInAllCellsEnrichment,
  //   *linAlgOpContext);

  // {
  //   const size_type numCells =
  //     quadRuleContainerAdaptiveOrbital->nCells();

  //   // Reconstruct numEnrichPerCell from the public partition API.
  //   auto        partition    = enrichClassIntfceOrbital->getEnrichmentIdsPartition();
  //   const auto &cellsInEId   = partition->cellsInLocalEIdVec();
  //   const auto &overlapCells = partition->overlappingCellsWithLocalEnrichmentIds();
  //   size_type   numLocalEIds = partition->nLocalEnrichmentIds();

  //   std::vector<size_type> numEnrichPerCell(numCells, 0);
  //   {
  //     const size_type *ptr = overlapCells.data();
  //     for (size_type iEId = 0; iEId < numLocalEIds; iEId++)
  //       {
  //         for (size_type iCell = 0; iCell < cellsInEId[iEId]; iCell++)
  //           numEnrichPerCell[ptr[iCell]]++;
  //         ptr += cellsInEId[iEId];
  //       }
  //   }

  //   // Build exclusive prefix-sum cell offsets (matches the function's layout).
  //   std::vector<size_type> cellOffset(numCells, 0);
  //   for (size_type iCell = 1; iCell < numCells; iCell++)
  //     {
  //       size_type nq = quadRuleContainerAdaptiveOrbital->nCellQuadraturePoints(iCell - 1);
  //       cellOffset[iCell] = cellOffset[iCell - 1] + numEnrichPerCell[iCell - 1] * nq;
  //     }

  //   // Compare cell by cell.
  //   size_type mismatchCount = 0;
  //   for (size_type iCell = 0; iCell < numCells; iCell++)
  //     {
  //       if (numEnrichPerCell[iCell] == 0)
  //         continue;

  //       size_type numQuad =
  //         quadRuleContainerAdaptiveOrbital->nCellQuadraturePoints(iCell);
  //       std::vector<dftefe::utils::Point> quadPts =
  //         quadRuleContainerAdaptiveOrbital->getCellRealPoints(iCell);

  //       // Reference: layout [enrich0_pt0, enrich0_pt1, ..., enrich1_pt0, ...]
  //       std::vector<double> refValues =
  //         enrichClassIntfceOrbital->getEnrichmentValue(iCell, quadPts);

  //       size_type offset = cellOffset[iCell];
  //       for (size_type iEnrich = 0; iEnrich < numEnrichPerCell[iCell]; iEnrich++)
  //         for (size_type iPt = 0; iPt < numQuad; iPt++)
  //           {
  //             double ref      = refValues[iEnrich * numQuad + iPt];
  //             double computed = quadValuesInAllCellsEnrichment[offset + iEnrich * numQuad + iPt];
  //             if (std::abs(ref - computed) > 1e-10)
  //               {
  //                 rootCout << "MISMATCH: cell=" << iCell
  //                          << " enrich=" << iEnrich
  //                          << " quadPt=" << iPt
  //                          << " ref=" << ref
  //                          << " computed=" << computed
  //                          << " diff=" << std::abs(ref - computed) << "\n";
  //                 mismatchCount++;
  //               }
  //           }
  //     }
  //   if (mismatchCount == 0)
  //     rootCout << "getEnrichmentValuesInAllCellsAtQuadPts: all values match getEnrichmentValue.\n";
  //   else
  //     rootCout << "getEnrichmentValuesInAllCellsAtQuadPts: " << mismatchCount << " mismatches found.\n";

  //   // Build gradient cell offsets: same prefix-sum as values but scaled by dim.
  //   std::vector<size_type> gradCellOffset(numCells, 0);
  //   for (size_type iCell = 1; iCell < numCells; iCell++)
  //     gradCellOffset[iCell] = gradCellOffset[iCell - 1] +
  //                             numEnrichPerCell[iCell - 1] *
  //                               quadRuleContainerAdaptiveOrbital->nCellQuadraturePoints(iCell - 1) * dim;

  //   size_type gradMismatchCount = 0;
  //   for (size_type iCell = 0; iCell < numCells; iCell++)
  //     {
  //       if (numEnrichPerCell[iCell] == 0)
  //         continue;

  //       size_type numQuad =
  //         quadRuleContainerAdaptiveOrbital->nCellQuadraturePoints(iCell);
  //       std::vector<dftefe::utils::Point> quadPts =
  //         quadRuleContainerAdaptiveOrbital->getCellRealPoints(iCell);

  //       // Reference layout: [iEnrich * numQuad * dim + iPt * dim + iDim]
  //       std::vector<double> refGrads =
  //         enrichClassIntfceOrbital->getEnrichmentDerivative(iCell, quadPts);

  //       size_type gOffset = gradCellOffset[iCell];
  //       for (size_type iEnrich = 0; iEnrich < numEnrichPerCell[iCell]; iEnrich++)
  //         for (size_type iPt = 0; iPt < numQuad; iPt++)
  //           for (size_type iDim = 0; iDim < dim; iDim++)
  //             {
  //               double ref      = refGrads[iEnrich * numQuad * dim + iPt * dim + iDim];
  //               double computed = quadGradientsInAllCellsEnrichment[gOffset + iEnrich * numQuad * dim + iPt * dim + iDim];
  //               if (std::abs(ref - computed) > 1e-10)
  //                 {
  //                   rootCout << "GRAD MISMATCH: cell=" << iCell
  //                            << " enrich=" << iEnrich
  //                            << " quadPt=" << iPt
  //                            << " dim=" << iDim
  //                            << " ref=" << ref
  //                            << " computed=" << computed
  //                            << " diff=" << std::abs(ref - computed) << "\n";
  //                   gradMismatchCount++;
  //                 }
  //             }
  //     }
  //   if (gradMismatchCount == 0)
  //     rootCout << "getEnrichmentGradientsInAllCellsAtQuadPts: all gradients match getEnrichmentDerivative.\n";
  //   else
  //     rootCout << "getEnrichmentGradientsInAllCellsAtQuadPts: " << gradMismatchCount << " mismatches found.\n";
  // }

  // initialize the basis Manager
  p.registerStart("Electrostatics DofHandler creation");
  std::shared_ptr<basis::FEBasisDofHandler<ValueTypeElectrostaticsCoeff, Host,dim>> basisDofHandlerTotalPot = nullptr;
  if (!isDeltaRhoPoissonSolve)
  {
    enrichClassIntfceTotalPot = std::make_shared<basis::EnrichmentClassicalInterfaceSpherical
                        <ValueTypeElectrostaticsCoeff,
                                                                                              ValueTypeElectrostaticsBasis,
                                                                                              Host,
                                                                                              dim>>
                        (cfeBasisDataStorageGLLElec,
                        cfeBasisDataStorageGaussSubdividedElec,
                        atomSphericalDataContainer,
                        atomPartitionTolerance,
                        atomSymbolVec,
                        atomCoordinatesVec,
                        "vtotal",
                        linAlgOpContextHost,
                        comm,
                        basis::ECIDefaults::ENRICHMENT_BATCH_SIZE,
                        basis::BasisDataStorageDefaults<Host>::CELL_BATCH_SIZE,
                        imageAtomGenerator);
     basisDofHandlerTotalPot =  
      std::make_shared<basis::EFEBasisDofHandlerDealii<ValueTypeElectrostaticsCoeff, ValueTypeElectrostaticsBasis,Host,dim>>(
        enrichClassIntfceTotalPot, comm);
  }
  else
    basisDofHandlerTotalPot = cfeBasisDofHandlerElec;
  p.registerEnd("Electrostatics DofHandler creation");
  p.registerStart("Orbital DofHandler creation");
  std::map<basis::kpoint::KPointId,
           std::shared_ptr<basis::FEBasisDofHandler<ValueTypeWaveFunctionCoeff, memorySpace,dim>>>
    basisDofHandlerWaveFn;
  for (const auto &kPoint : kPoints)
    basisDofHandlerWaveFn[kPoint.first] =
      std::make_shared<basis::EFEBasisDofHandlerDealii<ValueTypeWaveFunctionCoeff, ValueTypeWaveFunctionBasis,memorySpace,dim>>(
        enrichClassIntfceOrbital.at(kPoint.first), comm);
  p.registerEnd("Orbital DofHandler creation");
  /*
  utils::ConditionalOStream allCout(std::cout);
  for(int iProc = 0 ; iProc < numProcs ; iProc++)
  {
    if(rank == iProc)
    {
      allCout << rank << "\tNumber of Cells: " << 
        basisDofHandlerTotalPot->nLocallyOwnedCells() 
          << "\tElec Dofs: " << basisDofHandlerTotalPot->nLocalNodes() 
            << "\tEigen Dofs: " << basisDofHandlerWaveFn->nLocalNodes()
              << std::flush << std::endl;
    }
    utils::mpi::MPIBarrier(comm);
  }
  utils::mpi::MPIBarrier(comm);
  */

  utils::printCurrentMemoryUsage<memorySpace>(comm, "Ortho EFE basis manager creation");

  rootCout << "Total Number of dofs electrostatics: " << basisDofHandlerTotalPot->nGlobalNodes() << "\n";
  rootCout << "Total Number of dofs eigensolve: " << basisDofHandlerWaveFn.begin()->second->nGlobalNodes() << "\n";

  // Set up the quadrature rule

  p.registerStart("Electrostatics basis grad datastorage eval");

  basisAttrMap[basis::BasisStorageAttributes::StoreValues] = true;
  basisAttrMap[basis::BasisStorageAttributes::StoreGradient] = true;
  basisAttrMap[basis::BasisStorageAttributes::StoreHessian] = false;
  basisAttrMap[basis::BasisStorageAttributes::StoreOverlap] = false;
  basisAttrMap[basis::BasisStorageAttributes::StoreGradNiGradNj] = false;
  basisAttrMap[basis::BasisStorageAttributes::StoreJxW] = true;

   quadrature::QuadratureRuleAttributes quadAttrGaussElectro(quadrature::QuadratureFamily::GAUSS,true,feOrderElec + 1);

  // Set up Adaptive quadrature for EFE Basis Data Storage
  std::shared_ptr<basis::FEBasisDataStorage<ValueTypeElectrostaticsBasis, Host>> feBDTotalChargeStiffnessMatrix = nullptr;
  if (!isDeltaRhoPoissonSolve)
    feBDTotalChargeStiffnessMatrix =
    std::make_shared<basis::EFEBDSOnTheFlyComputeDealii<ValueTypeElectrostaticsCoeff, ValueTypeElectrostaticsBasis, Host,dim>>
    (basisDofHandlerTotalPot, quadAttrGaussSubdivided, basisAttrMap, ksdft::KSDFTDefaults<Host>::CELL_BATCH_SIZE_GRAD_EVAL, *linAlgOpContextHost);
  else
    feBDTotalChargeStiffnessMatrix =
    std::make_shared<basis::CFEBDSOnTheFlyComputeDealii<ValueTypeElectrostaticsCoeff, ValueTypeElectrostaticsBasis, Host,dim>>
    (basisDofHandlerTotalPot, quadAttrGaussElectro, basisAttrMap, ksdft::KSDFTDefaults<Host>::CELL_BATCH_SIZE_GRAD_EVAL, *linAlgOpContextHost);

  if (!isDeltaRhoPoissonSolve)
    feBDTotalChargeStiffnessMatrix->evaluateBasisData(quadAttrGaussSubdivided, quadRuleContainerAdaptiveGrad, basisAttrMap);
  else 
    feBDTotalChargeStiffnessMatrix->evaluateBasisData(quadAttrGaussElectro, basisAttrMap);

  p.registerEnd("Electrostatics basis grad datastorage eval");
  utils::printCurrentMemoryUsage<memorySpace>(comm, "Electrostatics basis grad datastorage eval");
  p.registerStart("Electrostatics basis bsmear datastorage eval");

  basisAttrMap[basis::BasisStorageAttributes::StoreValues] = true;
  basisAttrMap[basis::BasisStorageAttributes::StoreGradient] = false;
  basisAttrMap[basis::BasisStorageAttributes::StoreHessian] = false;
  basisAttrMap[basis::BasisStorageAttributes::StoreOverlap] = false;
  basisAttrMap[basis::BasisStorageAttributes::StoreGradNiGradNj] = false;
  basisAttrMap[basis::BasisStorageAttributes::StoreJxW] = true;

  std::shared_ptr<basis::FEBasisDataStorage<ValueTypeElectrostaticsBasis, Host>> feBDNucChargeRhs = nullptr;
  if (!isDeltaRhoPoissonSolve)
    feBDNucChargeRhs =   
      std::make_shared<basis::EFEBDSOnTheFlyComputeDealii<ValueTypeElectrostaticsCoeff, ValueTypeElectrostaticsBasis, Host,dim>>
      (basisDofHandlerTotalPot, quadAttrGaussSubdivided, basisAttrMap, ksdft::KSDFTDefaults<Host>::CELL_BATCH_SIZE_GRAD_EVAL, *linAlgOpContextHost);
  else
    feBDNucChargeRhs =   
      std::make_shared<basis::CFEBDSOnTheFlyComputeDealii<ValueTypeElectrostaticsCoeff, ValueTypeElectrostaticsBasis, Host,dim>>
      (basisDofHandlerTotalPot, quadAttrGaussSubdivided, basisAttrMap, ksdft::KSDFTDefaults<Host>::CELL_BATCH_SIZE_GRAD_EVAL, *linAlgOpContextHost);
  
  feBDNucChargeRhs->evaluateBasisData(quadAttrGaussSubdivided, quadRuleContainerGaussSubdividedElec, basisAttrMap);

  p.registerEnd("Electrostatics basis bsmear datastorage eval");
  utils::printCurrentMemoryUsage<memorySpace>(comm, "Electrostatics basis bsmear datastorage eval");
  p.registerStart("Electrostatics basis rho datastorage eval");

  std::shared_ptr<basis::FEBasisDataStorage<ValueTypeElectrostaticsBasis, Host>> feBDElecChargeRhs = nullptr;
  if (!isDeltaRhoPoissonSolve)
    feBDElecChargeRhs =   
      std::make_shared<basis::EFEBDSOnTheFlyComputeDealii<ValueTypeElectrostaticsCoeff, ValueTypeElectrostaticsBasis, Host,dim>>
      (basisDofHandlerTotalPot, quadAttrGaussSubdivided, basisAttrMap, ksdft::KSDFTDefaults<Host>::CELL_BATCH_SIZE_GRAD_EVAL, *linAlgOpContextHost);
  else
    feBDElecChargeRhs =   
      std::make_shared<basis::CFEBDSOnTheFlyComputeDealii<ValueTypeElectrostaticsCoeff, ValueTypeElectrostaticsBasis, Host,dim>>
      (basisDofHandlerTotalPot, quadAttrGaussSubdivided, basisAttrMap, ksdft::KSDFTDefaults<Host>::CELL_BATCH_SIZE_GRAD_EVAL, *linAlgOpContextHost);

  feBDElecChargeRhs->evaluateBasisData(quadAttrGaussSubdivided, quadRuleContainerAdaptiveOrbital, basisAttrMap);

  p.registerEnd("Electrostatics basis rho datastorage eval");
  utils::printCurrentMemoryUsage<memorySpace>(comm, "Electrostatics basis rho datastorage eval");
  p.registerStart("Orbital basis datastorage eval");

  // one set of cell-block work buffers for every per k-point EFE storage
  // and the FEBasisOperations built on them, which never run at once
  std::shared_ptr<basis::BasisScratch<ValueTypeWaveFunctionBasis, memorySpace>>
    basisScratchWaveFn = std::make_shared<
      basis::BasisScratch<ValueTypeWaveFunctionBasis, memorySpace>>();

  basisAttrMap[basis::BasisStorageAttributes::StoreValues] = true;
  basisAttrMap[basis::BasisStorageAttributes::StoreGradient] = true;
  basisAttrMap[basis::BasisStorageAttributes::StoreHessian] = false;
  basisAttrMap[basis::BasisStorageAttributes::StoreOverlap] = false;
  basisAttrMap[basis::BasisStorageAttributes::StoreGradNiGradNj] = false;
  basisAttrMap[basis::BasisStorageAttributes::StoreJxW] = true;

  std::map<basis::kpoint::KPointId,
           std::shared_ptr<const basis::FEBasisDataStorage<ValueTypeWaveFunctionBasis, memorySpace>>>
    efeBasisDataAdaptiveOrbital;
  for (const auto &kPoint : kPoints)
    {
      std::shared_ptr<basis::FEBasisDataStorage<ValueTypeWaveFunctionBasis, memorySpace>> efeBasisData =
        std::make_shared<basis::EFEBDSOnTheFlyComputeDealii<ValueTypeWaveFunctionCoeff, ValueTypeWaveFunctionBasis, memorySpace,dim>>
          (basisDofHandlerWaveFn.at(kPoint.first), quadAttrGaussSubdivided, basisAttrMap, ksdft::KSDFTDefaults<memorySpace>::CELL_BATCH_SIZE_GRAD_EVAL, *linAlgOpContext,
           cfeBasisDataStorageAdaptiveOrbital, true, false, basisScratchWaveFn);
      efeBasisData->evaluateBasisData(quadAttrGaussSubdivided, quadRuleContainerAdaptiveOrbital, basisAttrMap);
      efeBasisDataAdaptiveOrbital[kPoint.first] = efeBasisData;
    }

  basisAttrMap[basis::BasisStorageAttributes::StoreValues] = true;
  basisAttrMap[basis::BasisStorageAttributes::StoreGradient] = false;
  basisAttrMap[basis::BasisStorageAttributes::StoreHessian] = false;
  basisAttrMap[basis::BasisStorageAttributes::StoreOverlap] = false;
  basisAttrMap[basis::BasisStorageAttributes::StoreGradNiGradNj] = false;
  basisAttrMap[basis::BasisStorageAttributes::StoreJxW] = true;

  std::map<basis::kpoint::KPointId,
           std::shared_ptr<const basis::FEBasisDataStorage<ValueTypeWaveFunctionBasis, memorySpace>>>
    feBDAtomCenterNonLocalOperator;
  for (const auto &kPoint : kPoints)
    {
      std::shared_ptr<basis::FEBasisDataStorage<ValueTypeWaveFunctionBasis, memorySpace>> efeBasisData =
        std::make_shared<basis::EFEBDSOnTheFlyComputeDealii<ValueTypeWaveFunctionCoeff, ValueTypeWaveFunctionBasis, memorySpace,dim>>
          (basisDofHandlerWaveFn.at(kPoint.first), quadAttrGaussSubdivided, basisAttrMap, ksdft::KSDFTDefaults<memorySpace>::CELL_BATCH_SIZE_GRAD_EVAL, *linAlgOpContext,
           cfeBasisDataStorageAdaptiveAtomCenterNonLocalOperator, true, false, basisScratchWaveFn);
      efeBasisData->evaluateBasisData(quadAttrGaussSubdivided, quadRuleContainerAdaptiveAtomCenterNonLocalOperator, basisAttrMap);
      feBDAtomCenterNonLocalOperator[kPoint.first] = efeBasisData;
    }

  p.registerEnd("Orbital basis datastorage eval");

  utils::printCurrentMemoryUsage<memorySpace>(comm, "Orbital basis datastorage eval");
  
  p.registerStart("Orbital Grad basis datastorage eval");

  // values too: away from Gamma the kinetic term also needs M and the k.A
  // cross term, both built from values on this quadrature
  basisAttrMap[basis::BasisStorageAttributes::StoreValues] = true;
  basisAttrMap[basis::BasisStorageAttributes::StoreGradient] = true;
  basisAttrMap[basis::BasisStorageAttributes::StoreHessian] = false;
  basisAttrMap[basis::BasisStorageAttributes::StoreOverlap] = false;
  basisAttrMap[basis::BasisStorageAttributes::StoreGradNiGradNj] = false;
  basisAttrMap[basis::BasisStorageAttributes::StoreJxW] = true;

  std::map<basis::kpoint::KPointId,
           std::shared_ptr<const basis::FEBasisDataStorage<ValueTypeWaveFunctionBasis, memorySpace>>>
    efeBasisDataAdaptiveGrad;
  for (const auto &kPoint : kPoints)
    {
      std::shared_ptr<basis::FEBasisDataStorage<ValueTypeWaveFunctionBasis, memorySpace>> efeBasisData =
        std::make_shared<basis::EFEBDSOnTheFlyComputeDealii<ValueTypeWaveFunctionCoeff, ValueTypeWaveFunctionBasis, memorySpace,dim>>
          (basisDofHandlerWaveFn.at(kPoint.first), quadAttrGaussSubdivided, basisAttrMap, ksdft::KSDFTDefaults<memorySpace>::CELL_BATCH_SIZE_GRAD_EVAL, *linAlgOpContext,
           cfeBasisDataStorageAdaptiveGrad, true, false, basisScratchWaveFn);
      efeBasisData->evaluateBasisData(quadAttrGaussSubdivided, quadRuleContainerAdaptiveGrad, basisAttrMap);
      efeBasisDataAdaptiveGrad[kPoint.first] = efeBasisData;
    }

    std::map<basis::kpoint::KPointId, std::shared_ptr<const basis::FEBasisDataStorage<ValueTypeWaveFunctionBasis, memorySpace>>> feBDElectrostaticsHamiltonian = efeBasisDataAdaptiveOrbital;
    std::map<basis::kpoint::KPointId, std::shared_ptr<const basis::FEBasisDataStorage<ValueTypeWaveFunctionBasis,memorySpace>>> feBDKineticHamiltonian =  efeBasisDataAdaptiveGrad;
    std::map<basis::kpoint::KPointId, std::shared_ptr<const basis::FEBasisDataStorage<ValueTypeWaveFunctionBasis, memorySpace>>> feBDEXCHamiltonian = efeBasisDataAdaptiveOrbital;

    p.registerEnd("Orbital Grad basis datastorage eval");
    utils::printCurrentMemoryUsage<memorySpace>(comm, "Orbital Grad basis datastorage eval");

    p.registerStart("FE Basis Manager Init");
    std::shared_ptr<const utils::ScalarSpatialFunctionReal>
          zeroFunction = std::make_shared
            <utils::ScalarZeroFunctionReal>();

    std::map<basis::kpoint::KPointId,
             std::shared_ptr<const basis::FEBasisManager
      <ValueTypeWaveFunctionCoeff, ValueTypeWaveFunctionBasis, memorySpace,dim>>>
    basisManagerWaveFn;
    for (const auto &kPoint : kPoints)
      basisManagerWaveFn[kPoint.first] = std::make_shared
        <basis::FEBasisManager<ValueTypeWaveFunctionCoeff, ValueTypeWaveFunctionBasis, memorySpace,dim>>
          (basisDofHandlerWaveFn.at(kPoint.first));

    // The symmetry images are evaluated in a PRISTINE basis at each image's
    // own k, the rotated coefficients being in that representation. One per
    // image, built from the same classical basis the irreducible ones use.
    std::map<basis::kpoint::KPointId,
             std::shared_ptr<const basis::FEBasisDataStorage<
               ValueTypeWaveFunctionBasis,
               memorySpace>>>
      efeBasisDataAtSymImage;
    std::map<basis::kpoint::KPointId,
             std::shared_ptr<const basis::FEBasisManager<
               ValueTypeWaveFunctionCoeff,
               ValueTypeWaveFunctionBasis,
               memorySpace,
               dim>>>
      basisManagerAtSymImage;
    if (spaceGroup != nullptr)
      {
        p.registerStart("Symmetry image basis creation");
        auto cfeBasisDofHandlerOrbital =
          enrichClassIntfceOrbital.begin()
            ->second->getCFEBasisDofHandler();
        for (const auto &keyAndImages : symImagesOfKPoint)
          for (size_type iImage = 1; iImage < keyAndImages.second.size();
               iImage++)
            {
              const basis::kpoint::KPointId kImage =
                keyAndImages.second[iImage].kPointId;
              if (basisManagerAtSymImage.count(kImage) == 1)
                continue;
              const utils::Point kImageCoord = spaceGroup->getImageKPoint(
                kPoints.at(keyAndImages.first).coord,
                keyAndImages.second[iImage].symOpIndex);

              auto enrichClassIntfceAtImage = std::make_shared<
                const basis::EnrichmentClassicalInterfaceSpherical<
                  ValueTypeWaveFunctionCoeff,
                  ValueTypeWaveFunctionBasis,
                  memorySpace,
                  dim>>(cfeBasisDofHandlerOrbital,
                        atomSphericalDataContainer,
                        atomPartitionTolerance,
                        atomSymbolVec,
                        atomCoordinatesVec,
                        "orbital",
                        comm,
                        imageAtomGenerator,
                        kImageCoord);

              auto basisDofHandlerAtImage = std::make_shared<
                basis::EFEBasisDofHandlerDealii<ValueTypeWaveFunctionCoeff,
                                                ValueTypeWaveFunctionBasis,
                                                memorySpace,
                                                dim>>(
                enrichClassIntfceAtImage, comm);

              std::shared_ptr<basis::FEBasisDataStorage<
                ValueTypeWaveFunctionBasis,
                memorySpace>>
                efeBasisDataAtImage = std::make_shared<
                  basis::EFEBDSOnTheFlyComputeDealii<
                    ValueTypeWaveFunctionCoeff,
                    ValueTypeWaveFunctionBasis,
                    memorySpace,
                    dim>>(basisDofHandlerAtImage,
                          quadAttrGaussSubdivided,
                          basisAttrMap,
                          ksdft::KSDFTDefaults<
                            memorySpace>::CELL_BATCH_SIZE_GRAD_EVAL,
                          *linAlgOpContext,
                          cfeBasisDataStorageAdaptiveOrbital,
                          true,
                          false,
                          basisScratchWaveFn);
              efeBasisDataAtImage->evaluateBasisData(
                quadAttrGaussSubdivided,
                quadRuleContainerAdaptiveOrbital,
                basisAttrMap);

              efeBasisDataAtSymImage[kImage] = efeBasisDataAtImage;
              basisManagerAtSymImage[kImage] = std::make_shared<
                basis::FEBasisManager<ValueTypeWaveFunctionCoeff,
                                      ValueTypeWaveFunctionBasis,
                                      memorySpace,
                                      dim>>(basisDofHandlerAtImage);
            }
        rootCout << "Symmetry image bases built: "
                 << basisManagerAtSymImage.size() << "\n";
        p.registerEnd("Symmetry image basis creation");
      }

    // left empty when useGroupSymmetry is off, which makes the solver build
    // an ordinary density matrix over the k-points as given
    ksdft::KPointSymmetrizationInfo<ValueTypeWaveFunctionCoeff,
                                    ValueTypeWaveFunctionBasis,
                                    memorySpace,
                                    dim>
      kPointSymmetrization;
    if (spaceGroup != nullptr)
      {
        kPointSymmetrization.spaceGroup        = spaceGroup;
        kPointSymmetrization.symImagesOfKPoint = symImagesOfKPoint;
        kPointSymmetrization.febdsAtSymImage   = efeBasisDataAtSymImage;
        kPointSymmetrization.febmAtSymImage    = basisManagerAtSymImage;
      }

    std::shared_ptr<const basis::FEBasisManager
      <ValueTypeElectrostaticsCoeff, ValueTypeElectrostaticsBasis, Host,dim>>
    basisManagerTotalPot = std::make_shared
      <basis::FEBasisManager<ValueTypeElectrostaticsCoeff, ValueTypeElectrostaticsBasis, Host,dim>>
        (basisDofHandlerTotalPot, zeroFunction);
    p.registerEnd("FE Basis Manager Init");

    p.registerStart("Hamiltonian Basis overlap eval");

  // Create OperatorContext for Basisoverlap

  std::map<basis::kpoint::KPointId,
           std::shared_ptr<const linearAlgebra::OperatorContext<ValueTypeWaveFunctionBasis,
                                                ValueTypeWaveFunctionCoeff,
                                                memorySpace>>> MContext;
  for (const auto &kPoint : kPoints)
    MContext[kPoint.first] =
  std::make_shared<basis::OrthoEFEOverlapOperatorContext<ValueTypeWaveFunctionBasis,
                                                      ValueTypeWaveFunctionCoeff,
                                                      memorySpace,
                                                      dim>>(
                                                      *basisManagerWaveFn.at(kPoint.first),
                                                      *cfeBasisDataStorageAdaptiveOrbital,
                                                      *efeBasisDataAdaptiveOrbital.at(kPoint.first),
                                                      *cfeBasisDataStorageAdaptiveOrbital,
                                                      ksdft::KSDFTDefaults<memorySpace>::CELL_BATCH_SIZE,
                                                      numWantedEigenvalues,
                                                      linAlgOpContext,
                                                      true);

  utils::printCurrentMemoryUsage<memorySpace>(comm, "Hamiltonian Basis overlap");

  //   quadrature::QuadratureRuleAttributes quadAttrGaussEigen(quadrature::QuadratureFamily::GAUSS,true,feOrderEigen + 1);

  //   std::shared_ptr<basis::FEBasisDataStorage<double, memorySpace>> cfeBasisDataStorageGaussEigen =
  //     std::make_shared<basis::CFEBDSOnTheFlyComputeDealii<double, double,memorySpace, dim>>
  //     (cfeBasisDofHandlerEigen, quadAttrGaussEigen, basisAttrMap, ksdft::KSDFTDefaults<memorySpace>::CELL_BATCH_SIZE_GRAD_EVAL, *linAlgOpContext);

  // cfeBasisDataStorageGaussEigen->evaluateBasisData(quadAttrGaussEigen , basisAttrMap);

  //   std::shared_ptr<const basis::OrthoEFEOverlapOperatorContext<double,
  //                                                 double,
  //                                                 memorySpace,
  //                                                 dim>> MContextTestGauss =
  //   std::make_shared<basis::OrthoEFEOverlapOperatorContext<double,
  //                                                       double,
  //                                                       memorySpace,
  //                                                       dim>>(
  //                                                       *basisManagerWaveFn,
  //                                                       *cfeBasisDataStorageGaussEigen,
  //                                                       *efeBasisDataAdaptiveOrbital,
  //                                                       /**cfeBasisDataStorageGLLEigen,*/
  //                                                       numWantedEigenvalues * ksdft::KSDFTDefaults<memorySpace>::CELL_BATCH_SIZE,);  

    std::map<basis::kpoint::KPointId,
             std::shared_ptr<const linearAlgebra::OperatorContext<ValueTypeWaveFunctionBasis,
                                                  ValueTypeWaveFunctionCoeff,
                                                  memorySpace>>> MContextForInv;
    for (const auto &kPoint : kPoints)
      MContextForInv[kPoint.first] =
    std::make_shared<basis::OrthoEFEOverlapOperatorContext<ValueTypeWaveFunctionBasis,
                                                        ValueTypeWaveFunctionCoeff,
                                                        memorySpace,
                                                        dim>>(
                                                        *basisManagerWaveFn.at(kPoint.first),
                                                        *cfeBasisDataStorageGLLEigen,
                                                        *efeBasisDataAdaptiveOrbital.at(kPoint.first),
                                                        *cfeBasisDataStorageGLLEigen,
                                                        linAlgOpContext,
                                                        true);

    p.registerEnd("Hamiltonian Basis overlap eval");
    utils::printCurrentMemoryUsage<memorySpace>(comm, "Hamiltonian Basis overlap , overlap for inv");

    p.registerStart("Hamiltonian Basis overlap inverse eval");

  std::map<basis::kpoint::KPointId,
           std::shared_ptr<const linearAlgebra::OperatorContext<ValueTypeWaveFunctionBasis,
                                                   ValueTypeWaveFunctionCoeff,
                                                   memorySpace>>> MInvContext;
  for (const auto &kPoint : kPoints)
    MInvContext[kPoint.first] =
    std::make_shared<basis::/*OrthoEFEOverlapInverseOpContextGLL*/OEFEAtomBlockOverlapInvOpContextGLL<ValueTypeWaveFunctionBasis,
                                                   ValueTypeWaveFunctionCoeff,
                                                   memorySpace,
                                                   dim>>
                                                   (*basisManagerWaveFn.at(kPoint.first),
                                                    /**MContext,*/
                                                    *cfeBasisDataStorageGLLEigen,
                                                    *efeBasisDataAdaptiveOrbital.at(kPoint.first),
                                                    *cfeBasisDataStorageGLLEigen,
                                                    linAlgOpContext);

    p.registerEnd("Hamiltonian Basis overlap inverse eval");
  utils::printCurrentMemoryUsage<memorySpace>(comm, "Hamiltonian Basis overlap , overlap for inv and inv");
    p.print();
  p.registerStart("Kohn Sham DFT Class Init");
  ksdft::KohnShamDFT<ValueTypeElectrostaticsCoeff,
                                        ValueTypeElectrostaticsBasis,
                                        ValueTypeWaveFunctionCoeff,
                                        ValueTypeWaveFunctionBasis,
                                        memorySpace,
                                        dim>* dftefeSolve = nullptr;

  utils::printCurrentMemoryUsage<memorySpace>(comm, "Before Kohn Sham DFT Class Init");
                     
  std::shared_ptr<atoms::AtomSuperpositionFunction<memorySpace>> elecChargeDens = 
        std::make_shared<atoms::AtomSuperpositionFunction<memorySpace>>(
          atomSphericalDataContainerRhoVtot,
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
     new ksdft::KohnShamDFT<ValueTypeElectrostaticsCoeff,
                                          ValueTypeElectrostaticsBasis,
                                          ValueTypeWaveFunctionCoeff,
                                          ValueTypeWaveFunctionBasis,
                                          memorySpace,
                                          dim>(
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
                                          basisManagerWaveFn,
                                          kPoints,
                                          feBDTotalChargeStiffnessMatrix,
                                          feBDNucChargeRhs, 
                                          feBDElecChargeRhs,  
                                          feBDKineticHamiltonian,     
                                          feBDElectrostaticsHamiltonian, 
                                          feBDEXCHamiltonian,      
                                          feBDAtomCenterNonLocalOperator,                                                                          
                                          atomSymbolToPSPFileName,
                                          xcFunctional,
                                          linAlgOpContext,
                                          MContextForInv,
                                          MContext,
                                          /**MContextForInv,*/
                                          MInvContext,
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
          atomSphericalDataContainerRhoVtot,
          extendedAtomSymbolVec,
          extendedAtomCoordinatesVec,
          "vtotal",
          linAlgOpContext.get());             

    dftefeSolve =
     new ksdft::KohnShamDFT<ValueTypeElectrostaticsCoeff,
                                          ValueTypeElectrostaticsBasis,
                                          ValueTypeWaveFunctionCoeff,
                                          ValueTypeWaveFunctionBasis,
                                          memorySpace,
                                          dim>(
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
                                          basisManagerWaveFn,
                                          kPoints,
                                          feBDTotalChargeStiffnessMatrix,
                                          feBDNucChargeRhs, 
                                          feBDElecChargeRhs,  
                                          feBDKineticHamiltonian,     
                                          feBDElectrostaticsHamiltonian, 
                                          feBDEXCHamiltonian,  
                                          feBDAtomCenterNonLocalOperator,                                                                              
                                          atomSymbolToPSPFileName,
                                          xcFunctional,
                                          linAlgOpContext,
                                          MContextForInv,
                                          /**MContextForInv,*/
                                          MContext,
                                          MInvContext,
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
  utils::printCurrentMemoryUsage<memorySpace>(comm, "After Kohn Sham DFT Class Init");
  p.print();

  pTot.registerEnd("Initilization");   
  pTot.registerStart("Kohn Sham DFT Solve");

  dftefeSolve->solve(); 

  pTot.registerEnd("Kohn Sham DFT Solve");
  pTot.print();

  dftefeSolve->printTotalInScopeTimings();
  delete dftefeSolve;

  // gracefully end MPI

  int mpiFinalFlag = 0;
  utils::mpi::MPIFinalized(&mpiFinalFlag);
  if(!mpiFinalFlag)
  {
    utils::mpi::MPIFinalize();
  }
}
