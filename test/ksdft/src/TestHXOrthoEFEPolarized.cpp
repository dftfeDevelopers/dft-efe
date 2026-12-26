// What is tested: the Kohn-Sham operator apply HX on an orthogonalized
// enriched basis for an isolated Fe atom, collinear spin polarized with a
// pseudopotential (HXFePSPPolarized.json): H is fixed by the reference
// density and magnetization, and X is the known reference orbital of each
// spin. Built with DFTEFE_TEST_HX_ON_DEVICE, H and X live on the GPU;
// otherwise on the CPU.
//
// The reference is an independent radial Kohn-Sham solver, one single
// channel file per spin (HXTest/referenceFileUp, HXTest/referenceFileDown).
// The basis is spin free, so before it is built this test writes one single
// channel enrichment file (the name Atoms/enrichmentData gives) holding both
// spins' orbitals, spin s shell n as shell s * nN + n; each spin's orbital
// is then its own enrichment. X is written down: one on that enrichment,
// the coefficients of its classical component on the classical dofs, and
// the classical nodal interpolant of the cutoff tail.

// Passes if: for every occupied orbital and spin, the Rayleigh quotient
// X.HX / X.MX lies within eigenvalueTolerance of the radial eigenvalue eps,
// and the residual (HX - eps MX), measured in the approximate inverse
// overlap the eigensolver uses and divided by ||X||_M, is below
// residualTolerance; both are relative to max(1, |eps|). X.MX must exceed a
// floor, or neither check means anything.
//
// Timing: wall seconds times ranks of 100 HX applies on the CPU (rank
// seconds), or of 500 on the GPU (GPU seconds, one GPU per rank), written
// to outTestHXOrthoEFEPolarized under a key naming the case and the
// architecture (CPU type or GPU vendor). ctest compares it with that key's
// line in benchmarkTestHXOrthoEFECPU or benchmarkTestHXOrthoEFEGPU within
// the relative tolerance (0.5) of the registration; compare.py --update
// rewrites that one line.

#include <atoms/AtomSphericalDataContainer.h>
#include <atoms/AtomicSystemParameters.h>
#include <atoms/AtomicSystemSetup.h>
#include <atoms/Defaults.h>
#include <atoms/SphericalDataNumerical.h>
#include <atoms/SphericalHarmonicFunctions.h>
#include <atoms/SphericalHarmonics.h>
#include <basis/BasisParameters.h>
#include <basis/BasisSetup.h>
#include <basis/EFEBasisDofHandler.h>
#include <basis/EnrichmentClassicalInterfaceSpherical.h>
#include <electrostatics/PoissonParameters.h>
#include <ksdft/Defaults.h>
#include <ksdft/ElectrostaticONCVNonLocFE.h>
#include <ksdft/ExchangeCorrelationFE.h>
#include <ksdft/KSDFTParameters.h>
#include <ksdft/KineticFE.h>
#include <ksdft/KohnShamOperatorContextFE.h>
#include <ksdft/RDM1FE.h>
#include <linearAlgebra/MultiVector.h>
#include <quadrature/QuadratureValuesContainer.h>
#include <utils/ConditionalOStream.h>
#include <utils/JsonReader.h>
#include <utils/MemorySpaceType.h>
#include <utils/MemoryTransfer.h>
#ifdef DFTEFE_TEST_HX_ON_DEVICE
#  include <utils/DeviceAPICalls.h>
#  include <utils/DeviceUtils.h>
#endif
#include <utils/Point.h>
#include <utils/StringOperations.h>
#include <utils/TypeConfig.h>

#include <algorithm>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

using namespace dftefe;
const utils::MemorySpace Host = utils::MemorySpace::HOST;
// the GPU registration compiles this file again with DFTEFE_TEST_HX_ON_DEVICE,
// so the operator, the basis and the vectors live on the device
#ifdef DFTEFE_TEST_HX_ON_DEVICE
const utils::MemorySpace memorySpace = utils::MemorySpace::DEVICE;
#else
const utils::MemorySpace memorySpace = utils::MemorySpace::HOST;
#endif

int
main()
{
  // initialize MPI

  int mpiInitFlag = 0;
  utils::mpi::MPIInitialized(&mpiInitFlag);
  if (!mpiInitFlag)
    {
      utils::mpi::MPIInit(NULL, NULL);
    }

  utils::mpi::MPIComm comm = utils::mpi::MPICommWorld;

  int rank;
  utils::mpi::MPICommRank(comm, &rank);

  int numProcs;
  utils::mpi::MPICommSize(comm, &numProcs);

#ifdef DFTEFE_TEST_HX_ON_DEVICE
  // each rank takes a GPU, as the dft-efe driver assigns them
  utils::DeviceUtils::setupDevice(rank);
#endif

  utils::ConditionalOStream rootCout(std::cout);
  rootCout.setCondition(rank == 0);
  rootCout << std::setprecision(10);

  const unsigned int dim = 3;

  // elapsed time at each stage, to see where a slow run spends it
  const double timeTestStart = utils::mpi::MPIWtime();

  const std::string paramFileName = "HXFePSPPolarized.json";
  utils::throwException(std::ifstream(paramFileName).good(),
                        paramFileName + " must be in the working directory.");
  rootCout << " Entering test HX on Fe reference data, case " << paramFileName
           << std::endl;

  // the parameters are read as the dft-efe driver reads them, the data
  // files being staged in the working directory
  const std::string baseDirectory = ".";
  utils::JsonReader json(paramFileName);

  const std::string calculationType = json.getString("Mode/calculationType");
  const std::string spinModeName    = json.getString("Mode/spinMode");
  const std::vector<std::string> referenceFileNames{
    json.getString("HXTest/referenceFileUp"),
    json.getString("HXTest/referenceFileDown")};
  const std::string enrichmentFileName =
    json.getString("Atoms/enrichmentData/Fe");

  utils::throwException(calculationType == "psp",
                        "\"Mode/calculationType\" must be psp.");
  utils::throwException(spinModeName == "Collinear",
                        "\"Mode/spinMode\" must be Collinear.");

  const bool            isPseudopotential = true;
  const ksdft::SpinMode spinMode          = ksdft::SpinMode::Collinear;
  const size_type       numSpacesS        = 2;

  // read the reference radial data of both spins into the layouts, slowest
  // index first, eigVals and occupancies [S][nL][nN], eigVecsQuad
  // [NR][S][nL][nN] and rhoQuad [S][NR]; radial grid and Hartree are shared
  std::vector<double> radialPoints(0), radialWeights(0), vHartree(0);
  std::vector<double> eigVals(0), occupancies(0), eigVecsQuad(0), rhoQuad(0);
  size_type           numRadialPoints = 0, numL = 0, numN = 0;
  double              atomZ           = 0.0;
  for (size_type s = 0; s < numSpacesS; s++)
    {
      utils::JsonReader reference(referenceFileNames[s]);
      utils::throwException(reference.getInt("nspin") == 1,
                            referenceFileNames[s] +
                              " must hold one spin channel.");
      const std::vector<size_type> eigValsShape =
        reference.getArrayShape("eigVals");
      if (s == 0)
        {
          radialPoints    = reference.getDoubleArray("rQPts");
          radialWeights   = reference.getDoubleArray("rWts");
          vHartree        = reference.getDoubleArray("vhartreeQuad");
          atomZ           = reference.getDouble("vext/Z");
          numRadialPoints = radialPoints.size();
          numL            = eigValsShape[1];
          numN            = eigValsShape[2];
          eigVals.resize(numSpacesS * numL * numN);
          occupancies.resize(numSpacesS * numL * numN);
          eigVecsQuad.resize(numRadialPoints * numSpacesS * numL * numN);
          rhoQuad.resize(numSpacesS * numRadialPoints);
        }
      utils::throwException(eigValsShape[1] == numL &&
                              eigValsShape[2] == numN &&
                              reference.getDoubleArray("rQPts").size() ==
                                numRadialPoints,
                            "The up and down reference files must share their "
                            "shells and radial grid.");

      const std::vector<double> eigValsSpin =
        reference.getDoubleArray("eigVals");
      const std::vector<double> occupanciesSpin =
        reference.getDoubleArray("occupancies");
      const std::vector<double> eigVecsQuadSpin =
        reference.getDoubleArray("eigVecsQuad");
      const std::vector<double> rhoQuadSpin =
        reference.getDoubleArray("rhoQuad");
      for (size_type l = 0; l < numL; l++)
        for (size_type n = 0; n < numN; n++)
          {
            eigVals[(s * numL + l) * numN + n]     = eigValsSpin[l * numN + n];
            occupancies[(s * numL + l) * numN + n] =
              occupanciesSpin[l * numN + n];
            for (size_type i = 0; i < numRadialPoints; i++)
              eigVecsQuad[((i * numSpacesS + s) * numL + l) * numN + n] =
                eigVecsQuadSpin[(i * numL + l) * numN + n];
          }
      for (size_type i = 0; i < numRadialPoints; i++)
        rhoQuad[s * numRadialPoints + i] = rhoQuadSpin[i];
    }

  // the enrichment file: one channel, both spins as shells, the total
  // density, and a shell kept by the reader when either spin occupies it
  if (rank == 0)
    {
      std::ofstream enrichmentFile(enrichmentFileName);
      enrichmentFile << std::setprecision(17);
      enrichmentFile << "{\n\"nspin\": 1,\n\"charge\": 0,\n"
                     << "\"vext\": {\"symbol\": \"Fe\", \"Z\": " << atomZ
                     << "},\n";

      enrichmentFile << "\"eigVals\": [[";
      for (size_type l = 0; l < numL; l++)
        {
          enrichmentFile << (l == 0 ? "[" : ", [");
          for (size_type s = 0; s < numSpacesS; s++)
            for (size_type n = 0; n < numN; n++)
              enrichmentFile << (s + n == 0 ? "" : ", ")
                             << eigVals[(s * numL + l) * numN + n];
          enrichmentFile << "]";
        }
      enrichmentFile << "]],\n";

      enrichmentFile << "\"occupancies\": [[";
      for (size_type l = 0; l < numL; l++)
        {
          enrichmentFile << (l == 0 ? "[" : ", [");
          for (size_type s = 0; s < numSpacesS; s++)
            for (size_type n = 0; n < numN; n++)
              enrichmentFile
                << (s + n == 0 ? "" : ", ")
                << std::max(occupancies[(0 * numL + l) * numN + n],
                            occupancies[(1 * numL + l) * numN + n]);
          enrichmentFile << "]";
        }
      enrichmentFile << "]],\n";

      enrichmentFile << "\"eigVecsQuad\": [";
      for (size_type i = 0; i < numRadialPoints; i++)
        {
          enrichmentFile << (i == 0 ? "[[" : ", [[");
          for (size_type l = 0; l < numL; l++)
            {
              enrichmentFile << (l == 0 ? "[" : ", [");
              for (size_type s = 0; s < numSpacesS; s++)
                for (size_type n = 0; n < numN; n++)
                  enrichmentFile
                    << (s + n == 0 ? "" : ", ")
                    << eigVecsQuad[((i * numSpacesS + s) * numL + l) * numN +
                                   n];
              enrichmentFile << "]";
            }
          enrichmentFile << "]]";
        }
      enrichmentFile << "],\n";

      enrichmentFile << "\"rhoQuad\": [[";
      for (size_type i = 0; i < numRadialPoints; i++)
        enrichmentFile << (i == 0 ? "" : ", ")
                       << rhoQuad[i] + rhoQuad[numRadialPoints + i];
      enrichmentFile << "]],\n";

      enrichmentFile << "\"vhartreeQuad\": [";
      for (size_type i = 0; i < numRadialPoints; i++)
        enrichmentFile << (i == 0 ? "" : ", ") << vHartree[i];
      enrichmentFile << "],\n";

      enrichmentFile << "\"rQPts\": [";
      for (size_type i = 0; i < numRadialPoints; i++)
        enrichmentFile << (i == 0 ? "" : ", ") << radialPoints[i];
      enrichmentFile << "],\n";

      enrichmentFile << "\"rWts\": [";
      for (size_type i = 0; i < numRadialPoints; i++)
        enrichmentFile << (i == 0 ? "" : ", ") << radialWeights[i];
      enrichmentFile << "]\n}\n";
    }
  utils::mpi::MPIBarrier(comm);

  atoms::AtomicSystemParameters atomicSystemParams;
  atoms::readAtomicSystemParameters(json,
                                    dim,
                                    baseDirectory,
                                    atomicSystemParams);

  basis::MeshParameters meshParams;
  basis::readMeshParameters(json, meshParams);

  basis::BasisParameters basisParams;
  basis::readBasisParameters(json, basisParams);

  electrostatics::PoissonParameters poissonParams;
  electrostatics::readPoissonParameters(json, baseDirectory, poissonParams);

  std::map<std::string, quadrature::QuadratureRuleParameters> quadParams;
  basis::readQuadratureParameters(json,
                                  basisParams.basisType,
                                  meshParams,
                                  isPseudopotential,
                                  poissonParams.isDeltaRhoPoissonSolve,
                                  poissonParams.isNumericalNuclearSolve,
                                  !poissonParams.tciaParams.folderName.empty(),
                                  quadParams);

  basis::KPointParameters kPointParams;
  basis::readKPointParameters(json, dim, kPointParams);

  ksdft::XCParameters xcParams;
  ksdft::readXCParameters(json, xcParams);

  json.throwOnUnusedKeys();

  utils::throwException(!poissonParams.isDeltaRhoPoissonSolve &&
                          !poissonParams.isNumericalNuclearSolve,
                        "The HX reference test builds the electrostatics on "
                        "the enriched total potential route only.");

  atoms::AtomicSystemSetup atomicSystem(atomicSystemParams, comm);
  atomicSystem.readEnrichmentData(poissonParams.rc,
                                  poissonParams.isDeltaRhoPoissonSolve,
                                  isPseudopotential);
  utils::throwException(atomicSystem.getAtomCoordinates().size() == 1,
                        "The HX reference test is for a single atom.");
  const utils::Point atomOrigin = atomicSystem.getAtomCoordinates()[0];
  const std::string  atomSymbol = atomicSystem.getAtomSymbols()[0];

  // with this pair the smooth cutoff is one up to the last radial point, so
  // the reference functions are not truncated
  const double radialCutoff     = radialPoints[numRadialPoints - 1];
  const double radialSmoothness = 1e6;

  atoms::SphericalHarmonicFunctions sphericalHarmonicFunc(true);

  // a shell is tested, as the enrichment reader keeps it, when any spin
  // channel occupies it beyond the reader's tolerance; all its m are tested
  size_type numOrbitals = 0;
  for (size_type l = 0; l < numL; l++)
    for (size_type n = 0; n < numN; n++)
      {
        bool isOccupied = false;
        for (size_type s = 0; s < numSpacesS; s++)
          if (occupancies[(s * numL + l) * numN + n] >
              atoms::AtomSphDataEnrichmentJSONDefaults::OCCUPANCY_TOL)
            isOccupied = true;
        if (isOccupied)
          numOrbitals += 2 * l + 1;
      }

  std::vector<int> orbitalN(numOrbitals), orbitalL(numOrbitals),
    orbitalM(numOrbitals);
  size_type iOrbital = 0;
  for (size_type l = 0; l < numL; l++)
    for (size_type n = 0; n < numN; n++)
      {
        bool isOccupied = false;
        for (size_type s = 0; s < numSpacesS; s++)
          if (occupancies[(s * numL + l) * numN + n] >
              atoms::AtomSphDataEnrichmentJSONDefaults::OCCUPANCY_TOL)
            isOccupied = true;
        if (isOccupied)
          for (int m = -(int)l; m <= (int)l; m++)
            {
              orbitalN[iOrbital] = (int)n;
              orbitalL[iOrbital] = (int)l;
              orbitalM[iOrbital] = m;
              iOrbital++;
            }
      }

  // column s * N + j is orbital j of spin s, the spin blocked layout the
  // operator applies to
  const size_type numColumns = numSpacesS * numOrbitals;
  rootCout << "Number of occupied orbitals per spin: " << numOrbitals
           << std::endl;

  std::shared_ptr<linearAlgebra::LinAlgOpContext<memorySpace>> linAlgOpContext =
    std::make_shared<linearAlgebra::LinAlgOpContext<memorySpace>>(50);

  basis::BasisSetup<double, double, double, double, memorySpace, dim>
    basisSetup(
    meshParams,
    basisParams,
    quadParams,
    kPointParams,
    poissonParams.rc,
    numColumns,
    poissonParams.isDeltaRhoPoissonSolve,
    spinMode != ksdft::SpinMode::Unpolarized,
    atomicSystem,
    atomicSystemParams.domainVectors,
    atomicSystemParams.isPeriodicFlags,
    linAlgOpContext,
    comm);

  // the enriched basis, the overlaps and the electrostatics move with the
  // atoms, so the driver builds them here rather than in the constructor
  basisSetup.reinit(atomicSystem);
  rootCout << "[stage time] basis built: "
           << utils::mpi::MPIWtime() - timeTestStart << " s" << std::endl;

  const std::map<basis::kpoint::KPointId, basis::kpoint::KPointData> &kPoints =
    basisSetup.getKPoints();
  utils::throwException(kPoints.size() == 1,
                        "The HX reference test is non periodic, so it has "
                        "the Gamma point only.");
  const basis::kpoint::KPointId kPointId = kPoints.begin()->first;

  std::shared_ptr<const basis::FEBasisManager<double, double, memorySpace, dim>>
    basisManager = basisSetup.getEigenSolveBasisManagers().at(kPointId);

  std::shared_ptr<const quadrature::QuadratureRuleContainer>
    quadRuleContainerRho =
      basisSetup.getElectrostaticsDataStorage("ElectronicChargeRhs")
        ->getQuadratureRuleContainer();
  utils::throwException(
    quadRuleContainerRho == basisSetup.getEigenSolveDataStorages(
                                        "EXCHamiltonian")
                              .at(kPointId)
                              ->getQuadratureRuleContainer(),
    "ElectronicChargeRhs and EXCHamiltonian must share one quadrature, as "
    "the Kohn-Sham solver requires.");

  // the reference density on that quadrature; the radial data carries
  // Y_00, which is divided out as the solver does
  const double ylm00 = atoms::Clm(0, 0) * atoms::Dm(0) * atoms::Qm(0, 0);

  std::vector<std::shared_ptr<atoms::SphericalDataNumerical>> rhoSpin(
    numSpacesS);
  for (size_type s = 0; s < numSpacesS; s++)
    {
      std::vector<double> radialValues(numRadialPoints);
      for (size_type i = 0; i < numRadialPoints; i++)
        radialValues[i] = rhoQuad[s * numRadialPoints + i];
      rhoSpin[s] = std::make_shared<atoms::SphericalDataNumerical>(
        std::vector<int>{0, 0, 0},
        radialPoints,
        radialValues,
        radialCutoff,
        radialSmoothness,
        sphericalHarmonicFunc);
    }

  quadrature::QuadratureValuesContainer<double, Host> rhoTotal(
    quadRuleContainerRho, 1, 0.0);
  quadrature::QuadratureValuesContainer<double, Host> magZ(
    quadRuleContainerRho, 1, 0.0);
  for (size_type iCell = 0; iCell < rhoTotal.nCells(); iCell++)
    {
      const std::vector<utils::Point> points =
        quadRuleContainerRho->getCellRealPoints(iCell);
      std::vector<double> rhoTotalCell(points.size(), 0.0);
      std::vector<double> magZCell(points.size(), 0.0);
      for (size_type s = 0; s < numSpacesS; s++)
        {
          const std::vector<double> values =
            rhoSpin[s]->getValue(points, atomOrigin);
          for (size_type q = 0; q < points.size(); q++)
            {
              rhoTotalCell[q] += values[q] / ylm00;
              magZCell[q] += (s == 0 ? 1.0 : -1.0) * values[q] / ylm00;
            }
        }
      rhoTotal.setCellValues<Host>(iCell, rhoTotalCell.data());
      magZ.setCellValues<Host>(iCell, magZCell.data());
    }

  // the Hamiltonian components, built as the Kohn-Sham solver builds them
  // but on the reference density from the start
  const size_type waveFnBatch =
    std::min(numColumns,
             ksdft::KSDFTDefaults<memorySpace>::MAX_WAVEFN_BATCH_SIZE);

  std::shared_ptr<ksdft::KineticFE<double, double, memorySpace, dim>>
    hamiltonianKin =
      std::make_shared<ksdft::KineticFE<double, double, memorySpace, dim>>(
      basisSetup.getEigenSolveDataStorages("KineticHamiltonian"),
      basisSetup.getEigenSolveBasisManagers(),
      linAlgOpContext,
      ksdft::KSDFTDefaults<memorySpace>::CELL_BATCH_SIZE_GRAD_EVAL,
      std::min(numColumns,
               ksdft::KSDFTDefaults<memorySpace>::MAX_KINENG_WAVEFN_BATCH_SIZE),
      spinMode,
      kPoints);

  // the exchange correlation reads (rho, m_z) for collinear spin; with
  // evaluation off the descriptors are returned as set
  ksdft::RDM1FE<double, double, memorySpace, dim> rdm1(
    basisSetup.getEigenSolveDataStorages("EXCHamiltonian"),
    basisSetup.getEigenSolveBasisManagers(),
    kPoints,
    linAlgOpContext,
    comm,
    ksdft::KSDFTDefaults<memorySpace>::CELL_BATCH_SIZE,
    ksdft::KSDFTDefaults<memorySpace>::MAX_DENSCOMP_WAVEFN_BATCH_SIZE,
    spinMode);
  rdm1.setEvalDescrFlag(false);

  std::unordered_map<
    ksdft::DensityDescrAttr,
    std::vector<quadrature::QuadratureValuesContainer<double, Host>>>
    densityDescriptors;
  densityDescriptors[ksdft::DensityDescrAttr::Val] =
    std::vector<quadrature::QuadratureValuesContainer<double, Host>>{rhoTotal,
                                                                     magZ};
  rdm1.setDescriptors(densityDescriptors, {});

  using KohnShamOperator = ksdft::
    KohnShamOperatorContextFE<double, double, double, double, memorySpace, dim>;
  std::vector<KohnShamOperator::HamiltonianPtrVariant> hamiltonianComponentsVec;

  // the pseudopotential data and its nonlocal and core correction
  // fields, decided from the file as the Kohn-Sham solver decides them
  std::shared_ptr<atoms::AtomSphericalDataContainer> atomSphericalDataPSP =
    std::make_shared<atoms::AtomSphericalDataContainer>(
      atoms::AtomSphericalDataType::PSEUDOPOTENTIAL,
      atomicSystem.getAtomSymbolToPSPFileName(),
      std::vector<std::string>{"vlocal", "rhoatom"},
      atoms::AtomSphDataPSPDefaults::METADATANAMES);

  int numProj = 0;
  utils::stringOps::strToInt(
    atomSphericalDataPSP->getMetadata(atomSymbol, "number_of_proj"),
    numProj);
  bool isNlcc = false;
  utils::stringOps::strToBool(
    atomSphericalDataPSP->getMetadata(atomSymbol, "core_correction"),
    isNlcc);
  if (numProj > 0)
    atomSphericalDataPSP->addFieldName("beta");
  if (numProj > 0 && isNlcc)
    atomSphericalDataPSP->addFieldName("nlcc");

  std::shared_ptr<ksdft::ElectrostaticONCVNonLocFE<double,
                                                   double,
                                                   double,
                                                   double,
                                                   memorySpace,
                                                   dim>>
    hamiltonianElec = std::make_shared<ksdft::ElectrostaticONCVNonLocFE<
      double,
      double,
      double,
      double,
      memorySpace,
      dim>>(atomicSystem.getAtomCoordinates(),
            atomicSystem.getAtomCharges(),
            atomicSystem.getAtomSymbols(),
            atomSphericalDataPSP,
            poissonParams.rc,
            rhoTotal,
            basisSetup.getElectrostaticsBasisManager(),
            basisSetup.getEigenSolveBasisManagers(),
            basisSetup.getElectrostaticsDataStorage(
              "TotalChargeStiffnessMatrix"),
            basisSetup.getElectrostaticsDataStorage("NuclearChargeRhs"),
            basisSetup.getElectrostaticsDataStorage("ElectronicChargeRhs"),
            basisSetup.getEigenSolveDataStorages(
              "ElectrostaticsHamiltonian"),
            basisSetup.getEigenSolveDataStorages(
              "AtomCenterNonLocalOperator"),
            kPoints,
            linAlgOpContext,
            ksdft::KSDFTDefaults<memorySpace>::CELL_BATCH_SIZE,
            waveFnBatch,
            true,
            spinMode,
            basisSetup.getImageAtomGenerator());

  std::shared_ptr<
    ksdft::ExchangeCorrelationFE<double, double, memorySpace, dim>>
    hamiltonianXC = nullptr;
  if (numProj > 0 && isNlcc)
    hamiltonianXC = std::make_shared<
      ksdft::ExchangeCorrelationFE<double, double, memorySpace, dim>>(
      xcParams.functional,
      rdm1,
      linAlgOpContext,
      ksdft::KSDFTDefaults<memorySpace>::CELL_BATCH_SIZE,
      basisSetup.getEigenSolveDataStorages("EXCHamiltonian"),
      atomSphericalDataPSP,
      atomicSystem.getAtomSymbols(),
      atomicSystem.getAtomCoordinates(),
      basisSetup.getImageAtomGenerator());
  else
    hamiltonianXC = std::make_shared<
      ksdft::ExchangeCorrelationFE<double, double, memorySpace, dim>>(
      xcParams.functional,
      rdm1,
      linAlgOpContext,
      ksdft::KSDFTDefaults<memorySpace>::CELL_BATCH_SIZE,
      basisSetup.getEigenSolveDataStorages("EXCHamiltonian"));

  hamiltonianComponentsVec =
    std::vector<KohnShamOperator::HamiltonianPtrVariant>{hamiltonianKin,
                                                         hamiltonianElec,
                                                         hamiltonianXC};

  KohnShamOperator hamiltonianOperator(
    basisSetup.getEigenSolveBasisManagers(),
    hamiltonianComponentsVec,
    linAlgOpContext,
    ksdft::KSDFTDefaults<memorySpace>::CELL_BATCH_SIZE,
    waveFnBatch,
    true,
    spinMode);
  hamiltonianOperator.activateKpt(kPointId);
  rootCout << "[stage time] H built on the reference density: "
           << utils::mpi::MPIWtime() - timeTestStart << " s" << std::endl;

  // the reference orbitals, untruncated, and their eigenvalues
  std::vector<std::shared_ptr<atoms::SphericalDataNumerical>> psiReference(
    numColumns);
  std::vector<double> referenceEigenvalues(numColumns);
  for (size_type s = 0; s < numSpacesS; s++)
    for (size_type j = 0; j < numOrbitals; j++)
      {
        const size_type column = s * numOrbitals + j;
        const size_type l      = (size_type)orbitalL[j];
        const size_type n      = (size_type)orbitalN[j];
        std::vector<double> radialValues(numRadialPoints);
        for (size_type i = 0; i < numRadialPoints; i++)
          radialValues[i] =
            eigVecsQuad[((i * numSpacesS + s) * numL + l) * numN + n];
        psiReference[column] = std::make_shared<atoms::SphericalDataNumerical>(
          std::vector<int>{orbitalN[j], orbitalL[j], orbitalM[j]},
          radialPoints,
          radialValues,
          radialCutoff,
          radialSmoothness,
          sphericalHarmonicFunc);
        referenceEigenvalues[column] = eigVals[(s * numL + l) * numN + n];
      }

  // the enrichment of each orbital, as the basis holds it (with its cutoff),
  // and the orbital and spin an enrichment id belongs to, n' = s nN + n
  const basis::EFEBasisDofHandler<double, double, memorySpace, dim>
    &efeDofHandler = dynamic_cast<
      const basis::EFEBasisDofHandler<double, double, memorySpace, dim> &>(
      basisManager->getBasisDofHandler());
  std::shared_ptr<
    const basis::EnrichmentClassicalInterfaceSpherical<double,
                                                       double,
                                                       memorySpace,
                                                       dim>>
    eci = efeDofHandler.getEnrichmentClassicalInterface();

  const std::vector<std::shared_ptr<atoms::SphericalData>> &enrichmentData =
    eci->getAtomSphericalDataContainer()->getSphericalData(atomSymbol,
                                                           "orbital");

  std::vector<size_type> orbitalOfLocalIdInAtom(enrichmentData.size(),
                                                numOrbitals);
  std::vector<size_type> spinOfLocalIdInAtom(enrichmentData.size(), 0);
  for (size_type k = 0; k < enrichmentData.size(); k++)
    {
      const std::vector<int> qNumbers = enrichmentData[k]->getQNumbers();
      spinOfLocalIdInAtom[k]          = (size_type)qNumbers[0] / numN;
      for (size_type j = 0; j < numOrbitals; j++)
        if ((size_type)qNumbers[0] % numN == (size_type)orbitalN[j] &&
            qNumbers[1] == orbitalL[j] && qNumbers[2] == orbitalM[j])
          orbitalOfLocalIdInAtom[k] = j;
      utils::throwException(orbitalOfLocalIdInAtom[k] < numOrbitals &&
                              spinOfLocalIdInAtom[k] < numSpacesS,
                            "An enrichment of the basis is not an occupied "
                            "orbital of the reference file.");
    }

  std::vector<std::shared_ptr<atoms::SphericalData>> psiEnrichment(
    numColumns);
  for (size_type s = 0; s < numSpacesS; s++)
    for (size_type j = 0; j < numOrbitals; j++)
      psiEnrichment[s * numOrbitals + j] =
        eci->getAtomSphericalDataContainer()->getSphericalData(
          atomSymbol,
          "orbital",
          std::vector<int>{orbitalN[j] + (int)(s * numN),
                           orbitalL[j],
                           orbitalM[j]});

  // X = N^O_e + Pi_c psi_e + I_h(psi - psi_e), psi_e the orbital's
  // enrichment: first the exact part, set from every owned cell, then the
  // interpolant, added once per dof
  linearAlgebra::MultiVector<double, memorySpace> psiCoeffs(
    basisManager->getMPIPatternP2P(), linAlgOpContext, numColumns, 0.0);
  // assembled on the host and copied to where the operator runs
  std::vector<double> psiCoeffsData(psiCoeffs.localSize() * numColumns, 0.0);

  const size_type classicalDofsPerCell =
    (eci->getFEOrder() + 1) * (eci->getFEOrder() + 1) *
    (eci->getFEOrder() + 1);

  for (size_type iCell = 0; iCell < efeDofHandler.nLocallyOwnedCells();
       iCell++)
    {
      std::vector<global_size_type> cellGlobalIds;
      efeDofHandler.getCellDofsGlobalIds(iCell, cellGlobalIds);
      const size_type numEnrichmentIdsInCell =
        cellGlobalIds.size() - classicalDofsPerCell;
      if (numEnrichmentIdsInCell == 0)
        continue;

      // coefficient of classical dof i for cell enrichment e is at
      // numEnrichmentIdsInCell * i + e
      const std::vector<double> coeffsInCell =
        eci->getClassicalComponentCoeffsInCellOEFE(iCell);

      for (size_type e = 0; e < numEnrichmentIdsInCell; e++)
        {
          const size_type localIdInAtom =
            eci->getEnrichmentIdsPartition()
              ->getEnrichmentIdAttribute(eci->getEnrichmentId(iCell, e))
              .localIdInAtom;
          const size_type j = orbitalOfLocalIdInAtom[localIdInAtom];
          const size_type enrichmentLocalId = basisManager->globalToLocalIndex(
            cellGlobalIds[classicalDofsPerCell + e]);
          for (size_type s = 0; s < numSpacesS; s++)
            {
              if (s != spinOfLocalIdInAtom[localIdInAtom])
                continue;
              const size_type column = s * numOrbitals + j;
              psiCoeffsData[enrichmentLocalId * numColumns + column] = 1.0;
              for (size_type i = 0; i < classicalDofsPerCell; i++)
                psiCoeffsData[basisManager->globalToLocalIndex(
                                cellGlobalIds[i]) *
                                numColumns +
                              column] =
                  coeffsInCell[numEnrichmentIdsInCell * i + e];
            }
        }
    }

  std::vector<bool> isInterpolated(psiCoeffs.localSize(), false);
  utils::Point      nodeLocation(dim, 0.0);
  for (size_type iCell = 0; iCell < efeDofHandler.nLocallyOwnedCells();
       iCell++)
    {
      std::vector<global_size_type> cellGlobalIds;
      efeDofHandler.getCellDofsGlobalIds(iCell, cellGlobalIds);
      for (size_type i = 0; i < classicalDofsPerCell; i++)
        {
          const size_type localId =
            basisManager->globalToLocalIndex(cellGlobalIds[i]);
          if (isInterpolated[localId] ||
              basisManager->getConstraints().isConstrained(cellGlobalIds[i]))
            continue;
          isInterpolated[localId] = true;
          basisManager->getBasisCenters(localId, nodeLocation);
          for (size_type s = 0; s < numSpacesS; s++)
            for (size_type j = 0; j < numOrbitals; j++)
              psiCoeffsData[localId * numColumns + s * numOrbitals + j] +=
                psiReference[s * numOrbitals + j]->getValue(nodeLocation,
                                                            atomOrigin) -
                psiEnrichment[s * numOrbitals + j]->getValue(nodeLocation,
                                                             atomOrigin);
        }
    }

  utils::MemoryTransfer<memorySpace, Host>::copy(psiCoeffsData.size(),
                                                 psiCoeffs.begin(),
                                                 psiCoeffsData.data());
  basisManager->getConstraints().distributeParentToChild(psiCoeffs,
                                                         numColumns);
  rootCout << "[stage time] X written down: "
           << utils::mpi::MPIWtime() - timeTestStart << " s" << std::endl;

  // HX, MX and the residual HX - eps MX, measured with the approximate
  // inverse overlap the eigensolver uses
  const linearAlgebra::OperatorContext<double, double, memorySpace> &MContext =
    *basisSetup.getMContext().at(kPointId);
  const linearAlgebra::OperatorContext<double, double, memorySpace>
    &MInvContext = *basisSetup.getMInvContext().at(kPointId);

  linearAlgebra::MultiVector<double, memorySpace> HPsi(psiCoeffs, 0.0);
  linearAlgebra::MultiVector<double, memorySpace> MPsi(psiCoeffs, 0.0);
  linearAlgebra::MultiVector<double, memorySpace> residual(psiCoeffs, 0.0);
  linearAlgebra::MultiVector<double, memorySpace> MInvResidual(psiCoeffs, 0.0);

  hamiltonianOperator.apply(psiCoeffs, HPsi, true, true);
  MContext.apply(psiCoeffs, MPsi, true, true);

  // HPsi and MPsi are dual vectors, so the hanging nodes, already sent to
  // their parents, must not be counted again in the dot products
  basisManager->getConstraints().setConstrainedNodesToZero(HPsi, numColumns);
  basisManager->getConstraints().setConstrainedNodesToZero(MPsi, numColumns);

  std::vector<double> psiHPsi(numColumns, 0.0), psiMPsi(numColumns, 0.0);
  linearAlgebra::dot(psiCoeffs, HPsi, psiHPsi);
  linearAlgebra::dot(psiCoeffs, MPsi, psiMPsi);

  std::vector<double> ones(numColumns, 1.0), negEigenvalues(numColumns);
  for (size_type column = 0; column < numColumns; column++)
    negEigenvalues[column] = -referenceEigenvalues[column];
  linearAlgebra::add(ones, HPsi, negEigenvalues, MPsi, residual);

  MInvContext.apply(residual, MInvResidual, true, true);
  basisManager->getConstraints().setConstrainedNodesToZero(MInvResidual,
                                                           numColumns);
  std::vector<double> residualDot(numColumns, 0.0);
  linearAlgebra::dot(MInvResidual, residual, residualDot);
  rootCout << "[stage time] residuals computed: "
           << utils::mpi::MPIWtime() - timeTestStart << " s" << std::endl;

  // time the same apply, after a few warm up calls that allocate buffers;
  // the cost is wall seconds times the ranks, each driving its own share
  // (and on the device its own GPU), so rank placement does not change it
  const size_type numWarmupApplies = 5;
  const size_type numTimedApplies  = (memorySpace == Host) ? 100 : 500;

  linearAlgebra::MultiVector<double, memorySpace> HPsiTimed(psiCoeffs, 0.0);
  for (size_type i = 0; i < numWarmupApplies; i++)
    hamiltonianOperator.apply(psiCoeffs, HPsiTimed, true, true);

  utils::mpi::MPIBarrier(comm);
  const double timeStart = utils::mpi::MPIWtime();
  for (size_type i = 0; i < numTimedApplies; i++)
    hamiltonianOperator.apply(psiCoeffs, HPsiTimed, true, true);
#ifdef DFTEFE_TEST_HX_ON_DEVICE
  // the applies are queued on the GPU; the clock stops when they finish
  utils::deviceSynchronize();
#endif
  utils::mpi::MPIBarrier(comm);
  const double wallSeconds = utils::mpi::MPIWtime() - timeStart;
  const double rankSeconds = wallSeconds * numProcs;

  rootCout << "HX timing: " << numTimedApplies << " applies of "
           << numColumns << " columns on " << numProcs << " ranks: "
           << wallSeconds << " wall s, " << rankSeconds << " rank s in all"
           << std::endl;

  // compare.py reads the keyed line; the others record what was timed
  if (rank == 0)
    {
      std::ofstream timingFile("outTestHXOrthoEFEPolarized");
      timingFile << std::setprecision(6);
      timingFile << "case " << paramFileName << ", " << numTimedApplies
                 << " applies of " << numColumns << " columns, "
                 << numProcs << " ranks\n";
      // one benchmark file per device kind holds every case and
      // architecture, so the key names both: HXFe<case>.json -> <case>
      const std::string caseName =
        paramFileName.substr(4, paramFileName.size() - 9);
#if defined(DFTEFE_TEST_HX_ON_DEVICE) && defined(DFTEFE_WITH_DEVICE_NVIDIA)
      const std::string architecture = "nvidia";
#elif defined(DFTEFE_TEST_HX_ON_DEVICE) && defined(DFTEFE_WITH_DEVICE_AMD)
      const std::string architecture = "amd";
#elif defined(DFTEFE_TEST_HX_ON_DEVICE) && defined(DFTEFE_WITH_DEVICE_INTEL)
      const std::string architecture = "intel";
#elif defined(__x86_64__)
      const std::string architecture = "x86_64";
#elif defined(__aarch64__)
      const std::string architecture = "aarch64";
#else
      const std::string architecture = "unknown";
#endif
      if (memorySpace == Host)
        timingFile << "HXRankSeconds " << caseName << " " << architecture
                   << ": " << rankSeconds << "\n";
      else
        timingFile << "HXGPUSeconds " << caseName << " " << architecture
                   << ": " << rankSeconds << "\n";
    }

  // run test
  bool testPass = false;

  // eigenvalue errors reach 1e-3 on these cubic cells (t2g and eg differ);
  // the residual is first order where the eigenvalue is second, so its
  // tolerance is about the square root (all electron 4s tail: 0.027)
  const double eigenvalueTolerance = 2e-3;
  const double residualTolerance   = 5e-2;
  const double normFloor           = 1e-8;

  bool eigenvaluesMatch  = true;
  bool residualsAreSmall = true;
  bool normsAreNonZero   = true;

  rootCout << "s n l m | reference eps | Rayleigh quotient | relative eps "
              "error | relative residual" << std::endl;
  for (size_type s = 0; s < numSpacesS; s++)
    for (size_type j = 0; j < numOrbitals; j++)
      {
        const size_type column = s * numOrbitals + j;
        if (psiMPsi[column] < normFloor)
          {
            normsAreNonZero = false;
            rootCout << s << " " << orbitalN[j] << " " << orbitalL[j] << " "
                     << orbitalM[j] << " | norm " << psiMPsi[column]
                     << " is below the floor" << std::endl;
            continue;
          }

        const double eps   = referenceEigenvalues[column];
        const double scale = std::max(1.0, std::abs(eps));
        const double rayleighQuotient = psiHPsi[column] / psiMPsi[column];
        const double eigenvalueError =
          std::abs(rayleighQuotient - eps) / scale;
        const double residualNorm =
          std::sqrt(std::abs(residualDot[column]) / psiMPsi[column]) / scale;

        if (eigenvalueError > eigenvalueTolerance)
          eigenvaluesMatch = false;
        if (residualNorm > residualTolerance)
          residualsAreSmall = false;

        rootCout << s << " " << orbitalN[j] << " " << orbitalL[j] << " "
                 << orbitalM[j] << " | " << eps << " | " << rayleighQuotient
                 << " | " << eigenvalueError << " | " << residualNorm
                 << std::endl;
      }

  if (eigenvaluesMatch && residualsAreSmall && normsAreNonZero)
    testPass = true;

  rootCout << " eigenvalues match: " << eigenvaluesMatch
           << ", residuals small: " << residualsAreSmall
           << ", norms nonzero: " << normsAreNonZero << std::endl;
  rootCout << " test status = " << testPass << std::endl;

  // gracefully end MPI

  int mpiFinalFlag = 0;
  utils::mpi::MPIFinalized(&mpiFinalFlag);
  if (!mpiFinalFlag)
    {
      utils::mpi::MPIFinalize();
    }

  return testPass ? 0 : 1;
}
