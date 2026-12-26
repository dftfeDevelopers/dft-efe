// What is tested: the Kohn-Sham operator apply HX on an orthogonalized
// enriched basis for an isolated Fe atom, with H fixed by a reference
// density and X a known reference orbital, spin unpolarized. The case is
// the one param file staged beside the executable: all electron
// (HXFeAllElectron.json) or pseudopotential (HXFePSPUnpolarized.json); the
// spin polarized case is TestHXOrthoEFEPolarized. Built with
// DFTEFE_TEST_HX_ON_DEVICE, H and X live on the GPU; otherwise on the CPU.
//
// The density, orbitals and eigenvalues come from an independent radial
// Kohn-Sham solver, so no dftefe result is compared with another. Only the
// basis and the Hamiltonian components are built; there is no ground state
// setup and no linear solve. X is written down: the enrichment N^O_j is
// psi_j minus its classical component Pi_c psi_j, so psi_j has coefficient
// one on N^O_j and the coefficients of Pi_c psi_j on the classical dofs.
// What the enrichment does not hold, its cutoff tail, is added as its
// classical nodal interpolant.

// Passes if: for every occupied orbital, the Rayleigh quotient
// X.HX / X.MX lies within eigenvalueTolerance of the radial eigenvalue eps,
// and the residual (HX - eps MX), measured in the approximate inverse
// overlap the eigensolver uses and divided by ||X||_M, is below
// residualTolerance; both are relative to max(1, |eps|). X.MX must exceed a
// floor, or neither check means anything.
//
// Timing: wall seconds times ranks of 100 HX applies on the CPU (rank
// seconds), or of 500 on the GPU (GPU seconds, one GPU per rank), written
// to outTestHXOrthoEFEUnpolarized under a key naming the case and the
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
#include <ksdft/ElectrostaticLocalFE.h>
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
#include <utils/PointChargePotentialFunction.h>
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

  // each registration stages exactly one of these, which names the case
  const std::vector<std::string> paramFileNames{"HXFeAllElectron.json",
                                                "HXFePSPUnpolarized.json"};
  std::string paramFileName      = "";
  size_type   numParamFilesFound = 0;
  for (const std::string &name : paramFileNames)
    if (std::ifstream(name).good())
      {
        paramFileName = name;
        numParamFilesFound++;
      }
  utils::throwException(numParamFilesFound == 1,
                        "Exactly one of HXFeAllElectron.json and "
                        "HXFePSPUnpolarized.json must be in the working "
                        "directory.");
  rootCout << " Entering test HX on Fe reference data, case " << paramFileName
           << std::endl;

  // the parameters are read as the dft-efe driver reads them, the data
  // files being staged in the working directory
  const std::string baseDirectory = ".";
  utils::JsonReader json(paramFileName);

  const std::string calculationType = json.getString("Mode/calculationType");
  const std::string spinModeName    = json.getString("Mode/spinMode");
  const std::string referenceFileName =
    json.getString("HXTest/referenceFile");

  utils::throwException(calculationType == "ae" || calculationType == "psp",
                        "\"Mode/calculationType\" must be ae or psp.");
  utils::throwException(spinModeName == "Unpolarized",
                        "\"Mode/spinMode\" must be Unpolarized; the polarized "
                        "case is TestHXOrthoEFEPolarized.");

  const bool            isPseudopotential = calculationType == "psp";
  const ksdft::SpinMode spinMode          = ksdft::SpinMode::Unpolarized;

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

  // read the reference radial data; layouts, slowest index first, are
  // eigVals and occupancies [1][nL][nN], eigVecsQuad [NR][1][nL][nN],
  // rhoQuad [1][NR]
  utils::JsonReader reference(referenceFileName);
  utils::throwException(reference.getInt("nspin") == 1,
                        "\"HXTest/referenceFile\" must hold one spin "
                        "channel.");

  const std::vector<double> radialPoints = reference.getDoubleArray("rQPts");
  const std::vector<double> eigVals      = reference.getDoubleArray("eigVals");
  const std::vector<double> occupancies =
    reference.getDoubleArray("occupancies");
  const std::vector<double> eigVecsQuad =
    reference.getDoubleArray("eigVecsQuad");
  const std::vector<double> rhoQuad = reference.getDoubleArray("rhoQuad");
  const std::vector<size_type> eigValsShape =
    reference.getArrayShape("eigVals");

  const size_type numRadialPoints = radialPoints.size();
  const size_type numL            = eigValsShape[1];
  const size_type numN            = eigValsShape[2];

  // with this pair the smooth cutoff is one up to the last radial point, so
  // the reference functions are not truncated
  const double radialCutoff     = radialPoints[numRadialPoints - 1];
  const double radialSmoothness = 1e6;

  atoms::SphericalHarmonicFunctions sphericalHarmonicFunc(true);

  // a shell is tested, as the enrichment reader keeps it, when it is
  // occupied beyond the reader's tolerance; all its m are tested
  size_type numOrbitals = 0;
  for (size_type l = 0; l < numL; l++)
    for (size_type n = 0; n < numN; n++)
      if (occupancies[l * numN + n] >
          atoms::AtomSphDataEnrichmentJSONDefaults::OCCUPANCY_TOL)
        numOrbitals += 2 * l + 1;

  std::vector<int> orbitalN(numOrbitals), orbitalL(numOrbitals),
    orbitalM(numOrbitals);
  size_type iOrbital = 0;
  for (size_type l = 0; l < numL; l++)
    for (size_type n = 0; n < numN; n++)
      if (occupancies[l * numN + n] >
          atoms::AtomSphDataEnrichmentJSONDefaults::OCCUPANCY_TOL)
        for (int m = -(int)l; m <= (int)l; m++)
          {
            orbitalN[iOrbital] = (int)n;
            orbitalL[iOrbital] = (int)l;
            orbitalM[iOrbital] = m;
            iOrbital++;
          }

  // column j is orbital j
  const size_type numColumns = numOrbitals;
  rootCout << "Number of occupied orbitals: " << numOrbitals << std::endl;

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
    false,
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

  // getValue is not const, so neither is the object
  atoms::SphericalDataNumerical rhoReference(std::vector<int>{0, 0, 0},
                                             radialPoints,
                                             rhoQuad,
                                             radialCutoff,
                                             radialSmoothness,
                                             sphericalHarmonicFunc);

  quadrature::QuadratureValuesContainer<double, Host> rhoTotal(
    quadRuleContainerRho, 1, 0.0);
  for (size_type iCell = 0; iCell < rhoTotal.nCells(); iCell++)
    {
      const std::vector<utils::Point> points =
        quadRuleContainerRho->getCellRealPoints(iCell);
      std::vector<double> rhoTotalCell =
        rhoReference.getValue(points, atomOrigin);
      for (size_type q = 0; q < points.size(); q++)
        rhoTotalCell[q] /= ylm00;
      rhoTotal.setCellValues<Host>(iCell, rhoTotalCell.data());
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

  // the exchange correlation reads rho; with evaluation off the
  // descriptors are returned as set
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
    std::vector<quadrature::QuadratureValuesContainer<double, Host>>{
      rhoTotal};
  rdm1.setDescriptors(densityDescriptors, {});

  using KohnShamOperator = ksdft::
    KohnShamOperatorContextFE<double, double, double, double, memorySpace, dim>;
  std::vector<KohnShamOperator::HamiltonianPtrVariant> hamiltonianComponentsVec;

  std::shared_ptr<utils::PointChargePotentialFunction>
    externalPotentialFunction = nullptr;
  std::shared_ptr<atoms::AtomSphericalDataContainer> atomSphericalDataPSP =
    nullptr;

  if (!isPseudopotential)
    {
      externalPotentialFunction =
        std::make_shared<utils::PointChargePotentialFunction>(
          atomicSystem.getAtomCoordinates(), atomicSystem.getAtomCharges());

      std::shared_ptr<ksdft::ElectrostaticLocalFE<double,
                                                  double,
                                                  double,
                                                  double,
                                                  memorySpace,
                                                  dim>>
        hamiltonianElec = std::make_shared<
          ksdft::ElectrostaticLocalFE<double,
                                      double,
                                      double,
                                      double,
                                      memorySpace,
                                      dim>>(
          atomicSystem.getAtomCoordinates(),
          atomicSystem.getAtomCharges(),
          poissonParams.rc,
          rhoTotal,
          basisSetup.getElectrostaticsBasisManager(),
          basisSetup.getElectrostaticsDataStorage(
            "TotalChargeStiffnessMatrix"),
          basisSetup.getElectrostaticsDataStorage("NuclearChargeRhs"),
          basisSetup.getElectrostaticsDataStorage("ElectronicChargeRhs"),
          basisSetup.getEigenSolveDataStorages("ElectrostaticsHamiltonian"),
          *externalPotentialFunction,
          linAlgOpContext,
          ksdft::KSDFTDefaults<memorySpace>::CELL_BATCH_SIZE,
          true,
          spinMode,
          basisSetup.getImageAtomGenerator());

      std::shared_ptr<
        ksdft::ExchangeCorrelationFE<double, double, memorySpace, dim>>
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
    }
  else
    {
      // the pseudopotential data and its nonlocal and core correction
      // fields, decided from the file as the Kohn-Sham solver decides them
      atomSphericalDataPSP =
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
    }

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
  for (size_type j = 0; j < numOrbitals; j++)
    {
      const size_type l = (size_type)orbitalL[j];
      const size_type n = (size_type)orbitalN[j];
      std::vector<double> radialValues(numRadialPoints);
      for (size_type i = 0; i < numRadialPoints; i++)
        radialValues[i] = eigVecsQuad[(i * numL + l) * numN + n];
      psiReference[j] = std::make_shared<atoms::SphericalDataNumerical>(
        std::vector<int>{orbitalN[j], orbitalL[j], orbitalM[j]},
        radialPoints,
        radialValues,
        radialCutoff,
        radialSmoothness,
        sphericalHarmonicFunc);
      referenceEigenvalues[j] = eigVals[l * numN + n];
    }

  // the enrichment of each orbital, as the basis holds it (with its cutoff),
  // and the orbital an enrichment id belongs to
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
  for (size_type k = 0; k < enrichmentData.size(); k++)
    {
      const std::vector<int> qNumbers = enrichmentData[k]->getQNumbers();
      for (size_type j = 0; j < numOrbitals; j++)
        if (qNumbers[0] == orbitalN[j] && qNumbers[1] == orbitalL[j] &&
            qNumbers[2] == orbitalM[j])
          orbitalOfLocalIdInAtom[k] = j;
      utils::throwException(orbitalOfLocalIdInAtom[k] < numOrbitals,
                            "An enrichment of the basis is not an occupied "
                            "orbital of the reference file.");
    }

  std::vector<std::shared_ptr<atoms::SphericalData>> psiEnrichment(
    numOrbitals);
  for (size_type j = 0; j < numOrbitals; j++)
    psiEnrichment[j] = eci->getAtomSphericalDataContainer()->getSphericalData(
      atomSymbol,
      "orbital",
      std::vector<int>{orbitalN[j], orbitalL[j], orbitalM[j]});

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
          const size_type j = orbitalOfLocalIdInAtom
            [eci->getEnrichmentIdsPartition()
               ->getEnrichmentIdAttribute(eci->getEnrichmentId(iCell, e))
               .localIdInAtom];
          const size_type enrichmentLocalId = basisManager->globalToLocalIndex(
            cellGlobalIds[classicalDofsPerCell + e]);
          psiCoeffsData[enrichmentLocalId * numColumns + j] = 1.0;
          for (size_type i = 0; i < classicalDofsPerCell; i++)
            psiCoeffsData[basisManager->globalToLocalIndex(cellGlobalIds[i]) *
                            numColumns +
                          j] = coeffsInCell[numEnrichmentIdsInCell * i + e];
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
          for (size_type j = 0; j < numOrbitals; j++)
            psiCoeffsData[localId * numColumns + j] +=
              psiReference[j]->getValue(nodeLocation, atomOrigin) -
              psiEnrichment[j]->getValue(nodeLocation, atomOrigin);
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
      std::ofstream timingFile("outTestHXOrthoEFEUnpolarized");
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

  rootCout << "n l m | reference eps | Rayleigh quotient | relative eps "
              "error | relative residual" << std::endl;
  for (size_type j = 0; j < numOrbitals; j++)
    {
      if (psiMPsi[j] < normFloor)
        {
          normsAreNonZero = false;
          rootCout << orbitalN[j] << " " << orbitalL[j] << " " << orbitalM[j]
                   << " | norm " << psiMPsi[j] << " is below the floor"
                   << std::endl;
          continue;
        }

      const double eps              = referenceEigenvalues[j];
      const double scale            = std::max(1.0, std::abs(eps));
      const double rayleighQuotient = psiHPsi[j] / psiMPsi[j];
      const double eigenvalueError = std::abs(rayleighQuotient - eps) / scale;
      const double residualNorm =
        std::sqrt(std::abs(residualDot[j]) / psiMPsi[j]) / scale;

      if (eigenvalueError > eigenvalueTolerance)
        eigenvaluesMatch = false;
      if (residualNorm > residualTolerance)
        residualsAreSmall = false;

      rootCout << orbitalN[j] << " " << orbitalL[j] << " " << orbitalM[j]
               << " | " << eps << " | " << rayleighQuotient << " | "
               << eigenvalueError << " | " << residualNorm << std::endl;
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
