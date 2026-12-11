# Unit tests for src/basis. Sources stay in src/ beside this file.
#
# Every test source in src/ is registered here. Their add_executable lines
# were commented out in the ReFrame listfile; the rank counts and labels
# below come from each test's own .py, and the sources with no .py are read
# as serial because they call no MPI at all.
#
# Six of these read their atom data through $DFTEFE_PATH/test/basis/src/
# only after a fix made here: they had a path to a different machine
# hardcoded, which is the likeliest reason they were parked.

foreach(target TestAdaptiveQuad
               TestBasisStorageSerialTria
               TestInhomogeneousConstraintMatrix
               TestInterpolateWithBasisGradient
               TestTriangulationDealiiSerial)
  add_dftefe_unit_test(NAME ${target}
                       SOURCE src/${target}.cpp
                       LIBS dft-efe-basis dft-efe-utils dft-efe-quadrature
                            dft-efe-linalg dft-efe-atoms
                       RANKS 1
                       LABELS unit fast cpu serial basis)
endforeach()

# These resolve their data through $DFTEFE_PATH, so they take no DATA.
foreach(target TestHomogeneousConstraintMatrix
               TestDealiiAffineConstMemAfterCopy
               TestComputeFEMatrices
               TestCFEOverlapMatrix
               TestClassicalEnrichmentIdsMPICommunication
               TestOrthoEFEOverlapMatrix
               TestEnrichmentBasisManager
               TestOrthoEnrichmentBasisManager
               TestGenerateMesh
               TestBasisDataStorageMemOpt)
  add_dftefe_unit_test(NAME ${target}
                       SOURCE src/${target}.cpp
                       LIBS dft-efe-basis dft-efe-utils dft-efe-quadrature
                            dft-efe-linalg dft-efe-atoms
                       RANKS 2
                       LABELS unit fast cpu parallel basis)
endforeach()

# These open their input by a bare name, so it has to be staged beside them.
add_dftefe_unit_test(NAME TestAtomIdsPartitionSerial
                     SOURCE src/TestAtomIdsPartitionSerial.cpp
                     LIBS dft-efe-basis dft-efe-utils dft-efe-quadrature
                          dft-efe-linalg dft-efe-atoms
                     RANKS 2
                     DATA src/AtomData.in src/smeared_charge.json
                     LABELS unit fast cpu parallel basis)

add_dftefe_unit_test(NAME TestEnrichmentIdsPartitionSerial
                     SOURCE src/TestEnrichmentIdsPartitionSerial.cpp
                     LIBS dft-efe-basis dft-efe-utils dft-efe-quadrature
                          dft-efe-linalg dft-efe-atoms
                     RANKS 2
                     DATA src/AtomData.in src/smeared_charge.json
                     LABELS unit fast cpu parallel basis)

add_dftefe_unit_test(NAME TestAtomCenterNonLocalOpContextFE
                     SOURCE src/TestAtomCenterNonLocalOpContextFE.cpp
                     LIBS dft-efe-basis dft-efe-utils dft-efe-quadrature
                          dft-efe-linalg dft-efe-atoms
                     RANKS 2
                     DATA src/Cu.upf
                     LABELS unit fast cpu parallel basis)

# The partitioners run at two rank counts, as the utils patterns do, so a
# result that holds for one decomposition only fails at the other.
foreach(ranks 4 8)
  add_dftefe_unit_test(NAME TestAtomIdsPartitionParallel
                       SOURCE src/TestAtomIdsPartitionParallel.cpp
                       LIBS dft-efe-basis dft-efe-utils dft-efe-quadrature
                            dft-efe-linalg dft-efe-atoms
                       RANKS ${ranks}
                       TEST_NAME TestAtomIdsPartitionParallel.mpirun=${ranks}
                       DATA src/AtomData.in src/smeared_charge.json
                       LABELS unit fast cpu parallel basis)

  # The two partitioner runs are separate tests so that a break in one says
  # whether it is the periodic path or the plain one.
  add_dftefe_unit_test(NAME TestEnrichmentIdsPartitionNonPeriodic
                       SOURCE src/TestEnrichmentIdsPartitionNonPeriodic.cpp
                       LIBS dft-efe-basis dft-efe-utils dft-efe-quadrature
                            dft-efe-linalg dft-efe-atoms
                       RANKS ${ranks}
                       TEST_NAME
                         TestEnrichmentIdsPartitionNonPeriodic.mpirun=${ranks}
                       DATA src/pseudodojo.C.json src/AtomData.in
                       LABELS unit fast cpu parallel basis)

  add_dftefe_unit_test(NAME TestEnrichmentIdsPartitionPeriodic
                       SOURCE src/TestEnrichmentIdsPartitionPeriodic.cpp
                       LIBS dft-efe-basis dft-efe-utils dft-efe-quadrature
                            dft-efe-linalg dft-efe-atoms
                       RANKS ${ranks}
                       TEST_NAME
                         TestEnrichmentIdsPartitionPeriodic.mpirun=${ranks}
                       DATA src/pseudodojo.C.json src/AtomData.in
                       LABELS unit fast cpu parallel basis)
endforeach()
