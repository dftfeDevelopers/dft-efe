# Unit tests for src/utils. The sources stay in src/ beside this file; only
# the listfile moved up, so add_subdirectory() can reach it.

add_dftefe_unit_test(NAME TestCubicSplineTK
                     SOURCE src/TestCubicSplineTK.cpp
                     LIBS dft-efe-utils
                     RANKS 1
                     DATA src/RadialFunction
                     LABELS unit fast cpu serial utils)

add_dftefe_unit_test(NAME TestOptimizedIndexSet
                     SOURCE src/TestOptimizedIndexSet.cpp
                     LIBS dft-efe-utils
                     RANKS 1
                     LABELS unit fast cpu serial utils)

# Three targets were exercised at two rank counts under ReFrame, which is
# what makes partition independence structural rather than a separate test.
foreach(ranks 4 8)
  add_dftefe_unit_test(NAME TestMPIRequestersNBX
                       SOURCE src/TestMPIRequestersNBX.cpp
                       LIBS dft-efe-utils
                       RANKS ${ranks}
                       TEST_NAME TestMPIRequestersNBX.mpirun=${ranks}
                       LABELS unit fast cpu parallel utils)

  add_dftefe_unit_test(NAME TestMPIPatternP2PGhostData
                       SOURCE src/TestMPIPatternP2PGhostData.cpp
                       LIBS dft-efe-utils
                       RANKS ${ranks}
                       TEST_NAME TestMPIPatternP2PGhostData.mpirun=${ranks}
                       LABELS unit fast cpu parallel utils)

  add_dftefe_unit_test(NAME TestMPIPatternP2PTargetData
                       SOURCE src/TestMPIPatternP2PTargetData.cpp
                       LIBS dft-efe-utils
                       RANKS ${ranks}
                       TEST_NAME TestMPIPatternP2PTargetData.mpirun=${ranks}
                       LABELS unit fast cpu parallel utils)
endforeach()

# These four are built by the ReFrame CMakeLists but have no .py file, so
# they have been compiled and never run.
add_dftefe_unit_test(NAME TestMPIPatternP2PGhostDataPermute
                     SOURCE src/TestMPIPatternP2PGhostDataPermute.cpp
                     LIBS dft-efe-utils
                     RANKS 4
                     LABELS unit fast cpu parallel utils)

add_dftefe_unit_test(NAME TestMPIPatternP2PGhostDataPermuteSomeZeroLocalIds
                     SOURCE
                       src/TestMPIPatternP2PGhostDataPermuteSomeZeroLocalIds.cpp
                     LIBS dft-efe-utils
                     RANKS 4
                     LABELS unit fast cpu parallel utils)

add_dftefe_unit_test(
  NAME TestMPIPatternP2PGhostDataPermuteSomeZeroLocalIdsComposite
  SOURCE
    src/TestMPIPatternP2PGhostDataPermuteSomeZeroLocalIdsComposite.cpp
  LIBS dft-efe-utils
  RANKS 4
  LABELS unit fast cpu parallel utils)

add_dftefe_unit_test(
  NAME TestMPIPatternP2PTargetDataPermuteSomeZeroLocalIdsComposite
  SOURCE
    src/TestMPIPatternP2PTargetDataPermuteSomeZeroLocalIdsComposite.cpp
  LIBS dft-efe-utils
  RANKS 4
  LABELS unit fast cpu parallel utils)

add_dftefe_unit_test(NAME TestMPICommunicatorP2PUpdateGhosts
                     SOURCE src/TestMPICommunicatorP2PUpdateGhosts.cpp
                     LIBS dft-efe-utils
                     RANKS 4
                     LABELS unit fast cpu parallel utils)

# Both of these sit inside if(ENABLE_GPU) in the ReFrame listfile.
# TestMPICommunicatorP2PAccumulateAdd.py tags itself arch cpu, which the
# build contradicts, so it is labelled gpu here.
add_dftefe_unit_test(NAME TestMPICommunicatorP2PAccumulateAdd
                     SOURCE src/TestMPICommunicatorP2PAccumulateAdd.cpp
                     LIBS dft-efe-utils
                     RANKS 4
                     GPU
                     LABELS unit fast gpu parallel utils)

add_dftefe_unit_test(NAME TestMPICommunicatorP2PUpdateGhostsDevice
                     SOURCE src/TestMPICommunicatorP2PUpdateGhostsDevice.cpp
                     LIBS dft-efe-utils
                     RANKS 2
                     GPU
                     LABELS unit fast gpu parallel utils)
