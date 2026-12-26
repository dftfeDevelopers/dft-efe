# Registration helpers for the dft-efe test suite.
#
# add_dftefe_unit_test(NAME <target> SOURCE <file.cpp> LIBS <targets...>
#                      RANKS <n> LABELS <label...> [GPU] [MPI]
#                      [TEST_NAME <name>] [DATA <file...>]
#                      [BENCHMARK <file> OUTPUT <file> [KEY <string>]
#                       [TOLERANCE <t>] [NORM L1|L2|inf|point] [RELATIVE]])
#
# Builds the executable once per NAME and registers one ctest entry. The
# TIMEOUT is derived from the speed label rather than passed in, so a test
# that outgrows its tier fails instead of slowing every run from then on.
#
# Every test runs in its own working directory, emptied immediately before
# the run by RunDftefeTest.cmake. Several of these tests use the filesystem
# to exchange data between ranks, writing a fixed name into the current
# directory: sharing one directory would make concurrent tests overwrite
# each other, and keeping a directory between runs would let a stale file
# from a previous run be read as current. DATA files are copied in after the
# clean, which is how a test that reads an input by relative path finds it.
#
# DFTEFE_TEST_MPI_RANK_LIMIT caps the rank count a test may ask for. A test
# above the cap is still built, so it keeps compiling, but no ctest entry is
# made for it: a machine that cannot start that many ranks then reports
# nothing rather than a failure about itself. This
# is deal.II's TEST_MPI_RANK_LIMIT, which dft-fe inherits through
# DEAL_II_PICKUP_TESTS, and like it the cap is a configure time setting:
# raising it needs a reconfigure, and until then those ranks go untested.

include_guard(GLOBAL)

# The tests read their input files through getenv("DFTEFE_PATH") at run
# time. Checking it here means a bad setting is reported once, now, rather
# than by every test after it has built its mesh and solved its problem.
if(NOT DEFINED ENV{DFTEFE_PATH})
  message(FATAL_ERROR
          "BUILD_TESTS is ON but DFTEFE_PATH is not set in the environment. "
          "The tests locate their input files through it at run time. "
          "Set it to the root of this source tree: "
          "export DFTEFE_PATH=${CMAKE_SOURCE_DIR}")
endif()

set(dftefePathEnv "$ENV{DFTEFE_PATH}")
if(NOT IS_DIRECTORY "${dftefePathEnv}")
  message(FATAL_ERROR
          "DFTEFE_PATH is set to \"${dftefePathEnv}\", which is not a "
          "directory. Set it to the root of this source tree: "
          "export DFTEFE_PATH=${CMAKE_SOURCE_DIR}")
endif()

# A path that exists but points somewhere else is the worse failure: the
# tests would read input files from a different checkout than the one being
# built, and silently test the wrong thing.
if(NOT EXISTS "${dftefePathEnv}/test/cmake/RunDftefeTest.cmake")
  message(FATAL_ERROR
          "DFTEFE_PATH is set to \"${dftefePathEnv}\", which is not a "
          "dft-efe source tree: test/cmake/RunDftefeTest.cmake is not there. "
          "Set it to: export DFTEFE_PATH=${CMAKE_SOURCE_DIR}")
endif()

get_filename_component(dftefePathReal "${dftefePathEnv}" REALPATH)
get_filename_component(dftefeSourceReal "${CMAKE_SOURCE_DIR}" REALPATH)
if(NOT dftefePathReal STREQUAL dftefeSourceReal)
  message(WARNING
          "DFTEFE_PATH (${dftefePathReal}) is a different tree from the one "
          "being built (${dftefeSourceReal}). The tests will read their "
          "input files from DFTEFE_PATH.")
endif()

set(DFTEFE_TEST_DRIVER ${CMAKE_CURRENT_LIST_DIR}/RunDftefeTest.cmake)
set(DFTEFE_SYSTEM_TEST_DRIVER
    ${CMAKE_CURRENT_LIST_DIR}/RunDftefeSystemTest.cmake)
set(DFTEFE_SYSTEM_TEST_COMPARE ${CMAKE_CURRENT_LIST_DIR}/../compare.py)

# The name the driver writes under Output/writeSummary. One place, so a
# rename in src/ does not have to be chased through every case.
set(DFTEFE_SYSTEM_TEST_SUMMARY dftefe_summary.json)

set(DFTEFE_TEST_MPI_LAUNCHER "${MPIEXEC_EXECUTABLE}" CACHE STRING
    "Launcher used to start MPI tests (srun, mpirun, mpiexec)")
set(DFTEFE_TEST_MPI_NUMPROC_FLAG "${MPIEXEC_NUMPROC_FLAG}" CACHE STRING
    "Flag preceding the rank count for DFTEFE_TEST_MPI_LAUNCHER")

set(DFTEFE_TEST_MPI_RANK_LIMIT 0 CACHE STRING
    "Largest rank count to register; 0, the default, means no limit")

function(add_dftefe_unit_test)
  set(options GPU MPI RELATIVE)
  set(oneValueArgs NAME SOURCE RANKS TEST_NAME
                   BENCHMARK OUTPUT KEY TOLERANCE NORM)
  set(multiValueArgs LIBS LABELS DATA)
  cmake_parse_arguments(T "${options}" "${oneValueArgs}" "${multiValueArgs}"
                        ${ARGN})

  if(NOT T_NAME)
    message(FATAL_ERROR "add_dftefe_unit_test: NAME is required")
  endif()
  if(NOT T_SOURCE)
    message(FATAL_ERROR "add_dftefe_unit_test(${T_NAME}): SOURCE is required")
  endif()
  if(NOT T_RANKS)
    set(T_RANKS 1)
  endif()
  if(NOT T_TEST_NAME)
    set(T_TEST_NAME ${T_NAME})
  endif()

  # A test that writes a value and names the benchmark holding the expected
  # one is checked against it. Without BENCHMARK the only verdict is the
  # exit status, which is all several of these have ever had.
  if(T_BENCHMARK)
    if(NOT T_OUTPUT)
      message(FATAL_ERROR
              "add_dftefe_unit_test(${T_TEST_NAME}): BENCHMARK needs OUTPUT, "
              "the file the test writes its value to.")
    endif()
    if(NOT T_KEY)
      set(T_KEY "Values:")
    endif()
    if(NOT T_TOLERANCE)
      set(T_TOLERANCE 1e-9)
    endif()
    if(NOT T_NORM)
      set(T_NORM inf)
    endif()

    find_package(Python3 QUIET COMPONENTS Interpreter)
    if(NOT Python3_Interpreter_FOUND)
      message(FATAL_ERROR
              "add_dftefe_unit_test(${T_TEST_NAME}): BENCHMARK needs a "
              "Python 3 interpreter for test/compare.py. Pass "
              "-DPython3_EXECUTABLE=<path>.")
    endif()
    if(NOT EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/${T_BENCHMARK})
      message(FATAL_ERROR
              "add_dftefe_unit_test(${T_TEST_NAME}): no benchmark at "
              "${CMAKE_CURRENT_SOURCE_DIR}/${T_BENCHMARK}")
    endif()

    # read from the source tree rather than staged, since file(COPY) drops
    # the directory part and would leave the comparison looking for it
    set(compare "${Python3_EXECUTABLE}|${DFTEFE_SYSTEM_TEST_COMPARE}")
    set(compare "${compare}|--reference")
    set(compare "${compare}|${CMAKE_CURRENT_SOURCE_DIR}/${T_BENCHMARK}")
    set(compare "${compare}|--produced|${T_OUTPUT}")
    set(compare "${compare}|--key|${T_KEY}")
    set(compare "${compare}|--tolerance|${T_TOLERANCE}")
    set(compare "${compare}|--norm|${T_NORM}")
    if(T_RELATIVE)
      set(compare "${compare}|--relative")
    endif()
  else()
    set(compare "")
  endif()

  # A GPU test is not built at all on a CPU configure, so the target list
  # stays in step with what ENABLE_GPU actually produced.
  if(T_GPU AND NOT ENABLE_GPU)
    return()
  endif()

  # MPI marks a test that does not build without MPI, which is separate from
  # the rank count: several link MPI but have only ever been run on one rank.
  # Running a multi rank test on one rank instead would report a pass for a
  # case that never tested anything, so that is skipped rather than demoted.
  if((T_MPI OR T_RANKS GREATER 1) AND NOT ENABLE_MPI)
    return()
  endif()

  if(NOT TARGET ${T_NAME})
    add_executable(${T_NAME} ${T_SOURCE})
    target_link_libraries(${T_NAME} PUBLIC ${T_LIBS})
    target_include_directories(${T_NAME} PUBLIC ${PROJECT_SOURCE_DIR}/src)
  endif()

  # One target per module, so a change confined to src/<module> can be
  # tested without building the rest of the tree: make dftefe-test-<module>
  # builds that module's tests and only the libraries they link.
  get_filename_component(dftefe_module ${CMAKE_CURRENT_SOURCE_DIR} NAME)
  if(NOT TARGET dftefe-test-${dftefe_module})
    add_custom_target(dftefe-test-${dftefe_module})
  endif()
  add_dependencies(dftefe-test-${dftefe_module} ${T_NAME})

  set(workdir ${CMAKE_CURRENT_BINARY_DIR}/${T_TEST_NAME}.dir)

  set(datapaths "")
  foreach(datafile ${T_DATA})
    list(APPEND datapaths ${CMAKE_CURRENT_SOURCE_DIR}/${datafile})
  endforeach()
  string(REPLACE ";" "|" datapaths "${datapaths}")

  if(T_RANKS GREATER 1)
    if(NOT DFTEFE_TEST_MPI_LAUNCHER)
      message(FATAL_ERROR
              "add_dftefe_unit_test(${T_TEST_NAME}): RANKS=${T_RANKS} needs "
              "DFTEFE_TEST_MPI_LAUNCHER, which find_package(MPI) did not set. "
              "Pass -DDFTEFE_TEST_MPI_LAUNCHER=srun (or mpirun).")
    endif()
    set(command ${DFTEFE_TEST_MPI_LAUNCHER}
                ${DFTEFE_TEST_MPI_NUMPROC_FLAG} ${T_RANKS}
                $<TARGET_FILE:${T_NAME}>)
  else()
    set(command $<TARGET_FILE:${T_NAME}>)
  endif()
  string(REPLACE ";" "|" command "${command}")

  # A test wanting more ranks than the machine permits is built, so it goes
  # on compiling, but not registered: its failure would be about the
  # allocation and not the code. Zero, the default, means no limit.
  if(DFTEFE_TEST_MPI_RANK_LIMIT GREATER 0 AND
     T_RANKS GREATER DFTEFE_TEST_MPI_RANK_LIMIT)
    return()
  endif()

  # ctest's own working directory is the parent, never ${workdir}, which the
  # driver deletes before the run.
  add_test(NAME ${T_TEST_NAME}
           COMMAND ${CMAKE_COMMAND}
                   "-DDFTEFE_WORKDIR=${workdir}"
                   "-DDFTEFE_DATA=${datapaths}"
                   "-DDFTEFE_CMD=${command}"
                   "-DDFTEFE_COMPARE_CMD=${compare}"
                   "-DDFTEFE_RANKS=${T_RANKS}"
                   -P ${DFTEFE_TEST_DRIVER}
           WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR})

  if("slow" IN_LIST T_LABELS)
    set(timeout 3600)
  elseif("medium" IN_LIST T_LABELS)
    set(timeout 600)
  elseif("fast" IN_LIST T_LABELS)
    set(timeout 60)
  else()
    message(FATAL_ERROR
            "add_dftefe_unit_test(${T_TEST_NAME}): LABELS must carry exactly "
            "one of fast, medium, slow -- the label is the time budget.")
  endif()

  # deal.II is built without TBB and otherwise sizes its thread pool to
  # every core of the node, which the unbound ranks of a test then fight
  # over; dft-efe's own main sets the same limit in code
  set_tests_properties(${T_TEST_NAME} PROPERTIES
                       LABELS "${T_LABELS}"
                       PROCESSORS ${T_RANKS}
                       TIMEOUT ${timeout}
                       ENVIRONMENT "DEAL_II_NUM_THREADS=1;DFTEFE_PATH=${dftefePathEnv}"
                       SKIP_REGULAR_EXPRESSION "DFTEFE_TEST_SKIPPED")
endfunction()

# add_dftefe_system_test(NAME <name> CASE_DIR <dir> RANKS <n...>
#                        LABELS <label...> [PARAM <file.json>]
#                        [SUMMARY <file.json>] [TOLERANCE <ha>]
#                        [DATA <file...>] [GPU])
#
# GPU registers the case on the device instead: <name>Device.mpirun=<n>,
# skipped unless ENABLE_GPU, running the staged param.json with
# Mode/memorySpace rewritten to device. A CPU and a GPU run of one case are
# two registrations of one param.json, never two copies of it.
#
# DATA names files outside the case directory, relative to the calling
# listfile, staged beside the case's own; so a case can share large data
# with another test instead of carrying a copy.
#
# Registers one ctest entry per rank count, named <name>.mpirun=<n>, each
# comparing the run's summary against the one CASE_DIR/reference.json.
# The answer is a property of the case, not of how it is run: CPU and GPU
# runs of one case agree to 3e-11 Ha with the same SCF iteration count, so
# every rank count and both architectures check against the same file.
# All of these drive the one dft-efe executable on a parameter file, so
# nothing here compiles.
function(add_dftefe_system_test)
  set(oneValueArgs NAME CASE_DIR PARAM SUMMARY TOLERANCE)
  set(multiValueArgs RANKS LABELS DATA)
  cmake_parse_arguments(S "GPU" "${oneValueArgs}" "${multiValueArgs}"
                        ${ARGN})

  if(NOT S_NAME)
    message(FATAL_ERROR "add_dftefe_system_test: NAME is required")
  endif()
  if(S_GPU AND NOT ENABLE_GPU)
    return()
  endif()
  if(NOT S_CASE_DIR)
    message(FATAL_ERROR
            "add_dftefe_system_test(${S_NAME}): CASE_DIR is required")
  endif()
  if(NOT S_RANKS)
    set(S_RANKS 1)
  endif()
  if(NOT S_PARAM)
    set(S_PARAM param.json)
  endif()
  if(NOT S_SUMMARY)
    set(S_SUMMARY ${DFTEFE_SYSTEM_TEST_SUMMARY})
  endif()
  if(NOT S_TOLERANCE)
    set(S_TOLERANCE 1e-8)
  endif()

  if("slow" IN_LIST S_LABELS)
    set(timeout 3600)
  elseif("medium" IN_LIST S_LABELS)
    set(timeout 600)
  elseif("fast" IN_LIST S_LABELS)
    set(timeout 60)
  else()
    message(FATAL_ERROR
            "add_dftefe_system_test(${S_NAME}): LABELS must carry exactly "
            "one of fast, medium, slow -- the label is the time budget.")
  endif()

  set(casedir ${CMAKE_CURRENT_SOURCE_DIR}/${S_CASE_DIR})
  if(NOT EXISTS ${casedir}/${S_PARAM})
    message(FATAL_ERROR
            "add_dftefe_system_test(${S_NAME}): no ${S_PARAM} in ${casedir}")
  endif()

  set(datapaths "")
  foreach(datafile ${S_DATA})
    if(NOT EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/${datafile})
      message(FATAL_ERROR
              "add_dftefe_system_test(${S_NAME}): no DATA file ${datafile}")
    endif()
    list(APPEND datapaths ${CMAKE_CURRENT_SOURCE_DIR}/${datafile})
  endforeach()
  string(REPLACE ";" "|" datapaths "${datapaths}")

  find_package(Python3 QUIET COMPONENTS Interpreter)
  if(NOT Python3_Interpreter_FOUND)
    message(FATAL_ERROR
            "add_dftefe_system_test(${S_NAME}): the reference comparison is "
            "test/compare.py and no Python 3 interpreter was found. Pass "
            "-DPython3_EXECUTABLE=<path>.")
  endif()

  foreach(ranks ${S_RANKS})
    if(ranks GREATER 1 AND NOT ENABLE_MPI)
      continue()
    endif()

    # Dropped for the reason given in add_dftefe_unit_test, one rank count
    # at a time, because here each rank count is its own registered test.
    if(DFTEFE_TEST_MPI_RANK_LIMIT GREATER 0 AND
       ranks GREATER DFTEFE_TEST_MPI_RANK_LIMIT)
      continue()
    endif()

    set(reference ${casedir}/reference.json)
    if(S_GPU)
      set(testname ${S_NAME}Device.mpirun=${ranks})
      set(memorySpace device)
    else()
      set(testname ${S_NAME}.mpirun=${ranks})
      set(memorySpace "")
    endif()

    if(ranks GREATER 1)
      if(NOT DFTEFE_TEST_MPI_LAUNCHER)
        message(FATAL_ERROR
                "add_dftefe_system_test(${testname}): RANKS=${ranks} needs "
                "DFTEFE_TEST_MPI_LAUNCHER, which find_package(MPI) did not "
                "set. Pass -DDFTEFE_TEST_MPI_LAUNCHER=srun (or mpirun).")
      endif()
      set(command ${DFTEFE_TEST_MPI_LAUNCHER}
                  ${DFTEFE_TEST_MPI_NUMPROC_FLAG} ${ranks}
                  $<TARGET_FILE:dft-efe> ${S_PARAM})
    else()
      set(command $<TARGET_FILE:dft-efe> ${S_PARAM})
    endif()
    string(REPLACE ";" "|" command "${command}")

    add_test(NAME ${testname}
             COMMAND ${CMAKE_COMMAND}
                     "-DDFTEFE_WORKDIR=${CMAKE_CURRENT_BINARY_DIR}/${testname}.dir"
                     "-DDFTEFE_CASE_DIR=${casedir}"
                     "-DDFTEFE_DATA=${datapaths}"
                     "-DDFTEFE_REFERENCE=${reference}"
                     "-DDFTEFE_MEMORY_SPACE=${memorySpace}"
                     "-DDFTEFE_PARAM=${S_PARAM}"
                     "-DDFTEFE_SUMMARY=${S_SUMMARY}"
                     "-DDFTEFE_TOLERANCE=${S_TOLERANCE}"
                     "-DDFTEFE_COMPARE=${DFTEFE_SYSTEM_TEST_COMPARE}"
                     "-DDFTEFE_PYTHON=${Python3_EXECUTABLE}"
                     "-DDFTEFE_CMD=${command}"
                     "-DDFTEFE_RANKS=${ranks}"
                     -P ${DFTEFE_SYSTEM_TEST_DRIVER}
             WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR})

    set_tests_properties(${testname} PROPERTIES
                         LABELS "${S_LABELS}"
                         PROCESSORS ${ranks}
                         TIMEOUT ${timeout}
                         ENVIRONMENT "DEAL_II_NUM_THREADS=1;DFTEFE_PATH=${dftefePathEnv}"
                         SKIP_REGULAR_EXPRESSION "DFTEFE_TEST_SKIPPED")
  endforeach()
endfunction()
