# Driver for one dft-efe test. Empties the working directory, stages the
# input files, runs the command there, and forwards its exit status.
#
#   cmake -DDFTEFE_WORKDIR=<dir> -DDFTEFE_DATA=<paths> -DDFTEFE_CMD=<argv>
#         -P RunDftefeTest.cmake
#
# DFTEFE_DATA and DFTEFE_CMD are pipe separated, because a semicolon
# separated list passed through -D would arrive as several arguments.

if(NOT DFTEFE_WORKDIR)
  message(FATAL_ERROR "RunDftefeTest: DFTEFE_WORKDIR is required")
endif()
if(NOT DFTEFE_CMD)
  message(FATAL_ERROR "RunDftefeTest: DFTEFE_CMD is required")
endif()

# A test asking for more ranks than the allocation holds would fail in the
# launcher, which says nothing about the code. The token below is what
# SKIP_REGULAR_EXPRESSION on the test looks for.
if(DFTEFE_RANKS)
  set(allocated 0)
  if(DEFINED ENV{SLURM_NTASKS})
    set(allocated $ENV{SLURM_NTASKS})
  elseif(DEFINED ENV{SLURM_NPROCS})
    set(allocated $ENV{SLURM_NPROCS})
  elseif(DEFINED ENV{SLURM_JOB_NUM_NODES} AND
         DEFINED ENV{SLURM_NTASKS_PER_NODE})
    math(EXPR allocated
         "$ENV{SLURM_JOB_NUM_NODES} * $ENV{SLURM_NTASKS_PER_NODE}")
  endif()
  if(allocated GREATER 0 AND DFTEFE_RANKS GREATER allocated)
    message("DFTEFE_TEST_SKIPPED: needs ${DFTEFE_RANKS} ranks, "
            "the allocation holds ${allocated}")
    return()
  endif()
endif()

# The test itself reads its input files through getenv("DFTEFE_PATH"), and
# only finds out well into the run. Checking before the launch turns that
# into an immediate failure that names the cause. Checked after the skip
# above, so a test that would not have run does not fail on it.
if(NOT DEFINED ENV{DFTEFE_PATH})
  message(FATAL_ERROR
          "DFTEFE_PATH is not set in the environment this test runs in. "
          "The test reads its input files through it. Export it before "
          "running ctest, including inside a batch script or allocation.")
endif()
if(NOT IS_DIRECTORY "$ENV{DFTEFE_PATH}")
  message(FATAL_ERROR
          "DFTEFE_PATH is set to \"$ENV{DFTEFE_PATH}\", which is not a "
          "directory.")
endif()
if(NOT EXISTS "$ENV{DFTEFE_PATH}/test/cmake/RunDftefeTest.cmake")
  message(FATAL_ERROR
          "DFTEFE_PATH is set to \"$ENV{DFTEFE_PATH}\", which is not a "
          "dft-efe source tree.")
endif()

# The directory is emptied recursively, so refuse anything that is not one
# of the per test directories the helper macro names.
if(NOT DFTEFE_WORKDIR MATCHES "\\.dir$")
  message(FATAL_ERROR
          "RunDftefeTest: refusing to clean \"${DFTEFE_WORKDIR}\", which is "
          "not a <testname>.dir directory")
endif()

file(REMOVE_RECURSE ${DFTEFE_WORKDIR})
file(MAKE_DIRECTORY ${DFTEFE_WORKDIR})

if(DFTEFE_DATA)
  string(REPLACE "|" ";" datafiles "${DFTEFE_DATA}")
  foreach(datafile ${datafiles})
    file(COPY ${datafile} DESTINATION ${DFTEFE_WORKDIR})
  endforeach()
endif()

string(REPLACE "|" ";" command "${DFTEFE_CMD}")
execute_process(COMMAND ${command}
                WORKING_DIRECTORY ${DFTEFE_WORKDIR}
                RESULT_VARIABLE status)

if(NOT status EQUAL 0)
  message(FATAL_ERROR "test command exited with status ${status}")
endif()

# A test given a BENCHMARK is only done once compare.py agrees. Without one
# the exit status above is the whole verdict.
if(DFTEFE_COMPARE_CMD)
  string(REPLACE "|" ";" comparison "${DFTEFE_COMPARE_CMD}")
  execute_process(COMMAND ${comparison}
                  WORKING_DIRECTORY ${DFTEFE_WORKDIR}
                  RESULT_VARIABLE verdict)
  if(NOT verdict EQUAL 0)
    message(FATAL_ERROR "the run does not match its benchmark; see above")
  endif()
endif()
