# Driver for one dft-efe system test. Stages the case directory, runs the
# dft-efe binary on its parameter file, and hands the summary the run wrote
# to compare.py together with the reference committed beside the case.
#
#   cmake -DDFTEFE_WORKDIR=<dir> -DDFTEFE_CASE_DIR=<dir>
#         -DDFTEFE_REFERENCE=<file> -DDFTEFE_SUMMARY=<name>
#         -DDFTEFE_TOLERANCE=<ha> -DDFTEFE_COMPARE=<compare.py>
#         -DDFTEFE_PYTHON=<interpreter> -DDFTEFE_CMD=<argv>
#         [-DDFTEFE_DATA=<paths>] [-DDFTEFE_PARAM=<file>]
#         [-DDFTEFE_MEMORY_SPACE=device]
#         -P RunDftefeSystemTest.cmake
#
# DFTEFE_CMD and DFTEFE_DATA are pipe separated, because a semicolon
# separated list passed through -D would arrive as several arguments.

foreach(required DFTEFE_WORKDIR DFTEFE_CASE_DIR DFTEFE_REFERENCE
                 DFTEFE_SUMMARY DFTEFE_COMPARE DFTEFE_PYTHON DFTEFE_CMD)
  if(NOT ${required})
    message(FATAL_ERROR "RunDftefeSystemTest: ${required} is required")
  endif()
endforeach()

# A case asking for more ranks than the allocation holds would fail in the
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

# The directory is emptied recursively, so refuse anything that is not one
# of the per test directories the helper macro names.
if(NOT DFTEFE_WORKDIR MATCHES "\\.dir$")
  message(FATAL_ERROR
          "RunDftefeSystemTest: refusing to clean \"${DFTEFE_WORKDIR}\", "
          "which is not a <testname>.dir directory")
endif()

# Checked before the run rather than after, so a case missing its reference
# fails in a second instead of at the end of a long solve.
if(NOT EXISTS ${DFTEFE_REFERENCE})
  message(FATAL_ERROR
          "RunDftefeSystemTest: no reference at \"${DFTEFE_REFERENCE}\". A "
          "case without one for this rank count would report a pass for a "
          "run nothing checked.")
endif()

file(REMOVE_RECURSE ${DFTEFE_WORKDIR})
file(MAKE_DIRECTORY ${DFTEFE_WORKDIR})

# The whole case directory is staged, so a parameter file that names its
# coordinates or pseudopotential by relative path finds them.
file(GLOB casefiles ${DFTEFE_CASE_DIR}/*)
file(COPY ${casefiles} DESTINATION ${DFTEFE_WORKDIR})
if(DFTEFE_DATA)
  string(REPLACE "|" ";" datafiles "${DFTEFE_DATA}")
  file(COPY ${datafiles} DESTINATION ${DFTEFE_WORKDIR})
endif()

# a GPU registration runs the same param.json with only the memory space
# changed, so the case cannot drift from its CPU twin
if(DFTEFE_MEMORY_SPACE)
  file(READ ${DFTEFE_WORKDIR}/${DFTEFE_PARAM} params)
  string(REGEX MATCH "\"memorySpace\": *\"host\"" hostEntry "${params}")
  if(NOT hostEntry)
    message(FATAL_ERROR
            "RunDftefeSystemTest: ${DFTEFE_PARAM} has no \"memorySpace\": "
            "\"host\" to run on ${DFTEFE_MEMORY_SPACE}")
  endif()
  string(REGEX REPLACE "\"memorySpace\": *\"host\""
         "\"memorySpace\": \"${DFTEFE_MEMORY_SPACE}\"" params "${params}")
  file(WRITE ${DFTEFE_WORKDIR}/${DFTEFE_PARAM} "${params}")
endif()

string(REPLACE "|" ";" command "${DFTEFE_CMD}")
execute_process(COMMAND ${command}
                WORKING_DIRECTORY ${DFTEFE_WORKDIR}
                RESULT_VARIABLE status)

if(NOT status EQUAL 0)
  message(FATAL_ERROR "dft-efe exited with status ${status}")
endif()

if(NOT DFTEFE_TOLERANCE)
  set(DFTEFE_TOLERANCE 1e-8)
endif()

execute_process(COMMAND ${DFTEFE_PYTHON} ${DFTEFE_COMPARE}
                        --reference ${DFTEFE_REFERENCE}
                        --produced ${DFTEFE_WORKDIR}/${DFTEFE_SUMMARY}
                        --tolerance ${DFTEFE_TOLERANCE}
                RESULT_VARIABLE comparison)

if(NOT comparison EQUAL 0)
  message(FATAL_ERROR
          "the run does not match ${DFTEFE_REFERENCE}; see the report above")
endif()
