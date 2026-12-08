# Unit tests for src/atoms. Sources stay in src/ beside this file.

# This target has no ReFrame .py, so it was compiled and never run. It only
# prints a value and leaves the verdict to the exit code, so it catches a
# throw from the reader and nothing finer.
add_dftefe_unit_test(NAME TestAtomSphericalData
                     SOURCE src/TestAtomSphericalData.cpp
                     LIBS dft-efe-atoms dft-efe-linalg dft-efe-utils
                     RANKS 1
                     DATA src/TestAtom.xml src/Cu.upf src/pseudodojo.Si.json
                     LABELS unit fast cpu serial atoms)
