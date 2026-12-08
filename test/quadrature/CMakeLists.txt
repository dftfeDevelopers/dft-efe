# Unit tests for src/quadrature. Sources stay in src/ beside this file.
#
# The two adaptive tests write their integral to an outTest... file and are
# checked against the benchmark beside them, which holds the analytic
# integral, with the inf norm their ReFrame .py used before the migration.
#
# ExpNeg10x keeps that .py's 1e-9; it lands 1.5e-11 from the analytic value.
# ExpNeg100x needs 1e-8: the rule is given a tolerance of 1e-10 per cell, and
# the sharper exp(-100x) splits into enough cells near 0 to accumulate 2.2e-9.
#
# The two Gauss tests write a value too, but no benchmark for it has ever
# existed -- their .py only grepped stderr for a thrown exception -- so
# they still assert nothing beyond completing. Generating a benchmark for
# them needs a run that is trusted first; see unit_test_plan.md U3.

add_dftefe_unit_test(NAME TestAdaptiveQuadratureExpNeg100x
                     SOURCE src/TestAdaptiveQuadratureExpNeg100x.cpp
                     LIBS dft-efe-quadrature dft-efe-basis dft-efe-utils
                     RANKS 1
                     BENCHMARK src/benchmarkTestAdaptiveQuadratureExpNeg100x
                     OUTPUT outTestAdaptiveQuadratureExpNeg100x
                     KEY "Values:"
                     TOLERANCE 1e-8
                     NORM inf
                     LABELS unit fast cpu serial quadrature)

add_dftefe_unit_test(NAME TestAdaptiveQuadratureExpNeg10x
                     SOURCE src/TestAdaptiveQuadratureExpNeg10x.cpp
                     LIBS dft-efe-quadrature dft-efe-basis dft-efe-utils
                     RANKS 1
                     BENCHMARK src/benchmarkTestAdaptiveQuadratureExpNeg10x
                     OUTPUT outTestAdaptiveQuadratureExpNeg10x
                     KEY "Values:"
                     TOLERANCE 1e-9
                     NORM inf
                     LABELS unit fast cpu serial quadrature)

# Its name and its ReFrame tag both say serial; the -n 2 in its .py
# contradicts both, and the name is taken as the intent.
add_dftefe_unit_test(NAME TestGaussIteratedQuadratureExpNeg100xSerial
                     SOURCE src/TestGaussIteratedQuadratureExpNeg100xSerial.cpp
                     LIBS dft-efe-utils dft-efe-quadrature dft-efe-basis
                     RANKS 1
                     LABELS unit fast cpu serial quadrature)

add_dftefe_unit_test(NAME TestGaussIteratedQuadratureExpNeg100x
                     SOURCE src/TestGaussIteratedQuadratureExpNeg100x.cpp
                     LIBS dft-efe-utils dft-efe-quadrature dft-efe-basis
                     RANKS 8
                     LABELS unit fast cpu parallel quadrature)
