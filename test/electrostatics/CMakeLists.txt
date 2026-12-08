# Unit tests for src/electrostatics. Sources stay in src/ beside this file.
#
# Every test source in src/ is registered here. Their add_executable lines
# were commented out in the ReFrame listfile; the rank counts and labels
# below come from each test's own .py.
#
# All of these resolve their atom data through $DFTEFE_PATH, so none needs
# DATA; the files named in src/ are read by absolute path.

foreach(target TestLaplaceOperator
               TestFunctionClassical
               TestMultiCompFunctionClassical
               TestPoissonProblemClassical
               TestPoissonProblemEnrichment
               TestPoissonProblemEnrichmentAdaptiveQuad
               TestTwoBodyInteraction
               TestPoissonSolverDealiiMatrixFreeFE)
  add_dftefe_unit_test(NAME ${target}
                       SOURCE src/${target}.cpp
                       LIBS dft-efe-basis dft-efe-electrostatics dft-efe-utils
                            dft-efe-quadrature dft-efe-linalg dft-efe-atoms
                       RANKS 2
                       LABELS unit fast cpu parallel electrostatics)
endforeach()

add_dftefe_unit_test(NAME TestPoissonProblemOrthoEnrichmentAdaptiveQuad
                     SOURCE src/TestPoissonProblemOrthoEnrichmentAdaptiveQuad.cpp
                     LIBS dft-efe-basis dft-efe-electrostatics dft-efe-utils
                          dft-efe-quadrature dft-efe-linalg dft-efe-atoms
                     RANKS 5
                     LABELS unit fast cpu parallel electrostatics)
