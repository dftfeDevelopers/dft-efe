# Unit tests for src/ksdft. Sources stay in src/ beside this file.
#
# Every test source in src/ is registered here. Their add_executable lines
# were commented out in the ReFrame listfile; the rank count below is the 2
# each test's own .py asked for.
#
# Every unit test is fast, so each one has a minute. These drive an
# all-electron eigensolve, which is the heaviest thing in the tier; one that
# runs out of its minute is reporting a real problem.
#
# All of them resolve their atom data through $DFTEFE_PATH, so only the
# pseudopotential, which is opened by a bare name, needs staging.

# The three SCF drivers are not registered. KohnShamDFT now takes the
# k-point maps and upwards of forty arguments, and test.md 6.2 moves these
# cases to the system tier, where they are driven by a param.json instead of
# being built as unit executables. Wiring that constructor here would be
# thrown away: TestKSDFTClassical, TestKSDFTOrthoEFE, TestKSDFTClassicalPSP.

foreach(target TestHamiltonianClassical
               TestHXOrthoEFE
               TestKSAllElectronEigenSolveClassical
               TestKSAllElectronEigenSolveOrthoEFE)
  add_dftefe_unit_test(NAME ${target}
                       SOURCE src/${target}.cpp
                       LIBS dft-efe-basis dft-efe-electrostatics dft-efe-utils
                            dft-efe-quadrature dft-efe-linalg dft-efe-atoms
                            dft-efe-ksdft
                       RANKS 2
                       LABELS unit fast cpu parallel ksdft)
endforeach()
