# Unit tests for src/ksdft. Sources stay in src/ beside this file.
#
# Every test source in src/ is registered here, and src/ holds nothing but
# those sources and the data they read. Their add_executable lines were
# commented out in the ReFrame listfile; the rank count below is the 2 each
# test's own .py asked for.
#
# Every unit test is fast, so each one has a minute. These drive an
# all-electron eigensolve, which is the heaviest thing in the tier; one that
# runs out of its minute is reporting a real problem.
#
# All of them resolve their atom data through $DFTEFE_PATH, so only the
# pseudopotential, which is opened by a bare name, needs staging.

# The three SCF drivers that used to sit in src/ are gone. They were never
# registered, they no longer compile against the current KohnShamDFT
# constructor, and test.md 6.2 puts those cases in the system tier, which
# compiles nothing and drives a param.json instead. See test/system for
# what has to be written to replace them.

foreach(target TestKSAllElectronEigenSolveClassical
               TestKSAllElectronEigenSolveOrthoEFE)
  add_dftefe_unit_test(NAME ${target}
                       SOURCE src/${target}.cpp
                       LIBS dft-efe-basis dft-efe-electrostatics dft-efe-utils
                            dft-efe-quadrature dft-efe-linalg dft-efe-atoms
                            dft-efe-ksdft
                       RANKS 2
                       LABELS unit fast cpu parallel ksdft)
endforeach()

# HX on an isolated Fe atom, H fixed by a radial reference density and
# checked against that solver's eigenvalues. TestHXOrthoEFEUnpolarized runs
# the unpolarized cases, TestHXOrthoEFEPolarized the spin polarized one; each
# is built for the CPU and, in a GPU build, again for the device; each case
# stages the one param file that names it and the data it reads. Timings
# live in two benchmark files, CPU and GPU, one line per case and CPU type
# or GPU vendor.
foreach(hxCase AllElectron PSPUnpolarized PSPPolarized)
  if(hxCase STREQUAL "AllElectron")
    set(hxExecutable TestHXOrthoEFEUnpolarized)
    set(hxCaseData src/FeAtomAE.in src/allelec.Fe.json)
  elseif(hxCase STREQUAL "PSPUnpolarized")
    set(hxExecutable TestHXOrthoEFEUnpolarized)
    set(hxCaseData src/FeAtomPSP.in src/pseudodojo.Fe_unpol.json src/Fe.upf)
  else()
    set(hxExecutable TestHXOrthoEFEPolarized)
    set(hxCaseData src/FeAtomPSPPolarized.in src/pseudodojo.Fe_pol_up.json
                   src/pseudodojo.Fe_pol_down.json src/Fe.upf)
  endif()
  add_dftefe_unit_test(NAME ${hxExecutable}
                       TEST_NAME TestHXOrthoEFE${hxCase}
                       SOURCE src/${hxExecutable}.cpp
                       LIBS dft-efe-basis dft-efe-electrostatics dft-efe-utils
                            dft-efe-quadrature dft-efe-linalg dft-efe-atoms
                            dft-efe-ksdft
                       RANKS 2
                       DATA src/HXFe${hxCase}.json ${hxCaseData}
                       BENCHMARK src/benchmarkTestHXOrthoEFECPU
                       OUTPUT out${hxExecutable}
                       KEY "HXRankSeconds ${hxCase} ${CMAKE_SYSTEM_PROCESSOR}:"
                       TOLERANCE 0.5
                       NORM inf
                       RELATIVE
                       LABELS unit fast cpu parallel ksdft)
  add_dftefe_unit_test(NAME ${hxExecutable}Device
                       TEST_NAME TestHXOrthoEFE${hxCase}Device
                       SOURCE src/${hxExecutable}.cpp
                       LIBS dft-efe-basis dft-efe-electrostatics dft-efe-utils
                            dft-efe-quadrature dft-efe-linalg dft-efe-atoms
                            dft-efe-ksdft
                       RANKS 2
                       GPU
                       DATA src/HXFe${hxCase}.json ${hxCaseData}
                       BENCHMARK src/benchmarkTestHXOrthoEFEGPU
                       OUTPUT out${hxExecutable}
                       KEY "HXGPUSeconds ${hxCase} ${GPU_VENDOR}:"
                       TOLERANCE 0.5
                       NORM inf
                       RELATIVE
                       LABELS unit fast gpu parallel ksdft)
  # a test running beside it would slow the timed applies
  foreach(hxTest TestHXOrthoEFE${hxCase} TestHXOrthoEFE${hxCase}Device)
    if(TEST ${hxTest})
      set_tests_properties(${hxTest} PROPERTIES RUN_SERIAL TRUE)
    endif()
  endforeach()
endforeach()
foreach(hxExecutable TestHXOrthoEFEUnpolarizedDevice
                     TestHXOrthoEFEPolarizedDevice)
  if(TARGET ${hxExecutable})
    target_compile_definitions(${hxExecutable}
                               PRIVATE DFTEFE_TEST_HX_ON_DEVICE)
  endif()
endforeach()
