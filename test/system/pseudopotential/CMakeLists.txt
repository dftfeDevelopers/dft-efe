# Each rung of the matrix names its path when it breaks alone: classical
# against ortho enriched basis, and three rungs of periodicity (none, Gamma
# only in real arithmetic, a k-point mesh in complex). The periodic cases
# are Fe BCC, unpolarized and collinear; the non periodic ones a five atom
# Cu cluster with a vacancy, so several atoms share a rank and nothing is
# symmetric. The Chebyshev degree is taken from the spectrum.
#
# The Fe pseudopotential and atomic data are the ones the ksdft HX tests
# read, staged from there rather than copied; the Cu ones sit in
# test/system.

set(fePSPData ../../ksdft/src/Fe.upf ../../ksdft/src/pseudodojo.Fe_unpol.json)
set(cuPSPData ../Cu.upf ../pseudodojo.Cu.json)
set(tciaDir ../tciaPseudoDojo_rcSmear0p3_rcZZCorr5)

# The ortho enriched cases take the delta rho Poisson route with the
# PseudoDojo pseudopotential TCIA data: smeared charge radius 0.3, ZZ
# correction radius 5 (so Electrostatics/rc is 5). The classical ones
# solve for the total potential directly.
# Every case runs on the CPU and, in a GPU build, again on the device from
# the same param.json, against the same reference.
foreach(arch cpu gpu)
  # the device twins finish in under 30 s, the CPU runs in about 200 s
  set(gpuFlag "")
  set(speed medium)
  if(arch STREQUAL "gpu")
    set(gpuFlag GPU)
    set(speed fast)
  endif()

  foreach(basis Classical OrthoEFE)
    set(feTciaData "")
    set(cuTciaData "")
    if(basis STREQUAL "OrthoEFE")
      set(feTciaData ${tciaDir}/data.Fe.json ${tciaDir}/data.Fe-Fe.json
                     ${tciaDir}/data.DefaultAtom.json)
      set(cuTciaData ${tciaDir}/data.Cu.json ${tciaDir}/data.Cu-Cu.json
                     ${tciaDir}/data.DefaultAtom.json)
    endif()

    add_dftefe_system_test(NAME CuClusterPSP${basis}
                           CASE_DIR CuClusterPSP${basis}
                           RANKS 4
                           DATA ../CuCluster5Vacancy.in ${cuPSPData}
                                ${cuTciaData}
                           ${gpuFlag}
                           LABELS system ${speed} ${arch} parallel ksdft)

    foreach(rung Gamma KPoint)
      foreach(spin "" Collinear)
        add_dftefe_system_test(NAME FeBCCPSP${basis}${rung}${spin}
                               CASE_DIR FeBCCPSP${basis}${rung}${spin}
                               RANKS 2
                               DATA FeBCC.in ${fePSPData} ${feTciaData}
                               ${gpuFlag}
                               LABELS system ${speed} ${arch} parallel ksdft)
      endforeach()
    endforeach()
  endforeach()
endforeach()
