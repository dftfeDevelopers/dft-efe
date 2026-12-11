# All electron Si: the five atom vacancy cluster of the pseudopotential
# cases at the Si bond length on the ortho enriched basis, in a 40 Bohr
# domain, and a single atom on the classical basis, in a 30 Bohr domain.
# Both use multipass classical Gram Schmidt on a standard eigenproblem,
# which the core states need. The mesh is coarse (order 3, 2 Bohr within
# 4 Bohr of an atom, 1 Bohr at the atom for the classical case) and the
# Chebyshev degree is taken from the spectrum.

# Both run on the CPU and, in a GPU build, again on the device from the
# same param.json, against the same reference.
foreach(arch cpu gpu)
  # the device twins finish in under 30 s, the CPU runs in about 200 s
  set(gpuFlag "")
  set(speed medium)
  if(arch STREQUAL "gpu")
    set(gpuFlag GPU)
    set(speed fast)
  endif()

  # On the delta rho Poisson route with smeared charge radius 0.7 and no
  # TCIA data, there being no Si all electron set. Quadrature is adaptive,
  # as in the all electron HX test.
  add_dftefe_system_test(NAME SiClusterAEOrthoEFE
                         CASE_DIR SiClusterAEOrthoEFE
                         RANKS 4
                         DATA ../SiCluster5Vacancy.in ../allelec.Si.json
                         ${gpuFlag}
                         LABELS system ${speed} ${arch} parallel ksdft)

  # Solves for the total potential directly, as the classical
  # pseudopotential cases do.
  add_dftefe_system_test(NAME SiAtomAEClassical
                         CASE_DIR SiAtomAEClassical
                         RANKS 4
                         DATA ../SiAtom.in ../allelec.Si.json
                         ${gpuFlag}
                         LABELS system ${speed} ${arch} parallel ksdft)
endforeach()
