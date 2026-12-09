# Unit tests for src/atoms. Sources stay in src/ beside this file.

add_dftefe_unit_test(NAME TestAtomSphericalData
                     SOURCE src/TestAtomSphericalData.cpp
                     LIBS dft-efe-atoms dft-efe-linalg dft-efe-utils
                     RANKS 1
                     DATA src/TestAtom.xml src/Cu.upf src/pseudodojo.Si.json
                     LABELS unit fast cpu serial atoms)

add_dftefe_unit_test(NAME TestAtomSphericalDataPSP
                     SOURCE src/TestAtomSphericalDataPSP.cpp
                     LIBS dft-efe-atoms dft-efe-linalg dft-efe-utils
                     RANKS 1
                     DATA src/Cu.upf
                     LABELS unit fast cpu serial atoms)

# src/TestAtomSphericalElectronicData.cpp is not registered. The test itself is
# complete, but src/atoms/AtomSphericalElectronicData.cpp no longer compiles:
# it reads SphericalData::{radialPoints,radialValues,qNumbers,cutoff,smoothness}
# as data members, and SphericalData now exposes those only through getters.
# Registering it needs that source repaired first.
