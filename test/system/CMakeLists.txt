# Root of the system tier. Every test here drives the one dft-efe
# executable on a parameter file and compares the summary it writes
# against a reference committed beside the case, so nothing in this
# subtree compiles.
#
# The speed labels follow the measured run time, enforced by the TIMEOUT
# they imply: the device twins take under 30 s and are fast (a minute),
# the CPU runs up to about 200 s and are medium (ten minutes).
#
# A case needs "Output/writeSummary": true in its param.json, which is
# what makes the driver write the file compare.py reads.
#
# A summary also carries the SCF iteration count and final residual, and
# compare.py fails a run that stopped on maxSCFIter before reading any
# energy. Each case has one reference.json, shared by its CPU and GPU runs
# and any rank count; makeAllReferences.sh writes the missing ones.

# The periodic cases are Fe BCC, unpolarized and collinear; the non
# periodic ones a five atom cluster with a vacancy, Cu for the
# pseudopotential cases and Si for the all electron ones, whose classical
# case is a single Si atom. All are on coarse
# meshes, 2 Bohr within 4 Bohr of an atom and unrefined beyond, at order 4
# for pseudopotential and 3 for all electron, with the Chebyshev degree
# taken from the spectrum. pseudopotential/ and allElectron/ hold the two
# kinds of case. A new case's reference is written with
# makeAllReferences.sh, run from the build directory.

add_subdirectory(pseudopotential)
add_subdirectory(allElectron)
