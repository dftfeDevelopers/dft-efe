# Root of the system tier. Every test here drives the one dft-efe
# executable on a parameter file and compares the summary it writes
# against a reference committed beside the case, so nothing in this
# subtree compiles.
#
# The tiers are speed tiers, enforced by the TIMEOUT the LABELS imply:
# fast under a minute, medium under ten, slow under an hour. See test.md
# 7.1 for what each tier is meant to cover.
#
# A case needs "Output/writeSummary": true in its param.json, which is
# what makes the driver write the file compare.py reads.
#
# No case is registered yet. The driver writes the summary, but nothing
# yet pins the numerics that are free to drift between runs -- see
# test.md 7.3 -- so no run has a reference it would keep matching.

# add_subdirectory(fast)
# add_subdirectory(medium)
# add_subdirectory(slow)
