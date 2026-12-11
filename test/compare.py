#!/usr/bin/env python3
"""Compare a dft-efe run summary against the reference committed beside
its case.

    compare.py --reference <file> --produced <file> [--tolerance <t>]
               [--component-tolerance <t>]
    compare.py --reference <file> --produced <file> --update
    compare.py --reference <file> --produced <file> --key "Values:"
               [--norm L1|L2|inf|point] [--relative]

Two modes. Without --key both files are JSON and the comparison is per
field (the system tier). With --key both files are the older text format
-- a line beginning with the key, then numbers -- and the comparison is a
vector norm of the difference (the unit tier benchmarks). The key mode
reproduces what test/Parser.py and test/CompareUtil.py did before the
ReFrame suite was removed; the benchmark files it reads are the ones
those tests already write beside their sources.

Every field named by the reference has to be present and has to agree,
under the rule its own type implies:

  integer  exact -- a count. The SCF iteration count, the dof and
           quadrature counts and the number of k-points after symmetry
           reduction are all counts, so a changed mesh or a changed
           iteration count fails even when the energy survives.
  float    within the tolerance, which is absolute and in Hartree for an
           energy. The kinetic, electrostatic and exchange-correlation
           components take --component-tolerance instead: the total energy
           is variational, so its error is second order in the density's,
           but each component moves first order, and two runs converged to
           the same residual tolerance agree on them only to about 1e-7.
           scfResidualNorm is not compared, only checked against its
           tolerance below.
  string,  exact.
  bool

Before any field is compared, a JSON summary has to show a converged SCF:
a residual above its tolerance, which only an SCF stopped by maxSCFIter
leaves, fails the run and is refused by --update.

A field the run writes and the reference does not name is ignored, so the
driver can grow a field without invalidating every reference in the tree.
A field the reference names and the run did not write is a failure, which
is what keeps a reference from quietly covering less than it reads as
covering.

--update overwrites the reference with the run's summary. With --key it
replaces only the reference lines starting with the key, appending them
when there are none, so one benchmark file can hold several tests'
entries. Regenerating a reference is meant to be a visible diff under
review, never a silent retune, so this exists as its own flag and prints
what it changed.
"""

import argparse
import json
import math
import re
import sys


def extractKeyValues(text, key):
    """Every number on each line that starts with key, in order.

    This is test/Parser.py's extractKeyValues for dtype float, kept to the
    one case the benchmarks use: a key followed by numbers on the same
    line. Several occurrences of the key concatenate, as they did there.
    """
    number = re.compile(r"[+-]?(\d+\.?\d*([eE][+-]?\d+)?)")
    values = []
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped.startswith(key):
            continue
        for match in number.finditer(stripped[len(key):]):
            values.append(float(match.group(0)))
    return values


def norm(differences, which):
    """L1, L2 or inf of a difference vector; point is its largest entry."""
    if not differences:
        return 0.0
    if which == "L1":
        return sum(abs(d) for d in differences)
    if which == "L2":
        return math.sqrt(sum(d * d for d in differences))
    return max(abs(d) for d in differences)


def compareKeyed(reference, produced, key, tolerance, which, relative):
    """Return the list of disagreements, empty when the run matches."""
    expected = extractKeyValues(reference, key)
    actual = extractKeyValues(produced, key)

    if not expected:
        return ["no \"{}\" line in the reference".format(key)]
    if len(expected) != len(actual):
        return ["\"{}\": {} values, expected {}".format(
            key, len(actual), len(expected))]

    differences = [a - e for a, e in zip(actual, expected)]
    distance = norm(differences, which)
    if relative:
        scale = norm(expected, which)
        if scale == 0.0:
            return ["\"{}\": reference is all zero, so a relative "
                    "comparison is undefined".format(key)]
        distance = distance / scale

    if distance > tolerance:
        worst = max(range(len(differences)), key=lambda i: abs(differences[i]))
        return ["\"{}\": {} norm of the difference is {:.3e}, tolerance {:g}"
                .format(key, which, distance, tolerance),
                "  largest at index {}: {!r}, expected {!r}".format(
                    worst, actual[worst], expected[worst])]
    return []


def flatten(value, prefix=""):
    """Map a possibly nested JSON object to {dotted.path: leaf}."""
    flat = {}
    if isinstance(value, dict):
        for key, inner in value.items():
            flat.update(flatten(inner, prefix + key + "."))
    elif isinstance(value, list):
        for index, inner in enumerate(value):
            flat.update(flatten(inner, prefix + str(index) + "."))
    else:
        flat[prefix[:-1]] = value
    return flat


COMPONENT_FIELDS = ["kineticEnergy", "electrostaticEnergy", "xcEnergy"]


def compare(reference, produced, tolerance, componentTolerance):
    """Return the list of disagreements, empty when the run matches."""
    failures = []
    for field, expected in flatten(reference).items():
        if field == "scfResidualNorm":
            continue
        if field not in produced:
            failures.append("{}: missing from the run's summary".format(field))
            continue

        actual = produced[field]

        # bool is a subclass of int, so it has to be settled first or True
        # would compare equal to 1.
        if isinstance(expected, bool) or not isinstance(expected, float):
            if actual != expected:
                failures.append(
                    "{}: {!r}, expected {!r}".format(field, actual, expected))
            continue

        if not isinstance(actual, (int, float)) or isinstance(actual, bool):
            failures.append(
                "{}: {!r}, expected a number near {!r}".format(
                    field, actual, expected))
            continue

        fieldTolerance = (componentTolerance if field in COMPONENT_FIELDS
                          else tolerance)
        difference = abs(actual - expected)
        if difference > fieldTolerance:
            failures.append(
                "{}: {!r}, expected {!r} (off by {:.3e}, tolerance {:g})".format(
                    field, actual, expected, difference, fieldTolerance))

    return failures


def mainKeyed(args):
    """The key mode's half of main: read both files as text and compare."""
    try:
        with open(args.produced) as handle:
            produced = handle.read()
    except FileNotFoundError:
        sys.stderr.write(
            "compare.py: the run wrote no \"{}\"\n".format(args.produced))
        return 1

    try:
        with open(args.reference) as handle:
            reference = handle.read()
    except FileNotFoundError:
        sys.stderr.write(
            "compare.py: no benchmark at \"{}\". A test without one would "
            "report a pass for a run nothing checked.\n".format(
                args.reference))
        return 1

    if args.update:
        # only the key's lines change, so other tests' entries survive
        newLines = [line for line in produced.splitlines()
                    if line.strip().startswith(args.key)]
        if not newLines:
            sys.stderr.write("compare.py: the run wrote no \"{}\" line\n"
                             .format(args.key))
            return 1
        kept = []
        inserted = False
        for line in reference.splitlines():
            if line.strip().startswith(args.key):
                if not inserted:
                    kept.extend(newLines)
                    inserted = True
                continue
            kept.append(line)
        if not inserted:
            kept.extend(newLines)
        with open(args.reference, "w") as handle:
            handle.write("\n".join(kept) + "\n")
        sys.stdout.write(
            "compare.py: rewrote the \"{}\" lines of {} from {}. Review "
            "the diff.\n".format(args.key, args.reference, args.produced))
        return 0

    failures = compareKeyed(reference, produced, args.key, args.tolerance,
                            args.norm, args.relative)
    if failures:
        sys.stderr.write(
            "{} does not match {}:\n".format(args.produced, args.reference))
        for failure in failures:
            sys.stderr.write("  {}\n".format(failure))
        return 1

    return 0


def main():
    parser = argparse.ArgumentParser(
        description="Compare a dft-efe run summary against its reference.")
    parser.add_argument("--reference", required=True)
    parser.add_argument("--produced", required=True)
    parser.add_argument("--tolerance", type=float, default=1e-8)
    parser.add_argument("--component-tolerance", type=float, default=1e-6,
                        help="for the energy components, which move first "
                             "order in the density error")
    parser.add_argument("--update", action="store_true")
    parser.add_argument("--key",
                        help="compare the numbers on lines starting with "
                             "this key instead of JSON fields")
    parser.add_argument("--norm", default="L2",
                        choices=["L1", "L2", "inf", "point"],
                        help="norm of the difference vector, key mode only")
    parser.add_argument("--relative", action="store_true",
                        help="divide the norm by the reference's own norm")
    args = parser.parse_args()

    if args.key:
        return mainKeyed(args)

    try:
        with open(args.produced) as handle:
            produced = json.load(handle)
    except FileNotFoundError:
        sys.stderr.write(
            "compare.py: the run wrote no \"{}\". The case needs "
            "\"Output/writeSummary\": true for the driver to write "
            "one.\n".format(args.produced))
        return 1
    except json.JSONDecodeError as error:
        sys.stderr.write(
            "compare.py: {} is not valid JSON: {}\n".format(
                args.produced, error))
        return 1

    # an SCF stopped by the iteration cap writes energies that look like an
    # answer and are not one, so it fails here, before any energy is read,
    # and it can never become a reference either
    convergenceFields = ["numberSCFIterations", "maxSCFIter",
                         "scfResidualNorm", "scfDensityResidualNormTolerance"]
    missingFields = [f for f in convergenceFields if f not in produced]
    if missingFields:
        sys.stderr.write(
            "compare.py: {} does not say whether the SCF converged; it has "
            "no {}.\n".format(args.produced, ", ".join(missingFields)))
        return 1
    if (produced["scfResidualNorm"] >
            produced["scfDensityResidualNormTolerance"]):
        sys.stderr.write(
            "compare.py: the SCF did not converge. It stopped on the "
            "iteration cap after {} of maxSCFIter {} with density residual "
            "{:.3e}, above its tolerance {:g}; no energy was compared.\n"
            .format(produced["numberSCFIterations"], produced["maxSCFIter"],
                    produced["scfResidualNorm"],
                    produced["scfDensityResidualNormTolerance"]))
        return 1

    if args.update:
        with open(args.reference, "w") as handle:
            json.dump(produced, handle, indent=2)
            handle.write("\n")
        sys.stdout.write(
            "compare.py: rewrote {} from {}. Review the diff.\n".format(
                args.reference, args.produced))
        return 0

    try:
        with open(args.reference) as handle:
            reference = json.load(handle)
    except FileNotFoundError:
        sys.stderr.write(
            "compare.py: no reference at \"{}\". A case without one for "
            "this rank count would report a pass for a run nothing "
            "checked.\n".format(args.reference))
        return 1
    except json.JSONDecodeError as error:
        sys.stderr.write(
            "compare.py: {} is not valid JSON: {}\n".format(
                args.reference, error))
        return 1

    failures = compare(reference, flatten(produced), args.tolerance,
                       args.component_tolerance)
    if failures:
        sys.stderr.write(
            "summary does not match {}:\n".format(args.reference))
        for failure in failures:
            sys.stderr.write("  {}\n".format(failure))
        return 1

    return 0


if __name__ == "__main__":
    sys.exit(main())
