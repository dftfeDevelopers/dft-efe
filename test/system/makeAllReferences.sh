#!/bin/bash
# Writes each system case's reference.json, which the tests cannot do
# themselves: they check for their reference before running. One reference
# serves every run of a case, CPU or GPU, at any rank count. Run from the
# build directory, inside an allocation holding the largest rank count a
# case asks for:
#
#   ../test/system/makeAllReferences.sh                  # every system test
#   ../test/system/makeAllReferences.sh medium           # the CPU runs
#   ../test/system/makeAllReferences.sh gpu              # the GPU twins
#   ../test/system/makeAllReferences.sh system FeBCC     # names matching
#
# A case with no reference yet is staged and run exactly as ctest
# registered it (case files, DATA, launcher and rank count) and its
# reference written with compare.py --update, which refuses an unconverged
# run. Every test, new reference or not, is then run through ctest against
# it, so the GPU twin of a case checks the CPU run's reference. Delete a
# reference.json to regenerate it. A case that fails is reported and
# skipped; its log is in test/system/<tier>/<name>.mpirun=<n>.dir/out.
set -uo pipefail

label=${1:-system}
nameFilter=${2:-}

mapfile -t tests < <(ctest -N -L "$label" ${nameFilter:+-R "$nameFilter"} |
                       sed -n 's/^ *Test *#[0-9]*: //p' |
                       grep '\.mpirun=' || true)
if [ ${#tests[@]} -eq 0 ]; then
  echo "$0: no system test labelled $label under $(pwd); run cmake . first" >&2
  exit 1
fi

# the add_test line in the tier's CTestTestfile carries the case, data,
# command and reference as -D arguments
field() {
  echo "$addTest" | grep -o "\"-D$1=[^\"]*\"" | sed "s/^\"-D$1=//; s/\"$//"
}

echo "${#tests[@]} tests: ${tests[*]}"
failed=()
for testName in "${tests[@]}"; do
  echo
  echo "=== $testName"

  testFile=$(grep -lF "add_test(${testName} " \
               test/system/*/CTestTestfile.cmake 2>/dev/null | head -1)
  addTest=$(grep -F "add_test(${testName} " "$testFile" | head -1)
  caseDir=$(field DFTEFE_CASE_DIR)
  dataFiles=$(field DFTEFE_DATA)
  command=$(field DFTEFE_CMD)
  reference=$(field DFTEFE_REFERENCE)
  summary=$(field DFTEFE_SUMMARY)
  compare=$(field DFTEFE_COMPARE)
  python=$(field DFTEFE_PYTHON)
  param=$(field DFTEFE_PARAM)
  memorySpace=$(field DFTEFE_MEMORY_SPACE)

  if [ -f "$reference" ]; then
    echo "reference exists; checking against it"
    ctest -R "^${testName}\$" --output-on-failure || failed+=("$testName")
    continue
  fi

  workDir=$(dirname "$testFile")/${testName}.dir
  rm -rf "$workDir"
  mkdir -p "$workDir"
  cp -r "$caseDir"/. "$workDir"/
  if [ -n "$dataFiles" ]; then
    IFS='|' read -ra files <<< "$dataFiles"
    cp "${files[@]}" "$workDir"/
  fi
  rm -f "$workDir"/reference*.json

  # a GPU registration runs the same param.json on the device
  if [ -n "$memorySpace" ]; then
    if ! grep -q '"memorySpace": *"host"' "$workDir/$param"; then
      echo "$param has no \"memorySpace\": \"host\" to switch" >&2
      failed+=("$testName")
      continue
    fi
    sed -i "s/\"memorySpace\": *\"host\"/\"memorySpace\": \"$memorySpace\"/" \
      "$workDir/$param"
  fi

  IFS='|' read -ra argv <<< "$command"
  echo "running in $workDir: ${argv[*]}"
  start=$(date +%s)
  if ! (cd "$workDir" && "${argv[@]}" > out 2>&1); then
    echo "dft-efe failed; see $workDir/out" >&2
    failed+=("$testName")
    continue
  fi
  echo "run took $(( $(date +%s) - start )) s; output in $workDir/out"

  if ! "$python" "$compare" --reference "$reference" \
         --produced "$workDir/$summary" --update; then
    failed+=("$testName")
    continue
  fi
  cat "$reference"

  echo "rerunning ${testName} through ctest against the new reference"
  ctest -R "^${testName}\$" --output-on-failure || failed+=("$testName")
done

echo
echo "$(( ${#tests[@]} - ${#failed[@]} )) of ${#tests[@]} passed"
if [ ${#failed[@]} -gt 0 ]; then
  echo "failed: ${failed[*]}"
  exit 1
fi
