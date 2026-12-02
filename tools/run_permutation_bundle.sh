#!/usr/bin/env bash
# Guest entry for the staged permutation wheel. Keep results outside the work directory.
set -euo pipefail

if [[ $# != 4 && ! ( $# == 5 && "$5" == --bundle-fixture ) ]]; then
  echo "usage: $0 WORK_ROOT RESULTS_DIR ACCEPTANCE_RUN_ID WHEEL_SOURCE_SHA [--bundle-fixture]" >&2
  exit 2
fi
work_root="$1"
run_dir="$work_root/run"
results="$2/installed-permutation"
run_id="$3"
expected_source="$4"
mode="${5:---bundled-cutlass}"
bundle="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
mkdir -- "$results"

run_bundle() {
  if [[ ! "$expected_source" =~ ^[0-9a-f]{40}$ || ! -f "$bundle/source.sha" ||
        "$(cat -- "$bundle/source.sha")" != "$expected_source" ]]; then
    echo "staged wheel source differs from the requested source" >&2
    return 1
  fi
  mkdir -m 700 -- "$work_root" || return
  owns_work=true
  bash "$bundle/run_permutation_wheel.sh" "$run_dir" "$run_id" "$mode"
}

collect_results() {
  local path relative target
  local report=test_results/permutation-1-and-2-gpu.json
  if [[ -f "$run_dir/$report" ]]; then
    cp -- "$run_dir/$report" "$results/" || return
  fi
  for path in \
    "$run_dir"/permutation-cache/runs/*/{cmake-configure.log,cmake-build.log,native-library-configure.log,native-library-build.log,native.log,resident-protocol.log,adapter-error.json} \
    "$run_dir"/permutation-cache/runs/*/native-library-abi-*/{stdout.json,stderr.log} \
    "$run_dir"/permutation-cache/runs/*/resident-session/bootstrap-*.log \
    "$run_dir"/permutation-cache/runs/*/acceptance_frontier_call_*_rank_*.bin \
    "$run_dir"/permutation-cache/prepared-cli/*/saturated/output/acceptance_frontier_call_*_rank_*.bin \
    "$run_dir"/permutation-cache/prepared-cli/*/*/cli-stderr.log \
    "$run_dir"/permutation-cache/prepared-cli/*/*/output/{native.log,native-outcome.json,resident-rank-*.log} \
    "$run_dir"/permutation-cache/prepared-cli/*/*/output/resident-session/bootstrap-*.log \
    "$run_dir"/permutation-cache/{torchrun-fixture,external-torchrun}/*-torchrun.log \
    "$run_dir"/permutation-cache/{torchrun-fixture,external-torchrun}/*-status/rank-*.json \
    "$run_dir"/permutation-cache/{torchrun-fixture,external-torchrun}/runs/*/attempt-0/{FAILED,ADMITTED.json,rank-*/launch.json,rank-*/native.log}; do
    [[ -f "$path" ]] || continue
    relative="${path#"$run_dir"/permutation-cache/}"
    target="$results/diagnostics/$relative"
    mkdir -p -- "$(dirname -- "$target")" || return
    if [[ "$path" == *.log ]]; then
      tail -c 262144 -- "$path" > "$target" || return
    elif [[ "$path" == *.bin && "$(stat -c %s -- "$path")" -gt 4096 ]]; then
      echo "unexpectedly large permutation acceptance snapshot: $relative" >&2
      return 1
    else
      cp -- "$path" "$target" || return
    fi
  done
}

status=0
owns_work=false
run_bundle > "$results/launcher.log" 2>&1 || status=$?
if "$owns_work" && ! collect_results 2>> "$results/launcher.log"; then
  echo "could not collect permutation bundle diagnostics; see $results/launcher.log" >&2
  if [[ "$status" == 0 ]]; then
    status=1
  fi
fi
printf '%s\n' "$status" > "$results/launcher.exit"
exit "$status"
