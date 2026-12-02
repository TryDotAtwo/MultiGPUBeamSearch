#!/usr/bin/env bash
# Run the public permutation verifier from the tested wheel bundle on a Linux host.
set -euo pipefail

if [[ $# != 3 && $# != 4 ]]; then
  echo "usage: $0 RUN_DIR ACCEPTANCE_RUN_ID --fixture-only | --bundle-fixture | --bundled-cutlass | --cutlass-dir CUTLASS_DIR" >&2
  exit 2
fi
run_dir="$1"
run_id="$2"
mode="$3"
case "$mode" in
  --fixture-only|--bundle-fixture)
    [[ $# == 3 ]]
    verifier_args=(--fixture-only)
    ;;
  --bundled-cutlass)
    [[ $# == 3 ]]
    verifier_args=(--prepared-cli)
    ;;
  --cutlass-dir)
    [[ $# == 4 && -s "$4/include/cutlass/cutlass.h" ]]
    cutlass_dir="$(cd -- "$4" && pwd -P)"
    verifier_args=(--cutlass-dir "$cutlass_dir" --prepared-cli)
    ;;
  *)
    echo "invalid permutation wheel launch mode: $mode" >&2
    exit 2
    ;;
esac

bundle="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
shopt -s nullglob
wheels=("$bundle"/multigpubeamsearch-*.whl)
[[ "${#wheels[@]}" == 1 ]] || { echo "expected one MultiGPUBeamSearch wheel" >&2; exit 1; }
wheel="${wheels[0]}"
source_sha="$(<"$bundle/source.sha")"
wheel_sha256="$(<"$bundle/wheel.sha256")"
[[ "$source_sha" =~ ^[0-9a-f]{40}$ && "$wheel_sha256" =~ ^[0-9a-f]{64}$ && "$run_id" =~ ^[A-Za-z0-9_.-]+$ ]]
[[ "$(sha256sum -- "$wheel" | cut -d' ' -f1)" == "$wheel_sha256" ]] || { echo "wheel SHA-256 mismatch" >&2; exit 1; }

mkdir -- "$run_dir"
cd -- "$run_dir"
unset PYTHONPATH PYTHONHOME
python3 -m venv --system-site-packages venv
venv_python="$PWD/venv/bin/python"
"$venv_python" -m pip install --no-index --no-deps --force-reinstall "$wheel"
"$venv_python" - <<'PY'
from pathlib import Path
import sys
import multigpubeamsearch

package_path = Path(multigpubeamsearch.__file__).resolve()
if not package_path.is_relative_to(Path(sys.prefix).resolve()):
    raise SystemExit(f"permutation verifier imported outside its wheel venv: {package_path}")
PY

if [[ "$mode" == --bundle-fixture || "$mode" == --bundled-cutlass ]]; then
  cutlass_dir="$PWD/cutlass"
  "$venv_python" - "$bundle/cutlass.tar.gz" "$cutlass_dir" <<'PY'
from pathlib import Path
import sys
from multigpubeamsearch.sources import CUTLASS_SOURCE, _extract, _sha256

archive, tree = map(Path, sys.argv[1:])
if not archive.is_file() or _sha256(archive) != CUTLASS_SOURCE.sha256:
    raise SystemExit("staged CUTLASS archive SHA-256 mismatch")
_extract(archive, tree, CUTLASS_SOURCE)
if not (tree / "include/cutlass/cutlass.h").is_file():
    raise SystemExit("staged CUTLASS archive does not contain its public header")
print(f"PERMUTATION_STAGED_CUTLASS revision={CUTLASS_SOURCE.revision}")
PY
  verifier_args+=(--cutlass-dir "$cutlass_dir")
fi

report="$PWD/test_results/permutation-1-and-2-gpu.json"
"$venv_python" "$bundle/verify_permutation_cuda.py" \
  --cache-dir "$PWD/permutation-cache" --output "$report" --external-torchrun \
  --source-sha "$source_sha" --wheel-sha256 "$wheel_sha256" --acceptance-run-id "$run_id" \
  "${verifier_args[@]}"

if [[ "$mode" == --cutlass-dir || "$mode" == --bundled-cutlass ]]; then
  exec "$venv_python" "$bundle/verify_permutation_report.py" --report "$report" \
    --source-sha "$source_sha" --wheel-sha256 "$wheel_sha256" --run-id "$run_id" \
    --require-external-torchrun --require-prepared-cli
fi
