#!/usr/bin/env bash
set -euo pipefail
result="${VAST_RESULT_DIR:?result directory required}"
mkdir -p "$result"
printf '%s\n' "${VAST_SOURCE_SHA:?source revision required}" > "$result/source.sha"
(cd runtime && sha256sum -c SHA256SUMS) > "$result/runtime-integrity.log"
cp runtime/{build-source.sha,native-inputs.sha,SHA256SUMS} "$result/"
nvidia-smi --query-gpu=uuid,name,driver_version --format=csv,noheader > "$result/gpus.csv"
mapfile -t devices < <(awk -F, '$2 ~ /^[[:space:]]*NVIDIA GeForce RTX 3060[[:space:]]*$/ { print $1 }' "$result/gpus.csv")
if [[ "${#devices[@]}" != 2 || "${devices[0]}" == "${devices[1]}" ]]; then
  echo "Expected two distinct desktop RTX 3060 CUDA devices" >&2
  exit 1
fi
export CUDA_VISIBLE_DEVICES="${devices[0]},${devices[1]}"
export LD_LIBRARY_PATH="$PWD/runtime${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
ldd runtime/production_runner > "$result/runtime-libraries.txt"
if grep -q 'not found' "$result/runtime-libraries.txt"; then
  cat "$result/runtime-libraries.txt" >&2
  exit 1
fi
runtime/production_runner --build-info > "$result/build-info.json"
python3 tools/verify_final_birth_placement_cuda.py --runner "$PWD/runtime/production_runner" --output "$result"
