#!/usr/bin/env bash
set -euo pipefail
out="$1"
tmp="$(mktemp -d)"
trap 'rm -rf -- "$tmp"' EXIT
mkdir -p "$out"

curl --fail --silent --show-error --location --retry 3 \
  https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2404/x86_64/cuda-keyring_1.1-1_all.deb \
  -o "$tmp/cuda-keyring.deb"
sudo dpkg -i "$tmp/cuda-keyring.deb"
sudo apt-get update
sudo apt-get install -y --no-install-recommends \
  cuda-nvcc-12-8 cuda-cudart-dev-12-8 cuda-cccl-12-8 cuda-nvtx-12-8 libcurand-dev-12-8 ninja-build

cutlass=afa1772203677c5118fcd82537a9c8fefbcc7008
curl --fail --silent --show-error --location --retry 3 \
  "https://codeload.github.com/NVIDIA/cutlass/tar.gz/$cutlass" -o "$tmp/cutlass.tar.gz"
echo "e62fb320c2b61e7e0c7a1163c9c5a58f6dd86025adf7df4d124933152482997f  $tmp/cutlass.tar.gz" | sha256sum -c
tar -xzf "$tmp/cutlass.tar.gz" -C "$tmp"
printf '%s\n' 'nvidia-nccl-cu12==2.27.7 --hash=sha256:de5ba5562f08029a19cb1cd659404b18411ed0d6c90ac5f52f30bf99ad5809aa' \
  > "$tmp/requirements.txt"
python3 -m pip download --only-binary=:all: --no-deps --require-hashes \
  -r "$tmp/requirements.txt" -d "$tmp"
python3 -m zipfile -e "$tmp"/nvidia_nccl_cu12-*.whl "$tmp"
nccl="$tmp/nvidia/nccl"
test -s "$nccl/include/nccl.h"
test -s "$nccl/lib/libnccl.so.2"

export PATH="/usr/local/cuda-12.8/bin:$PATH"
cmake -S . -B "$tmp/build" -G Ninja \
  -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_COMPILER=/usr/local/cuda-12.8/bin/nvcc \
  -DBEAM_CUDA_ARCHITECTURES=86 -DBEAM_STATE_LOGICAL_BYTES=120 -DBEAM_MOVE_COUNT=7 \
  -DBEAM_ENABLE_DEBUG=ON -DBEAM_DEBUG_DEPTH_FLOW_TRACE=ON \
  -DBEAM_DEBUG_FINAL_EXCHANGE_TRACE=ON \
  -DCUTLASS_DIR="$tmp/cutlass-$cutlass" -DNCCL_INCLUDE_DIR="$nccl/include" \
  -DNCCL_LIBRARY="$nccl/lib/libnccl.so.2"
cmake --build "$tmp/build" --target production_runner --parallel 2

install -m 0755 "$tmp/build/production_runner" "$out/production_runner"
install -m 0644 "$nccl/lib/libnccl.so.2" "$out/libnccl.so.2"
export LD_LIBRARY_PATH="$out:/usr/local/cuda-12.8/lib64"
ldd "$out/production_runner"
"$out/production_runner" --build-info
git rev-parse HEAD > "$out/build-source.sha"
git ls-tree -r HEAD CMakeLists.txt cmake cuda native src third_party tools \
  | awk '$4 ~ /\.(cpp|cu|h|hpp|cuh|cmake)$/ || $4 == "CMakeLists.txt"' \
  | sha256sum | cut -d" " -f1 > "$out/native-inputs.sha"
(cd "$out" && sha256sum production_runner libnccl.so.2 build-source.sha native-inputs.sha > SHA256SUMS)
