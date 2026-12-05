#!/usr/bin/env bash
set -euo pipefail

: "${CUDA_HOME:?Set CUDA_HOME to the CUDA 13.2 toolkit}"
CUDA_HOME=$(cd "$CUDA_HOME" && pwd)
export CUDA_HOME
export PATH="$CUDA_HOME/bin:$PATH"
export LD_LIBRARY_PATH="$CUDA_HOME/compat:$CUDA_HOME/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"

output=${1:?Usage: bash tools/build_hopper_fa3.sh OUTPUT_DIRECTORY}
python_path=$(command -v "${PYTHON:-python}")
python="$(cd "$(dirname "$python_path")" && pwd)/$(basename "$python_path")"
flash_rev=0251105a2fb19d2957484b7f023cd8c115286ced
cutlass_rev=7127592069c2fe01b041e174ba4345ef9b279671
flash_repo=${PITHTRAIN_FLASH_ATTN_REPOSITORY:-https://github.com/Dao-AILab/flash-attention}
cutlass_repo=${PITHTRAIN_CUTLASS_REPOSITORY:-https://github.com/NVIDIA/cutlass.git}

"$CUDA_HOME/bin/nvcc" --version | grep -F 'release 13.2,'
"$python" -B - <<'PY'
import torch

if torch.__version__.split(".")[:2] != ["2", "15"] or torch.version.cuda != "13.2":
    raise SystemExit("Build with PithTrain's PyTorch 2.15 and CUDA 13.2 environment")
PY

mkdir -p "$output"
output=$(cd "$output" && pwd)
build=$(mktemp -d "$output/fa3-build.XXXXXX")
trap 'rm -rf -- "$build"' EXIT
git -C "$build" init --quiet
git -C "$build" fetch --quiet --depth=1 "$flash_repo" "$flash_rev"
git -C "$build" checkout --quiet --detach FETCH_HEAD
git -C "$build" config submodule.csrc/cutlass.url "$cutlass_repo"
git -C "$build" -c protocol.file.allow=always submodule update --init --depth=1 csrc/cutlass
test "$(git -C "$build/csrc/cutlass" rev-parse HEAD)" = "$cutlass_rev"

cd "$build/hopper"
"$python" -B - <<'PY'
from pathlib import Path

path = Path("setup.py")
source = path.read_text()
if source.count("-std=c++17") != 2:
    raise SystemExit("Unexpected upstream compiler settings")
path.write_text(source.replace("-std=c++17", "-std=c++20"))
PY

export FLASH_ATTENTION_FORCE_BUILD=TRUE FLASH_ATTENTION_OFFLINE_BUILD=TRUE
export FLASH_ATTN_LOCAL_VERSION=cu132torch2.15.sm90a
export TORCH_CUDA_ARCH_LIST=9.0a
export FLASH_ATTENTION_DISABLE_BACKWARD=FALSE FLASH_ATTENTION_DISABLE_HDIM256=FALSE
export MAX_JOBS=${MAX_JOBS:-4} NVCC_THREADS=${NVCC_THREADS:-2}
for feature in FP16 FP8 HDIM64 HDIM96 HDIM128 HDIM192 HDIMDIFF64 HDIMDIFF192 SM80 SPLIT PAGEDKV APPENDKV SOFTCAP LOCAL VARLEN; do
    export "FLASH_ATTENTION_DISABLE_$feature=TRUE"
done
"$python" -B setup.py bdist_wheel --dist-dir "$output"
