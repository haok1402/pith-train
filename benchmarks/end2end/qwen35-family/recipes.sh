#!/usr/bin/env bash
set -euo pipefail

if (( $# != 5 )); then
    echo 'Usage: recipes.sh {0p8b|2b|4b|9b|27b} {matched|tuned|stack} MODEL_DIR CORPUS_BIN OUTPUT_DIR' >&2
    exit 2
fi
size=$1
mode=$2
shift 2
runner="$(dirname -- "${BASH_SOURCE[0]}")/run.sh"
steps=12
bf16_allocator=expandable
fp8_tuned_allocator=expandable

case $size in
    0p8b)
        bf16=8:0:24:none:8
        tuned=$bf16
        ;;
    2b)
        bf16=8:0:24:none:8
        tuned=8:0:24:none:12:256
        bf16_allocator=default
        ;;
    4b)
        bf16=4:0:32:none:16
        tuned=4:0:32:none:16:0
        ;;
    9b)
        bf16=4:0:32:gated-delta:8
        tuned=4:0:32:gated-delta:4:0
        ;;
    27b)
        bf16=2:12:0:none:2
        tuned=8:4:0:both:2:1024:replay
        steps=10
        ;;
    *) echo "Unknown model size $size" >&2; exit 2 ;;
esac

export QWEN35_BF16_ALLOCATOR=$bf16_allocator
case $mode in
    matched)
        export QWEN35_FP8_ALLOCATOR=$bf16_allocator
        exec bash "$runner" "$mode" "$@" "$steps" "$bf16"
        ;;
    tuned|stack)
        if [[ $mode == stack && $size != 27b ]]; then
            echo 'Stack order is the 27B protocol' >&2
            exit 2
        fi
        export QWEN35_FP8_ALLOCATOR=$fp8_tuned_allocator
        exec bash "$runner" "$mode" "$@" "$steps" "$bf16" "$tuned"
        ;;
    *) echo "Unknown comparison $mode" >&2; exit 2 ;;
esac
