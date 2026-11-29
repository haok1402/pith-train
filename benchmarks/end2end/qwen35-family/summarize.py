"""Summarize a family runner directory with the Megatron dense GDN estimator."""

import argparse
import json
import math
import re
from pathlib import Path
from statistics import median

H200_BF16_FLOPS = 989.4e12
GLOBAL_BATCH, SEQUENCE_LENGTH, GPUS = 64, 4096, 8
STEP = re.compile(
    r"\bstep (\d+)/(\d+) \| step-time (\S+) sec \| cross-entropy-loss (\S+)"
    r".*?gradient-norm (\S+) \| tokens-per-second ([\d,]+)"
    r" \| peak-gpu-memory (\S+) GB"
    r"(?: \| peak-gpu-reserved (\S+) GB \| cuda-alloc-retries (\d+))?"
)


def model_size_and_flops(config):
    """Count text-tower weights and FLOPs per token, excluding the vision and MTP towers."""
    cfg = config.get("text_config", config)
    hidden = cfg["hidden_size"]
    layer_types = cfg["layer_types"]
    linear = layer_types.count("linear_attention")
    full = layer_types.count("full_attention")
    layers = cfg["num_hidden_layers"]
    if linear + full != layers or len(layer_types) != layers:
        raise ValueError("Expected a dense Qwen3.5 layer pattern")
    tied = cfg.get("tie_word_embeddings", config.get("tie_word_embeddings", False))
    q = cfg["head_dim"] * cfg["num_attention_heads"]
    kv = cfg["head_dim"] * cfg["num_key_value_heads"]
    full_projections = hidden * (2 * q + 2 * kv + q * cfg["attn_output_gate"])

    key = cfg["linear_key_head_dim"] * cfg["linear_num_key_heads"]
    value_dim = cfg["linear_value_head_dim"]
    value_heads = cfg["linear_num_value_heads"]
    value = value_dim * value_heads
    gdn_projections = hidden * (2 * key + 3 * value + 2 * value_heads)
    convolution = cfg["linear_conv_kernel_dim"] * (2 * key + value)
    mlp = 3 * hidden * cfg["intermediate_size"]
    head = hidden * cfg["vocab_size"]

    parameters = (
        head * (1 if tied else 2)
        + hidden * (2 * layers + 1)
        + layers * mlp
        + full * (full_projections + 2 * cfg["head_dim"])
        + linear * (gdn_projections + convolution + 2 * value_heads + value_dim)
    )
    # Megatron num_floating_point_operations (dense GDN, causal BSHD, no MTP).
    # Multiply forward MACs by 2 for FMA and by 3 for forward plus backward.
    flops = {
        "mlp": 6 * layers * mlp,
        "lm_head": 6 * head,
        "full_projections": 6 * full * full_projections,
        "full_attention_core": 6 * full * SEQUENCE_LENGTH * q,
        "gdn_projections": 6 * linear * gdn_projections,
        "gdn_convolution": 6 * linear * convolution,
        "gdn_core": 6 * linear * 4 * value_heads * value_dim**2,
    }
    return parameters, flops


def read_arm(path, steps, first, last, *, rounded_step_time=False):
    rows = STEP.findall((path / "train.log").read_text(errors="replace"))
    if [(int(s), int(n)) for s, n, *_ in rows] != [(s, steps) for s in range(1, steps + 1)]:
        raise ValueError(f"{path.name} has {len(rows)} of {steps} expected updates")
    loss = [float(row[3]) for row in rows]
    norm = [float(row[4]) for row in rows]
    if not all(math.isfinite(number) for number in loss + norm):
        raise ValueError(f"{path.name} has a nonfinite loss or gradient norm")
    timed = rows[first - 1 : last]
    if rounded_step_time:
        rate = GLOBAL_BATCH * SEQUENCE_LENGTH / GPUS / median(float(row[2]) for row in timed)
    else:
        rate = median(int(row[5].replace(",", "")) for row in timed) / GPUS
    if all(row[7] and row[8] for row in rows):
        reserved = [float(row[7]) for row in rows]
        retries = [int(row[8]) for row in rows]
    else:
        memory = [
            json.loads((path / f"memory-rank{rank}.json").read_text()) for rank in range(GPUS)
        ]
        if any([r["step"] for r in rank] != list(range(1, steps + 1)) for rank in memory):
            raise ValueError(f"{path.name} has incomplete allocator telemetry")
        reserved = [max(row["peak_reserved_gib"] for row in ranks) for ranks in zip(*memory)]
        retries = [max(row["allocator_retries"] for row in ranks) for ranks in zip(*memory)]
    return {
        "recipe": (path / "recipe.txt").read_text().strip(),
        "tok_s_gpu": rate,
        "peak_allocated_gib": max(float(row[6]) for row in timed),
        "peak_reserved_gib": max(reserved[first - 1 : last]),
        "warmup_max_rank_retries": sum(retries[: first - 1]),
        "timed_max_rank_retries": sum(retries[first - 1 : last]),
        "loss_by_step": loss,
        "gradient_norm_by_step": norm,
    }


def summarize(path, first, last):
    metadata = dict(line.split("=", 1) for line in (path / "run.txt").read_text().splitlines())
    steps = int(metadata["steps"])
    if not 1 <= first <= last <= steps:
        raise ValueError(f"Invalid timing window {first}–{last} for {steps} updates")
    params, flops = model_size_and_flops(json.loads((path / "config.json").read_text()))
    mode = metadata["mode"]
    if mode == "stack":
        groups = {
            "bf16": ("01-bf16", "06-bf16"),
            "fp8_matched": ("02-fp8-matched", "05-fp8-matched"),
            "fp8_tuned": ("03-fp8-tuned", "04-fp8-tuned"),
        }
    elif mode in ("matched", "tuned"):
        groups = {"bf16": ("01-bf16", "04-bf16"), "fp8": ("02-fp8", "03-fp8")}
    else:
        groups = {mode: (f"01-{mode}",)}
    arms = {
        name: read_arm(path / name, steps, first, last, rounded_step_time=mode == "stack")
        for names in groups.values()
        for name in names
    }
    corpus_digests = {(path / name / "corpus.sha256").read_text() for name in arms}
    if len(corpus_digests) != 1:
        raise ValueError("Arms used different sample order")
    metrics = {
        **metadata,
        "parameters": params,
        "training_flops_per_token": sum(flops.values()),
        "training_flops_breakdown": flops,
        "timing_window": [first, last],
        "corpus_digests": corpus_digests.pop().splitlines(),
        "arms": arms,
    }
    for precision, names in groups.items():
        repeats = [arms[name] for name in names]
        rate = median(arm["tok_s_gpu"] for arm in repeats)
        metrics[precision] = {
            "tok_s_gpu": rate,
            "mfu_percent": 100 * rate * sum(flops.values()) / H200_BF16_FLOPS
            if precision == "bf16"
            else None,
            "peak_allocated_gib": max(arm["peak_allocated_gib"] for arm in repeats),
            "peak_reserved_gib": max(arm["peak_reserved_gib"] for arm in repeats),
            "warmup_max_rank_retries": max(arm["warmup_max_rank_retries"] for arm in repeats),
            "timed_max_rank_retries": max(arm["timed_max_rank_retries"] for arm in repeats),
        }
    if mode == "stack":
        for precision in ("fp8_matched", "fp8_tuned"):
            metrics[precision].update(compare(arms, groups["bf16"], groups[precision]))
    elif mode in ("matched", "tuned"):
        metrics.update(compare(arms, groups["bf16"], groups["fp8"]))
    return metrics


def compare(arms, bf16_names, fp8_names):
    pairs = [(arms[bf16], arms[fp8]) for bf16, fp8 in zip(bf16_names, fp8_names, strict=True)]
    speedups = [fp8["tok_s_gpu"] / bf16["tok_s_gpu"] for bf16, fp8 in pairs]
    return {
        "speedups_in_arm_order": speedups,
        "speedup": median(speedups),
        "max_abs_paired_loss_delta": max(
            abs(a - b)
            for bf16, fp8 in pairs
            for a, b in zip(bf16["loss_by_step"], fp8["loss_by_step"], strict=True)
        ),
        "max_relative_paired_norm_delta": max(
            abs(a - b) / max(abs(a), 1e-12)
            for bf16, fp8 in pairs
            for a, b in zip(
                bf16["gradient_norm_by_step"], fp8["gradient_norm_by_step"], strict=True
            )
        ),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--first", type=int)
    parser.add_argument("--last", type=int)
    args = parser.parse_args()
    try:
        is_stack = "mode=stack" in (args.run / "run.txt").read_text().splitlines()
        first = args.first if args.first is not None else (3 if is_stack else 7)
        last = args.last if args.last is not None else (10 if is_stack else 12)
        result = summarize(args.run, first, last)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
