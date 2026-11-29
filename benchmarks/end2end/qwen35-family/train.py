"""Run the current dense FSDP2 training path with the family benchmark recipes."""

import argparse
import json
import os
import runpy
import sys
from functools import partial
from itertools import batched
from pathlib import Path
from types import MethodType

import torch
from torch.distributed.fsdp import MixedPrecisionPolicy, fully_shard
from torch.nn import functional as F
from transformers import AutoConfig

STOCK_SCRIPT = (
    Path(__file__).resolve().parent.parent / "qwen3.5-27b-seq4096-bf16/h200-1n8g/fsdp2/script.py"
)


def tied_forward(model, tokens):
    hidden_states = F.embedding(tokens, model.embed_tokens.weight)
    rotary_posemb = tuple(t.unsqueeze(0) for t in model.rotary_emb(tokens.size(1)))
    for layer in model.layers:
        hidden_states = layer(hidden_states, rotary_posemb)
    return model.embed_tokens(model.norm(hidden_states))


def shard_family(model, mesh, *, checkpoint_layers, group_size, tied, **checkpoint_options):
    if tied:
        # The BF16 projection owns the published shared checkpoint key and accumulates its
        # matrix gradient in FP32. FSDP combines it with the embedding lookup gradient.
        model.embed_tokens = model.lm_head
        model.lm_head = None
        model.forward = MethodType(tied_forward, model)

    checkpoint_layers(model, **checkpoint_options)
    mp = MixedPrecisionPolicy(param_dtype=torch.bfloat16, reduce_dtype=torch.float32)
    for blocks in batched(model.layers, group_size):
        fully_shard(list(blocks), mesh=mesh, mp_policy=mp, reshard_after_forward=True)
        blocks[0].set_gradient_divide_factor(1.0)

    if not tied:
        fp8 = checkpoint_options["fp8"]
        fully_shard(model.embed_tokens, mesh=mesh, mp_policy=mp, reshard_after_forward=True)
        if fp8:
            model.embed_tokens.set_unshard_in_backward(False)
        model.embed_tokens.set_gradient_divide_factor(1.0)

        fully_shard(model.lm_head, mesh=mesh, mp_policy=mp, reshard_after_forward=not fp8)
        model.lm_head.set_gradient_divide_factor(1.0)

    fully_shard(model, mesh=mesh, mp_policy=mp, reshard_after_forward=False)
    model.set_gradient_divide_factor(1.0)


def record_memory(train_step, records, cfg, dataset, step):
    retries = torch.cuda.memory_stats()["num_alloc_retries"]
    train_step(cfg, dataset, step)
    memory = torch.cuda.memory_stats()
    records.append(
        {
            "step": step + 1,
            "peak_reserved_gib": memory["reserved_bytes.all.peak"] / 1024**3,
            "allocator_retries": memory["num_alloc_retries"] - retries,
        }
    )


def main():
    # Parse the family-only argument separately and leave the remaining CLI to the stock runner.
    family = argparse.ArgumentParser(add_help=False)
    family.add_argument("--fsdp-group-size", type=int, default=2)
    family.add_argument("--memory-log-dir", required=True, type=Path)
    family.add_argument("--packed-weights", type=Path)
    options, sys.argv[1:] = family.parse_known_args()
    if options.fsdp_group_size < 1:
        family.error("--fsdp-group-size must be positive")
    stock = runpy.run_path(str(STOCK_SCRIPT))
    args = stock["parse_args"]()
    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))

    from pithtrain.tasks import pretrain_lm

    if options.packed_weights is not None:
        from packed_weights import load_packed_hf

        if args.weights is None:
            family.error("--packed-weights requires --weights")
        pretrain_lm.load_hf_into_model = partial(load_packed_hf, options.packed_weights)

    cfg = pretrain_lm.PretrainLMCfg()
    shard = stock["customize"](cfg, args)
    tied = AutoConfig.from_pretrained(args.model).get_text_config().tie_word_embeddings
    if tied or options.fsdp_group_size != 2:
        shard = partial(
            shard_family,
            checkpoint_layers=stock["checkpoint_layers"],
            group_size=options.fsdp_group_size,
            tied=tied,
            **shard.keywords,
        )

    # The current task logs max allocated GPU memory. Collect allocator retries and reserved
    # peaks per rank outside its step timer and merge them offline.
    records = []
    pretrain_lm.train_step = partial(record_memory, pretrain_lm.train_step, records)
    with stock["bulk_reduce_scatter_packing"](cfg.training.fp8):
        pretrain_lm.launch(cfg, shard_dense_model=shard)
    path = options.memory_log_dir / f"memory-rank{os.environ['RANK']}.json"
    path.write_text(json.dumps(records) + "\n")


if __name__ == "__main__":
    main()
