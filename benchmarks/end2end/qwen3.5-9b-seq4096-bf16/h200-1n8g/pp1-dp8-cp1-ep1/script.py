"""Benchmark Qwen3.5-9B at 4K tokens on one 8-GPU H200 node: pp 1, dp 8, cp 1, ep 1."""

import argparse
from functools import partial
from itertools import batched
from pathlib import Path
from typing import cast

import torch
from torch import nn
from torch.distributed.fsdp import MixedPrecisionPolicy, fully_shard

from pithtrain.models.qwen35 import Qwen35TextModel
from pithtrain.modules.training import make_adamw_optimizer, make_constant_scheduler
from pithtrain.tasks.pretrain_lm import PretrainLMCfg, launch


def prepare(
    model: nn.Module, *, optimizer_only: bool = False, layers_per_group: int = 4
) -> None:
    """
    Shard the decoder groups, embedding, LM head and root over the data-parallel ranks with
    BF16 compute parameters and FP32 gradient reduction. Optimizer-only mode keeps those
    compute parameters unsharded across the micro-batches.
    """
    model = cast(Qwen35TextModel, model)
    bf16, fp32 = torch.bfloat16, torch.float32
    mp = MixedPrecisionPolicy(param_dtype=bf16, reduce_dtype=fp32, cast_forward_inputs=False)
    for layers in batched(model.layers, layers_per_group):
        fully_shard(list(layers), mp_policy=mp, reshard_after_forward=not optimizer_only)
    for module in (model.embed_tokens, model.lm_head):
        fully_shard(module, mp_policy=mp, reshard_after_forward=not optimizer_only)
    fully_shard(model, mp_policy=mp, reshard_after_forward=False)


cfg = PretrainLMCfg()
cfg.dataset = Path("/synthetic")

distributed = cfg.distributed
distributed.pipeline_parallel_size = 1
distributed.context_parallel_size = 1
distributed.expert_parallel_size = 1

training = cfg.training
training.model = Path("examples/pretrain_lm/qwen3.5-9b")
training.optimizer = make_adamw_optimizer
training.scheduler = make_constant_scheduler
training.prepare = prepare
training.lr = 1e-5
training.max_steps = 12
training.micro_batch_size = 4
training.global_batch_size = 64
training.sequence_length = 4096
training.fp8 = False
training.benchmark = True


def use_optimizer_only(cfg: PretrainLMCfg, *, layers_per_group: int = 4) -> None:
    cfg.training.prepare = partial(
        prepare, optimizer_only=True, layers_per_group=layers_per_group
    )
    cfg.training.defer_gradient_sync = True


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--optimizer-only", action="store_true", help="Gather and reduce once per step."
    )
    if parser.parse_args().optimizer_only:
        use_optimizer_only(cfg)
    launch(cfg)
