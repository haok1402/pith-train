"""Benchmark Qwen3.5-4B at 4K tokens on one 8-GPU H200 node: pp 1, dp 8, cp 1, ep 1."""

from itertools import batched
from pathlib import Path
from typing import cast

import torch
from torch import nn
from torch.distributed.fsdp import MixedPrecisionPolicy, fully_shard

from pithtrain.models.qwen35 import Qwen35TextModel
from pithtrain.modules.training import make_adamw_optimizer, make_constant_scheduler
from pithtrain.tasks.pretrain_lm import PretrainLMCfg, launch


def prepare(model: nn.Module) -> None:
    """
    Tie the embedding and LM head weights. Shard the decoder in groups of four layers and
    shard the shared weights with the root. Use BF16 parameters and FP32 gradient reduction,
    keeping the BF16 parameters gathered after forward.
    """
    model = cast(Qwen35TextModel, model)
    model.lm_head.weight = model.embed_tokens.weight
    bf16, fp32 = torch.bfloat16, torch.float32
    mp = MixedPrecisionPolicy(param_dtype=bf16, reduce_dtype=fp32, cast_forward_inputs=False)
    for layers in batched(model.layers, 4):
        fully_shard(list(layers), mp_policy=mp, reshard_after_forward=False)
    fully_shard(model, mp_policy=mp, reshard_after_forward=False)


cfg = PretrainLMCfg()
cfg.dataset = Path("/synthetic")

distributed = cfg.distributed
distributed.pipeline_parallel_size = 1
distributed.context_parallel_size = 1
distributed.expert_parallel_size = 1

training = cfg.training
training.model = Path("examples/pretrain_lm/qwen3.5-4b")
training.optimizer = make_adamw_optimizer
training.scheduler = make_constant_scheduler
training.prepare = prepare
training.defer_gradient_sync = True
training.lr = 1e-5
training.max_steps = 12
training.micro_batch_size = 4
training.global_batch_size = 64
training.sequence_length = 4096
training.fp8 = False
training.benchmark = True


if __name__ == "__main__":
    launch(cfg)
