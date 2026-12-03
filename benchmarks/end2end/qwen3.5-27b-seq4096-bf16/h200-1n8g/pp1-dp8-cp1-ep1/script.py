"""Benchmark Qwen3.5-27B at 4K tokens on one 8-GPU H200 node: pp 1, dp 8, cp 1, ep 1."""

from functools import partial
from pathlib import Path
from typing import cast

import torch
from torch import nn
from torch.distributed._composable import checkpoint
from torch.utils.checkpoint import create_selective_checkpoint_contexts

from pithtrain.models.qwen35 import Qwen35TextModel
from pithtrain.modules.sharding import reshard_weights
from pithtrain.modules.training import make_adamw_optimizer, make_constant_scheduler
from pithtrain.tasks.pretrain_lm import PretrainLMCfg, launch


def checkpoint_decoder(model: nn.Module) -> None:
    """
    Selectively checkpoint the first 52 of 64 decoder layers, the fewest that fit in memory, and
    the MLPs of the last 12, saving the matmul, Gated DeltaNet and FA4 forward outputs.
    """
    model = cast(Qwen35TextModel, model)
    saved_ops = [
        torch.ops.aten.mm.default,
        torch.ops.aten.addmm.default,
        torch.ops.pithtrain.gated_delta_rule_dense_fwd.default,
        torch.ops.pithtrain.flash_attn4_mha_fwd.default,
    ]
    selective = partial(create_selective_checkpoint_contexts, saved_ops)
    for i, layer in enumerate(model.layers):
        target = layer if i < len(model.layers) - 12 else layer.mlp
        checkpoint(target, context_fn=selective, preserve_rng_state=False)


cfg = PretrainLMCfg()
cfg.dataset = Path("/synthetic")

distributed = cfg.distributed
distributed.pipeline_parallel_size = 1
distributed.context_parallel_size = 1
distributed.expert_parallel_size = 1

training = cfg.training
training.model = Path("examples/pretrain_lm/qwen3.5-27b")
training.optimizer = make_adamw_optimizer
training.scheduler = make_constant_scheduler
training.sharding = reshard_weights(layers_per_group=2)
training.prepare = checkpoint_decoder
training.lr = 1e-5
training.max_steps = 12
training.micro_batch_size = 2
training.global_batch_size = 64
training.sequence_length = 4096
training.fp8 = False
training.benchmark = True


if __name__ == "__main__":
    launch(cfg)
