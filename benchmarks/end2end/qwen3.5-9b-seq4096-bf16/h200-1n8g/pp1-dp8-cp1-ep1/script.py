"""Benchmark Qwen3.5-9B at 4K tokens on one 8-GPU H200 node: pp 1, dp 8, cp 1, ep 1."""

from itertools import batched
from pathlib import Path
from typing import cast

import torch
from torch import nn
from torch.distributed.fsdp import MixedPrecisionPolicy, fully_shard

from pithtrain.models.qwen35 import Qwen35TextModel
from pithtrain.modules.training import make_adamw_optimizer, make_constant_scheduler
from pithtrain.tasks.pretrain_lm import PretrainLMCfg, launch


def customize(model: nn.Module) -> None:
    """
    Recompute: all 32 decoder layers retain activations at micro-batch 4. Linear-attention
    layers bypass the inner Gated DeltaNet checkpoint.

    Sharding: FSDP2 over all data-parallel ranks, in groups of eight decoder layers plus the
    embedding, the LM head and the root, with BF16 parameters and FP32 gradient reduction. The
    gradient divide factor is 1.0 because the training step normalizes by the global token count.
    """
    model = cast(Qwen35TextModel, model)
    for layer in model.layers:
        layer.forward = layer.forward_stock_stages
        if layer.is_linear:
            layer.linear_attn.forward = layer.linear_attn.block
    mp = MixedPrecisionPolicy(param_dtype=torch.bfloat16, reduce_dtype=torch.float32)
    for layers in batched(model.layers, 8):
        fully_shard(list(layers), mp_policy=mp, reshard_after_forward=True)
        layers[0].set_gradient_divide_factor(1.0)
    for module in (model.embed_tokens, model.lm_head):
        fully_shard(module, mp_policy=mp, reshard_after_forward=True)
        module.set_gradient_divide_factor(1.0)
    fully_shard(model, mp_policy=mp, reshard_after_forward=False)
    model.set_gradient_divide_factor(1.0)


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
training.customize = customize
training.lr = 1e-5
training.max_steps = 12
training.micro_batch_size = 4
training.global_batch_size = 64
training.sequence_length = 4096
training.fp8 = False
training.benchmark = True


if __name__ == "__main__":
    launch(cfg)
