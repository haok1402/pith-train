"""FSDP2 layouts and gradient setup for direct dense and pipeline training."""

from dataclasses import dataclass
from itertools import batched

import torch
from torch import nn
from torch.distributed.device_mesh import DeviceMesh
from torch.distributed.fsdp import FSDPModule, MixedPrecisionPolicy, fully_shard

from pithtrain.contexts import training
from pithtrain.modules.fp8_param_gather import (
    install_fp8_param_gather,
    install_raw_fp8_param_gather,
)
from pithtrain.modules.fsdp_forward import install_lean_hooks, register_fsdp_forward_method
from pithtrain.modules.wgrad_accumulation import (
    install_raw_main_grad,
    install_side_grads,
    install_wgrad_accumulation,
)
from pithtrain.operators.grouped_linear import FP8GroupedLinear
from pithtrain.operators.linear import FP8Linear

__all__ = ["keep_weights_gathered", "reshard_weights"]


@dataclass(frozen=True, slots=True)
class ShardingPolicy:
    """
    Specify whether FSDP2 reshards after forward and how many decoder layers each shard group holds.
    """

    reshard_after_forward: bool
    layers_per_group: int

    def __post_init__(self) -> None:
        """
        Require a positive integer number of decoder layers per shard group.
        """
        if type(self.layers_per_group) is not int or self.layers_per_group < 1:
            raise ValueError("layers_per_group must be a positive integer")


def keep_weights_gathered(*, layers_per_group: int = 1) -> ShardingPolicy:
    """
    Keep weights gathered between micro-batches and reduce gradients at the final backward of each
    step.
    """
    return ShardingPolicy(False, layers_per_group)


def reshard_weights(*, layers_per_group: int = 1) -> ShardingPolicy:
    """
    Reshard weights after forward and reduce gradients at each micro-batch's backward.
    """
    return ShardingPolicy(True, layers_per_group)


def _mixed_precision(*, cast: bool) -> MixedPrecisionPolicy:
    """
    Gather parameters in BF16 and reduce gradients in FP32, with optional forward input casting.
    """
    bf16, fp32 = training.PARAM_DTYPE, torch.float32
    return MixedPrecisionPolicy(param_dtype=bf16, reduce_dtype=fp32, cast_forward_inputs=cast)


def _set_gradient_sum(model: nn.Module) -> None:
    """
    Set every FSDP module to sum gradients so the training step can normalize by the global token
    count.
    """
    for module in model.modules():
        if isinstance(module, FSDPModule):
            module.set_gradient_divide_factor(1.0)


def shard_dense(model: nn.Module, policy: ShardingPolicy) -> None:
    """
    Shard decoder layer groups over the dense data-parallel world. Shard untied model edges
    separately and keep tied weights together on the root.
    """
    mp = _mixed_precision(cast=False)
    reshard = policy.reshard_after_forward
    for layers in batched(model.layers, policy.layers_per_group):
        fully_shard(list(layers), mp_policy=mp, reshard_after_forward=reshard)
    if model.embed_tokens.weight is not model.lm_head.weight:
        for edge in (model.embed_tokens, model.lm_head):
            fully_shard(edge, mp_policy=mp, reshard_after_forward=reshard)
    fully_shard(model, mp_policy=mp, reshard_after_forward=False)
    _set_gradient_sum(model)


def shard_pipeline(model: nn.Sequential, attn_mesh: DeviceMesh, expt_mesh: DeviceMesh) -> None:
    """
    Shard each V-chunk on the attention mesh and routed experts on the expert mesh. Register staged
    forwards and gradient hooks, and install FP8 gather hooks when FP8 training is enabled.
    """
    mp = _mixed_precision(cast=True)
    install_lean_hooks()
    # FSDP2 shards submodules before their parents; the walk stops at a sharded submodule, so
    # the expert parameters stay out of the layer's group.
    for chunk in model:
        for name, child in chunk.named_children():
            if name != "layers" and next(child.parameters(), None) is not None:
                fully_shard(child, mesh=attn_mesh, reshard_after_forward=True, mp_policy=mp)
        for layer in chunk.layers.values():
            if hasattr(layer.mlp, "experts"):
                fully_shard(
                    layer.mlp.experts,
                    mesh=expt_mesh,
                    reshard_after_forward=False,
                    mp_policy=mp,
                )
                if hasattr(layer.mlp.experts, "forward_from_tokens"):
                    register_fsdp_forward_method(layer.mlp.experts, "forward_from_tokens")
            fully_shard(layer, mesh=attn_mesh, reshard_after_forward=False, mp_policy=mp)
            register_fsdp_forward_method(layer, "forward_stage1")
            register_fsdp_forward_method(layer, "forward_stage3")
            register_fsdp_forward_method(layer, "forward_stage5")
        fully_shard(chunk, mesh=attn_mesh, reshard_after_forward=False, mp_policy=mp)

    _set_gradient_sum(model)

    # Gathering FP8 weights in FP8 gives the same operands as quantizing the gathered bf16 weight.
    if training.fp8:
        install_fp8_param_gather(model, (FP8Linear, FP8GroupedLinear))
        # gpt-oss raw expert parameters; must follow the call above, which resets the registry.
        install_raw_fp8_param_gather(model)
    install_wgrad_accumulation(model)
    install_raw_main_grad(model)
    install_side_grads(model)
