"""FSDP2 layouts and gradient setup for direct dense and pipeline training."""

from collections.abc import Callable, Iterable

import torch
from torch import nn
from torch.distributed.device_mesh import DeviceMesh
from torch.distributed.fsdp import FSDPModule, MixedPrecisionPolicy, fully_shard
from torch.distributed.tensor import DTensor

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


def _groups(module: nn.Module):
    """
    Read FSDP's group layout. Its public API exposes setters for resharding but no layout getter.
    """
    state = fully_shard.state(module)
    return state._fsdp_param_groups if state is not None else ()


def _parameter_layout(model: nn.Module) -> dict:
    """
    Record parameter names, shapes, devices, dtypes, trainability and aliases before prepare.
    """
    aliases = {}
    return {
        name: (
            param.shape,
            param.device,
            param.dtype,
            param.requires_grad,
            aliases.setdefault(id(param), name),
        )
        for name, param in model.named_parameters(remove_duplicate=False)
    }


def _prepare(model: nn.Module, prepare: Callable[[nn.Module], None]) -> None:
    """
    Apply the recipe in place, preserving the parameter layout needed by initialization and I/O.
    """
    before = _parameter_layout(model)
    result = prepare(model)
    if result is not None:
        raise ValueError(
            f"training.prepare must change the model in place and return None, got {type(result).__name__}"
        )
    after = _parameter_layout(model)
    for name in before.keys() | after.keys():
        if before.get(name) != after.get(name):
            raise ValueError(
                f"training.prepare changed parameter {name!r}: expected {before.get(name)}, got {after.get(name)} "
                "(shape, device, dtype, requires_grad, alias)"
            )
    for name, module in model.named_modules():
        for group in _groups(module):
            for param in group.fsdp_params:
                policy = param.mp_policy
                if policy.reduce_dtype != torch.float32:
                    raise ValueError(
                        f"training.prepare set reduce_dtype={policy.reduce_dtype} for {name or '<root>'}; expected torch.float32"
                    )
                if policy.param_dtype != training.PARAM_DTYPE:
                    raise ValueError(
                        f"training.prepare set param_dtype={policy.param_dtype} for {name or '<root>'}; expected {training.PARAM_DTYPE}"
                    )


def prepare_fsdp(
    model: nn.Module, prepare: Callable[[nn.Module], None], decoder_layers: Iterable[nn.Module]
) -> bool:
    """
    Validate and configure recipe-owned FSDP, then report whether to defer gradient sync.
    """
    _prepare(model, prepare)
    if not isinstance(model, FSDPModule):
        raise ValueError("training.prepare must fully_shard the full-model root")
    for name, param in model.named_parameters():
        if not isinstance(param, DTensor):
            raise ValueError(f"training.prepare left parameter {name!r} unsharded")
    _set_gradient_sum(model)
    groups = {group for layer in decoder_layers for group in _groups(layer)}
    return not any(group._reshard_after_forward for group in groups or _groups(model))


def shard_pipeline(model: nn.Sequential, attn_mesh: DeviceMesh, expt_mesh: DeviceMesh) -> None:
    """
    Shard each V-chunk on the attention mesh and routed experts on the expert mesh. Register staged
    forwards and gradient hooks, and install FP8 gather hooks when FP8 training is enabled.
    """
    mp = _mixed_precision(cast=True)
    install_lean_hooks()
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

    if training.fp8:
        install_fp8_param_gather(model, (FP8Linear, FP8GroupedLinear))
        install_raw_fp8_param_gather(model)
    install_wgrad_accumulation(model)
    install_raw_main_grad(model)
    install_side_grads(model)
