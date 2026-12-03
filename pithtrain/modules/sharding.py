"""Configure recipe-owned full-model FSDP and shard DualPipeV chunks."""

from collections.abc import Iterable, Iterator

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


def _set_gradient_sum(model: nn.Module) -> None:
    """
    Set every FSDP module to sum gradients so the training step can normalize by the global token
    count.
    """
    for module in model.modules():
        if isinstance(module, FSDPModule):
            module.set_gradient_divide_factor(1.0)


def _fsdp_groups(
    model: nn.Module,
) -> Iterator[tuple[str, torch.dtype | None, bool, tuple[nn.Module, ...]]]:
    """
    Read populated groups and their policies. FSDP exposes no public layout getter.
    """
    seen = set()
    for name, module in model.named_modules():
        if not isinstance(module, FSDPModule):
            continue
        state = fully_shard.state(module)
        for group in state._fsdp_param_groups:
            if group in seen or not group.fsdp_params:
                continue
            seen.add(group)
            reshard = group._reshard_after_forward and not (
                module is model and state._auto_reshard_after_forward
            )
            owners = tuple(param._module_info.module for param in group.fsdp_params)
            yield name or "<root>", group.fsdp_params[0].mp_policy.reduce_dtype, reshard, owners


def keeps_weights_gathered(groups, decoder_layers: Iterable[nn.Module]) -> bool:
    """
    Defer gradient sync iff no populated decoder group reshards after forward.
    """
    decoder_modules = {module for layer in decoder_layers for module in layer.modules()}
    return not any(
        reshard and not decoder_modules.isdisjoint(owners) for _, _, reshard, owners in groups
    )


def configure_fsdp(model: nn.Module, decoder_layers: Iterable[nn.Module]) -> bool:
    """
    Validate the recipe's meta layout, configure summed gradients and infer the sync cadence.
    """
    if not isinstance(model, FSDPModule):
        raise ValueError("training.prepare must fully_shard the full-model root")
    for name, param in model.named_parameters():
        if not param.is_meta or param.dtype != torch.float32:
            raise ValueError(
                f"training.prepare left parameter {name!r} with device={param.device} "
                f"and dtype={param.dtype}. Expected meta and torch.float32."
            )
        if not isinstance(param, DTensor):
            raise ValueError(f"training.prepare left parameter {name!r} unsharded")
    groups = tuple(_fsdp_groups(model))
    for name, reduce_dtype, _, _ in groups:
        if reduce_dtype != torch.float32:
            raise ValueError(
                f"training.prepare set reduce_dtype={reduce_dtype} for {name}. Expected torch.float32."
            )
    _set_gradient_sum(model)
    return keeps_weights_gathered(groups, decoder_layers)


def shard_pipeline(model: nn.Sequential, attn_mesh: DeviceMesh, expt_mesh: DeviceMesh) -> None:
    """
    Shard each V-chunk on the attention mesh and routed experts on the expert mesh. Register staged
    forwards and gradient hooks, and install FP8 gather hooks when FP8 training is enabled.
    """
    bf16, fp32 = training.PARAM_DTYPE, torch.float32
    mp = MixedPrecisionPolicy(param_dtype=bf16, reduce_dtype=fp32, cast_forward_inputs=True)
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
