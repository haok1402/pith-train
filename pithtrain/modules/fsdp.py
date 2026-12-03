"""
Configure FSDP2 and register DualPipeV stage forwards.
"""

import torch
from torch import nn
from torch.distributed.device_mesh import DeviceMesh
from torch.distributed.fsdp import (
    FSDPModule,
    MixedPrecisionPolicy,
    fully_shard,
    register_fsdp_forward_method,
)

from pithtrain.contexts import training
from pithtrain.modules.fp8_param_gather import (
    install_fp8_param_gather,
    install_raw_fp8_param_gather,
)
from pithtrain.modules.wgrad_accumulation import (
    install_raw_main_grad,
    install_side_grads,
    install_wgrad_accumulation,
)
from pithtrain.operators.grouped_linear import FP8GroupedLinear
from pithtrain.operators.linear import FP8Linear


def shard_pipeline(model: nn.Sequential, attn_mesh: DeviceMesh, expt_mesh: DeviceMesh) -> None:
    """
    Shard each V-chunk on the attention mesh and routed experts on the expert mesh.
    Register staged forwards and gradient hooks, and install FP8 gather hooks under FP8 training.
    """
    bf16, fp32 = training.PARAM_DTYPE, torch.float32
    mp = MixedPrecisionPolicy(param_dtype=bf16, reduce_dtype=fp32, cast_forward_inputs=True)
    for chunk in model:
        for name, child in chunk.named_children():
            if name != "layers" and next(child.parameters(), None) is not None:
                fully_shard(child, mesh=attn_mesh, reshard_after_forward=True, mp_policy=mp)
        for layer in chunk.layers.values():
            if hasattr(layer.mlp, "experts"):
                experts = layer.mlp.experts
                fully_shard(experts, mesh=expt_mesh, reshard_after_forward=False, mp_policy=mp)
                if hasattr(experts, "forward_from_tokens"):
                    register_fsdp_forward_method(experts, "forward_from_tokens")
            fully_shard(layer, mesh=attn_mesh, reshard_after_forward=False, mp_policy=mp)
            register_fsdp_forward_method(layer, "forward_stage1")
            register_fsdp_forward_method(layer, "forward_stage3")
            register_fsdp_forward_method(layer, "forward_stage5")
        fully_shard(chunk, mesh=attn_mesh, reshard_after_forward=False, mp_policy=mp)

    for module in model.modules():
        if isinstance(module, FSDPModule):
            module.set_gradient_divide_factor(1.0)

    if training.fp8:
        install_fp8_param_gather(model, (FP8Linear, FP8GroupedLinear))
        install_raw_fp8_param_gather(model)
    install_wgrad_accumulation(model)
    install_raw_main_grad(model)
    install_side_grads(model)
