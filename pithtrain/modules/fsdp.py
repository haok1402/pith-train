"""
Configure FSDP2 and register DualPipeV stage forwards.
"""

import functools
from typing import Any

import torch
from torch import nn
from torch.distributed import _spmd_no_typecheck
from torch.distributed.device_mesh import DeviceMesh
from torch.distributed.fsdp import FSDPModule, MixedPrecisionPolicy, fully_shard
from torch.distributed.fsdp import (
    register_fsdp_forward_method as upstream_register_fsdp_forward_method,
)
from torch.distributed.fsdp._fully_shard._fsdp_common import (
    TrainingState,
    _dynamo_disable,
    is_bw,
)
from torch.distributed.fsdp._fully_shard._fsdp_param_group import (
    FSDPParamGroup,
    RegisterPostBackwardFunction,
)
from torch.distributed.fsdp._fully_shard._fsdp_state import FSDPState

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


def configure_fsdp(model: nn.Module) -> bool:
    """
    Sum gradients and defer sync to the last micro-batch when decoder groups retain weights.
    Use the root's forward policy when it owns the decoder. PyTorch retains the root by default.
    """
    if not isinstance(model, FSDPModule):
        raise ValueError("training.prepare must call fully_shard on the model itself")
    for module in model.modules():
        if isinstance(module, FSDPModule):
            module.set_gradient_divide_factor(1.0)
    groups = [
        group
        for layer in model.layers
        if isinstance(layer, FSDPModule)
        for group in fully_shard.state(layer)._fsdp_param_groups
    ]
    root = fully_shard.state(model)
    groups = groups or (() if root._auto_reshard_after_forward else root._fsdp_param_groups)
    return not any(group._reshard_after_forward for group in groups)


def shard_pipeline(model: nn.Sequential, attn_mesh: DeviceMesh, expt_mesh: DeviceMesh) -> None:
    """
    Shard each V-chunk on the attention mesh and routed experts on the expert mesh. Register staged
    forwards and gradient hooks, and install FP8 gather hooks when FP8 training is enabled.
    """
    bf16, fp32 = training.PARAM_DTYPE, torch.float32
    mp = MixedPrecisionPolicy(param_dtype=bf16, reduce_dtype=fp32, cast_forward_inputs=True)
    trim_fsdp_hook_overhead()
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

    for module in model.modules():
        if isinstance(module, FSDPModule):
            module.set_gradient_divide_factor(1.0)

    if training.fp8:
        install_fp8_param_gather(model, (FP8Linear, FP8GroupedLinear))
        install_raw_fp8_param_gather(model)
    install_wgrad_accumulation(model)
    install_raw_main_grad(model)
    install_side_grads(model)


SCALAR_TYPES = frozenset((bool, int, float, str, type(None)))
NOT_PLAIN, NEEDS_CAST = 1, 2


def scan_tree(x: Any, dtype: torch.dtype | None, grads: list) -> int:
    """
    Walk x once and return its flags: NOT_PLAIN unless x holds only tensors, tuples, named tuples,
    lists, None and scalars; NEEDS_CAST if casting its floating tensors to dtype (None: no cast)
    would change one. Appends its grad-requiring tensors to grads in depth-first order, the order
    of FSDP's collect_grad_tensors.
    """
    if isinstance(x, torch.Tensor):
        if x.requires_grad:
            grads.append(x)
        if dtype is not None and x.dtype != dtype and torch.is_floating_point(x):
            return NEEDS_CAST
        return 0
    if type(x) in SCALAR_TYPES or isinstance(x, (bool, int, float, str)):
        return 0
    if not (type(x) in (tuple, list) or (isinstance(x, tuple) and hasattr(type(x), "_fields"))):
        return NOT_PLAIN
    flags = 0
    for elem in x:
        if type(elem) not in SCALAR_TYPES:
            flags |= scan_tree(elem, dtype, grads)
    return flags


def scan_call(args: tuple, kwargs: dict, dtype: torch.dtype | None, grads: list) -> int:
    """
    Collect gradient inputs and casting flags from one staged forward call.
    """
    flags = scan_tree(args, dtype, grads)
    for value in kwargs.values():
        flags |= scan_tree(value, dtype, grads)
    return flags


def cast_tree(x: Any, dtype: torch.dtype) -> Any:
    """
    Matches FSDP's _cast_fp_tensor on a plain structure.
    """
    if isinstance(x, torch.Tensor):
        return x.to(dtype) if torch.is_floating_point(x) and x.dtype != dtype else x
    if type(x) in (tuple, list) or (isinstance(x, tuple) and hasattr(type(x), "_fields")):
        elements = [cast_tree(elem, dtype) for elem in x]
        return type(x)(*elements) if hasattr(type(x), "_fields") else type(x)(elements)
    return x


def replace_grad_tensors(x: Any, replacements) -> Any:
    """
    Insert the hooked tensors back into the original nested inputs.
    """
    if isinstance(x, torch.Tensor):
        return next(replacements) if x.requires_grad else x
    if type(x) in (tuple, list) or (isinstance(x, tuple) and hasattr(type(x), "_fields")):
        elements = [replace_grad_tensors(elem, replacements) for elem in x]
        return type(x)(*elements) if hasattr(type(x), "_fields") else type(x)(elements)
    return x


def cast_call_inputs(state: Any, args: tuple, kwargs: dict, flags: int) -> tuple[tuple, dict]:
    """
    FSDP's _cast_forward_inputs, given the scan_call flags of the arguments.
    """
    if flags & NOT_PLAIN:
        return state._cast_forward_inputs(args, kwargs)
    if flags & NEEDS_CAST:
        dtype = state._mp_policy.param_dtype
        return cast_tree(args, dtype), {
            name: cast_tree(value, dtype) for name, value in kwargs.items()
        }
    return args, kwargs


def register_fsdp_forward_method(module: nn.Module, method_name: str) -> None:
    """
    Register a staged call with a fast path for already-gathered layers. Use full FSDP hooks
    for all-gathers, tracing, prefetching and output casts. When weights stay gathered, keep
    FSDP's input casting, backward hook registration and forward order. During a gathered
    pre-backward call, only cast inputs.
    """
    if not isinstance(module, FSDPModule):
        upstream_register_fsdp_forward_method(module, method_name)
        return
    orig_method = getattr(module, method_name)

    @functools.wraps(orig_method)
    def wrapped_method(self, *args, **kwargs):
        """
        Run the staged forward with the FSDP work required for this call.
        """
        state = self._get_fsdp_state()
        groups, policy = state._fsdp_param_groups, state._mp_policy
        dtype = policy.param_dtype if policy.cast_forward_inputs else None
        if (
            state._training_state == TrainingState.PRE_BACKWARD
            and not torch.compiler.is_compiling()
            and policy.output_dtype is None
            and all(group.is_unsharded for group in groups)
        ):
            if dtype is not None:
                flags = scan_call(args, kwargs, dtype, [])
                args, kwargs = cast_call_inputs(state, args, kwargs, flags)
            return orig_method(*args, **kwargs)
        root = state._state_ctx.iter_forward_root
        if (
            not torch.is_grad_enabled()
            or torch.compiler.is_compiling()
            or is_bw()
            or torch._C._are_functorch_transforms_active()
            or state._training_state != TrainingState.IDLE
            or state._states_to_forward_prefetch
            or policy.output_dtype is not None
            or root is state
            or any(
                (root is None and group.comm_ctx.all_gather_state is not None)
                or group._training_state != TrainingState.IDLE
                or group._all_gather_result is not None
                or not group.is_unsharded
                or group._reshard_after_forward
                for group in groups
            )
        ):
            args, kwargs = state._pre_forward(self, args, kwargs)
            out = orig_method(*args, **kwargs)
            return state._post_forward(self, args, out)

        tensors = []
        flags = scan_call(args, kwargs, dtype, tensors)
        plain = not flags & NOT_PLAIN
        state._training_state = TrainingState.FORWARD
        args, kwargs = cast_call_inputs(state, args, kwargs, flags)
        recollect = bool(flags & NEEDS_CAST)
        for group in groups:
            group._training_state = TrainingState.FORWARD
            if not plain:
                args, kwargs = group._register_post_backward_hook(args, kwargs)
                continue

            if recollect:
                tensors = []
                scan_call(args, kwargs, None, tensors)
            recollect = True
            if tensors:
                applied = RegisterPostBackwardFunction.apply(group, *tensors)
                replacements = iter(applied)
                args = replace_grad_tensors(args, replacements)
                kwargs = {
                    name: replace_grad_tensors(value, replacements)
                    for name, value in kwargs.items()
                }
        out = orig_method(*args, **kwargs)
        for group in groups:
            group._record_post_forward()
            group._training_state = TrainingState.IDLE
        outs = []
        if not scan_tree(out, None, outs) & NOT_PLAIN:
            for tensor in outs:
                tensor.register_hook(state._pre_backward)
        else:
            out = state._register_pre_backward_hook(out)
        state._training_state = TrainingState.IDLE
        return out

    setattr(module, method_name, wrapped_method.__get__(module, type(module)))


HOOKS_TO_TRIM = (
    (FSDPState, "_pre_forward"),
    (FSDPState, "_post_forward"),
    (FSDPState, "_pre_backward"),
    (FSDPState, "_root_post_backward_final_callback"),
    (FSDPParamGroup, "pre_backward"),
    (FSDPParamGroup, "post_backward"),
)
PER_CALL_DISABLE_CODE = _dynamo_disable(lambda: None).__code__


def trim_fsdp_hook_overhead() -> None:
    """
    Replace the per-call torch._dynamo.disable wrapper of FSDP's step hooks with one built once,
    and trim post_backward when it has no gradient reduction to run.
    """
    for cls, name in HOOKS_TO_TRIM:
        hook = cls.__dict__[name]
        if getattr(hook, "__code__", None) is not PER_CALL_DISABLE_CODE:
            continue
        func = hook.__wrapped__
        if (cls, name) == (FSDPParamGroup, "post_backward"):
            post_backward = func

            @functools.wraps(post_backward)
            def trimmed(param_group, *unused):
                """
                Skip logging and profiling when post-backward has no reduction to run.
                """
                if param_group.reduce_grads:
                    return post_backward(param_group, *unused)
                with _spmd_no_typecheck():
                    param_group._training_state = TrainingState.POST_BACKWARD
                    param_group._post_backward_pending = True
                    param_group._set_unsharded_grad_dtypes(defer_upcast=False)
                    if param_group.reshard_after_backward:
                        param_group.reshard()

            func = trimmed
        setattr(
            cls, name, torch._dynamo.disable(func, recursive=True, reason="skipping FSDP hooks")
        )
