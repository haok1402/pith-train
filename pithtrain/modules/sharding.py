"""
Configure recipe-owned full-model FSDP and shard DualPipeV chunks.

FSDP2 forward methods with a lean path for the repeated calls of a step.

FSDP's register_fsdp_forward_method runs its full pre- and post-forward around every call. Under
reshard_after_forward=False the parameters stay unsharded from a group's first call of the step to
the end-of-step reduce, so from the second call on most of that work is host-side overhead.

register_fsdp_forward_method here takes FSDP's full path whenever a precondition fails (a group
not unsharded or with an all-gather in flight, a pending forward root, forward prefetching, an
output cast, no grad mode, tracing). Otherwise it performs only the per-call side effects, through
FSDP's own functions and in its order: the training-state transitions, the mixed-precision input
cast, RegisterPostBackwardFunction on the grad-requiring inputs, the post-forward order record and
the pre-backward hook on every grad-requiring output. A call to a module in PRE_BACKWARD does only
the input cast.

install_lean_hooks builds the dynamo-disable wrapper of FSDP's hooks once instead of on every call,
and drops the debug log and profiler ranges of a post-backward that reduces nothing.
"""

import functools
from collections.abc import Iterable, Iterator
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
from torch.distributed.tensor import DTensor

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


def is_sequence(x: Any) -> bool:
    return type(x) in (tuple, list) or (isinstance(x, tuple) and hasattr(type(x), "_fields"))


def rebuild_sequence(x: Any, elems) -> Any:
    return type(x)(*elems) if hasattr(type(x), "_fields") else type(x)(elems)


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
    if not is_sequence(x):
        return NOT_PLAIN
    flags = 0
    for elem in x:
        if type(elem) not in SCALAR_TYPES:
            flags |= scan_tree(elem, dtype, grads)
    return flags


def scan_call(args: tuple, kwargs: dict, dtype: torch.dtype | None, grads: list) -> int:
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
    if is_sequence(x):
        return rebuild_sequence(x, [cast_tree(elem, dtype) for elem in x])
    return x


def replace_grad_tensors(x: Any, replacements) -> Any:
    if isinstance(x, torch.Tensor):
        return next(replacements) if x.requires_grad else x
    if is_sequence(x):
        return rebuild_sequence(x, [replace_grad_tensors(elem, replacements) for elem in x])
    return x


def backward_state_call_ok(state: Any) -> bool:
    """
    Whether a call to a module in PRE_BACKWARD needs only the input cast.
    """

    if torch.compiler.is_compiling() or state._mp_policy.output_dtype is not None:
        return False
    return all(group.is_unsharded for group in state._fsdp_param_groups)


def forward_cast_dtype(state: Any) -> torch.dtype | None:
    policy = state._mp_policy
    return policy.param_dtype if policy.cast_forward_inputs else None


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


def repeat_call_ok(state: Any) -> bool:
    """
    Whether a call may take the lean path: FSDP's full pre- and post-forward would reduce to the
    side effects the lean path performs.
    """
    if not torch.is_grad_enabled() or torch.compiler.is_compiling() or is_bw():
        return False
    if torch._C._are_functorch_transforms_active():
        return False
    if state._training_state != TrainingState.IDLE or state._states_to_forward_prefetch:
        return False
    if state._mp_policy.output_dtype is not None:
        return False

    root = state._state_ctx.iter_forward_root
    if root is state:
        return False
    for group in state._fsdp_param_groups:
        if root is None and group.comm_ctx.all_gather_state is not None:
            return False
        if group._training_state != TrainingState.IDLE or group._all_gather_result is not None:
            return False
        if not group.is_unsharded or group._reshard_after_forward:
            return False
    return True


def register_fsdp_forward_method(module: nn.Module, method_name: str) -> None:
    """
    Drop-in for torch.distributed.fsdp.register_fsdp_forward_method that takes the lean path for
    the repeated calls of a step.
    """
    if not isinstance(module, FSDPModule):
        upstream_register_fsdp_forward_method(module, method_name)
        return
    orig_method = getattr(module, method_name)

    @functools.wraps(orig_method)
    def wrapped_method(self, *args, **kwargs):
        state = self._get_fsdp_state()
        if state._training_state == TrainingState.PRE_BACKWARD and backward_state_call_ok(state):
            dtype = forward_cast_dtype(state)
            if dtype is not None:
                flags = scan_call(args, kwargs, dtype, [])
                args, kwargs = cast_call_inputs(state, args, kwargs, flags)
            return orig_method(*args, **kwargs)
        if not repeat_call_ok(state):
            args, kwargs = state._pre_forward(self, args, kwargs)
            out = orig_method(*args, **kwargs)
            return state._post_forward(self, args, out)
        groups = state._fsdp_param_groups
        tensors = []
        flags = scan_call(args, kwargs, forward_cast_dtype(state), tensors)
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


LEAN_HOOKS = (
    (FSDPState, "_pre_forward"),
    (FSDPState, "_post_forward"),
    (FSDPState, "_pre_backward"),
    (FSDPState, "_root_post_backward_final_callback"),
    (FSDPParamGroup, "pre_backward"),
    (FSDPParamGroup, "post_backward"),
)
PER_CALL_DISABLE_CODE = _dynamo_disable(lambda: None).__code__


def lean_post_backward(post_backward):
    """
    Wrap FSDPParamGroup.post_backward so that a backward that reduces nothing skips FSDP's debug log
    and profiler ranges; one that reduces runs FSDP's own.
    """

    @functools.wraps(post_backward)
    def lean(param_group, *unused):
        if param_group.reduce_grads:
            return post_backward(param_group, *unused)
        with _spmd_no_typecheck():
            param_group._training_state = TrainingState.POST_BACKWARD
            param_group._post_backward_pending = True
            param_group._set_unsharded_grad_dtypes(defer_upcast=False)
            if param_group.reshard_after_backward:
                param_group.reshard()

    return lean


def install_lean_hooks() -> None:
    """
    Replace the per-call torch._dynamo.disable wrapper of FSDP's step hooks with one built once,
    with lean_post_backward around post_backward. Hooks not decorated that way are left alone.
    """
    for cls, name in LEAN_HOOKS:
        hook = cls.__dict__[name]
        if getattr(hook, "__code__", None) is not PER_CALL_DISABLE_CODE:
            continue
        func = hook.__wrapped__
        if (cls, name) == (FSDPParamGroup, "post_backward"):
            func = lean_post_backward(func)
        setattr(
            cls, name, torch._dynamo.disable(func, recursive=True, reason="skipping FSDP hooks")
        )
