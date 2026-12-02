"""Use the per-parameter FSDP buffers as the NCCL collective endpoints."""

import torch
import torch.distributed as dist
from torch import nn
from torch.distributed.fsdp import FSDPModule, fully_shard
from torch.distributed.fsdp._fully_shard import _fsdp_collectives as collectives
from torch.distributed.fsdp._fully_shard import _fsdp_param_group as param_group
from torch.distributed.fsdp._fully_shard._fsdp_param import ShardedState
from torch.distributed.tensor import DTensor, Shard

__all__ = ["enable_fsdp_no_copy"]

_stock_gather = param_group.foreach_all_gather
_stock_gather_copy_out = param_group.foreach_all_gather_copy_out
_stock_reduce = param_group.foreach_reduce
_dim0 = Shard(0)


class _DirectGather(collectives.DefaultAllGather):
    pass


class _DirectReduce(collectives.DefaultReduceScatter):
    pass


class _DirectGatherResult(collectives.AllGatherResult):
    __slots__ = ()


def _has_even_dim0_shard(param, world_size):
    return (
        param.fsdp_placement == _dim0
        and bool(param._orig_size)
        and param._orig_size[0] % world_size == 0
        and not param.offload_to_cpu
        and not param.is_dtensor
    )


@torch.no_grad()
def _gather(params, group, async_op, copy_in_stream, gather_stream, device, comm):
    world_size = group.size()
    if not isinstance(comm, _DirectGather) or not all(
        _has_even_dim0_shard(param, world_size)
        and param.sharded_state == ShardedState.SHARDED
        and not hasattr(param._sharded_local_tensor, "fsdp_pre_all_gather")
        and not hasattr(param._sharded_local_tensor, "fsdp_post_all_gather")
        for param in params
    ):
        return _stock_gather(params, group, async_op, copy_in_stream, gather_stream, device, comm)

    # Preserve prefetch overlap by allocating on the same stream as the staging inputs.
    with torch.cuda.stream(copy_in_stream):
        shards = [tensors[0] for tensors in collectives._get_param_all_gather_inputs(params)]
        outputs = []
        for param, shard in zip(params, shards):
            param.init_all_gather_outputs([shard.numel()], [shard.dtype], world_size, device)
            param.alloc_all_gather_outputs()
            outputs.append(param.all_gather_outputs[0])
    gather_stream.wait_stream(copy_in_stream)
    with torch.cuda.stream(gather_stream):
        for tensor in (*shards, *outputs):
            tensor.record_stream(gather_stream)
        if len(shards) == 1:
            work = comm(outputs[0], shards[0], group, async_op=async_op)
        else:
            options = dist.AllgatherOptions()
            options.asyncOp = async_op
            work = group.all_gather_single_coalesced(outputs, shards, options)
            if not async_op:
                work.wait()
                work = None
        return _DirectGatherResult(outputs[0], gather_stream.record_event(), work, [], [], [])


def _gather_copy_out(result, params, group, **kwargs):
    if not isinstance(result, _DirectGatherResult):
        return _stock_gather_copy_out(result, params, group, **kwargs)
    consumer = torch.cuda.current_stream(result.all_gather_output.device)
    consumer.wait_event(result.all_gather_event)
    if result.all_gather_work is not None:
        result.all_gather_work.wait()
    for param in params:
        param.all_gather_outputs[0].record_stream(consumer)


@torch.no_grad()
def _reduce(*args, **kwargs):
    if len(args) != 14 or not isinstance(args[4], _DirectReduce):
        return _stock_reduce(*args, **kwargs)
    (
        params,
        grads,
        group,
        stream,
        comm,
        dtype,
        device,
        divide_factor,
        all_reduce_group,
        _all_reduce_stream,
        _all_reduce_grads,
        partial_reduce_output,
        all_reduce_hook,
        force_sum,
    ) = args
    world_size = group.size() if group is not None else 1
    if (
        world_size < 2
        or all_reduce_group is not None
        or all_reduce_hook is not None
        or partial_reduce_output is not None
        or dtype != torch.float32
        or kwargs.get(
            "prepare_reduce_scatter_inputs", collectives._default_reduce_scatter_input_fn
        ) is not collectives._default_reduce_scatter_input_fn
        or not all(
            _has_even_dim0_shard(param, world_size)
            and grad.is_contiguous()
            and grad.size() == param._orig_size
            for param, grad in zip(params, grads)
        )
    ):
        return _stock_reduce(*args, **kwargs)

    predivide, postdivide, op, _ = collectives._get_gradient_divide_factors(
        group, None, dtype, device.type, divide_factor, force_sum
    )
    if predivide not in (None, 1) or postdivide not in (None, 1):
        return _stock_reduce(*args, **kwargs)

    sizes = [grad.size() for grad in grads]
    inputs = [grad.view(-1).to(dtype) for grad in grads]
    consumer_stream = torch.cuda.current_stream(device)
    stream.wait_stream(consumer_stream)
    with torch.cuda.stream(stream):
        grad_shards = torch.empty(
            sum(t.numel() for t in inputs) // world_size, device=device, dtype=dtype
        )
        if len(inputs) == 1:
            comm(grad_shards, inputs[0], group, op)
        else:
            outputs = list(grad_shards.split([t.numel() // world_size for t in inputs]))
            options = dist.ReduceScatterOptions()
            options.reduceOp = op
            options.asyncOp = False
            group.reduce_scatter_single_coalesced(outputs, inputs, options).wait()
        # Lazy wgrad shrinks its storage as soon as post_backward returns.
        # Register the reading stream before allowing the allocation to be recycled.
        for grad in inputs:
            grad.record_stream(stream)
        completion = stream.record_event()
        collectives.record_grad_output_stream(grad_shards, consumer_stream)
        gradients = collectives._cast_and_view_sharded_grads(
            grad_shards, params, sizes, world_size, consumer_stream
        )
        for param, grad in zip(params, gradients):
            sharded = param.sharded_param
            if sharded.grad is None:
                sharded.grad = param.to_sharded_dtensor(grad)
            else:
                assert isinstance(sharded.grad, DTensor)
                sharded.grad._local_tensor += grad
            for hook in (getattr(sharded, "_post_accumulate_grad_hooks", None) or {}).values():
                hook(sharded)
        post_reduce = stream.record_event()
    grads.clear()
    return None, completion, stream, post_reduce, None, None, None


def enable_fsdp_no_copy(module: nn.Module) -> None:
    """Opt in to direct NCCL endpoints for eligible FSDP2 groups."""
    for layer in module.modules():
        if not isinstance(layer, FSDPModule):
            continue
        for group in fully_shard.state(layer)._fsdp_param_groups:
            if group.device.type != "cuda" or not isinstance(
                group.mesh_info, param_group.FSDPMeshInfo
            ):
                continue
            if dist.get_backend(group._all_gather_process_group) != "nccl":
                continue
            if (
                type(group._all_gather_comm) is collectives.DefaultAllGather
                and group._all_gather_output_fn is collectives._default_all_gather_output_fn
            ):
                group._all_gather_comm = _DirectGather()
            if type(group._reduce_scatter_comm) is collectives.DefaultReduceScatter:
                group._reduce_scatter_comm = _DirectReduce()
    param_group.foreach_all_gather = _gather
    param_group.foreach_all_gather_copy_out = _gather_copy_out
    param_group.foreach_reduce = _reduce
