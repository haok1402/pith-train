"""All-to-all collectives for expert-parallel dispatch and combine."""

import functools
from typing import List, Tuple

import torch
import torch.autograd
import torch.distributed

__all__ = [
    "all_to_all_async",
    "all_to_all_autograd",
    "all_to_all_output",
    "all_to_all_sync",
    "direct_all_to_all",
]

all_to_all_single_eager = torch.compiler.disable(torch.distributed.all_to_all_single)

# The lean path calls the process group's binding with prebuilt options, skipping the Python
# layers of torch.distributed.all_to_all_single, which cost more host time than the enqueue itself.
ASYNC_OPTIONS = torch.distributed.AllToAllOptions()
ASYNC_OPTIONS.asyncOp = True
SYNC_OPTIONS = torch.distributed.AllToAllOptions()
SYNC_OPTIONS.asyncOp = False


def without_grad(fn):
    """
    Run fn with grad mode off, like torch.no_grad() but without its per-call context object.
    """

    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        if torch.compiler.is_compiling():
            with torch.no_grad():
                return fn(*args, **kwargs)
        was_grad_enabled = torch.is_grad_enabled()
        torch._C._set_grad_enabled(False)
        try:
            return fn(*args, **kwargs)
        finally:
            torch._C._set_grad_enabled(was_grad_enabled)

    return wrapper


# Output rows are allocated in multiples of this, so varying sizes reuse one allocator block.
ALLTOALL_PAD_ALIGNMENT = 1024


def all_to_all_output(x: torch.Tensor, output_split_sizes: List[int]) -> torch.Tensor:
    """Allocate the receive buffer on the caller's stream and round its backing storage."""
    valid_size = sum(output_split_sizes)
    padded_size = (
        (valid_size + ALLTOALL_PAD_ALIGNMENT - 1) // ALLTOALL_PAD_ALIGNMENT * ALLTOALL_PAD_ALIGNMENT
    )
    return x.new_empty(padded_size, *x.shape[1:])[:valid_size]


@without_grad
def all_to_all_async(
    x: torch.Tensor,
    output_split_sizes: List[int],
    input_split_sizes: List[int],
    group: torch.distributed.ProcessGroup,
    *,
    output: torch.Tensor | None = None,
) -> Tuple[torch.Tensor, torch.distributed.Work]:
    """
    The caller waits on work before reading output. The split sizes and group are
    those of torch.distributed.all_to_all_single. A supplied output must be ready for the
    current stream and have the shape returned by all_to_all_output.
    """
    # NCCL reads x by these splits; a mismatch would read past the tensor.
    assert sum(input_split_sizes) == x.shape[0], "input splits do not cover the input rows"
    if output is None:
        output = all_to_all_output(x, output_split_sizes)
    else:
        assert output.shape[0] == sum(output_split_sizes), "output splits do not cover output"
    if group is not None and not torch.compiler.is_compiling():
        work = group.all_to_all_single(
            output, x, output_split_sizes, input_split_sizes, ASYNC_OPTIONS
        )
    else:
        work = all_to_all_single_eager(
            output, x, output_split_sizes, input_split_sizes, group, async_op=True
        )
    return output, work


@without_grad
def all_to_all_sync(
    output: torch.Tensor,
    x: torch.Tensor,
    output_split_sizes: List[int] | None = None,
    input_split_sizes: List[int] | None = None,
    group: torch.distributed.ProcessGroup | None = None,
) -> None:
    if group is None or torch.compiler.is_compiling():
        all_to_all_single_eager(output, x, output_split_sizes, input_split_sizes, group)
        return
    if input_split_sizes:
        assert sum(input_split_sizes) == x.shape[0], "input splits do not cover the input rows"
        assert sum(output_split_sizes) == output.shape[0], "output splits do not cover the output"
    work = group.all_to_all_single(
        output, x, output_split_sizes or [], input_split_sizes or [], SYNC_OPTIONS
    )
    if work is not None:
        work.wait()


@without_grad
def direct_all_to_all(
    x: torch.Tensor,
    output_split_sizes: List[int],
    input_split_sizes: List[int],
    group: torch.distributed.ProcessGroup,
) -> torch.Tensor:
    output, comm_work = all_to_all_async(x, output_split_sizes, input_split_sizes, group)
    output.comm_work = comm_work
    return output


class AllToAll(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, output_splits, input_splits, group, payload):
        ctx.output_splits, ctx.input_splits, ctx.group = output_splits, input_splits, group
        wire = x if payload is None else payload
        output, work = all_to_all_async(wire, output_splits, input_splits, group)
        work.wait()
        if payload is None:
            return output, None
        ctx.mark_non_differentiable(output)
        ctx.set_materialize_grads(False)
        return x.new_empty(()).expand(output.shape[0], *x.shape[1:]), output

    @staticmethod
    def backward(ctx, grad, _grad_payload):
        output, work = all_to_all_async(
            grad.contiguous(), ctx.input_splits, ctx.output_splits, ctx.group
        )
        work.wait()
        return output, None, None, None, None


def all_to_all_autograd(x, output_splits, input_splits, group, *, payload=None):
    """Exchange rows and reverse the exchange on the gradient. An optional packed payload
    replaces the forward data while the first result still carries the gradient of x.
    """
    return AllToAll.apply(x, output_splits, input_splits, group, payload)
