"""Bitwise regression tests for direct FSDP2 weight-gradient accumulation."""

import pytest
import torch
import torch.distributed as dist
from torch import nn
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.fsdp import MixedPrecisionPolicy, fully_shard

from pithtrain.kernels import fp8_quant_act, fp8_quant_grad, fp8_wgrad, fp8_wgrad_supported
from pithtrain.modules.wgrad_accumulation import install_wgrad_accumulation
from pithtrain.operators.linear import BF16Linear, FP8Linear


class TwoLinears(nn.Module):
    def __init__(self, linear):
        super().__init__()
        self.first = linear(128, 128, bias=False)
        self.second = linear(128, 128, bias=False)

    def forward(self, x, case):
        first = self.first(x)
        if case == "repeated":
            first = first + self.first(2 * x)
        second = self.second(x)
        if case == "skipped":
            second = second.detach()
        return first + second


@pytest.fixture(scope="module")
def fsdp_mesh():
    dist.init_process_group(
        "nccl-legacy",
        store=dist.HashStore(),
        rank=0,
        world_size=1,
        device_id=torch.device("cuda:0"),
    )
    try:
        yield init_device_mesh("cuda", (1,))
    finally:
        dist.destroy_process_group()


def reference_wgrad(linear, x, dy):
    grad = torch.empty_like(x, dtype=torch.float32)
    if linear is FP8Linear:
        _, _, x_t, x_scale = fp8_quant_act(x)
        _, _, dy_t, dy_scale = fp8_quant_grad(dy)
        fp8_wgrad(dy_t, dy_scale, x_t, x_scale, grad)
    else:
        torch.addmm(grad, dy.T, x, beta=0, out_dtype=torch.float32, out=grad)
    return grad


@pytest.mark.parametrize("case", ["default", "deferred", "repeated", "skipped"])
@pytest.mark.parametrize("compiled", [False, True], ids=["eager", "compiled"])
@pytest.mark.parametrize("linear", [BF16Linear, FP8Linear], ids=["bf16", "fp8"])
def test_first_write_main_grad(fsdp_mesh, case, compiled, linear):
    if linear is FP8Linear and not fp8_wgrad_supported():
        pytest.skip("requires Hopper")
    torch.manual_seed(0)
    model = TwoLinears(linear).cuda()
    if compiled:
        model.forward = torch.compile(model.forward, fullgraph=True)
    mp = MixedPrecisionPolicy(param_dtype=torch.bfloat16, reduce_dtype=torch.float32)
    fully_shard(model, mesh=fsdp_mesh, mp_policy=mp)
    install_wgrad_accumulation(model, lazy=True)
    buffers = tuple(layer.main_grad for layer in (model.first, model.second))

    generator = torch.Generator(device="cuda").manual_seed(1)
    with torch._dynamo.config.patch(recompile_limit=32):
        for _ in range(2):
            model.zero_grad(set_to_none=True)
            first_grads, second_grads = [], []
            for microbatch in range(4):
                sync = case != "deferred" or microbatch == 3
                model.set_requires_gradient_sync(sync)
                x = torch.randint(-5, 6, (128, 128), device="cuda", generator=generator).bfloat16()
                grad = reference_wgrad(linear, x, torch.ones_like(x))
                first_grads.append(grad)
                if case == "repeated":
                    first_grads.append(reference_wgrad(linear, 2 * x, torch.ones_like(x)))
                if case != "skipped":
                    second_grads.append(grad)
                model(x, case).sum().backward()
                for layer, buffer in zip((model.first, model.second), buffers, strict=True):
                    assert layer.main_grad is buffer
                    has_storage = not sync and (layer is model.first or case != "skipped")
                    assert bool(buffer.untyped_storage().nbytes()) == has_storage

            zero = torch.zeros_like(grad)
            expected = (sum(first_grads, zero), sum(second_grads, zero))
            for param, reference in zip(model.parameters(), expected, strict=True):
                actual = param.grad.to_local()
                assert actual.dtype == torch.float32
                assert torch.equal(actual.view(torch.int32), reference.view(torch.int32))
