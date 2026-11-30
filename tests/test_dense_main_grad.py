"""Bitwise regression tests for direct FSDP2 BF16 weight-gradient accumulation."""

import pytest
import torch
import torch.distributed as dist
from torch import nn
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.fsdp import MixedPrecisionPolicy, fully_shard

from pithtrain.modules.wgrad_accumulation import install_wgrad_accumulation
from pithtrain.operators.linear import BF16Linear


class TwoLinears(nn.Module):
    def __init__(self):
        super().__init__()
        self.first = BF16Linear(32, 32, bias=False)
        self.second = BF16Linear(32, 32, bias=False)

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


def weight_grad_bits(mesh, case, mode, compiled):
    torch.manual_seed(0)
    model = TwoLinears().cuda()
    if compiled:
        model.forward = torch.compile(model.forward, fullgraph=True)
    mp = MixedPrecisionPolicy(param_dtype=torch.bfloat16, reduce_dtype=torch.float32)
    fully_shard(model, mesh=mesh, mp_policy=mp)
    install_wgrad_accumulation(model, overwrite=mode == "overwrite", lazy=mode == "lazy")

    if case == "skipped" and mode == "overwrite":
        # Give the old path's uninitialized storage known contents so the result is independent
        # of what the allocator hands back for the weight that gets no backward call.
        (group,) = fully_shard.state(model)._fsdp_param_groups
        pre_backward = group.pre_backward

        def poison_skipped_grad(*args):
            pre_backward(*args)
            model.second.main_grad.fill_(1)

        group.pre_backward = poison_skipped_grad

    generator = torch.Generator(device="cuda").manual_seed(1)
    steps = []
    for _ in range(2):
        model.zero_grad(set_to_none=True)
        for microbatch in range(4):
            model.set_requires_gradient_sync(case != "deferred" or microbatch == 3)
            inputs = torch.randint(-5, 6, (16, 32), device="cuda", generator=generator)
            model(inputs.to(torch.bfloat16), case).sum().backward()
        steps.append(torch.stack([p.grad.to_local().view(torch.int32) for p in model.parameters()]))
        assert model.first.main_grad.untyped_storage().nbytes() == 0
        assert model.second.main_grad.untyped_storage().nbytes() == 0
    return torch.stack(steps)


@pytest.mark.parametrize("case", ["default", "deferred", "repeated", "skipped"])
@pytest.mark.parametrize("compiled", [False, True], ids=["eager", "compiled"])
def test_first_write_main_grad(fsdp_mesh, case, compiled):
    with torch._dynamo.config.patch(recompile_limit=16):
        overwrite = weight_grad_bits(fsdp_mesh, case, "overwrite", compiled)
        first_write = weight_grad_bits(fsdp_mesh, case, "lazy", compiled)
        if case == "default":
            assert torch.equal(first_write, overwrite)
        else:
            zero_then_add = weight_grad_bits(fsdp_mesh, case, "zero", compiled)
            assert torch.equal(first_write, zero_then_add)
            assert not torch.equal(overwrite, zero_then_add)
