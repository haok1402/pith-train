"""Exercise gradient normalization for a dense prepare hook on two data-parallel ranks."""

from contextlib import nullcontext
from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
import torch.distributed as dist
from torch import nn
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.fsdp import MixedPrecisionPolicy, fully_shard
from torch.distributed.fsdp._fully_shard._fsdp_collectives import DefaultReduceScatter
from torch.distributed.tensor import Shard, distribute_tensor
from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5TextConfig


def check_gradients(rank, rendezvous):
    # The kernel dispatcher probes CUDA at import. This test only runs CPU embedding, norm and
    # linear operations, so it does not need a GPU or load any GPU kernels.
    with (
        patch("torch.cuda.get_device_capability", return_value=(9, 0)),
        patch("torch.cuda.current_device", return_value=0),
        patch(
            "torch.cuda.get_device_properties",
            return_value=SimpleNamespace(multi_processor_count=132),
        ),
    ):
        from pithtrain.modules import training as training_module
        from pithtrain.modules import wgrad_accumulation
        from pithtrain.operators.linear import BF16Linear

    from pithtrain.contexts import distributed, training

    class CPULinear(BF16Linear):
        # Let autograd write .grad on CPU, then exercise the normal main_grad handoff.
        forward = nn.Linear.forward

    dist.init_process_group(
        "gloo", init_method=rendezvous, rank=rank, world_size=2, timeout=timedelta(seconds=60)
    )
    try:
        mesh = init_device_mesh("cpu", (2,))
        distributed.device = torch.device("cpu")
        distributed.dp_size = 2
        distributed.pp_size = distributed.cp_size = distributed.ep_size = 1
        distributed.cp_group = None
        config = Qwen3_5TextConfig(
            hidden_size=8,
            vocab_size=8,
            num_hidden_layers=0,
            layer_types=[],
            head_dim=8,
            rope_parameters={"rope_type": "default", "rope_theta": 10_000.0},
        )
        cfg = training_module.TrainingCfg()
        cfg.model = Path("unused")
        cfg.hf_import_path = cfg.model
        cfg.sequence_length = 4

        def prepare(model, *, head_placement=None, mp_policy=MixedPrecisionPolicy()):
            model.lm_head = CPULinear(config.hidden_size, config.vocab_size, bias=False)
            fully_shard(model.embed_tokens, mesh=mesh)
            fully_shard(
                model.lm_head, mesh=mesh, shard_placement_fn=head_placement, mp_policy=mp_policy
            )
            fully_shard(model, mesh=mesh)
            # Gloo only supports SUM for reduce-scatter. FSDP applies any division separately.
            for module in (model, model.embed_tokens, model.lm_head):
                module.set_force_sum_reduction_for_comms(True)

        cfg.prepare = prepare
        torch.manual_seed(152)
        reference = training_module.Qwen35TextModel(config)
        weights = dict(reference.named_parameters())
        tokens = torch.arange(8).reshape(2, 4)
        valid = torch.tensor([[True, True, False, False], [True, True, True, True]])
        token_count = valid[rank].sum()
        dist.all_reduce(token_count)
        (reference(tokens)[valid].square().sum() / token_count).backward()

        reduce_scatter = DefaultReduceScatter.__call__
        baseline = {}
        for direct in (False, True):
            disable_direct_input = (
                nullcontext()
                if direct
                else patch.object(wgrad_accumulation, "_default_reduce_scatter_input_fn", None)
            )
            with (
                patch.object(training_module.AutoConfig, "from_pretrained", return_value=config),
                disable_direct_input,
            ):
                training_module.setup_model(cfg)

            model = training.model
            used_main_grad = []

            def record_input(self, output_tensor, input_tensor, group, op, async_op=False):
                used_main_grad.append(input_tensor.data_ptr() == model.lm_head.main_grad.data_ptr())
                return reduce_scatter(self, output_tensor, input_tensor, group, op, async_op)

            with torch.no_grad():
                for name, param in model.named_parameters():
                    param.copy_(
                        distribute_tensor(weights[name], mesh, param.placements, src_data_rank=None)
                    )
            with patch.object(DefaultReduceScatter, "__call__", record_input):
                model(tokens[rank : rank + 1])[valid[rank : rank + 1]].square().sum().backward()
            assert sum(used_main_grad) == int(direct)
            for name, param in model.named_parameters():
                grad = param.grad.full_tensor()
                torch.testing.assert_close(grad / token_count, weights[name].grad)
                if direct:
                    assert torch.equal(grad.view(torch.int32), baseline[name].view(torch.int32))
                else:
                    baseline[name] = grad

        with patch.object(training_module.AutoConfig, "from_pretrained", return_value=config):
            cfg.prepare = lambda model: prepare(model, head_placement=lambda _: Shard(1))
            with pytest.raises(ValueError, match=r"lm_head.weight with Shard\(0\)"):
                training_module.setup_model(cfg)
            cfg.prepare = lambda model: prepare(
                model, mp_policy=MixedPrecisionPolicy(reduce_dtype=torch.bfloat16)
            )
            with pytest.raises(ValueError, match="requires FP32 gradient reduction"):
                training_module.setup_model(cfg)
    finally:
        dist.destroy_process_group()


def test_prepare_sums_gradients_across_ranks(tmp_path):
    rendezvous = (tmp_path / "rendezvous").as_uri()
    torch.multiprocessing.spawn(check_gradients, args=(rendezvous,), nprocs=2)
