"""Exercise framework sharding, gradient accumulation and validation on two CPU ranks."""

from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
import torch.distributed as dist
from torch import nn
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.fsdp import FSDPModule, MixedPrecisionPolicy, fully_shard
from torch.distributed.tensor import Shard
from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5TextConfig


def check_gradients(rank, world_size, rendezvous):
    with (
        patch("torch.cuda.get_device_capability", return_value=(9, 0)),
        patch("torch.cuda.current_device", return_value=0),
        patch(
            "torch.cuda.get_device_properties",
            return_value=SimpleNamespace(multi_processor_count=132),
        ),
    ):
        from pithtrain.models import qwen35
        from pithtrain.modules import training as training_module
        from pithtrain.modules.sharding import keep_weights_gathered, reshard_weights
        from pithtrain.modules.wgrad_accumulation import install_wgrad_accumulation
        from pithtrain.operators.linear import BF16Linear, wgrad_accumulate_library
        from pithtrain.pipeline.dualpipev import set_gradient_sync

    from pithtrain.contexts import distributed, training

    class Decoder(nn.Module):
        def __init__(self, config, idx):
            super().__init__()
            self.linear = BF16Linear(config.hidden_size, config.hidden_size, bias=False)
            self.unused = BF16Linear(config.hidden_size, config.hidden_size, bias=False)
            self.idx = idx

        def forward(self, hidden, rotary):
            hidden = self.linear(hidden)
            return hidden + self.linear(hidden) if self.idx == 0 else hidden

    def cpu_accumulate(main_grad, a, b, lazy=False):
        storage = main_grad.untyped_storage()
        if storage.nbytes() == 0:
            storage.resize_(main_grad.numel() * main_grad.element_size())
            main_grad.zero_()
        main_grad.addmm_(a.float(), b.float())

    wgrad_accumulate_library.impl("wgrad_accumulate_", cpu_accumulate, "CPU")
    dist.init_process_group(
        "gloo",
        init_method=rendezvous,
        rank=rank,
        world_size=world_size,
        timeout=timedelta(seconds=60),
    )
    try:
        mesh = init_device_mesh("cpu", (world_size,))
        distributed.device = torch.device("cpu")
        distributed.dp_size = world_size
        distributed.pp_size = distributed.cp_size = distributed.ep_size = 1
        distributed.cp_group = None
        config = Qwen3_5TextConfig(
            hidden_size=8,
            vocab_size=8,
            num_hidden_layers=3,
            layer_types=["full_attention"] * 3,
            head_dim=8,
            tie_word_embeddings=False,
            rope_parameters={"rope_type": "default", "rope_theta": 10_000.0},
        )
        cfg = training_module.TrainingCfg()
        cfg.model = Path("unused")
        cfg.sequence_length = 4

        def groups(module):
            return fully_shard.state(module)._fsdp_param_groups

        def setup_legacy(reshard):
            with torch.device("meta"):
                model = qwen35.Qwen35TextModel(config)
            mp = MixedPrecisionPolicy(
                param_dtype=torch.bfloat16, reduce_dtype=torch.float32, cast_forward_inputs=False
            )
            for layers in (list(model.layers[:2]), list(model.layers[2:])):
                fully_shard(layers, mesh=mesh, mp_policy=mp, reshard_after_forward=reshard)
            for edge in (model.embed_tokens, model.lm_head):
                fully_shard(edge, mesh=mesh, mp_policy=mp, reshard_after_forward=reshard)
            fully_shard(model, mesh=mesh, mp_policy=mp, reshard_after_forward=False)
            for module in model.modules():
                if isinstance(module, FSDPModule):
                    module.set_gradient_divide_factor(1.0)
            model.to_empty(device="cpu")
            model.rotary_emb = training_module.Qwen35MoeRotaryEmbedding(config)
            training_module.init_dense_weights(model, config, cfg)
            install_wgrad_accumulation(model, lazy=True)
            return model

        def run(model, optimizer, steps, n_microbatches, toggle):
            results = []
            for step in range(steps):
                for mb in range(n_microbatches):
                    toggle(mb + 1 == n_microbatches)
                    tokens = (torch.arange(4)[None, :] + rank + mb + step) % config.vocab_size
                    logits = model(tokens)
                    logits[:, : (2 if rank == 0 else 4)].float().square().sum().backward()
                grads = [p.grad.to_local().clone() for p in model.parameters()]
                count = torch.tensor(n_microbatches * (2 if rank == 0 else 4))
                dist.all_reduce(count)
                for p in model.parameters():
                    p.grad.div_(count)
                torch.nn.utils.clip_grad_norm_(tuple(model.parameters()), 1.0)
                scaled = [p.grad.to_local().clone() for p in model.parameters()]
                optimizer.step()
                results.append((grads, scaled))
                if step + 1 < steps:
                    optimizer.zero_grad(set_to_none=True)
            return results

        with (
            patch.object(training_module.AutoConfig, "from_pretrained", return_value=config),
            patch.object(qwen35, "Qwen35DecoderLayer", Decoder),
            patch(
                "torch.distributed.fsdp._fully_shard._fully_shard._init_default_mesh",
                return_value=mesh,
            ),
        ):
            for policy in (keep_weights_gathered, reshard_weights):
                cfg.sharding = policy(layers_per_group=2)
                reshard = cfg.sharding.reshard_after_forward
                for n_microbatches in (1, 3):
                    training_module.setup_model(cfg)
                    model = training.model
                    legacy = setup_legacy(reshard)
                    for module in (*model.modules(), *legacy.modules()):
                        if isinstance(module, FSDPModule):
                            module.set_force_sum_reduction_for_comms(True)
                    assert groups(model.layers[0]) == groups(model.layers[1])
                    assert groups(model.layers[0]) != groups(model.layers[2])
                    for module in (model.embed_tokens, model.lm_head, *model.layers):
                        (group,) = groups(module)
                        assert group._reshard_after_forward is reshard
                        assert group.fsdp_params[0].mp_policy.param_dtype == torch.bfloat16
                        assert group.fsdp_params[0].mp_policy.reduce_dtype == torch.float32
                        assert not group.fsdp_params[0].mp_policy.cast_forward_inputs
                    (root_group,) = groups(model)
                    assert not root_group._reshard_after_forward
                    for p, ref in zip(model.parameters(), legacy.parameters(), strict=True):
                        assert p.placements == (Shard(0),)
                        assert p.device_mesh.size() == world_size
                        torch.testing.assert_close(p.to_local(), ref.to_local(), atol=0, rtol=0)
                    optimizer = torch.optim.AdamW(model.parameters(), lr=0.01, foreach=False)
                    ref_optim = torch.optim.AdamW(legacy.parameters(), lr=0.01, foreach=False)

                    def toggle_legacy(last):
                        if not reshard:
                            set_gradient_sync(legacy, last)

                    before = run(legacy, ref_optim, 2, n_microbatches, toggle_legacy)
                    after = run(
                        model,
                        optimizer,
                        2,
                        n_microbatches,
                        lambda last: training_module.prepare_dense_microbatch(
                            model, cfg, last=last
                        ),
                    )
                    torch.testing.assert_close(after, before, atol=0, rtol=0)
                    for p, ref in zip(model.parameters(), legacy.parameters(), strict=True):
                        torch.testing.assert_close(p.to_local(), ref.to_local(), atol=0, rtol=0)
                        torch.testing.assert_close(
                            optimizer.state[p], ref_optim.state[ref], atol=0, rtol=0
                        )

            cfg.sharding = None
            cfg.prepare = lambda model: pytest.fail("invalid prepare ran")
            with pytest.raises(ValueError, match="prepare requires a direct dense sharding policy"):
                training_module.setup_model(cfg)
            cfg.sharding = keep_weights_gathered()
            cfg.fp8 = True
            with pytest.raises(ValueError, match="requires BF16 dense Qwen3.5"):
                training_module.setup_model(cfg)
            cfg.fp8 = False
            cfg.moe_load_balance_coef = 0.01
            with pytest.raises(ValueError, match="requires BF16 dense Qwen3.5"):
                training_module.setup_model(cfg)
            cfg.moe_load_balance_coef = 0.0
            for axis in ("pp_size", "cp_size", "ep_size"):
                with patch.object(distributed, axis, 2):
                    with pytest.raises(ValueError, match="requires PP, CP and EP all 1"):
                        training_module.setup_model(cfg)

            with patch.object(config, "model_type", "qwen3_5_moe_text"):
                with pytest.raises(ValueError, match="requires BF16 dense Qwen3.5"):
                    training_module.setup_model(cfg)
            for size in (0, -1, 2.5, True):
                with pytest.raises(ValueError, match="positive integer"):
                    keep_weights_gathered(layers_per_group=size)
            cfg.prepare = lambda model: fully_shard(model.embed_tokens, mesh=mesh)
            with pytest.raises(ValueError, match="leave sharding to training.sharding"):
                training_module.setup_model(cfg)
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize("world_size", [1, 2])
def test_dense_sharding_contract(tmp_path, world_size):
    rendezvous = (tmp_path / "rendezvous").as_uri()
    torch.multiprocessing.spawn(check_gradients, args=(world_size, rendezvous), nprocs=world_size)
