"""Train a full Qwen3.5 MoE model with FSDP2 and expert parallelism on GB200."""

from functools import partial
from itertools import batched
from pathlib import Path

import torch
from torch.distributed.fsdp import MixedPrecisionPolicy, fully_shard
from torch.utils.checkpoint import checkpoint

from pithtrain.contexts import distributed, training
from pithtrain.modules.training import make_constant_scheduler, make_muon_optimizer
from pithtrain.tasks.pretrain_lm import PretrainLMCfg, launch


def prepare(model, *, layers_per_group=1, reshard_after_forward=True, recompute_attention=False):
    """Shard routed experts over expert DP and all other weights over the full world."""
    dense_mesh = distributed.attn_mesh["dp", "cp"]._flatten()
    expert_mesh = distributed.expt_mesh["dp"]
    mp = MixedPrecisionPolicy(param_dtype=torch.bfloat16, reduce_dtype=torch.float32)
    for layer in model.layers:
        if recompute_attention:
            attention = layer.linear_attn if layer.is_linear else layer.self_attn
            attention.forward = partial(
                checkpoint, attention.forward, use_reentrant=False, preserve_rng_state=False
            )
        fully_shard(
            layer.mlp.experts,
            mesh=expert_mesh,
            mp_policy=mp,
            reshard_after_forward=reshard_after_forward and expert_mesh.size() > 1,
        )
    for layers in batched(model.layers, layers_per_group):
        fully_shard(
            list(layers), mesh=dense_mesh, mp_policy=mp, reshard_after_forward=reshard_after_forward
        )
    fully_shard(model.embed_tokens, mesh=dense_mesh, mp_policy=mp, reshard_after_forward=True)
    fully_shard(model.lm_head, mesh=dense_mesh, mp_policy=mp, reshard_after_forward=True)
    fully_shard(model, mesh=dense_mesh, mp_policy=mp, reshard_after_forward=False)


def prepare_one_node(model, *, global_batch_size, microbatch_size):
    """Keep dense weights through backward and alternate which groups keep them for the step."""
    layers_per_group = 2
    prepare(model, layers_per_group=layers_per_group)
    dense_groups = model.layers[::layers_per_group]
    retained = dense_groups[1::2]
    last_microbatch = global_batch_size // (distributed.dp_size * microbatch_size) - 1
    # Keep the first group resharding to use per-microbatch gradient reduction at this memory budget.
    for layer in dense_groups[1:]:
        layer.set_reshard_after_forward(False, recurse=False)

    def set_reshard_for_microbatch(_model, _args):
        index = training.current_microbatch
        # Restore the shards before the optimizer updates the weights.
        if index in (0, last_microbatch):
            for layer in retained:
                layer.set_reshard_after_backward(index == last_microbatch, recurse=False)

    model.register_forward_pre_hook(set_reshard_for_microbatch)


def make_recipe(model, *, ep, microbatch, fp8, prepare_model=prepare):
    """Build a 4K, CP1 benchmark recipe on the current allocation."""
    cfg = PretrainLMCfg()
    cfg.dataset = Path("/synthetic")
    cfg.distributed.pipeline_parallel_size = 1
    cfg.distributed.context_parallel_size = 1
    cfg.distributed.expert_parallel_size = ep

    training = cfg.training
    training.model = Path("examples/pretrain_lm") / model
    training.optimizer = make_muon_optimizer
    training.scheduler = make_constant_scheduler
    training.prepare = prepare_model
    training.lr = 3e-4
    training.max_steps = 12
    training.micro_batch_size = microbatch
    training.global_batch_size = 256
    training.sequence_length = 4096
    training.moe_load_balance_type = "global-batch"
    training.moe_load_balance_coef = 1e-3
    training.fp8 = fp8
    training.fp8_attention = fp8
    training.benchmark = True
    return cfg


if __name__ == "__main__":
    cfg = make_recipe(
        "qwen3.5-35b-a3b",
        ep=4,
        microbatch=2,
        fp8=False,
    )
    cfg.training.prepare = partial(
        prepare_one_node,
        global_batch_size=cfg.training.global_batch_size,
        microbatch_size=cfg.training.micro_batch_size,
    )
    launch(cfg)
