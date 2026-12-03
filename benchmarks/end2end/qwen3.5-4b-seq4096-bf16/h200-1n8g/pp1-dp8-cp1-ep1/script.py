"""Benchmark Qwen3.5-4B at 4K tokens on one 8-GPU H200 node: pp 1, dp 8, cp 1, ep 1."""

from pathlib import Path
from typing import cast

from torch import nn

from pithtrain.models.qwen35 import Qwen35TextModel
from pithtrain.modules.sharding import keep_weights_gathered
from pithtrain.modules.training import make_adamw_optimizer, make_constant_scheduler
from pithtrain.tasks.pretrain_lm import PretrainLMCfg, launch


def tie_embeddings(model: nn.Module) -> None:
    """Share the input embedding and LM head weights."""
    model = cast(Qwen35TextModel, model)
    model.lm_head.weight = model.embed_tokens.weight


cfg = PretrainLMCfg()
cfg.dataset = Path("/synthetic")

distributed = cfg.distributed
distributed.pipeline_parallel_size = 1
distributed.context_parallel_size = 1
distributed.expert_parallel_size = 1

training = cfg.training
training.model = Path("examples/pretrain_lm/qwen3.5-4b")
training.optimizer = make_adamw_optimizer
training.scheduler = make_constant_scheduler
training.sharding = keep_weights_gathered(layers_per_group=4)
training.prepare = tie_embeddings
training.lr = 1e-5
training.max_steps = 12
training.micro_batch_size = 4
training.global_batch_size = 64
training.sequence_length = 4096
training.fp8 = False
training.benchmark = True


if __name__ == "__main__":
    launch(cfg)
