"""
Benchmark Qwen3.5-35B-A3B with FP8 and Delta-Matching at 4K tokens on two 4-GPU GB200 nodes with PP1, CP1, and EP8.
"""

import os
from pathlib import Path

from torch._functorch import config as functorch_config

from pithtrain.modules.training import make_constant_scheduler, make_muon_optimizer
from pithtrain.tasks.pretrain_lm import PretrainLMCfg, launch

cfg = PretrainLMCfg()
cfg.dataset = Path("/synthetic")

distributed = cfg.distributed
distributed.pipeline_parallel_size = 1
distributed.context_parallel_size = 1
distributed.expert_parallel_size = 8

training = cfg.training
training.model = Path("examples/pretrain_lm/qwen3.5-35b-a3b")
training.optimizer = make_muon_optimizer
training.scheduler = make_constant_scheduler
training.lr = 3.0e-4
training.max_steps = 12
training.micro_batch_size = 4
training.global_batch_size = 512
training.sequence_length = 4096
training.moe_load_balance_type = "global-batch"
training.moe_load_balance_coef = 1e-3
training.fp8 = True
training.fp8_attention = True
training.benchmark = True

if __name__ == "__main__":
    # The launch-plan verifier synchronizes during overlapped multi-node backward.
    os.environ.setdefault("DM_FASTPATH", "0")
    with functorch_config.patch(activation_memory_budget=0.5):
        launch(cfg)
