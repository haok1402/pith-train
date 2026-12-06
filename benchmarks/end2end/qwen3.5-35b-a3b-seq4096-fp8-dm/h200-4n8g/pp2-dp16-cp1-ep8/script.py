"""
Benchmark Qwen3.5-35B-A3B with FP8 and Delta-Matching at 4K on four H200 nodes with PP2, CP1, EP8, and microbatch 2.
"""

from pathlib import Path

from pithtrain.modules.training import make_constant_scheduler, make_muon_optimizer
from pithtrain.tasks.pretrain_lm import PretrainLMCfg, launch

cfg = PretrainLMCfg()
cfg.dataset = Path("/synthetic")

distributed = cfg.distributed
distributed.pipeline_parallel_size = 2
distributed.context_parallel_size = 1
distributed.expert_parallel_size = 8

training = cfg.training
training.model = Path("examples/pretrain_lm/qwen3.5-35b-a3b")
training.optimizer = make_muon_optimizer
training.scheduler = make_constant_scheduler
training.lr = 3.0e-4
training.max_steps = 12
training.micro_batch_size = 2
training.global_batch_size = 2048
training.sequence_length = 4096
training.moe_load_balance_type = "global-batch"
training.moe_load_balance_coef = 1e-3
training.fp8 = True
training.fp8_attention = True
training.benchmark = True
training.pp_layout = (10, 10, 11, 9)

if __name__ == "__main__":
    launch(cfg)
