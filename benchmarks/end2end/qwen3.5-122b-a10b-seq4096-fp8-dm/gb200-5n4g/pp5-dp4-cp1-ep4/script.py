"""
Benchmark Qwen3.5-122B-A10B at 4K tokens on five 4-GPU GB200 nodes with FP8 and Delta-Matching.
Requires delta-matching d4cf731 on the Python path.
"""

from pathlib import Path

from pithtrain.modules.training import make_constant_scheduler, make_muon_optimizer
from pithtrain.tasks.pretrain_lm import PretrainLMCfg, launch

cfg = PretrainLMCfg()
cfg.dataset = Path("/synthetic")

distributed = cfg.distributed
distributed.pipeline_parallel_size = 5
distributed.context_parallel_size = 1
distributed.expert_parallel_size = 4

training = cfg.training
training.model = Path("examples/pretrain_lm/qwen3.5-122b-a10b")
training.optimizer = make_muon_optimizer
training.scheduler = make_constant_scheduler
training.lr = 3.0e-4
training.max_steps = 12
training.micro_batch_size = 1
training.global_batch_size = 320
training.sequence_length = 4096
training.pp_layout = (4, 5, 5, 5, 5, 5, 5, 5, 5, 4)
training.moe_load_balance_type = "global-batch"
training.moe_load_balance_coef = 1e-3
training.fp8 = True
training.fp8_attention = True
training.benchmark = True

if __name__ == "__main__":
    launch(cfg)
