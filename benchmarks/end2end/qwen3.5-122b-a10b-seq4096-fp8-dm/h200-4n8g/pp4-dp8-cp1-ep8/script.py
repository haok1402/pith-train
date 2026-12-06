"""
Benchmark FP8 and Delta-Matching on Qwen3.5-122B-A10B at 4K tokens on four 8-GPU H200 nodes: pp 4, cp 1, ep 8, micro-batch 1.
"""

from pathlib import Path

from torch._functorch import config as functorch_config

from pithtrain.modules.training import make_constant_scheduler, make_muon_optimizer
from pithtrain.tasks.pretrain_lm import PretrainLMCfg, launch

cfg = PretrainLMCfg()
cfg.dataset = Path("/synthetic")

distributed = cfg.distributed
distributed.pipeline_parallel_size = 4
distributed.context_parallel_size = 1
distributed.expert_parallel_size = 8

training = cfg.training
training.model = Path("examples/pretrain_lm/qwen3.5-122b-a10b")
training.optimizer = make_muon_optimizer
training.scheduler = make_constant_scheduler
training.lr = 3.0e-4
training.max_steps = 12
training.micro_batch_size = 1
training.global_batch_size = 2048
training.sequence_length = 4096
training.moe_load_balance_type = "global-batch"
training.moe_load_balance_coef = 1e-3
training.fp8 = True
training.fp8_attention = True
training.benchmark = True
training.pp_layout = (6, 6, 6, 6, 7, 6, 6, 5)

if __name__ == "__main__":
    with functorch_config.patch(activation_memory_budget=0.5):
        launch(cfg)
