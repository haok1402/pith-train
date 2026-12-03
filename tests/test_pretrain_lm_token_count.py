"""Run with torchrun --standalone --nproc-per-node=2."""

from unittest.mock import patch

import torch
from torch import nn
from torch.distributed.elastic.multiprocessing.errors import record
from torch.distributed.fsdp import MixedPrecisionPolicy, fully_shard
from torch.nn import functional as F
from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5TextConfig

from pithtrain.contexts import distributed, logging, training
from pithtrain.models.qwen35 import Qwen35TextStage
from pithtrain.modules.distributed import setup_distributed
from pithtrain.modules.logging import setup_logging
from pithtrain.pipeline import DualPipeV
from pithtrain.tasks.pretrain_lm import PretrainLMCfg, train_step


class MaskedSamples:
    """
    Serve two samples whose valid-label counts are two and four.
    """

    tokens = ((1, 2, 3, 4), (5, 6, 7, 8))
    labels = ((3, -100, -100, 4), (8, 9, 10, 11))

    def get_chunk(self, index, offset, length):
        """
        Return the CPU token and label slices requested by the actual task loader.
        """
        span = slice(offset, offset + length)
        return torch.tensor(self.tokens[index][span]), torch.tensor(self.labels[index][span])


@record
def main():
    """
    Compare the actual task's clipped gradients and logged loss with one unsharded step.
    """
    cfg = PretrainLMCfg()
    cfg.training.global_batch_size = 2
    cfg.training.micro_batch_size = 1
    cfg.training.sequence_length = 4
    cfg.training.max_steps = 1
    setup_logging(cfg)
    setup_distributed(cfg)
    assert distributed.world_size == 2

    model_cfg = Qwen3_5TextConfig(
        hidden_size=64,
        vocab_size=128,
        num_hidden_layers=0,
        head_dim=64,
        layer_types=[],
        rope_parameters={"rope_type": "default", "rope_theta": 10_000.0},
    )
    torch.manual_seed(17)
    device = distributed.device
    bf16, fp32 = torch.bfloat16, torch.float32
    with torch.device(device):
        reference = Qwen35TextStage(model_cfg, phase=-1)
        chunks = nn.Sequential(
            Qwen35TextStage(model_cfg, phase=0), Qwen35TextStage(model_cfg, phase=1)
        )
    for chunk in chunks:
        chunk.load_state_dict(reference.state_dict(), strict=False)

    mesh = distributed.attn_mesh["dp", "cp"]._flatten()
    mp = MixedPrecisionPolicy(param_dtype=bf16, reduce_dtype=fp32, cast_forward_inputs=True)
    for chunk in chunks:
        fully_shard(chunk, mesh=mesh, reshard_after_forward=False, mp_policy=mp)
        chunk.set_gradient_divide_factor(1.0)

    training.fp8 = False
    training.model = DualPipeV(chunks)
    optimizer = torch.optim.SGD(training.model.parameters(), lr=0.1)
    training.optimizers = (optimizer,)
    training.schedulers = (torch.optim.lr_scheduler.LambdaLR(optimizer, lambda _: 1.0),)

    samples = MaskedSamples()
    tokens = torch.tensor(samples.tokens, device=device)
    labels = torch.tensor(samples.labels, device=device)
    reference.to(dtype=bf16)
    logits = reference.reference_forward(tokens)
    expected_loss = F.cross_entropy(
        logits.flatten(0, 1).float(), labels.flatten(), ignore_index=-100
    )
    expected_loss.backward()
    torch.nn.utils.clip_grad_norm_(reference.parameters(), 1.0)

    def compare_grads(optimizer, args, kwargs):
        """
        Compare each FSDP gradient before the optimizer clears it.
        """
        reference_params = dict(reference.named_parameters())
        for chunk in chunks:
            for name, param in chunk.named_parameters():
                torch.testing.assert_close(
                    param.grad.full_tensor(),
                    reference_params[name].grad.float(),
                    rtol=0.02,
                    atol=3e-4,
                    msg=f"global token normalization for {name}",
                )

    optimizer.register_step_pre_hook(compare_grads)
    with patch.object(logging.stdout, "info") as log:
        train_step(cfg, samples, 0)
    if distributed.rank == 0:
        message = log.call_args.args[0]
        logged_loss = float(message.split("cross-entropy-loss ")[1].split()[0])
        assert abs(logged_loss - expected_loss.item()) < 1e-4, message
        print("Unequal valid-token counts match the single-process gradients and loss.")


if __name__ == "__main__":
    main()
