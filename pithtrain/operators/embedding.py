"""Embedding backward that adds token rows directly into an FP32 main gradient."""

import torch
from torch import nn
from torch.nn import functional as F


class _EmbeddingMainGrad(torch.autograd.Function):
    @staticmethod
    def forward(ctx, tokens, weight, main_grad):
        ctx.save_for_backward(tokens)
        ctx.main_grad = main_grad
        return F.embedding(tokens, weight)

    @staticmethod
    def backward(ctx, grad_output):
        (tokens,) = ctx.saved_tensors
        main_grad = ctx.main_grad
        storage = main_grad.untyped_storage()
        if storage.nbytes() == 0:
            storage.resize_(main_grad.numel() * main_grad.element_size())
            main_grad.zero_()
        rows = grad_output.reshape(-1, main_grad.shape[1]).float()
        indices = tokens.reshape(-1)
        if main_grad.is_cuda:
            # CUDA index_put_ sorts repeated indices when accumulating.
            main_grad.index_put_((indices.long(),), rows, accumulate=True)
        else:
            main_grad.index_add_(0, indices, rows)
        return None, None, None


class EmbeddingWithMainGrad(nn.Embedding):
    """Accumulate looked-up rows into main_grad when the sharding runtime supplies it."""

    main_grad: torch.Tensor | None = None

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        if self.main_grad is None or not torch.is_grad_enabled():
            return super().forward(tokens)
        return _EmbeddingMainGrad.apply(tokens, self.weight, self.main_grad)
