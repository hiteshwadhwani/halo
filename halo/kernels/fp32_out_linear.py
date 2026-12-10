"""BF16->FP32 Tensor-Core linear projection (``HALO_FAST_ROUTER_MM``).

Computes ``x @ weight.T`` with FP32 output directly from BF16 operands via ``torch.mm(..., out_dtype=torch.float32)``,
avoiding the full-activation ``x.float()`` copy, FP32 saved tensor, and backward ``ToCopyBackward0`` cast. Because
every exact ``bf16 * bf16`` product has <=16 significant bits, it fits losslessly inside FP32's 24-bit significand."""

from __future__ import annotations

import torch
import torch.nn.functional as F

from halo.env import env_flag


def uses_fast_router_mm() -> bool:
    """Whether FP32-logit MoE routers use BF16->FP32 Tensor-Core ``torch.mm`` instead of ``F.linear(x.float(), w.float())``."""
    return env_flag("HALO_FAST_ROUTER_MM", False)


class _BF16ToFP32Linear(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
        ctx.save_for_backward(x, weight)
        return torch.mm(x, weight.t(), out_dtype=torch.float32)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        x, weight = ctx.saved_tensors
        go = grad_out.to(torch.bfloat16)
        grad_x = torch.mm(go, weight) if ctx.needs_input_grad[0] else None
        grad_w = torch.mm(go.t(), x) if ctx.needs_input_grad[1] else None
        return grad_x, grad_w


def fp32_out_linear(x: torch.Tensor, weight: torch.Tensor, *, fast: bool | None = None) -> torch.Tensor:
    """Compute ``x @ weight.T`` in FP32 without upcasting BF16 operands when ``fast`` (default: ``HALO_FAST_ROUTER_MM``)
    is enabled and both operands are 2-D CUDA BF16 tensors; otherwise falls back to ``F.linear(x.float(), weight.float())``."""
    use_fast = uses_fast_router_mm() if fast is None else fast
    with torch.amp.autocast(x.device.type, enabled=False):
        if (
            use_fast
            and x.is_cuda
            and x.ndim == 2
            and weight.ndim == 2
            and x.dtype == torch.bfloat16
            and weight.dtype == torch.bfloat16
        ):
            return _BF16ToFP32Linear.apply(x, weight)
        return F.linear(x.float(), weight.float())
