"""Fused ReLU² for expert MLPs, where its autocast semantics are pinned by the caller.

The routed Nemotron-H expert path disables autocast because its square would otherwise return fp32 where the next
``grouped_mm`` casts nothing back. Liger's Triton kernel preserves that pinned bf16 arithmetic in one pass. On CPU,
or with autocast on, the eager expression is the contract.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from liger_kernel.ops import LigerReLUSquaredFunction
from torch import nn


class FusedReLUSquared(nn.Module):
    """``relu(x) ** 2`` as one Triton kernel on CUDA, eager elsewhere; refuses an autocast-enabled call."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.is_cuda:
            if torch.is_autocast_enabled("cuda"):
                raise RuntimeError(
                    "FusedReLUSquared would change autocast's fp32 square; call it with autocast disabled, "
                    "as the EP expert path does."
                )
            return LigerReLUSquaredFunction.apply(x)
        return F.relu(x).square()


def is_relu2_activation(act_fn: object) -> bool:
    """Whether ``act_fn`` is exactly ``relu(x) ** 2`` on a CPU probe; an exception means it is not."""
    if not callable(act_fn):
        return False
    probe = torch.tensor([-64.0, -1.0, -1e-3, 0.0, 1e-3, 1.0, 64.0])
    try:
        with torch.no_grad():
            return torch.equal(act_fn(probe), F.relu(probe).square())
    except Exception:
        return False
