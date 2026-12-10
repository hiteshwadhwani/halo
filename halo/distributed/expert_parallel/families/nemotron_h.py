"""EP layer for Nemotron-H MoE: gateless experts on a latent, which is what travels between the ranks."""

from __future__ import annotations

from collections.abc import Callable

import torch
import torch.nn as nn
import torch.nn.functional as F

from halo.distributed.expert_parallel.moe_layer.shared_experts_layer import EPGroupLimitedMoELayerBase
from halo.env import env_flag
from halo.kernels.fused_relu2 import (
    AutocastReLUSquared,
    FusedReLUSquared,
    is_relu2_activation,
    warm_autocast_relu2,
)
from halo.models.moe.family_specs import NEMOTRON_H


def uses_fast_router_mm() -> bool:
    """Whether Nemotron-H's router uses BF16 Tensor-Core GEMM with FP32 output instead of materializing flat.float()."""
    return env_flag("HALO_FAST_ROUTER_MM", False)


class _BF16ToFP32Linear(torch.autograd.Function):
    """Exact BF16->FP32 linear via ``torch.mm(..., out_dtype=torch.float32)``: every bf16*bf16 product fits
    losslessly in FP32's 24-bit significand while avoiding the ``flat.float()`` + ``ToCopyBackward0`` copies."""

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


class EPNemotronHMoELayer(EPGroupLimitedMoELayerBase):
    """EP layer for ``NemotronHMoE``. Routing reads the hidden state, while ``fc1_latent_proj`` and
    ``fc2_latent_proj`` stay replicated around the dispatch, so the wire and the experts run at the latent's width. The
    expert-TP sums sit inside that span: the FFN stays linear over its intermediate axis, whose relu2 is elementwise."""

    HF_MODULE_NAMES = ("NemotronHMoE",)
    FAMILY = NEMOTRON_H

    # The router's module never runs here, and the modeling has no aux loss to lose: the bias is the one balancing.
    SEVERS_AUX_LOSS = True

    # Set when the shared expert's autocast-aware ReLU² replaces its eager activation; warmed once per layer.
    _shared_relu2_warmed: bool = False

    @classmethod
    def _detect_hidden_dim(cls, router: nn.Module | None, experts: nn.Module) -> int:
        """The latent; the router's input width is the hidden state's, which never reaches the wire."""
        return experts.up_proj.shape[2]

    def _adopt_expert_compute(self, original_layer: nn.Module, experts: nn.Module) -> None:
        super()._adopt_expert_compute(original_layer, experts)
        self.fc1_latent_proj = original_layer.fc1_latent_proj
        self.fc2_latent_proj = original_layer.fc2_latent_proj
        if is_relu2_activation(self.act_fn):
            self.act_fn = FusedReLUSquared()
        shared = getattr(self, "shared_experts", None)
        if shared is not None and is_relu2_activation(getattr(shared, "act_fn", None)):
            shared.act_fn = AutocastReLUSquared()
            width = getattr(shared, "intermediate_size", None)
            self._shared_relu2_width = int(width if width is not None else shared.up_proj.out_features)

    def _warm_expert_kernels(self, device: torch.device, dtype: torch.dtype, hidden: int, top_k: int) -> None:
        super()._warm_expert_kernels(device, dtype, hidden, top_k)
        if self._shared_relu2_warmed or not hasattr(self, "_shared_relu2_width"):
            return
        self._shared_relu2_warmed = True
        warm_autocast_relu2(device, dtype, self._shared_relu2_width)

    def _start_shared_overlap(self, flat: torch.Tensor, shared_fn: Callable[[], torch.Tensor]):
        """Warm this layer before the side stream launches, then start the shared FFN."""
        self._warm_expert_kernels(flat.device, flat.dtype, flat.shape[-1], self.top_k)
        return super()._start_shared_overlap(flat, shared_fn)

    def _adopt_expert_params(self, experts: nn.Module, weights_already_sharded: bool = False) -> None:
        start, end = self._local_expert_range(weights_already_sharded)
        up = experts.up_proj.data[start:end]  # [E, M, L]
        down = experts.down_proj.data[start:end]  # [E, L, M]
        if self.expert_tp_size > 1:
            up, down = self._etp_narrow(up, 1), self._etp_narrow(down, 2)
        self.up_proj = nn.Parameter(up.transpose(1, 2).contiguous())
        self.down_proj = nn.Parameter(down.transpose(1, 2).contiguous())

    def _expert_activation(self, tokens: torch.Tensor) -> torch.Tensor:
        """Autocast off: its relu2 squares, which autocast returns in fp32, and ``grouped_mm`` casts nothing back."""
        with torch.amp.autocast("cuda", enabled=False):
            return self.act_fn(tokens)

    def _glu_ffn(self, x: torch.Tensor, proj: Callable[[torch.Tensor, str], torch.Tensor]) -> torch.Tensor:
        return proj(self._expert_activation(proj(x, "up_proj")), "down_proj")

    def _glu_combine_name(self) -> str:
        return "none (gateless)"

    def _warm_expert_activation(self, gate_up: torch.Tensor) -> torch.Tensor:
        return self._expert_activation(gate_up)

    def _router_logits(self, flat: torch.Tensor) -> torch.Tensor:
        """In fp32 from the router's bf16 weight, as ``NemotronHTopkRouter`` computes them."""
        weight = self.gate.weight
        if (
            uses_fast_router_mm()
            and flat.is_cuda
            and flat.ndim == 2
            and flat.dtype == torch.bfloat16
            and weight.dtype == torch.bfloat16
        ):
            with torch.amp.autocast("cuda", enabled=False):
                return _BF16ToFP32Linear.apply(flat, weight)
        with torch.amp.autocast("cuda", enabled=False):
            return F.linear(flat.float(), weight.float())

    def _dispatch_compute_combine(
        self, flat: torch.Tensor, experts: torch.Tensor, weights: torch.Tensor, input_dtype: torch.dtype
    ) -> torch.Tensor:
        routed = super()._dispatch_compute_combine(self.fc1_latent_proj(flat), experts, weights, input_dtype)
        return self.fc2_latent_proj(routed)

    def replicated_named_params(self) -> list:
        return super().replicated_named_params() + self._submodule_named_params(
            [("fc1_latent_proj", self.fc1_latent_proj), ("fc2_latent_proj", self.fc2_latent_proj)]
        )
