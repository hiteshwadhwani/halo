"""EP layer for Nemotron-H MoE: gateless experts on a latent, which is what travels between the ranks."""

from __future__ import annotations

from collections.abc import Callable

import torch
import torch.nn as nn
from torch.distributed.tensor import DTensor

from halo.distributed.expert_parallel.moe_layer.shared_experts_layer import EPGroupLimitedMoELayerBase
from halo.kernels.fused_relu2 import (
    AutocastReLUSquared,
    FusedReLUSquared,
    is_relu2_activation,
    warm_autocast_relu2,
)
from halo.kernels.grouped_mm import uses_ep_bw_overlap
from halo.kernels.moe_ffn import (
    MOE_FFN_RECOMPUTE_MIN_SORTED_ROWS,
    SHARED_MLP_RECOMPUTE_MIN_TOKENS,
    fused_gateless_relu2_moe_ffn,
    fused_shared_relu2_mlp,
    uses_moe_drop_cheap_intermediates,
    warm_moe_ffn_relu2_kernels,
)
from halo.kernels.moe_permute import MoEGatherPermute, MoEWeightedUnpermute
from halo.kernels.moe_route_sort import sort_routing_by_expert
from halo.models.moe.family_specs import NEMOTRON_H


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
        if not self._shared_relu2_warmed:
            self._shared_relu2_warmed = True
            shared_width = getattr(self, "_shared_relu2_width", None)
            if shared_width is not None:
                warm_autocast_relu2(device, dtype, shared_width)
            if uses_moe_drop_cheap_intermediates():
                warm_moe_ffn_relu2_kernels(
                    device,
                    dtype,
                    routed_width=self._expert_intermediate_width(),
                    shared_width=shared_width,
                )

    def _compute_experts_grouped(
        self,
        tokens: torch.Tensor,
        experts: torch.Tensor,
        weights: torch.Tensor,
        output_dtype: torch.dtype,
        *,
        recv_counts: tuple[int, ...] | None,
    ) -> torch.Tensor:
        if (
            uses_moe_drop_cheap_intermediates()
            and tokens.is_cuda
            and torch.is_grad_enabled()
            and (self._lowp is None or not self._lowp.enabled)
            and not (self._expert_adapters_enabled and self._expert_lora_attrs)
            and isinstance(self.act_fn, FusedReLUSquared)
            and not uses_ep_bw_overlap()
        ):
            counts = self._require_recv_counts(recv_counts) if self.ep_size > 1 else None
            sorted_token_idx, sorted_weights, sorted_expert_ids, offs, inv_map = sort_routing_by_expert(
                experts, weights, self.experts_per_rank, counts
            )
            if sorted_token_idx.shape[0] >= MOE_FFN_RECOMPUTE_MIN_SORTED_ROWS:
                expert_out = fused_gateless_relu2_moe_ffn(
                    tokens,
                    self.up_proj,
                    self.down_proj,
                    offs,
                    sorted_token_idx,
                    inv_map,
                    output_dtype,
                )
                return MoEWeightedUnpermute.apply(
                    expert_out.to(output_dtype).contiguous(),
                    sorted_weights.to(output_dtype),
                    sorted_token_idx,
                    inv_map,
                )
            sorted_tokens = MoEGatherPermute.apply(tokens, sorted_token_idx, inv_map)
            with torch.amp.autocast("cuda", dtype=output_dtype):
                expert_out = self._grouped_expert_ffn(sorted_tokens, offs, sorted_expert_ids, output_dtype)
            return MoEWeightedUnpermute.apply(
                expert_out.to(output_dtype).contiguous(),
                sorted_weights.to(output_dtype),
                sorted_token_idx,
                inv_map,
            )
        return super()._compute_experts_grouped(tokens, experts, weights, output_dtype, recv_counts=recv_counts)

    def _shared_expert_output(self, hidden_states: torch.Tensor) -> torch.Tensor:
        shared = getattr(self, self._shared_expert_attr)
        if (
            uses_moe_drop_cheap_intermediates()
            and hidden_states.is_cuda
            and hidden_states.dtype is torch.bfloat16
            and torch.is_grad_enabled()
            and hidden_states.numel() // max(hidden_states.shape[-1], 1) >= SHARED_MLP_RECOMPUTE_MIN_TOKENS
            and isinstance(getattr(shared, "act_fn", None), AutocastReLUSquared)
            and type(getattr(shared, "up_proj", None)) is nn.Linear
            and type(getattr(shared, "down_proj", None)) is nn.Linear
            and shared.up_proj.bias is None
            and shared.down_proj.bias is None
            and not shared.up_proj._forward_pre_hooks
            and not shared.down_proj._forward_pre_hooks
            and not shared.up_proj._forward_hooks
            and not shared.down_proj._forward_hooks
            and not isinstance(shared.up_proj.weight, DTensor)
            and not isinstance(shared.down_proj.weight, DTensor)
        ):
            return fused_shared_relu2_mlp(
                hidden_states,
                shared.up_proj.weight,
                shared.down_proj.weight,
                autocast_fp32=torch.is_autocast_enabled("cuda"),
            )
        return shared(hidden_states)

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
        return self._fp32_router_logits(flat)

    def _dispatch_compute_combine(
        self, flat: torch.Tensor, experts: torch.Tensor, weights: torch.Tensor, input_dtype: torch.dtype
    ) -> torch.Tensor:
        routed = super()._dispatch_compute_combine(self.fc1_latent_proj(flat), experts, weights, input_dtype)
        return self.fc2_latent_proj(routed)

    def replicated_named_params(self) -> list:
        return super().replicated_named_params() + self._submodule_named_params(
            [("fc1_latent_proj", self.fc1_latent_proj), ("fc2_latent_proj", self.fc2_latent_proj)]
        )
