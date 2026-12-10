"""The gradient-checkpointing plan: which text decoder layers a run checkpoints, chosen from one fully checkpointed
step. Policies replay the same forward, so losses and gradients match full checkpointing on deterministic kernels."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

import torch
from transformers.modeling_layers import GradientCheckpointingLayer

from halo.env import env_flag
from halo.models.introspection.module_tree import backbone_with_layers, decoder_layers
from halo.models.introspection.unwrapping import base_transformers_model

RUN_PLAN_VERSION = 1
CHECKPOINTING_OFF = 0
# Device share a prediction may fill. Dropless EP routing moves the hot rank's receive count from step to
# step, so an EP group plans with more headroom than its measured step showed.
DENSE_BUDGET_FRACTION = 0.85
EP_BUDGET_FRACTION = 0.75
ADAPTIVE_EP_BUDGET_FRACTION = 0.82
# Dropless EP routing skew margin applied to MoE layer activation costs when ep_group_size > 1.
EP_MOE_SKEW_FACTOR = 1.25
_MIN_ALLOC_OVERHEAD = 1.08
_MAX_ALLOC_OVERHEAD = 1.12
_KNAPSACK_BUCKETS = 2048
PLAN_OFF_REMEDY = (
    "Set gradient_checkpointing_plan: off (with gradient_checkpointing_kwargs.every_n_layers for a fixed policy)"
)


def uses_adaptive_gc_plan() -> bool:
    """Whether the heterogeneous ms/GiB adaptive gradient-checkpointing planner is enabled."""
    return env_flag("HALO_ADAPTIVE_GC_PLAN", False)


@dataclass(frozen=True)
class StepMemory:
    """Bytes. ``head_phase_peak`` is the peak before the first backward recompute, ``backward_peak`` before the
    optimizer step; ``layer_recompute_bytes`` is what one layer's recompute leaves allocated (its uncheckpointed saved
    set) and ``non_torch_bytes`` the memory outside the allocator (CUDA context, DeepEP and NCCL buffers)."""

    peak: int
    head_phase_peak: int
    backward_peak: int
    layer_recompute_bytes: int
    layer_input_bytes: int
    reserved_peak: int
    non_torch_bytes: int


@dataclass(frozen=True)
class PlanContext:
    """The rank-uniform facts the refusal rules read, and the fingerprint a recorded plan is valid for."""

    num_layers: int
    gradient_checkpointing: bool
    every_n_layers_configured: bool
    offload: bool
    pp_size: int
    torch_compile: bool
    trains_on_generated_rollouts: bool
    auto_find_batch_size: bool
    packed_rows: bool
    multimodal_rows: bool
    ep_group_size: int
    looped_layers: bool
    fingerprint: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class GradientCheckpointingPlan:
    every_n_layers: int
    fingerprint: dict[str, Any]
    finished: bool = False
    version: int = RUN_PLAN_VERSION


def refusal_reasons(ctx: PlanContext) -> list[str]:
    reasons = []
    if not ctx.gradient_checkpointing:
        reasons.append("gradient_checkpointing is off: there is no recompute to relax")
    if ctx.num_layers == 0:
        reasons.append(
            "the text decoder layers are not GradientCheckpointingLayer (the model checkpoints at the model level), "
            "so no per-layer policy applies"
        )
    if ctx.every_n_layers_configured:
        reasons.append("gradient_checkpointing_kwargs sets every_n_layers: an explicit policy is never overridden")
    if ctx.offload:
        reasons.append("activation offload holds the checkpoints on the host, so device readings do not price them")
    if ctx.pp_size > 1:
        reasons.append(
            "pipeline parallelism: a stage holds one activation set per in-flight microbatch, so one step's "
            "reading prices no schedule position, and the stage builder owns its checkpointing"
        )
    if ctx.torch_compile:
        reasons.append("torch_compile: flipping a layer's checkpointing retraces its graph on every rank")
    if ctx.trains_on_generated_rollouts:
        reasons.append(
            "the trainer re-enables checkpointing around each generation (TRL), which resets every layer's flag"
        )
    if ctx.auto_find_batch_size:
        reasons.append(
            "auto_find_batch_size answers an OOM by halving the batch mid-run, under a plan measured for the full one"
        )
    if not ctx.packed_rows:
        reasons.append(
            "the collator does not pack the rows, so micro-batches vary in token count and the measured step need "
            "not be the largest (SFT packs them under packing: true or from a corpus pre-processed packed)"
        )
    if ctx.multimodal_rows:
        reasons.append("multimodal rows: vision activations do not scale with the measured text shape")
    if ctx.looped_layers:
        reasons.append(
            "the model loops some of its layers (Inkling-2-Mini): an unchecked looped layer keeps one activation set "
            "per pass, where the plan prices one per layer"
        )
    return reasons


def reject_unplannable_run(ctx: PlanContext) -> None:
    reasons = refusal_reasons(ctx)
    if reasons:
        raise ValueError(
            f"gradient_checkpointing_plan: auto is refused for this run: {'; '.join(reasons)}. {PLAN_OFF_REMEDY}, "
            "or change what a reason names."
        )


def checkpointed_layer_count(num_layers: int, every_n_layers: int) -> int:
    """Under transformers' ``index % k == 0`` rule; 0 for off."""
    if every_n_layers == CHECKPOINTING_OFF:
        return 0
    return -(-num_layers // every_n_layers)


def predict_peak(step: StepMemory, num_layers: int, every_n_layers: int) -> int:
    """A layer that stops being checkpointed holds ``layer_recompute_bytes - layer_input_bytes`` more through the
    forward and the backward, and with no layer checkpointed the backward loses its recompute; the optimizer phase,
    after the activations are freed, is the same under every policy."""
    checkpointed = checkpointed_layer_count(num_layers, every_n_layers)
    extra = (num_layers - checkpointed) * (step.layer_recompute_bytes - step.layer_input_bytes)
    head_phase = step.head_phase_peak + extra
    backward = step.backward_peak + extra - (step.layer_recompute_bytes if checkpointed == 0 else 0)
    return max(head_phase, backward, step.peak)


def candidate_policies(num_layers: int) -> list[int]:
    """From least to most recompute. Every step checkpoints more layers than the last, so a restart whose floor rises
    one step (:func:`recompute_floor_index`) always moves activations into recompute."""
    policies, checkpointed = [CHECKPOINTING_OFF], 0
    for k in (8, 4, 3, 2):
        count = checkpointed_layer_count(num_layers, k)
        if k <= num_layers and count > checkpointed:
            policies.append(k)
            checkpointed = count
    return [*policies, 1]


def plan_budget_bytes(step: StepMemory, total_device_bytes: int, ep_group_size: int) -> int:
    """The budget fraction net of the memory outside the allocator, scaled by the measured allocated-to-reserved ratio,
    since the device holds what the allocator reserves, fragmentation included."""
    fraction = EP_BUDGET_FRACTION if ep_group_size > 1 else DENSE_BUDGET_FRACTION
    device_share = int(total_device_bytes * fraction) - step.non_torch_bytes
    return device_share * step.peak // max(step.reserved_peak, step.peak)


def resolve_policy(step: StepMemory, num_layers: int, budget_bytes: int, floor_index: int = 0) -> tuple[int, int]:
    """The least-recompute policy from ``floor_index`` on whose predicted peak fits, with that prediction."""
    for k in candidate_policies(num_layers)[floor_index:]:
        predicted = predict_peak(step, num_layers, k)
        if predicted <= budget_bytes or k == 1:
            return k, predicted
    raise AssertionError("unreachable: full checkpointing is always a candidate")


def fingerprint_mismatches(saved: dict[str, Any], live: dict[str, Any]) -> list[str]:
    return [
        f"{key}: saved={saved.get(key, '<absent>')!r} live={live.get(key, '<absent>')!r}"
        for key in sorted(set(saved) | set(live))
        if saved.get(key) != live.get(key)
    ]


def recompute_floor_index(
    record: GradientCheckpointingPlan | None, fingerprint: dict[str, Any], num_layers: int
) -> int:
    """One step more recompute than a plan the previous run ended before finishing on (an OOM, a crash or a
    preemption), so a plan never replays into the same OOM. 0 without a record for these inputs or a finished run."""
    if record is None or record.finished or fingerprint_mismatches(record.fingerprint, fingerprint):
        return 0
    policies = candidate_policies(num_layers)
    if record.every_n_layers not in policies:
        raise ValueError(
            f"The checkpointing plan record names every_n_layers={record.every_n_layers}, not one of the policies "
            f"{policies} the plan chooses from for {num_layers} layers."
        )
    return min(policies.index(record.every_n_layers) + 1, len(policies) - 1)


def plan_layers(model: torch.nn.Module) -> list[GradientCheckpointingLayer]:
    """The text decoder list, or none when its layers are not all ``GradientCheckpointingLayer``. A multimodal
    checkpoint's vision blocks keep their flags, as a text run never calls them."""
    backbone = backbone_with_layers(base_transformers_model(model))
    layers = list(decoder_layers(backbone)) if backbone is not None else []
    return layers if all(isinstance(layer, GradientCheckpointingLayer) for layer in layers) else []


def apply_checkpointing_policy(model: torch.nn.Module, every_n_layers: int) -> int:
    """Only the flags move, as ``gradient_checkpointing_disable``/``enable`` would replace the installed scoped
    checkpoint function. Returns the count checkpointed."""
    layers = plan_layers(model)
    if not layers:
        raise RuntimeError(
            f"{type(model).__name__} has no text decoder GradientCheckpointingLayer to set a policy on."
        )
    for index, layer in enumerate(layers):
        layer.gradient_checkpointing = every_n_layers != CHECKPOINTING_OFF and index % every_n_layers == 0
    return sum(layer.gradient_checkpointing for layer in layers)


@dataclass(frozen=True)
class LayerProfile:
    """Per-layer step-2 recompute measurement: integer microseconds (rank-uniform) and byte deltas."""

    recompute_us: int
    recompute_bytes: int
    input_bytes: int
    is_moe: bool


@dataclass(frozen=True)
class HeterogeneousStepMemory:
    """World-reduced step-2 measurement for heterogeneous selective activation checkpointing."""

    peak: int
    head_phase_peak: int
    backward_peak: int
    reserved_peak: int
    non_torch_bytes: int
    measured_tokens: int
    layers: tuple[LayerProfile, ...]


def layer_is_moe(layer: torch.nn.Module) -> bool:
    """Model-agnostic MoE detector: checks for an EP dispatcher or block_type == 'moe'."""
    if getattr(layer, "block_type", None) == "moe":
        return True
    return any(hasattr(module, "dispatcher") for module in layer.modules())


def adaptive_ineligibility_reasons(ctx: PlanContext, *, max_tokens: int | None) -> list[str]:
    """Reasons an adaptive heterogeneous plan must not run; relaxes packed_rows when max_tokens is bounded."""
    reasons = [r for r in refusal_reasons(ctx) if not r.startswith("the collator does not pack the rows")]
    if not ctx.packed_rows and (max_tokens is None or max_tokens <= 0):
        reasons.append(
            "the collator does not pack the rows and max_length is unbounded, so worst-case activation bytes cannot be bounded"
        )
    return reasons


def adaptive_plan_budget_bytes(
    step: HeterogeneousStepMemory, total_device_bytes: int, ep_group_size: int
) -> int:
    """Safe allocated-byte ceiling net of non-torch memory and bounded caching-allocator overhead."""
    fraction = ADAPTIVE_EP_BUDGET_FRACTION if ep_group_size > 1 else DENSE_BUDGET_FRACTION
    reserved_ceiling = max(0, int(total_device_bytes * fraction) - step.non_torch_bytes)
    measured_ratio = step.reserved_peak / max(step.peak, 1)
    alloc_overhead = max(_MIN_ALLOC_OVERHEAD, min(measured_ratio, _MAX_ALLOC_OVERHEAD))
    return int(reserved_ceiling / alloc_overhead)


def _solve_uncheckpoint_knapsack(costs: list[int], values: list[int], capacity: int) -> list[int]:
    """Deterministic 0-1 knapsack maximizing saved recompute_us within ``capacity`` bytes.

    Compares a conservative-ceiling quantized DP (never exceeding ``capacity``) against a density-sorted
    greedy solution and returns the strictly higher-value subset of layer indices to uncheckpoint.
    """
    n = len(costs)
    if n == 0 or capacity < 0:
        return []

    # Zero-cost layers (no net extra bytes) are always uncheckpointed first.
    free_indices = [i for i in range(n) if costs[i] <= 0]
    items = [i for i in range(n) if 0 < costs[i] <= capacity]
    if not items:
        return free_indices

    # 1. Greedy by (value / cost, -cost, -index) descending.
    greedy_order = sorted(items, key=lambda i: (-values[i] / costs[i], costs[i], i))
    greedy_pick: list[int] = []
    greedy_cost = 0
    greedy_val = 0
    for i in greedy_order:
        if greedy_cost + costs[i] <= capacity:
            greedy_pick.append(i)
            greedy_cost += costs[i]
            greedy_val += values[i]

    # 2. Quantized 0-1 DP with ceiling weights so any DP pick is guaranteed <= capacity bytes.
    unit = max(1, capacity // _KNAPSACK_BUCKETS)
    cap_u = capacity // unit
    dp_val = [0] * (cap_u + 1)
    # Track chosen bitmask per capacity bucket (Python int bitmask handles arbitrary layer counts).
    dp_mask = [0] * (cap_u + 1)
    for bit_pos, item_idx in enumerate(items):
        w = (costs[item_idx] + unit - 1) // unit
        if w > cap_u:
            continue
        v = values[item_idx]
        bit = 1 << bit_pos
        for c in range(cap_u, w - 1, -1):
            cand = dp_val[c - w] + v
            if cand > dp_val[c]:
                dp_val[c] = cand
                dp_mask[c] = dp_mask[c - w] | bit

    best_c = max(range(cap_u + 1), key=lambda c: dp_val[c])
    dp_pick = [items[bit_pos] for bit_pos in range(len(items)) if dp_mask[best_c] & (1 << bit_pos)]
    dp_total_cost = sum(costs[i] for i in dp_pick)
    dp_total_val = sum(values[i] for i in dp_pick)

    chosen = dp_pick if (dp_total_cost <= capacity and dp_total_val > greedy_val) else greedy_pick
    return sorted(free_indices + chosen)


def resolve_heterogeneous_policy(
    step: HeterogeneousStepMemory,
    budget_bytes: int,
    *,
    ep_group_size: int,
    max_tokens: int | None = None,
) -> tuple[tuple[bool, ...], int]:
    """Select per-layer checkpointing flags (``True`` = keep checkpointed, ``False`` = uncheckpoint) maximizing
    eliminated recompute microseconds within ``budget_bytes``, with worst-case ``max_tokens`` and EP skew margins."""
    num_layers = len(step.layers)
    if num_layers == 0:
        return (), step.peak

    seq_scale = 1.0
    if max_tokens is not None and max_tokens > 0 and step.measured_tokens > 0 and max_tokens > step.measured_tokens:
        seq_scale = max_tokens / step.measured_tokens

    costs: list[int] = []
    values: list[int] = []
    max_recompute = 0
    for layer in step.layers:
        raw_extra = max(0, layer.recompute_bytes - layer.input_bytes)
        skew = EP_MOE_SKEW_FACTOR if (ep_group_size > 1 and layer.is_moe) else 1.0
        costs.append(int(math.ceil(raw_extra * seq_scale * skew)))
        values.append(max(1, layer.recompute_us))
        max_recompute = max(max_recompute, layer.recompute_bytes)

    head = step.head_phase_peak if step.head_phase_peak > 0 else step.backward_peak

    # Fast path: if all layers fit uncheckpointed, backward loses its recompute spike entirely.
    all_extra = sum(costs)
    pred_all = max(head + all_extra, step.peak)
    if pred_all <= budget_bytes:
        return (False,) * num_layers, pred_all

    # Reserve room for the worst remaining checkpointed layer's recompute spike on top of head_phase_peak.
    capacity = max(0, budget_bytes - head - max_recompute)
    uncheckpointed = set(_solve_uncheckpoint_knapsack(costs, values, capacity))
    checkpoint_mask = tuple(i not in uncheckpointed for i in range(num_layers))
    chosen_extra = sum(costs[i] for i in uncheckpointed)
    rem_recompute = max((step.layers[i].recompute_bytes for i in range(num_layers) if i not in uncheckpointed), default=0)
    predicted = step.peak if not uncheckpointed else max(head + chosen_extra + rem_recompute, step.peak)
    return checkpoint_mask, predicted


def apply_heterogeneous_checkpointing_policy(model: torch.nn.Module, checkpoint_mask: Sequence[bool]) -> int:
    """Apply per-layer checkpointing flags in place without replacing scoped checkpoint functions."""
    layers = plan_layers(model)
    if len(layers) != len(checkpoint_mask):
        raise RuntimeError(
            f"Heterogeneous checkpointing mask length ({len(checkpoint_mask)}) does not match "
            f"{type(model).__name__}'s {len(layers)} text decoder layers."
        )
    for layer, flag in zip(layers, checkpoint_mask, strict=True):
        layer.gradient_checkpointing = bool(flag)
    return sum(layer.gradient_checkpointing for layer in layers)
