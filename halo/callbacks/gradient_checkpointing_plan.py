"""``gradient_checkpointing_plan: auto``: measure one fully checkpointed step, agree a lighter policy across the world,
apply it from the next step, and record it in ``output_dir``, whose unfinished plan floors the next run's."""

from __future__ import annotations

import functools
import json
import logging
import os
from collections.abc import Callable
from dataclasses import asdict, dataclass, replace

import torch
import torch.utils.checkpoint
import transformers
from transformers import TrainerCallback

from halo.checkpoint.atomic import staged_file
from halo.checkpoint.format import RUN_PLAN_FILE
from halo.distributed.parallelism_config import ParallelismConfig
from halo.hardware import detect_gpu_model
from halo.models.gradient_checkpointing import in_backward_pass
from halo.models.gradient_checkpointing_plan import (
    PLAN_OFF_REMEDY,
    RUN_PLAN_VERSION,
    GradientCheckpointingPlan,
    HeterogeneousStepMemory,
    LayerProfile,
    PlanContext,
    StepMemory,
    adaptive_ineligibility_reasons,
    adaptive_plan_budget_bytes,
    apply_checkpointing_policy,
    apply_heterogeneous_checkpointing_policy,
    candidate_policies,
    fingerprint_mismatches,
    layer_is_moe,
    plan_budget_bytes,
    plan_layers,
    recompute_floor_index,
    reject_unplannable_run,
    resolve_heterogeneous_policy,
    resolve_policy,
)
from halo.models.introspection.loops import is_looped
from halo.runtime.consensus import (
    DeferredRankFailure,
    barrier_on_exit,
    rank_max,
    rank_min,
    reject_across_ranks,
    reject_divergent_settings,
)
from halo.runtime.filesystem import is_fs_save_rank
from halo.runtime.ranks import get_global_world_size, is_global_main_process

logger = logging.getLogger(__name__)

# The process step measured: the first allocates optimizer moments lazily and runs every JIT warm-up, so the second is
# the first at the steady-state footprint (a resume counts from its own start).
MEASURE_STEP = 2
# Fixed-point scale of a rank's reserved-to-allocated ratio in the int64 world reduction.
RESERVED_RATIO_SCALE = 10**6


@dataclass(frozen=True)
class MemoryReader:
    """The probe's readings: host-side allocator stats on CUDA (no device sync), and once per plan the device
    bytes outside the allocator."""

    allocated: Callable[[], int]
    peak: Callable[[], int]
    reserved_peak: Callable[[], int]
    reset_peak: Callable[[], None]
    non_torch: Callable[[], int]


def _cuda_non_torch_bytes() -> int:
    free, total = torch.cuda.mem_get_info()
    return (total - free) - torch.cuda.memory_reserved()


CUDA_MEMORY = MemoryReader(
    torch.cuda.memory_allocated,
    torch.cuda.max_memory_allocated,
    torch.cuda.max_memory_reserved,
    torch.cuda.reset_peak_memory_stats,
    _cuda_non_torch_bytes,
)


class StepMemoryProbe:
    """One step's :class:`~halo.models.gradient_checkpointing_plan.StepMemory`, from a wrapper on every plan layer's
    checkpoint function, inside the recompute scope it installs: the peak at each micro-step's first backward
    recompute, each recompute's allocation delta, a checkpoint's input size and the peak before the optimizer step.
    transformers checkpoints a layer's ``forward``, inside its module hooks, so only the checkpointed function runs again
    in the recompute. Early stop is off for the step, so a non-reentrant recompute runs to its layer's end."""

    def __init__(self, model, reader: MemoryReader):
        self._reader = reader
        self._head_phase_peak = 0
        self._backward_peak: int | None = None
        self._recompute: list[int] = []
        self._layer_input = 0
        self._in_backward_recompute = False
        self._checkpoint_funcs = {layer: layer._gradient_checkpointing_func for layer in plan_layers(model)}
        for layer, checkpoint in self._checkpoint_funcs.items():
            layer._gradient_checkpointing_func = self._measuring(checkpoint)
        self._early_stop = torch.utils.checkpoint.set_checkpoint_early_stop(False)
        self._early_stop.__enter__()
        reader.reset_peak()

    def mark_backward_end(self) -> None:
        """Take the peak of the step's forwards and backwards, before the optimizer step allocates its own."""
        self._backward_peak = self._reader.peak()

    def close(self) -> StepMemory | None:
        """Restore the checkpoint functions; the step's reading, or None when no layer recomputed (nothing
        checkpointed)."""
        for layer, checkpoint in self._checkpoint_funcs.items():
            layer._gradient_checkpointing_func = checkpoint
        self._early_stop.__exit__(None, None, None)
        if not self._recompute:
            return None
        peak = self._reader.peak()
        return StepMemory(
            peak=peak,
            head_phase_peak=self._head_phase_peak,
            backward_peak=peak if self._backward_peak is None else self._backward_peak,
            layer_recompute_bytes=max(self._recompute),
            layer_input_bytes=self._layer_input,
            reserved_peak=self._reader.reserved_peak(),
            non_torch_bytes=self._reader.non_torch(),
        )

    def _measuring(self, checkpoint: Callable) -> Callable:
        """``functools.wraps`` keeps the scoped marker and the ``__wrapped__`` chain to the installed ``partial``."""

        @functools.wraps(checkpoint)
        def measuring(function: Callable, *args, **kwargs):
            return checkpoint(functools.partial(self._measure, function), *args, **kwargs)

        return measuring

    def _measure(self, function: Callable, *args, **kwargs):
        if not in_backward_pass():
            self._in_backward_recompute = False
            if args and isinstance(args[0], torch.Tensor):
                self._layer_input = args[0].untyped_storage().nbytes()
            return function(*args, **kwargs)
        if not self._in_backward_recompute:
            self._head_phase_peak = max(self._head_phase_peak, self._reader.peak())
            self._in_backward_recompute = True
        start = self._reader.allocated()
        output = function(*args, **kwargs)
        self._recompute.append(self._reader.allocated() - start)
        return output


def step_memory_across_ranks(local: StepMemory) -> StepMemory:
    """COLLECTIVE, one all-reduce: the input takes the world MIN and the rest the MAX, since the prediction shrinks
    with the input and grows with the peaks and recompute bytes, and the budget shrinks with non-torch bytes and the
    reserved ratio. The ratio is each rank's own; the world's reserved peak is the world peak at the largest."""
    ratio = -(-local.reserved_peak * RESERVED_RATIO_SCALE // max(local.peak, 1))
    peak, head, backward, recompute, neg_input, world_ratio, non_torch = rank_max(
        [
            local.peak,
            local.head_phase_peak,
            local.backward_peak,
            local.layer_recompute_bytes,
            -local.layer_input_bytes,
            ratio,
            local.non_torch_bytes,
        ]
    )
    reserved = -(-peak * world_ratio // RESERVED_RATIO_SCALE)
    return StepMemory(peak, head, backward, recompute, -neg_input, reserved, non_torch)


def agree_plan(plan: GradientCheckpointingPlan) -> None:
    """COLLECTIVE: raise on every rank when any rank resolved a different plan: inputs are world-reduced, so it is a
    resolver bug, and under FSDP it would hang, as checkpointed and plain layers gather at different times."""
    reject_divergent_settings(
        asdict(plan), "The resolved gradient-checkpointing plan", f"{PLAN_OFF_REMEDY} to bypass the plan."
    )


def save_gradient_checkpointing_plan(directory: str, plan: GradientCheckpointingPlan) -> None:
    """COLLECTIVE: publish ``plan`` as ``directory/RUN_PLAN_FILE`` from the FS-aware save rank(s); a write failure
    raises on every rank."""
    with barrier_on_exit(f"Writing {RUN_PLAN_FILE} to {directory}"):
        if is_fs_save_rank():
            os.makedirs(directory, exist_ok=True)
            with staged_file(directory, RUN_PLAN_FILE) as staged:
                staged.write_text(json.dumps(asdict(plan), indent=1, sort_keys=True))


def _read_gradient_checkpointing_plan(path: str) -> GradientCheckpointingPlan | None:
    """The record at ``path``, or None when there is none or another record version wrote it (no floor)."""
    if not os.path.isfile(path):
        return None
    with open(path) as handle:
        raw = json.load(handle)
    if raw.get("version") != RUN_PLAN_VERSION:
        if is_global_main_process():
            logger.warning(
                f"{path} has record version {raw.get('version')!r}, not {RUN_PLAN_VERSION}: it sets no floor here."
            )
        return None
    return GradientCheckpointingPlan(**raw)


def restore_recompute_floor(output_dir: str, fingerprint: dict, num_layers: int) -> int:
    """COLLECTIVE: the floor index a previous run's record sets on this run's plan. Each rank reads its own node's copy
    and the world takes the highest floor; an unreadable copy raises on every rank."""
    path = os.path.join(output_dir, RUN_PLAN_FILE)
    guard = DeferredRankFailure(f"Reading {path} (delete it on every node to plan without its floor)", ValueError)
    record = guard.run(lambda: _read_gradient_checkpointing_plan(path))
    floor = guard.run(lambda: recompute_floor_index(record, fingerprint, num_layers))
    guard.reject()
    world_floor = rank_max([floor])[0]
    if is_global_main_process():
        mismatches = fingerprint_mismatches(record.fingerprint, fingerprint) if record is not None else []
        if world_floor:
            logger.warning(
                f"A run that left {path} ended before it finished training on its checkpointing plan (an OOM, a "
                f"crash or a preemption), so this run checkpoints at least one step more: every_n_layers="
                f"{candidate_policies(num_layers)[world_floor]} or tighter (0 = off, 1 = every layer). Delete the "
                f"file on every node to plan without that floor."
            )
        elif mismatches:
            logger.warning(f"{path} was made for other inputs ({'; '.join(mismatches)}): it sets no floor here.")
    return world_floor


def build_plan_context(
    training_config,
    model,
    parallelism_config: ParallelismConfig,
    trainer_cls: type,
    *,
    packed_rows: bool,
    multimodal_rows: bool,
) -> PlanContext:
    """The refusal facts of this run, ``packed_rows`` and ``multimodal_rows`` as its collator builds them."""
    gc_kwargs = training_config.gradient_checkpointing_kwargs or {}
    return PlanContext(
        num_layers=len(plan_layers(model)),
        gradient_checkpointing=bool(training_config.gradient_checkpointing),
        every_n_layers_configured="every_n_layers" in gc_kwargs,
        offload=bool(gc_kwargs.get("offload", False)),
        pp_size=parallelism_config.pp_size,
        torch_compile=bool(training_config.torch_compile),
        trains_on_generated_rollouts=trainer_cls.SYNCS_TO_EXTERNAL_GENERATOR,
        auto_find_batch_size=bool(training_config.auto_find_batch_size),
        packed_rows=packed_rows,
        multimodal_rows=multimodal_rows,
        ep_group_size=parallelism_config.ep_group_size,
        looped_layers=is_looped(model.config),
    )


def build_plan_fingerprint(
    training_config, model, parallelism_config: ParallelismConfig, *, num_layers: int, total_device_bytes: int
) -> dict:
    """The run inputs an unfinished plan's record must match to floor this run's: model shape, row shape, parallel
    layout, device, attention backend, and the torch and transformers versions."""
    text_config = model.config.get_text_config()
    return {
        "model_type": text_config.model_type,
        "num_layers": num_layers,
        "hidden_size": text_config.hidden_size,
        "vocab_size": text_config.vocab_size,
        "attn_implementation": model.config._attn_implementation,
        "max_length": getattr(training_config, "max_length", None),
        "per_device_train_batch_size": training_config.per_device_train_batch_size,
        "gradient_accumulation_steps": training_config.gradient_accumulation_steps,
        "world_size": get_global_world_size(),
        "parallel_mode": parallelism_config.mode_string or "standard",
        "ep_size": parallelism_config.ep_size,
        "cp_size": parallelism_config.cp_size,
        "tp_size": parallelism_config.tp_size,
        "expert_tp_size": parallelism_config.expert_tp_size,
        "gpu_model": detect_gpu_model(),
        "total_device_bytes": total_device_bytes,
        "torch": torch.__version__,
        "transformers": transformers.__version__,
    }


class GradientCheckpointingPlanCallback(TrainerCallback):
    """Measure this process's step :data:`MEASURE_STEP` fully checkpointed and checkpoint only what the budget needs
    from the next step on, never below ``floor_index``. The record is written unfinished and train end marks it
    finished, so the next run knows whether this one survived its plan."""

    def __init__(
        self,
        context: PlanContext,
        *,
        total_device_bytes: int,
        floor_index: int = 0,
        reader: MemoryReader = CUDA_MEMORY,
    ):
        self.context = context
        self.total_device_bytes = total_device_bytes
        self.floor_index = floor_index
        self.reader = reader
        self.plan: GradientCheckpointingPlan | None = None
        self._steps_begun = 0
        self._probe: StepMemoryProbe | None = None

    def on_step_begin(self, args, state, control, model=None, **kwargs):
        self._steps_begun += 1
        if self.plan is None and self._steps_begun == MEASURE_STEP:
            self._probe = StepMemoryProbe(model, self.reader)

    def on_pre_optimizer_step(self, args, state, control, **kwargs):
        if self._probe is not None:
            self._probe.mark_backward_end()

    def on_step_end(self, args, state, control, model=None, **kwargs):
        if self._probe is None:
            return
        reading, self._probe = self._probe.close(), None
        # Joined before the reduce: a rank raising alone would strand its peers in it.
        reject_across_ranks(
            None if reading is not None else "no checkpointed layer recomputed in the measured step",
            "The checkpointing plan's measurement",
        )
        world = step_memory_across_ranks(reading)
        budget = plan_budget_bytes(world, self.total_device_bytes, self.context.ep_group_size)
        every_n, predicted = resolve_policy(world, self.context.num_layers, budget, self.floor_index)
        self.plan = GradientCheckpointingPlan(every_n_layers=every_n, fingerprint=self.context.fingerprint)
        agree_plan(self.plan)
        apply_checkpointing_policy(model, every_n)
        save_gradient_checkpointing_plan(args.output_dir, self.plan)
        if is_global_main_process():
            gib = 2**30
            floor = (
                f", floored at every_n_layers={candidate_policies(self.context.num_layers)[self.floor_index]}"
                if self.floor_index
                else ""
            )
            logger.info(
                f"Checkpointing plan at step {state.global_step}: every_n_layers={every_n} (0 = off{floor}), "
                f"predicted peak {predicted / gib:.2f} GiB allocated against a {budget / gib:.2f} GiB budget (fully "
                f"checkpointed: peak {world.peak / gib:.2f} GiB, reserved {world.reserved_peak / gib:.2f} GiB, one "
                f"layer's activations {world.layer_recompute_bytes / gib:.3f} GiB)."
            )

    def on_train_end(self, args, state, control, **kwargs):
        if self.plan is not None:
            save_gradient_checkpointing_plan(args.output_dir, replace(self.plan, finished=True))


def build_gradient_checkpointing_plan_callback(
    training_config,
    model,
    parallelism_config: ParallelismConfig,
    trainer_cls: type,
    *,
    packed_rows: bool,
    multimodal_rows: bool,
) -> GradientCheckpointingPlanCallback:
    """COLLECTIVE: the callback, floored by the record in ``output_dir`` and budgeted on the world's smallest device.
    Raises ``ValueError`` with every reason the run cannot take a plan, and on every rank when fingerprints differ."""
    if not torch.cuda.is_available():
        raise ValueError("gradient_checkpointing_plan: auto measures CUDA allocator readings and needs a GPU.")
    context = build_plan_context(
        training_config,
        model,
        parallelism_config,
        trainer_cls,
        packed_rows=packed_rows,
        multimodal_rows=multimodal_rows,
    )
    reject_unplannable_run(context)
    # The world MIN: one GPU model can report different totals (ECC mode, driver reservations).
    total_device_bytes = rank_min([torch.cuda.get_device_properties(torch.cuda.current_device()).total_memory])[0]
    fingerprint = build_plan_fingerprint(
        training_config,
        model,
        parallelism_config,
        num_layers=context.num_layers,
        total_device_bytes=total_device_bytes,
    )
    context = replace(context, fingerprint=fingerprint)
    reject_divergent_settings(
        fingerprint,
        "The gradient-checkpointing plan's inputs",
        "gradient_checkpointing_plan: auto plans one policy for every rank; set it to off on a mixed cluster.",
    )
    floor_index = restore_recompute_floor(training_config.output_dir, fingerprint, context.num_layers)
    return GradientCheckpointingPlanCallback(context, total_device_bytes=total_device_bytes, floor_index=floor_index)


class HeterogeneousStepProbe:
    """Measure per-layer recompute time (via async CUDA events, zero mid-step sync) and per-layer activation
    memory deltas on one fully checkpointed step for heterogeneous ms/GiB selective checkpointing."""

    def __init__(self, model, reader: MemoryReader, *, record_cuda_events: bool = True):
        self._reader = reader
        self._record_cuda_events = record_cuda_events and torch.cuda.is_available()
        layers = plan_layers(model)
        self._num_layers = len(layers)
        self._head_phase_peak = 0
        self._backward_peak: int | None = None
        self._in_backward_recompute = False
        self._measured_tokens = 0
        self._layer_is_moe = [layer_is_moe(layer) for layer in layers]
        self._layer_inputs = [0] * self._num_layers
        self._layer_recompute_bytes: list[list[int]] = [[] for _ in range(self._num_layers)]
        self._layer_events: list[list[tuple[torch.cuda.Event, torch.cuda.Event]]] = [
            [] for _ in range(self._num_layers)
        ]
        self._checkpoint_funcs = {layer: layer._gradient_checkpointing_func for layer in layers}
        for idx, layer in enumerate(layers):
            layer._gradient_checkpointing_func = self._measuring(idx, self._checkpoint_funcs[layer])
        self._early_stop = torch.utils.checkpoint.set_checkpoint_early_stop(False)
        self._early_stop.__enter__()
        reader.reset_peak()

    def mark_backward_end(self) -> None:
        self._backward_peak = self._reader.peak()

    def close(self) -> HeterogeneousStepMemory | None:
        for layer, checkpoint in self._checkpoint_funcs.items():
            layer._gradient_checkpointing_func = checkpoint
        self._early_stop.__exit__(None, None, None)
        if not any(self._layer_recompute_bytes):
            return None
        if self._record_cuda_events and any(self._layer_events):
            torch.cuda.synchronize()
        peak = self._reader.peak()
        profiles: list[LayerProfile] = []
        for idx in range(self._num_layers):
            rec_bytes = max(self._layer_recompute_bytes[idx], default=0)
            events = self._layer_events[idx]
            if events:
                mean_ms = sum(s.elapsed_time(e) for s, e in events) / len(events)
                rec_us = max(1, round(mean_ms * 1000.0))
            else:
                rec_us = 1
            profiles.append(
                LayerProfile(
                    recompute_us=rec_us,
                    recompute_bytes=rec_bytes,
                    input_bytes=self._layer_inputs[idx],
                    is_moe=self._layer_is_moe[idx],
                )
            )
        return HeterogeneousStepMemory(
            peak=peak,
            head_phase_peak=self._head_phase_peak,
            backward_peak=peak if self._backward_peak is None else self._backward_peak,
            reserved_peak=self._reader.reserved_peak(),
            non_torch_bytes=self._reader.non_torch(),
            measured_tokens=self._measured_tokens,
            layers=tuple(profiles),
        )

    def _measuring(self, layer_idx: int, checkpoint: Callable) -> Callable:
        @functools.wraps(checkpoint)
        def measuring(function: Callable, *args, **kwargs):
            return checkpoint(functools.partial(self._measure, layer_idx, function), *args, **kwargs)

        return measuring

    def _measure(self, layer_idx: int, function: Callable, *args, **kwargs):
        if not in_backward_pass():
            self._in_backward_recompute = False
            input_bytes = 0
            if args and isinstance(args[0], torch.Tensor):
                hidden = args[0]
                input_bytes = hidden.untyped_storage().nbytes()
                if layer_idx == 0:
                    tokens = hidden.shape[0] * hidden.shape[1] if hidden.ndim >= 2 else hidden.shape[0]
                    self._measured_tokens = max(self._measured_tokens, int(tokens))
            # Measure bytes retained across the checkpointed forward (e.g., RecomputeScope EP receive buffers),
            # which are already inside head_phase_peak and disappear when the layer is uncheckpointed.
            start_fwd = self._reader.allocated()
            output = function(*args, **kwargs)
            fwd_retained = max(0, self._reader.allocated() - start_fwd)
            self._layer_inputs[layer_idx] = max(input_bytes, fwd_retained)
            return output
        if not self._in_backward_recompute:
            self._head_phase_peak = max(self._head_phase_peak, self._reader.peak())
            self._in_backward_recompute = True
        start_ev = end_ev = None
        if self._record_cuda_events:
            start_ev = torch.cuda.Event(enable_timing=True)
            end_ev = torch.cuda.Event(enable_timing=True)
            start_ev.record()
        start_alloc = self._reader.allocated()
        output = function(*args, **kwargs)
        delta_alloc = max(0, self._reader.allocated() - start_alloc)
        if end_ev is not None and start_ev is not None:
            end_ev.record()
            self._layer_events[layer_idx].append((start_ev, end_ev))
        self._layer_recompute_bytes[layer_idx].append(delta_alloc)
        return output


def heterogeneous_step_memory_across_ranks(local: HeterogeneousStepMemory) -> HeterogeneousStepMemory:
    """COLLECTIVE, one int64 MAX all-reduce: takes world MAX on peaks, ratios, non-torch bytes, per-layer
    recompute bytes and straggler recompute_us, and world MIN on input bytes and measured_tokens."""
    ratio = -(-local.reserved_peak * RESERVED_RATIO_SCALE // max(local.peak, 1))
    n = len(local.layers)
    payload = [
        local.peak,
        local.head_phase_peak,
        local.backward_peak,
        ratio,
        local.non_torch_bytes,
        -local.measured_tokens,
    ]
    for layer in local.layers:
        payload.extend((layer.recompute_us, layer.recompute_bytes, -layer.input_bytes, int(layer.is_moe)))
    reduced = rank_max(payload)
    peak, head, backward, world_ratio, non_torch, neg_tokens = reduced[:6]
    reserved = -(-peak * world_ratio // RESERVED_RATIO_SCALE)
    layers: list[LayerProfile] = []
    for i in range(n):
        base = 6 + 4 * i
        layers.append(
            LayerProfile(
                recompute_us=reduced[base],
                recompute_bytes=reduced[base + 1],
                input_bytes=-reduced[base + 2],
                is_moe=bool(reduced[base + 3]),
            )
        )
    return HeterogeneousStepMemory(
        peak=peak,
        head_phase_peak=head,
        backward_peak=backward,
        reserved_peak=reserved,
        non_torch_bytes=non_torch,
        measured_tokens=-neg_tokens,
        layers=tuple(layers),
    )


class AdaptiveGradientCheckpointingPlanCallback(TrainerCallback):
    """In-memory heterogeneous ms/GiB adaptive selective activation checkpointing (opt-in via
    ``HALO_ADAPTIVE_GC_PLAN``). Probes step 2 fully checkpointed, solves the exact world-uniform knapsack,
    verifies consensus across ranks, and applies per-layer checkpointing flags from step 3 onward."""

    def __init__(
        self,
        context: PlanContext,
        *,
        total_device_bytes: int,
        max_tokens: int | None = None,
        reader: MemoryReader = CUDA_MEMORY,
        record_cuda_events: bool = True,
    ):
        self.context = context
        self.total_device_bytes = total_device_bytes
        self.max_tokens = max_tokens
        self.reader = reader
        self._record_cuda_events = record_cuda_events
        self.checkpoint_mask: tuple[bool, ...] | None = None
        self._steps_begun = 0
        self._probe: HeterogeneousStepProbe | None = None

    def on_step_begin(self, args, state, control, model=None, **kwargs):
        self._steps_begun += 1
        if self.checkpoint_mask is None and self._steps_begun == MEASURE_STEP:
            self._probe = HeterogeneousStepProbe(model, self.reader, record_cuda_events=self._record_cuda_events)

    def on_pre_optimizer_step(self, args, state, control, **kwargs):
        if self._probe is not None:
            self._probe.mark_backward_end()

    def on_step_end(self, args, state, control, model=None, **kwargs):
        if self._probe is None:
            return
        reading, self._probe = self._probe.close(), None
        reject_across_ranks(
            None if reading is not None else "no checkpointed layer recomputed in the measured step",
            "The adaptive checkpointing plan's measurement",
        )
        world = heterogeneous_step_memory_across_ranks(reading)
        budget = adaptive_plan_budget_bytes(world, self.total_device_bytes, self.context.ep_group_size)
        mask, predicted = resolve_heterogeneous_policy(
            world,
            budget,
            ep_group_size=self.context.ep_group_size,
            max_tokens=self.max_tokens,
        )
        reject_divergent_settings(
            {"checkpoint_mask": list(mask)},
            "The resolved adaptive gradient-checkpointing mask",
            "Set HALO_ADAPTIVE_GC_PLAN=0 to bypass adaptive checkpointing.",
        )
        self.checkpoint_mask = mask
        still_ckpt = apply_heterogeneous_checkpointing_policy(model, mask)
        if still_ckpt < len(mask) and torch.cuda.is_available():
            # Flush Step 1-2's fully-checkpointed allocator segments once before Step 3 allocates the new activation set.
            torch.cuda.empty_cache()
        if is_global_main_process():
            gib = 2**30
            unckpt_indices = [i for i, ckpt in enumerate(mask) if not ckpt]
            unckpt_moe = sum(1 for i in unckpt_indices if world.layers[i].is_moe)
            unckpt_other = len(unckpt_indices) - unckpt_moe
            saved_ms = sum(world.layers[i].recompute_us for i in unckpt_indices) / 1000.0
            total_ms = sum(layer.recompute_us for layer in world.layers) / 1000.0
            moe_layers = [layer for layer in world.layers if layer.is_moe]
            non_moe_layers = [layer for layer in world.layers if not layer.is_moe]
            mib = 2**20
            moe_avg_mb = (
                sum(max(0, layer.recompute_bytes - layer.input_bytes) for layer in moe_layers)
                / max(len(moe_layers), 1)
                / mib
            )
            moe_avg_ms = sum(layer.recompute_us for layer in moe_layers) / max(len(moe_layers), 1) / 1000.0
            non_moe_avg_mb = (
                sum(max(0, layer.recompute_bytes - layer.input_bytes) for layer in non_moe_layers)
                / max(len(non_moe_layers), 1)
                / mib
            )
            non_moe_avg_ms = sum(layer.recompute_us for layer in non_moe_layers) / max(len(non_moe_layers), 1) / 1000.0
            logger.info(
                f"Adaptive GC plan at step {state.global_step}: uncheckpointed {len(unckpt_indices)}/{len(mask)} "
                f"layers (moe={unckpt_moe}, non-moe={unckpt_other}, kept_ckpt={still_ckpt}), "
                f"est recompute saved {saved_ms:.1f}/{total_ms:.1f} ms; predicted peak {predicted / gib:.2f} GiB "
                f"vs {budget / gib:.2f} GiB budget (step-2 fully-ckpt peak {world.peak / gib:.2f} GiB, "
                f"head {world.head_phase_peak / gib:.2f} GiB, bwd {world.backward_peak / gib:.2f} GiB, "
                f"reserved {world.reserved_peak / gib:.2f} GiB, non_torch {world.non_torch_bytes / gib:.2f} GiB; "
                f"moe_avg={moe_avg_ms:.2f}ms/{moe_avg_mb:.0f}MiB, non_moe_avg={non_moe_avg_ms:.2f}ms/{non_moe_avg_mb:.0f}MiB)."
            )


def maybe_build_adaptive_gc_plan_callback(
    training_config,
    model,
    parallelism_config: ParallelismConfig,
    trainer_cls: type,
    *,
    packed_rows: bool,
    multimodal_rows: bool,
) -> AdaptiveGradientCheckpointingPlanCallback | None:
    """COLLECTIVE: build the heterogeneous adaptive GC callback if eligible, else log and return None."""
    if not torch.cuda.is_available():
        return None
    context = build_plan_context(
        training_config,
        model,
        parallelism_config,
        trainer_cls,
        packed_rows=packed_rows,
        multimodal_rows=multimodal_rows,
    )
    max_length = getattr(training_config, "max_length", None)
    max_tokens = (
        int(training_config.per_device_train_batch_size) * int(max_length)
        if isinstance(max_length, int) and max_length > 0
        else None
    )
    reasons = adaptive_ineligibility_reasons(context, max_tokens=max_tokens)
    if reasons:
        if is_global_main_process():
            logger.info(f"HALO_ADAPTIVE_GC_PLAN skipped for this run: {'; '.join(reasons)}.")
        return None
    total_device_bytes = rank_min([torch.cuda.get_device_properties(torch.cuda.current_device()).total_memory])[0]
    return AdaptiveGradientCheckpointingPlanCallback(
        context,
        total_device_bytes=total_device_bytes,
        max_tokens=None if packed_rows else max_tokens,
    )
