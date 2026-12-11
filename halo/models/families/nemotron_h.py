"""Toolkit patches for upstream Nemotron-H and its Radio vision tower: the Mamba scan rewritten per group and per
document, and the two values no serving engine reads the way upstream's trainer does. Idempotent; a moved upstream
signature fails loud. The composite's head accessors, which change no forward, are set at import."""

import functools
import logging
from types import ModuleType
from typing import NamedTuple

import peft.tuners.tuners_utils as peft_tuners_utils
import torch
import torch.nn.functional as F
import transformers.models.nemotron_h.modeling_nemotron_h as nemotron_modeling
import transformers.models.nemotron_h_omni.modeling_nemotron_h_omni as omni_modeling
import transformers.models.radio.modeling_radio as radio_modeling
from torch import nn
from torch.distributed.tensor import DTensor

from halo.env import env_flag
from halo.kernels.fused_rms_norm import fused_rms_norm, uses_fused_rms_norm, warm_fused_rms_norm_kernels
from halo.kernels.gated_rms_norm import (
    fused_gated_rms_norm,
    fused_gated_rms_norm_linear,
    uses_nemotron_fused_gated_norm,
    warm_gated_rms_norm_kernels,
)
from halo.kernels.mamba_ssd import mamba_ssd_chunk_scan, uses_mamba_ssd_kernel, warm_mamba_ssd_kernels
from halo.models.attention.tensor_memo import TensorMemo
from halo.models.gradient_checkpointing import active_recompute_scope, patch_layer_forward
from halo.models.kernel_warmups import register_kernel_warmup
from halo.models.row_documents import row_documents
from halo.models.upstream.conversion_overrides import NEMOTRON_H_COMPOSITE_CLASS
from halo.models.upstream.upstream_guard import verify_upstream_parameters
from halo.runtime.ranks import is_global_main_process

logger = logging.getLogger(__name__)

# Documents share a scan while the padded batch they make costs at most this over their tokens. A short document's cost
# is mostly the scan's own, so a row of them gains from sharing, and a skewed row pays the longest for every member.
_MAX_PADDED_AREA = 1.25
# Small-batch token ceiling for per-layer Mamba body CUDA Graph capture (keeps graph memory <= ~13 GiB where >85 GiB HBM is free).
_MAMBA_CUDAGRAPH_MAX_TOKENS = 4096
_MAMBA_CUDAGRAPH_CACHE_LIMIT = 2


def uses_mamba_cudagraph() -> bool:
    """Whether small-batch uncheckpointed Nemotron-H Mamba bodies capture into per-layer CUDA Graphs."""
    return env_flag("HALO_MAMBA_CUDAGRAPH", True)


# The upstream originals, read here before apply_nemotron_h_patches replaces them.
UPSTREAM_MAMBA2_CHUNK_SCAN = nemotron_modeling.mamba2_chunk_scan
UPSTREAM_MAMBA2_SPLIT_CONV1D_SCAN_COMBINED = nemotron_modeling.mamba2_split_conv1d_scan_combined
UPSTREAM_MAMBA2_MIXER_INIT = nemotron_modeling.NemotronHMamba2Mixer.__init__
UPSTREAM_MAMBA2_MIXER_FORWARD = nemotron_modeling.NemotronHMamba2Mixer.forward
UPSTREAM_RMS_NORM_FORWARD = nemotron_modeling.NemotronHRMSNorm.forward
UPSTREAM_RMS_NORM_GATED_FORWARD = nemotron_modeling.NemotronHRMSNormGated.forward
UPSTREAM_RADIO_LAYER_SCALE_INIT = radio_modeling.RadioLayerScale.__init__
# None on a PEFT release without it, which apply_nemotron_h_patches refuses.
UPSTREAM_PEFT_MAMBA_TARGET_CHECK = getattr(peft_tuners_utils, "_check_lora_target_modules_mamba", None)


class _RowLayout(NamedTuple):
    """Every document in row-major order: each row's lengths, and the documents sharing a padded batch, longest
    first."""

    lengths_per_row: tuple[tuple[int, ...], ...]
    batches: tuple[tuple[int, ...], ...]


def _padded_batches(lengths: list[int]) -> tuple[tuple[int, ...], ...]:
    batches: list[list[int]] = []
    tokens = 0
    for index in sorted(range(len(lengths)), key=lengths.__getitem__, reverse=True):
        if batches and lengths[batches[-1][0]] * (len(batches[-1]) + 1) <= _MAX_PADDED_AREA * (
            tokens + lengths[index]
        ):
            batches[-1].append(index)
            tokens += lengths[index]
        else:
            batches.append([index])
            tokens = lengths[index]
    return tuple(tuple(batch) for batch in batches)


def _resolve_row_layout(seq_idx: torch.Tensor) -> _RowLayout:
    batch, length = seq_idx.shape
    per_row: list[list[int]] = [[] for _ in range(batch)]
    for document in row_documents(seq_idx, None, batch, length, seq_idx.device):
        per_row[document.row].append(document.stop - document.start)
    return _RowLayout(
        tuple(tuple(lengths) for lengths in per_row),
        _padded_batches([length for lengths in per_row for length in lengths]),
    )


# Every Mamba layer of a forward and its recompute read one host copy of the row's boundaries.
_row_layout = TensorMemo(_resolve_row_layout)


def _grouped_chunk_scan(hidden_states, dt, A, B, C, chunk_size, D, dt_bias, initial_states, dt_softplus, dt_limit):
    """Upstream's chunk scan, with the state contractions per group, as a group's heads share B and C and upstream
    copies them per head. Letters as upstream's: batch, chunk, l and s positions in a chunk, head, p head_dim, n state;
    g a group and q a head within it. Returns the output and the state past the last chunk."""
    if hidden_states.is_cuda and uses_mamba_ssd_kernel():
        return mamba_ssd_chunk_scan(
            hidden_states, dt, A, B, C, chunk_size, D, dt_bias, initial_states, dt_softplus, dt_limit
        )
    batch, length, heads, head_dim = hidden_states.shape
    groups, state_size = B.shape[2:]
    heads_per_group = heads // groups

    dt = dt + dt_bias.to(dt.dtype)
    if dt_softplus:
        dt = F.softplus(dt)
    dt = torch.clamp(dt, min=dt_limit[0], max=dt_limit[1]).float()

    hidden_states = hidden_states.float()
    pad_size = (chunk_size - length % chunk_size) % chunk_size
    residual = D[..., None] * nemotron_modeling.pad_tensor_by_size(hidden_states, pad_size)

    x, A, B, C = (
        nemotron_modeling.reshape_into_chunks(tensor, pad_size, chunk_size)
        for tensor in (hidden_states * dt[..., None], A.to(hidden_states.dtype) * dt, B.float(), C.float())
    )
    chunks = x.shape[1]
    A = A.permute(0, 3, 1, 2)
    A_cumsum = torch.cumsum(A, dim=-1)

    L = torch.exp(nemotron_modeling.segment_sum(A))
    G = torch.einsum("bclgn,bcsgn->bclsg", C, B)
    M = (
        G.unsqueeze(-1)
        * L.permute(0, 2, 3, 4, 1).reshape(batch, chunks, chunk_size, chunk_size, groups, heads_per_group)
    ).reshape(batch, chunks, chunk_size, chunk_size, heads)
    del G, L
    y_diag = torch.einsum("bclsh,bcshp->bclhp", M, x)
    del M

    decay = torch.exp(A_cumsum[:, :, :, -1:] - A_cumsum).permute(0, 2, 3, 1)[..., None]
    x_decay = (x * decay).reshape(batch, chunks, chunk_size, groups, heads_per_group, head_dim)
    states = torch.einsum("bclgn,bclgqp->bcgqpn", B, x_decay).reshape(batch, chunks, heads, head_dim, state_size)
    del x_decay

    previous = (
        torch.zeros_like(states[:, :1])
        if initial_states is None
        else initial_states[:, None].to(dtype=states.dtype, device=states.device)
    )
    decay_chunk = nemotron_modeling.segment_sum(F.pad(A_cumsum[:, :, :, -1], (1, 0)))
    joined = torch.cat([previous, states], dim=1)
    new_states = torch.einsum("bzch,bzhpn->bchpn", torch.exp(decay_chunk).transpose(1, 3), joined)
    states, final_state = new_states[:, :-1], new_states[:, -1]

    grouped_states = states.reshape(batch, chunks, groups, heads_per_group, head_dim, state_size)
    y_off = (
        torch.einsum("bclgn,bcgqpn->bclgqp", C, grouped_states).reshape(batch, chunks, chunk_size, heads, head_dim)
        * torch.exp(A_cumsum).permute(0, 2, 3, 1)[..., None]
    )

    output = (y_diag + y_off).reshape(batch, -1, heads, head_dim) + residual
    return (output[:, :length] if pad_size > 0 else output), final_state


def _split_documents(tensor: torch.Tensor, lengths_per_row: tuple[tuple[int, ...], ...]) -> list[torch.Tensor]:
    """One split per row, as one slice per document would zero-fill the whole row per document in the backward."""
    return [
        piece for row, lengths in zip(tensor.unbind(0), lengths_per_row, strict=True) for piece in row.split(lengths)
    ]


def _padded_stack(pieces: list[torch.Tensor]) -> torch.Tensor:
    longest = pieces[0].shape[0]
    return torch.stack(
        [
            piece
            if piece.shape[0] == longest
            else F.pad(piece, (0, 0) * (piece.dim() - 1) + (0, longest - piece.shape[0]))
            for piece in pieces
        ]
    )


def _scan_documents(layout: _RowLayout, hidden_states, dt, A, B, C, **scan_arguments) -> torch.Tensor:
    """Each document alone from a zero state, chunks counted from its first token, whichever row and batch it takes."""
    pieces = [_split_documents(tensor, layout.lengths_per_row) for tensor in (hidden_states, dt, B, C)]
    lengths = [length for row in layout.lengths_per_row for length in row]
    outputs: list[torch.Tensor | None] = [None] * len(lengths)
    for batch in layout.batches:
        hidden_batch, dt_batch, b_batch, c_batch = (_padded_stack([part[i] for i in batch]) for part in pieces)
        scanned, _ = _grouped_chunk_scan(hidden_batch, dt_batch, A, b_batch, c_batch, **scan_arguments)
        for index, row in zip(batch, scanned.unbind(0), strict=True):
            outputs[index] = row[: lengths[index]]
    return torch.cat(outputs).reshape(hidden_states.shape)


@functools.wraps(nemotron_modeling.mamba2_chunk_scan)
def _document_chunk_scan(
    hidden_states,
    dt,
    A,
    B,
    C,
    chunk_size,
    D,
    dt_bias,
    initial_states,
    dt_softplus,
    dt_limit,
    return_final_states,
    seq_idx=None,
    **_kwargs,
):
    """Autocast off, as it would run the state contractions of this fp32 body in bf16."""
    scan_arguments = {
        "chunk_size": chunk_size,
        "D": D,
        "dt_bias": dt_bias,
        "dt_softplus": dt_softplus,
        "dt_limit": dt_limit,
    }
    with torch.autocast(hidden_states.device.type, enabled=False):
        layout = None if seq_idx is None else _row_layout(seq_idx)
        if layout is not None and sum(map(len, layout.lengths_per_row)) > hidden_states.shape[0]:
            if initial_states is not None or return_final_states:
                raise ValueError(
                    "A row holding several documents has no one state to carry through a cache; seq_idx marks "
                    "training rows, which take none."
                )
            return _scan_documents(layout, hidden_states, dt, A, B, C, initial_states=None, **scan_arguments)
        output, final_state = _grouped_chunk_scan(
            hidden_states, dt, A, B, C, initial_states=initial_states, **scan_arguments
        )
    return (output, final_state) if return_final_states else output


def _no_fused_scan(*_args, **_kwargs) -> None:
    """The mixer's own path, so the fused kernel a later ``mamba-ssm`` install would select cannot read ``in_proj`` and
    ``out_proj`` past their adapters, or refuse ``seq_idx``."""
    return None


def _can_use_mamba_body_cudagraph(
    mixer: nn.Module,
    hidden_states: torch.Tensor,
    cache,
    attention_mask,
    kwargs: dict,
) -> bool:
    if (
        not uses_mamba_cudagraph()
        or not mixer.training
        or not torch.is_grad_enabled()
        or cache is not None
        or kwargs.get("seq_idx") is not None
        or active_recompute_scope() is not None
        or not hidden_states.is_cuda
        or torch.cuda.is_current_stream_capturing()
        or not uses_mamba_ssd_kernel()
        or not uses_nemotron_fused_gated_norm()
        or nemotron_modeling.causal_conv1d_fn is None
        or not isinstance(mixer.norm, nemotron_modeling.NemotronHRMSNormGated)
    ):
        return False
    if attention_mask is not None and not isinstance(attention_mask, torch.Tensor):
        return False
    batch_size, seq_len = hidden_states.shape[0], hidden_states.shape[1]
    if seq_len <= 0 or batch_size * seq_len > _MAMBA_CUDAGRAPH_MAX_TOKENS:
        return False
    params = (mixer.conv1d.weight, mixer.conv1d.bias, mixer.A_log, mixer.dt_bias, mixer.D, mixer.norm.weight)
    return not any(isinstance(p, DTensor) for p in params if p is not None)


def _run_mamba_body_cudagraph(
    mixer: nn.Module,
    projected_states: torch.Tensor,
    attention_mask: torch.Tensor | None,
    out_dtype: torch.dtype,
) -> torch.Tensor:
    """Run ``split -> causal_conv1d -> apply_mask -> mamba_ssd_chunk_scan -> fused_gated_rms_norm -> cast`` inside
    a per-layer CUDA Graph (with its own isolated graph pool), eliminating ~24 ms of CPU dispatch on small batches."""
    batch_size, seq_len = projected_states.shape[0], projected_states.shape[1]
    conv_w = mixer.conv1d.weight.squeeze(1)
    conv_b = mixer.conv1d.bias
    has_conv_bias = conv_b is not None
    # ``apply_mask_to_padding_states`` is a no-op when batch_size <= 1 or seq_len <= 1.
    needs_mask = attention_mask is not None and batch_size > 1 and seq_len > 1
    args_list: list[torch.Tensor] = [projected_states, conv_w]
    if has_conv_bias:
        args_list.append(conv_b)
    args_list.extend((mixer.A_log, mixer.dt_bias, mixer.D, mixer.norm.weight))
    if needs_mask:
        args_list.append(attention_mask)
    args = tuple(args_list)
    key = (
        batch_size,
        seq_len,
        out_dtype,
        has_conv_bias,
        needs_mask,
        tuple((t.shape, t.dtype, t.requires_grad) for t in args),
    )
    cg_cache: dict = getattr(mixer, "_mamba_body_cg_cache", None)
    if cg_cache is None:
        cg_cache = {}
        mixer._mamba_body_cg_cache = cg_cache
    graphed = cg_cache.get(key)
    if graphed is None:
        if len(cg_cache) >= _MAMBA_CUDAGRAPH_CACHE_LIMIT:
            cg_cache.clear()
        intermediate_size = mixer.intermediate_size
        conv_dim = mixer.conv_dim
        num_heads = mixer.num_heads
        head_dim = mixer.head_dim
        n_groups = mixer.n_groups
        state_size = mixer.ssm_state_size
        chunk_size = mixer.chunk_size
        gn = n_groups * state_size
        activation = mixer.activation
        time_step_limit = mixer.time_step_limit
        group_size = mixer.norm.group_size
        eps = mixer.norm.variance_epsilon
        conv_fn = nemotron_modeling.causal_conv1d_fn
        mask_fn = nemotron_modeling.apply_mask_to_padding_states

        def _body(*body_args: torch.Tensor) -> torch.Tensor:
            idx = 0
            proj = body_args[idx]
            idx += 1
            cw = body_args[idx]
            idx += 1
            cb = body_args[idx] if has_conv_bias else None
            if has_conv_bias:
                idx += 1
            a_log, dt_bias, d_param, norm_w = body_args[idx : idx + 4]
            idx += 4
            attn_m = body_args[idx] if needs_mask else None
            gate, x_b_c, dt = proj.split([intermediate_size, conv_dim, num_heads], dim=-1)
            x_b_c = conv_fn(x_b_c.transpose(1, 2), cw, cb, activation=activation).transpose(1, 2)
            if needs_mask:
                x_b_c = mask_fn(x_b_c, attn_m)
            x, b_t, c_t = torch.split(x_b_c, [intermediate_size, gn, gn], dim=-1)
            a_neg = -torch.exp(a_log.float())
            with torch.amp.autocast("cuda", enabled=False):
                y, _ = mamba_ssd_chunk_scan(
                    x.view(batch_size, seq_len, num_heads, head_dim),
                    dt,
                    a_neg,
                    b_t.view(batch_size, seq_len, n_groups, state_size),
                    c_t.view(batch_size, seq_len, n_groups, state_size),
                    chunk_size,
                    d_param,
                    dt_bias,
                    None,
                    True,
                    time_step_limit,
                )
            out = fused_gated_rms_norm(
                y.reshape(batch_size, seq_len, intermediate_size), gate, norm_w, group_size, eps
            )
            return out.to(out_dtype)

        sample_args = tuple(t.detach().clone().requires_grad_(t.requires_grad) for t in args)
        with torch.amp.autocast("cuda", enabled=False):
            graphed = torch.cuda.make_graphed_callables(
                _body, sample_args, num_warmup_iters=2, pool=torch.cuda.graph_pool_handle()
            )
        cg_cache[key] = graphed
    with torch.amp.autocast("cuda", enabled=False):
        return graphed(*args)


def _can_use_mamba_fused_norm_linear(
    mixer: nn.Module,
    hidden_states: torch.Tensor,
    cache,
    kwargs: dict,
) -> bool:
    return (
        mixer.training
        and torch.is_grad_enabled()
        and cache is None
        and kwargs.get("seq_idx") is None
        and hidden_states.is_cuda
        and hidden_states.dtype is torch.bfloat16
        and hidden_states.shape[0] * hidden_states.shape[1] > _MAMBA_CUDAGRAPH_MAX_TOKENS
        and uses_mamba_ssd_kernel()
        and uses_nemotron_fused_gated_norm()
        and nemotron_modeling.causal_conv1d_fn is not None
        and isinstance(mixer.norm, nemotron_modeling.NemotronHRMSNormGated)
        and type(mixer.out_proj) is nn.Linear
        and mixer.out_proj.bias is None
        and not mixer.out_proj._forward_pre_hooks
        and not mixer.out_proj._forward_hooks
        and not isinstance(mixer.out_proj.weight, DTensor)
        and not isinstance(mixer.norm.weight, DTensor)
    )


def _run_mamba_fused_norm_linear(
    mixer: nn.Module, hidden_states: torch.Tensor, attention_mask: torch.Tensor | None
) -> torch.Tensor:
    batch_size, seq_len, _ = hidden_states.shape
    dtype = hidden_states.dtype
    masked = nemotron_modeling.apply_mask_to_padding_states(hidden_states, attention_mask)
    projected_states = mixer.in_proj(masked)
    gate, x_b_c, dt = projected_states.split([mixer.intermediate_size, mixer.conv_dim, mixer.num_heads], dim=-1)
    x_b_c = nemotron_modeling.causal_conv1d_fn(
        x_b_c.transpose(1, 2),
        mixer.conv1d.weight.squeeze(1),
        mixer.conv1d.bias,
        activation=mixer.activation,
    ).transpose(1, 2)
    x_b_c = nemotron_modeling.apply_mask_to_padding_states(x_b_c, attention_mask)
    gn = mixer.n_groups * mixer.ssm_state_size
    x, b_t, c_t = torch.split(x_b_c, [mixer.intermediate_size, gn, gn], dim=-1)
    a_neg = -torch.exp(mixer.A_log.float())
    with torch.amp.autocast("cuda", enabled=False):
        scan_output, _ = mamba_ssd_chunk_scan(
            x.view(batch_size, seq_len, mixer.num_heads, mixer.head_dim),
            dt,
            a_neg,
            b_t.view(batch_size, seq_len, mixer.n_groups, mixer.ssm_state_size),
            c_t.view(batch_size, seq_len, mixer.n_groups, mixer.ssm_state_size),
            mixer.chunk_size,
            mixer.D,
            mixer.dt_bias,
            None,
            True,
            mixer.time_step_limit,
        )
    return fused_gated_rms_norm_linear(
        scan_output.reshape(batch_size, seq_len, -1),
        gate,
        mixer.norm.weight,
        mixer.out_proj.weight,
        mixer.norm.group_size,
        mixer.norm.variance_epsilon,
        dtype,
    )


def _patch_mamba_mixer() -> None:
    mixer_cls = nemotron_modeling.NemotronHMamba2Mixer
    original_init, original_forward = mixer_cls.__init__, mixer_cls.forward

    @functools.wraps(original_init)
    def __init__(self, config, *args, **kwargs):
        original_init(self, config, *args, **kwargs)
        # Upstream clamps at ``time_step_min``; both engines apply (0, inf) whether a release declares it or not.
        self.time_step_limit = tuple(config.time_step_limit)

    @functools.wraps(original_forward)
    def forward(self, hidden_states, cache=None, attention_mask=None, **kwargs):
        if not isinstance(self.conv1d, nn.Conv1d):
            raise TypeError(
                f"Nemotron-H's Mamba mixer reads conv1d.weight directly, so the {type(self.conv1d).__name__} on it "
                f"would be bypassed. Leave conv1d out of lora_target_modules; in_proj and out_proj take adapters."
            )
        if _can_use_mamba_body_cudagraph(self, hidden_states, cache, attention_mask, kwargs):
            masked = nemotron_modeling.apply_mask_to_padding_states(hidden_states, attention_mask)
            projected_states = self.in_proj(masked)
            scan_output = _run_mamba_body_cudagraph(self, projected_states, attention_mask, hidden_states.dtype)
            return self.out_proj(scan_output)
        if _can_use_mamba_fused_norm_linear(self, hidden_states, cache, kwargs):
            return _run_mamba_fused_norm_linear(self, hidden_states, attention_mask)
        return original_forward(self, hidden_states, cache=cache, attention_mask=attention_mask, **kwargs)

    mixer_cls.__init__ = __init__
    patch_layer_forward(mixer_cls, forward)


def _patch_rms_norm() -> None:
    norm_cls = nemotron_modeling.NemotronHRMSNorm
    original_forward = norm_cls.forward

    @functools.wraps(original_forward)
    def forward(self, hidden_states):
        if hidden_states.is_cuda and uses_fused_rms_norm():
            return fused_rms_norm(hidden_states, self.weight, self.variance_epsilon)
        return original_forward(self, hidden_states)

    patch_layer_forward(norm_cls, forward)


def _patch_gated_rms_norm() -> None:
    norm_cls = nemotron_modeling.NemotronHRMSNormGated
    original_forward = norm_cls.forward

    @functools.wraps(original_forward)
    def forward(self, hidden_states, gate=None):
        if hidden_states.is_cuda and uses_nemotron_fused_gated_norm():
            return fused_gated_rms_norm(hidden_states, gate, self.weight, self.group_size, self.variance_epsilon)
        return original_forward(self, hidden_states, gate=gate)

    patch_layer_forward(norm_cls, forward)


def _warm_nemotron_mamba_kernels(model: nn.Module) -> None:
    """Compile opt-in Nemotron-H Mamba SSD, RMSNorm, and grouped gated RMSNorm kernels at load time."""
    warm_ssd = uses_mamba_ssd_kernel()
    warm_norm = uses_nemotron_fused_gated_norm()
    warm_rms = uses_fused_rms_norm()
    if not (warm_ssd or warm_norm or warm_rms):
        return
    seen_ssd: set[tuple] = set()
    seen_norm: set[tuple] = set()
    seen_rms: set[tuple] = set()
    for module in model.modules():
        if warm_ssd and isinstance(module, nemotron_modeling.NemotronHMamba2Mixer):
            param = module.in_proj.weight
            if param.device.type == "cuda":
                key = (
                    param.device,
                    param.dtype,
                    module.num_heads,
                    module.head_dim,
                    module.n_groups,
                    module.ssm_state_size,
                    module.chunk_size,
                )
                if key not in seen_ssd:
                    seen_ssd.add(key)
                    warm_mamba_ssd_kernels(*key)
        if warm_norm and isinstance(module, nemotron_modeling.NemotronHRMSNormGated):
            weight = module.weight
            if weight.device.type == "cuda":
                key = (weight.device, weight.numel(), module.group_size, weight.dtype, module.variance_epsilon)
                if key not in seen_norm:
                    seen_norm.add(key)
                    warm_gated_rms_norm_kernels(*key)
        if warm_rms and isinstance(module, nemotron_modeling.NemotronHRMSNorm):
            weight = module.weight
            if weight.device.type == "cuda":
                key = (weight.device, weight.numel(), weight.dtype, module.variance_epsilon)
                if key not in seen_rms:
                    seen_rms.add(key)
                    warm_fused_rms_norm_kernels(*key)


def _require_peft_mamba_target_check():
    check = getattr(peft_tuners_utils, "_check_lora_target_modules_mamba", None)
    if check is None:
        raise RuntimeError(
            "peft.tuners.tuners_utils defines no _check_lora_target_modules_mamba in this peft release, but the "
            "toolkit's replacement (apply_nemotron_h_patches) wraps it to let LoRA on Nemotron-H's out_proj past "
            "PEFT's Mamba target check: re-derive it on this release's target check."
        )
    return check


def _patch_peft_mamba_target_check(stock_check) -> None:
    """PEFT refuses LoRA on ``out_proj`` of every Mamba model type, as a fused scan reads its weight past the adapter;
    with that scan pinned off (:func:`_no_fused_scan`) the mixer calls it as a module. ``conv1d`` stays refused."""

    @functools.wraps(stock_check)
    def check(peft_config, model, target_name):
        if target_name == "out_proj" and getattr(getattr(model, "config", None), "model_type", None) == "nemotron_h":
            return
        stock_check(peft_config, model, target_name)

    peft_tuners_utils._check_lora_target_modules_mamba = check


def _patch_radio_layer_scale() -> None:
    """The release stores no ``lambda1`` and neither engine reads one, so a trained value would serve as 1.0. A buffer,
    since an eager load of a checkpoint carrying it would turn a frozen parameter trainable again."""
    scale_cls = radio_modeling.RadioLayerScale
    original_init = scale_cls.__init__

    @functools.wraps(original_init)
    def __init__(self, config):
        original_init(self, config)
        self.register_buffer("lambda1", self._parameters.pop("lambda1").data)

    scale_cls.__init__ = __init__


def _composite_output_embeddings(self) -> nn.Module:
    return self.language_model.get_output_embeddings()


def _set_composite_output_embeddings(self, new_embeddings: nn.Module) -> None:
    self.language_model.set_output_embeddings(new_embeddings)


def set_composite_head_accessors(module: ModuleType) -> None:
    """On the composite ``module`` defines, transformers' or the release's own file an export carries. Upstream's
    accessors look for ``lm_head`` on the composite, which holds it under ``language_model``: a reader would find no
    head, and a resize would grow the embedding alone."""
    composite = getattr(module, NEMOTRON_H_COMPOSITE_CLASS, None)
    if isinstance(composite, type):
        composite.get_output_embeddings = _composite_output_embeddings
        composite.set_output_embeddings = _set_composite_output_embeddings


# At import, as a tool resizing a checkpoint takes no family patch.
set_composite_head_accessors(omni_modeling)


def apply_nemotron_h_patches() -> None:
    if nemotron_modeling.mamba2_chunk_scan is _document_chunk_scan:
        return
    patch = "apply_nemotron_h_patches"
    verify_upstream_parameters(
        nemotron_modeling.mamba2_chunk_scan,
        (
            "hidden_states",
            "dt",
            "A",
            "B",
            "C",
            "chunk_size",
            "D",
            "dt_bias",
            "initial_states",
            "dt_softplus",
            "dt_limit",
            "return_final_states",
            "kwargs",
        ),
        patch,
    )
    mixer_cls = nemotron_modeling.NemotronHMamba2Mixer
    verify_upstream_parameters(mixer_cls.__init__, ("self", "config", "layer_idx", "initialize_mixer_weights"), patch)
    verify_upstream_parameters(
        mixer_cls.forward, ("self", "hidden_states", "cache", "attention_mask", "kwargs"), patch
    )
    verify_upstream_parameters(nemotron_modeling.NemotronHRMSNorm.forward, ("self", "hidden_states"), patch)
    verify_upstream_parameters(
        nemotron_modeling.NemotronHRMSNormGated.forward, ("self", "hidden_states", "gate"), patch
    )
    verify_upstream_parameters(radio_modeling.RadioLayerScale.__init__, ("self", "config"), patch)
    peft_mamba_check = _require_peft_mamba_target_check()
    verify_upstream_parameters(peft_mamba_check, ("peft_config", "model", "target_name"), patch)
    nemotron_modeling.mamba2_chunk_scan = _document_chunk_scan
    nemotron_modeling.mamba2_split_conv1d_scan_combined = _no_fused_scan
    _patch_mamba_mixer()
    _patch_rms_norm()
    _patch_gated_rms_norm()
    register_kernel_warmup(_warm_nemotron_mamba_kernels)
    _patch_radio_layer_scale()
    _patch_peft_mamba_target_check(peft_mamba_check)
    if is_global_main_process():
        logger.info(
            "Patched Nemotron-H's Mamba scan per group and document, its time-step limit, Radio's lambda1, and PEFT's "
            "Mamba target check to admit out_proj"
        )
