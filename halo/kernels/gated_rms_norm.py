"""Fused Triton grouped gated RMSNorm matching ``NemotronHRMSNormGated``'s exact dtype and cast contract.

Runs one forward pass and one atomic-free split-reduction backward pass on CUDA, preserving fp32 variance and the
input-dtype cast before weight multiplication. Opt-in via ``HALO_NEMOTRON_FUSED_GATED_NORM``."""

from __future__ import annotations

import torch
import torch.nn.functional as F
import triton
import triton.language as tl

from halo.env import env_flag
from halo.kernels.triton_launch import launch_triton_fast

_SUPPORTED_DTYPES = frozenset({torch.bfloat16, torch.float16, torch.float32})
_MAX_GROUP_SIZE = 4096
# Fixed split count so one backward Triton binary serves every batch size and sequence length without recompiling.
_BWD_NUM_SPLITS = 64
_ROUND_NONE = 0
_ROUND_BF16 = 1
_ROUND_FP16 = 2


def uses_nemotron_fused_gated_norm() -> bool:
    """Whether the fused Triton grouped gated RMSNorm is enabled for Nemotron-H Mamba layers (default on)."""
    return env_flag("HALO_NEMOTRON_FUSED_GATED_NORM", True)


def _resolve_round_mode(dtype: torch.dtype) -> int:
    if dtype is torch.bfloat16:
        return _ROUND_BF16
    if dtype is torch.float16:
        return _ROUND_FP16
    return _ROUND_NONE


def validate_gated_rms_norm_inputs(
    hidden_states: torch.Tensor,
    gate: torch.Tensor | None,
    weight: torch.Tensor,
    group_size: int,
) -> None:
    """Validate CUDA inputs for fused grouped gated RMSNorm; raises loudly on unsupported shapes or dtypes."""
    if not hidden_states.is_cuda:
        raise ValueError("fused_gated_rms_norm requires CUDA tensors; use the eager path on CPU.")
    if hidden_states.ndim < 1:
        raise ValueError(
            f"fused_gated_rms_norm requires at least 1D hidden_states, got shape {tuple(hidden_states.shape)}."
        )
    hidden = hidden_states.shape[-1]
    if group_size < 1 or hidden % group_size != 0:
        raise ValueError(f"fused_gated_rms_norm requires hidden ({hidden}) divisible by group_size ({group_size}).")
    if group_size > _MAX_GROUP_SIZE:
        raise ValueError(f"fused_gated_rms_norm supports group_size <= {_MAX_GROUP_SIZE}, got {group_size}.")
    if weight.shape != (hidden,):
        raise ValueError(f"fused_gated_rms_norm weight shape {tuple(weight.shape)} does not match hidden ({hidden},).")
    if gate is not None and gate.shape != hidden_states.shape:
        raise ValueError(
            f"fused_gated_rms_norm gate shape {tuple(gate.shape)} does not match hidden_states {tuple(hidden_states.shape)}."
        )
    if hidden_states.dtype not in _SUPPORTED_DTYPES or weight.dtype not in _SUPPORTED_DTYPES:
        raise ValueError(
            f"fused_gated_rms_norm unsupported dtypes hidden_states={hidden_states.dtype}, weight={weight.dtype}."
        )
    if gate is not None and gate.dtype not in _SUPPORTED_DTYPES:
        raise ValueError(f"fused_gated_rms_norm unsupported gate.dtype={gate.dtype}.")


@triton.jit(do_not_specialize=["n_rows", "eps"])
def _gated_rms_norm_fwd_kernel(
    x_ptr,
    gate_ptr,
    w_ptr,
    out_ptr,
    rstd_ptr,
    n_rows,
    stride_x,
    stride_g,
    stride_o,
    eps,
    HAS_GATE: tl.constexpr,
    ROUND_MODE: tl.constexpr,
    N_GROUPS: tl.constexpr,
    GROUP_SIZE: tl.constexpr,
    BLOCK_G: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    row = pid // N_GROUPS
    grp = pid % N_GROUPS
    col_off = grp * GROUP_SIZE
    offs = tl.arange(0, BLOCK_G)
    mask = offs < GROUP_SIZE

    x = tl.load((x_ptr + row * stride_x + col_off) + offs, mask=mask, other=0.0).to(tl.float32)
    w = tl.load((w_ptr + col_off) + offs, mask=mask, other=0.0).to(tl.float32)

    if HAS_GATE:
        g = tl.load((gate_ptr + row * stride_g + col_off) + offs, mask=mask, other=0.0).to(tl.float32)
        xg = x * (g * tl.sigmoid(g))
    else:
        xg = x

    var = tl.sum(xg * xg, axis=0) / GROUP_SIZE
    rstd = tl.rsqrt(var + eps)
    tl.store(rstd_ptr + pid, rstd)

    x_norm = xg * rstd
    if ROUND_MODE == 1:
        x_norm = x_norm.to(tl.bfloat16).to(tl.float32)
    elif ROUND_MODE == 2:
        x_norm = x_norm.to(tl.float16).to(tl.float32)

    tl.store((out_ptr + row * stride_o + col_off) + offs, x_norm * w, mask=mask)


@triton.jit(do_not_specialize=["n_rows"])
def _gated_rms_norm_bwd_kernel(
    dy_ptr,
    x_ptr,
    gate_ptr,
    w_ptr,
    rstd_ptr,
    dx_ptr,
    dgate_ptr,
    dw_part_ptr,
    recomputed_out_ptr,
    n_rows,
    stride_dy,
    stride_x,
    stride_g,
    stride_dx,
    stride_dg,
    stride_ro,
    HAS_GATE: tl.constexpr,
    ROUND_MODE: tl.constexpr,
    OUT_ROUND_MODE: tl.constexpr,
    WRITE_OUT: tl.constexpr,
    N_GROUPS: tl.constexpr,
    GROUP_SIZE: tl.constexpr,
    BLOCK_G: tl.constexpr,
    NUM_SPLITS: tl.constexpr,
):
    grp = tl.program_id(0).to(tl.int64)
    split = tl.program_id(1).to(tl.int64)
    col_off = grp * GROUP_SIZE
    offs = tl.arange(0, BLOCK_G)
    mask = offs < GROUP_SIZE

    w = tl.load((w_ptr + col_off) + offs, mask=mask, other=0.0).to(tl.float32)
    dw_acc = tl.zeros((BLOCK_G,), dtype=tl.float32)

    row = split
    while row < n_rows:
        dy = tl.load((dy_ptr + row * stride_dy + col_off) + offs, mask=mask, other=0.0).to(tl.float32)
        x = tl.load((x_ptr + row * stride_x + col_off) + offs, mask=mask, other=0.0).to(tl.float32)
        rstd = tl.load(rstd_ptr + row * N_GROUPS + grp).to(tl.float32)

        if HAS_GATE:
            g = tl.load((gate_ptr + row * stride_g + col_off) + offs, mask=mask, other=0.0).to(tl.float32)
            g_sig = tl.sigmoid(g)
            g_silu = g * g_sig
            xg = x * g_silu
        else:
            g_sig = 0.0
            g_silu = 1.0
            xg = x

        x_norm = xg * rstd
        x_norm_out = x_norm
        if ROUND_MODE == 1:
            x_norm_out = x_norm.to(tl.bfloat16).to(tl.float32)
        elif ROUND_MODE == 2:
            x_norm_out = x_norm.to(tl.float16).to(tl.float32)
        if WRITE_OUT:
            tl.store(
                (recomputed_out_ptr + row * stride_ro + col_off) + offs,
                (x_norm_out * w).to(recomputed_out_ptr.dtype.element_ty),
                mask=mask,
            )
        dw_prod = dy * x_norm_out
        if OUT_ROUND_MODE == 1:
            dw_prod = dw_prod.to(tl.bfloat16).to(tl.float32)
        elif OUT_ROUND_MODE == 2:
            dw_prod = dw_prod.to(tl.float16).to(tl.float32)
        dw_acc += dw_prod

        # Under bf16/fp16 input_dtype, eager casts normalized output to input_dtype before weight multiply,
        # so the gradient entering the cast is (dy * weight).to(input_dtype) before promoting back to fp32.
        dy_w = dy * w
        if ROUND_MODE == 1:
            dy_w = dy_w.to(tl.bfloat16).to(tl.float32)
        elif ROUND_MODE == 2:
            dy_w = dy_w.to(tl.float16).to(tl.float32)

        dot = tl.sum(dy_w * x_norm, axis=0) / GROUP_SIZE
        d_xg = rstd * (dy_w - x_norm * dot)

        if HAS_GATE:
            dx = d_xg * g_silu
            d_silu = g_sig * (1.0 + g * (1.0 - g_sig))
            dg = d_xg * x * d_silu
            tl.store((dgate_ptr + row * stride_dg + col_off) + offs, dg, mask=mask)
        else:
            dx = d_xg

        tl.store((dx_ptr + row * stride_dx + col_off) + offs, dx, mask=mask)
        row += NUM_SPLITS

    tl.store((dw_part_ptr + split * (N_GROUPS * GROUP_SIZE) + col_off) + offs, dw_acc, mask=mask)


class _FusedGroupedGatedRMSNorm(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        hidden_states: torch.Tensor,
        gate: torch.Tensor | None,
        weight: torch.Tensor,
        group_size: int,
        eps: float,
    ) -> torch.Tensor:
        orig_shape = hidden_states.shape
        hidden = orig_shape[-1]
        n_groups = hidden // group_size
        x2 = hidden_states.reshape(-1, hidden)
        if x2.stride(-1) != 1:
            x2 = x2.contiguous()
        n_rows = x2.shape[0]

        has_gate = gate is not None
        if has_gate:
            g2 = gate.reshape(-1, hidden)
            if g2.stride(-1) != 1:
                g2 = g2.contiguous()
        else:
            g2 = x2

        out_dtype = torch.promote_types(hidden_states.dtype, weight.dtype)
        out = torch.empty((n_rows, hidden), device=hidden_states.device, dtype=out_dtype)
        rstd = torch.empty((n_rows * n_groups,), device=hidden_states.device, dtype=torch.float32)
        round_mode = _resolve_round_mode(hidden_states.dtype)
        block_g = triton.next_power_of_2(group_size)

        if n_rows > 0:
            dev_idx = (
                hidden_states.device.index if hidden_states.device.index is not None else torch.cuda.current_device()
            )
            launch_triton_fast(
                _gated_rms_norm_fwd_kernel,
                (n_rows * n_groups,),
                (
                    x2.dtype,
                    g2.dtype,
                    weight.dtype,
                    out.dtype,
                    has_gate,
                    round_mode,
                    n_groups,
                    group_size,
                    block_g,
                    (x2.stride(0) & 15) == 0,
                    (g2.stride(0) & 15) == 0,
                    (out.stride(0) & 15) == 0,
                ),
                (x2, g2, weight, out, rstd, n_rows, x2.stride(0), g2.stride(0), out.stride(0), eps),
                {
                    "HAS_GATE": has_gate,
                    "ROUND_MODE": round_mode,
                    "N_GROUPS": n_groups,
                    "GROUP_SIZE": group_size,
                    "BLOCK_G": block_g,
                    "num_warps": 4,
                },
                device_index=dev_idx,
                tensor_count=5,
            )

        ctx.save_for_backward(x2, g2 if has_gate else None, weight, rstd)
        ctx.orig_shape = orig_shape
        ctx.group_size = group_size
        ctx.n_groups = n_groups
        ctx.has_gate = has_gate
        ctx.round_mode = round_mode
        ctx.out_round_mode = _resolve_round_mode(out_dtype)
        return out.view(orig_shape)

    @staticmethod
    def backward(ctx, dy: torch.Tensor):
        with torch.amp.autocast("cuda", enabled=False):
            return _FusedGroupedGatedRMSNorm._backward_impl(ctx, dy)

    @staticmethod
    def _backward_impl(ctx, dy: torch.Tensor):
        x2, g2, weight, rstd = ctx.saved_tensors
        hidden = x2.shape[-1]
        n_rows = x2.shape[0]
        dy2 = dy.reshape(-1, hidden)
        if dy2.stride(-1) != 1:
            dy2 = dy2.contiguous()

        dx = torch.empty_like(x2)
        dg = torch.empty_like(g2) if ctx.has_gate else dx
        dw_part = torch.zeros((_BWD_NUM_SPLITS, hidden), device=x2.device, dtype=torch.float32)
        block_g = triton.next_power_of_2(ctx.group_size)

        if n_rows > 0:
            g_arg = g2 if ctx.has_gate else x2
            dev_idx = x2.device.index if x2.device.index is not None else torch.cuda.current_device()
            launch_triton_fast(
                _gated_rms_norm_bwd_kernel,
                (ctx.n_groups, _BWD_NUM_SPLITS),
                (
                    dy2.dtype,
                    x2.dtype,
                    g_arg.dtype,
                    weight.dtype,
                    dx.dtype,
                    dg.dtype,
                    dx.dtype,
                    ctx.has_gate,
                    ctx.round_mode,
                    ctx.out_round_mode,
                    False,
                    ctx.n_groups,
                    ctx.group_size,
                    block_g,
                    (dy2.stride(0) & 15) == 0,
                    (x2.stride(0) & 15) == 0,
                    (g_arg.stride(0) & 15) == 0,
                    (dx.stride(0) & 15) == 0,
                    (dg.stride(0) & 15) == 0,
                    (dx.stride(0) & 15) == 0,
                ),
                (
                    dy2,
                    x2,
                    g_arg,
                    weight,
                    rstd,
                    dx,
                    dg,
                    dw_part,
                    dx,
                    n_rows,
                    dy2.stride(0),
                    x2.stride(0),
                    g_arg.stride(0),
                    dx.stride(0),
                    dg.stride(0),
                    dx.stride(0),
                ),
                {
                    "HAS_GATE": ctx.has_gate,
                    "ROUND_MODE": ctx.round_mode,
                    "OUT_ROUND_MODE": ctx.out_round_mode,
                    "WRITE_OUT": False,
                    "N_GROUPS": ctx.n_groups,
                    "GROUP_SIZE": ctx.group_size,
                    "BLOCK_G": block_g,
                    "NUM_SPLITS": _BWD_NUM_SPLITS,
                    "num_warps": 4,
                },
                device_index=dev_idx,
                tensor_count=9,
            )

        dw = dw_part.sum(dim=0).to(weight.dtype)
        return (
            dx.view(ctx.orig_shape),
            dg.view(ctx.orig_shape) if ctx.has_gate else None,
            dw,
            None,
            None,
        )


def _eager_grouped_gated_rms_norm(
    hidden_states: torch.Tensor,
    gate: torch.Tensor | None,
    weight: torch.Tensor,
    group_size: int,
    eps: float,
) -> torch.Tensor:
    input_dtype = hidden_states.dtype
    hidden = hidden_states.to(torch.float32)
    if gate is not None:
        hidden = hidden * F.silu(gate.to(torch.float32))
    *prefix_dims, last_dim = hidden.shape
    group_count = last_dim // group_size
    grouped = hidden.view(*prefix_dims, group_count, group_size)
    variance = grouped.pow(2).mean(-1, keepdim=True)
    grouped = grouped * torch.rsqrt(variance + eps)
    return weight * grouped.view(*prefix_dims, last_dim).to(input_dtype)


class _FusedGroupedGatedRMSNormLinear(torch.autograd.Function):
    """Fuses ``out_proj(gated_rms_norm(x, gate).to(out_dtype))``: emits ``norm_out`` directly in ``out_dtype``
    (skipping the FP32 intermediate buffer and cast), drops ``norm_out`` from saved tensors (-352 MiB/Mamba layer
    at 4096x11), and recomputes it inside the backward norm pass with zero extra reads of ``x`` or ``gate``."""

    @staticmethod
    def forward(
        ctx,
        hidden_states: torch.Tensor,
        gate: torch.Tensor,
        norm_weight: torch.Tensor,
        linear_weight: torch.Tensor,
        group_size: int,
        eps: float,
        out_dtype: torch.dtype,
    ) -> torch.Tensor:
        orig_shape = hidden_states.shape
        hidden = orig_shape[-1]
        n_groups = hidden // group_size
        x2 = hidden_states.reshape(-1, hidden)
        if x2.stride(-1) != 1:
            x2 = x2.contiguous()
        g2 = gate.reshape(-1, hidden)
        if g2.stride(-1) != 1:
            g2 = g2.contiguous()
        n_rows = x2.shape[0]

        norm_out = torch.empty((n_rows, hidden), device=x2.device, dtype=out_dtype)
        rstd = torch.empty((n_rows * n_groups,), device=x2.device, dtype=torch.float32)
        round_mode = _resolve_round_mode(hidden_states.dtype)
        block_g = triton.next_power_of_2(group_size)
        if n_rows > 0:
            dev_idx = x2.device.index if x2.device.index is not None else torch.cuda.current_device()
            launch_triton_fast(
                _gated_rms_norm_fwd_kernel,
                (n_rows * n_groups,),
                (
                    x2.dtype,
                    g2.dtype,
                    norm_weight.dtype,
                    norm_out.dtype,
                    True,
                    round_mode,
                    n_groups,
                    group_size,
                    block_g,
                    (x2.stride(0) & 15) == 0,
                    (g2.stride(0) & 15) == 0,
                    (norm_out.stride(0) & 15) == 0,
                ),
                (x2, g2, norm_weight, norm_out, rstd, n_rows, x2.stride(0), g2.stride(0), norm_out.stride(0), eps),
                {
                    "HAS_GATE": True,
                    "ROUND_MODE": round_mode,
                    "N_GROUPS": n_groups,
                    "GROUP_SIZE": group_size,
                    "BLOCK_G": block_g,
                    "num_warps": 4,
                },
                device_index=dev_idx,
                tensor_count=5,
            )

        lin_w = linear_weight.to(out_dtype)
        y2 = F.linear(norm_out, lin_w)
        del norm_out

        ctx.save_for_backward(x2, g2, norm_weight, linear_weight, rstd)
        ctx.orig_shape = orig_shape
        ctx.out_shape = (*orig_shape[:-1], linear_weight.shape[0])
        ctx.group_size = group_size
        ctx.n_groups = n_groups
        ctx.round_mode = round_mode
        ctx.out_round_mode = _resolve_round_mode(torch.promote_types(hidden_states.dtype, norm_weight.dtype))
        ctx.out_dtype = out_dtype
        ctx.lin_dtype = linear_weight.dtype
        return y2.view(ctx.out_shape)

    @staticmethod
    def backward(ctx, grad_y: torch.Tensor):
        with torch.amp.autocast("cuda", enabled=False):
            return _FusedGroupedGatedRMSNormLinear._backward_impl(ctx, grad_y)

    @staticmethod
    def _backward_impl(ctx, grad_y: torch.Tensor):
        x2, g2, norm_weight, linear_weight, rstd = ctx.saved_tensors
        hidden = x2.shape[-1]
        n_rows = x2.shape[0]
        out_dtype = ctx.out_dtype
        dy_lin = grad_y.reshape(-1, grad_y.shape[-1])
        if dy_lin.dtype != out_dtype:
            dy_lin = dy_lin.to(out_dtype)
        lin_w = linear_weight.to(out_dtype)

        dy_norm = dy_lin @ lin_w
        if dy_norm.stride(-1) != 1:
            dy_norm = dy_norm.contiguous()

        needs_lin_w = ctx.needs_input_grad[3]
        dx = torch.empty_like(x2)
        dg = torch.empty_like(g2)
        dw_part = torch.zeros((_BWD_NUM_SPLITS, hidden), device=x2.device, dtype=torch.float32)
        recomputed_out = torch.empty((n_rows, hidden), device=x2.device, dtype=out_dtype) if needs_lin_w else dx
        block_g = triton.next_power_of_2(ctx.group_size)

        if n_rows > 0:
            dev_idx = x2.device.index if x2.device.index is not None else torch.cuda.current_device()
            launch_triton_fast(
                _gated_rms_norm_bwd_kernel,
                (ctx.n_groups, _BWD_NUM_SPLITS),
                (
                    dy_norm.dtype,
                    x2.dtype,
                    g2.dtype,
                    norm_weight.dtype,
                    dx.dtype,
                    dg.dtype,
                    recomputed_out.dtype,
                    True,
                    ctx.round_mode,
                    ctx.out_round_mode,
                    needs_lin_w,
                    ctx.n_groups,
                    ctx.group_size,
                    block_g,
                    (dy_norm.stride(0) & 15) == 0,
                    (x2.stride(0) & 15) == 0,
                    (g2.stride(0) & 15) == 0,
                    (dx.stride(0) & 15) == 0,
                    (dg.stride(0) & 15) == 0,
                    (recomputed_out.stride(0) & 15) == 0,
                ),
                (
                    dy_norm,
                    x2,
                    g2,
                    norm_weight,
                    rstd,
                    dx,
                    dg,
                    dw_part,
                    recomputed_out,
                    n_rows,
                    dy_norm.stride(0),
                    x2.stride(0),
                    g2.stride(0),
                    dx.stride(0),
                    dg.stride(0),
                    recomputed_out.stride(0),
                ),
                {
                    "HAS_GATE": True,
                    "ROUND_MODE": ctx.round_mode,
                    "OUT_ROUND_MODE": ctx.out_round_mode,
                    "WRITE_OUT": needs_lin_w,
                    "N_GROUPS": ctx.n_groups,
                    "GROUP_SIZE": ctx.group_size,
                    "BLOCK_G": block_g,
                    "NUM_SPLITS": _BWD_NUM_SPLITS,
                    "num_warps": 4,
                },
                device_index=dev_idx,
                tensor_count=9,
            )
        del dy_norm

        if needs_lin_w:
            grad_lin_w = dy_lin.transpose(0, 1) @ recomputed_out
            if grad_lin_w.dtype != ctx.lin_dtype:
                grad_lin_w = grad_lin_w.to(ctx.lin_dtype)
            del recomputed_out
        else:
            grad_lin_w = None

        dw = dw_part.sum(dim=0).to(norm_weight.dtype)
        return (
            dx.view(ctx.orig_shape),
            dg.view(ctx.orig_shape),
            dw,
            grad_lin_w,
            None,
            None,
            None,
        )


def fused_gated_rms_norm_linear(
    hidden_states: torch.Tensor,
    gate: torch.Tensor,
    norm_weight: torch.Tensor,
    linear_weight: torch.Tensor,
    group_size: int,
    eps: float,
    out_dtype: torch.dtype,
) -> torch.Tensor:
    """Fused grouped gated RMSNorm + linear projection dropping ``norm_out`` and FP32 intermediate buffers."""
    validate_gated_rms_norm_inputs(hidden_states, gate, norm_weight, group_size)
    return _FusedGroupedGatedRMSNormLinear.apply(
        hidden_states, gate, norm_weight, linear_weight, group_size, eps, out_dtype
    )


def fused_gated_rms_norm(
    hidden_states: torch.Tensor,
    gate: torch.Tensor | None,
    weight: torch.Tensor,
    group_size: int,
    eps: float,
) -> torch.Tensor:
    """Grouped gated RMSNorm matching ``NemotronHRMSNormGated``: fused Triton on CUDA, eager on CPU."""
    if not hidden_states.is_cuda:
        return _eager_grouped_gated_rms_norm(hidden_states, gate, weight, group_size, eps)
    validate_gated_rms_norm_inputs(hidden_states, gate, weight, group_size)
    return _FusedGroupedGatedRMSNorm.apply(hidden_states, gate, weight, group_size, eps)


def gated_rms_norm_compiled_kernel_counts() -> dict[str, int]:
    """Number of compiled Triton binaries per gated RMSNorm kernel across devices."""
    return {
        kernel.__name__: sum(len(entry[0]) for entry in kernel.device_caches.values())
        for kernel in (_gated_rms_norm_fwd_kernel, _gated_rms_norm_bwd_kernel)
    }


def warm_gated_rms_norm_kernels(
    device: torch.device,
    hidden_size: int,
    group_size: int,
    weight_dtype: torch.dtype,
    eps: float = 1e-5,
) -> None:
    """Compile forward and backward Triton kernels for the production fp32-scan and bf16 input variants."""
    if device.type != "cuda" or weight_dtype not in _SUPPORTED_DTYPES:
        return
    with torch.inference_mode(False), torch.enable_grad():
        weight = torch.ones((hidden_size,), device=device, dtype=weight_dtype, requires_grad=True)
        for input_dtype in dict.fromkeys((torch.float32, weight_dtype)):
            x = torch.zeros((2, hidden_size), device=device, dtype=input_dtype, requires_grad=True)
            gate = torch.zeros((2, hidden_size), device=device, dtype=weight_dtype, requires_grad=True)
            out = fused_gated_rms_norm(x, gate, weight, group_size, eps)
            torch.autograd.grad(out.sum(), (x, gate, weight))
        # Also warm the fused norm+linear (bf16 direct out + WRITE_OUT=True/False) binaries.
        if weight_dtype is torch.bfloat16:
            x32 = torch.zeros((2, hidden_size), device=device, dtype=torch.float32, requires_grad=True)
            gate16 = torch.zeros((2, hidden_size), device=device, dtype=torch.bfloat16, requires_grad=True)
            for req_lin in (True, False):
                lin_w = torch.zeros((16, hidden_size), device=device, dtype=torch.bfloat16, requires_grad=req_lin)
                y = fused_gated_rms_norm_linear(x32, gate16, weight, lin_w, group_size, eps, torch.bfloat16)
                targets = (x32, gate16, weight, lin_w) if req_lin else (x32, gate16, weight)
                torch.autograd.grad(y.sum(), targets)
