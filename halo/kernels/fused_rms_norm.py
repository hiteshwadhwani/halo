"""Fused Triton RMSNorm matching ``NemotronHRMSNorm``'s exact FP32 variance and weight-multiply contract.

Runs one forward pass and one atomic-free 128-split backward pass on CUDA, saving only the input tensor and FP32
``rstd`` (eliminating upstream eager's 3× FP32 activation copies = -693 MiB/layer at 4096×11). Controlled by
``HALO_FUSED_RMS_NORM``."""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from halo.env import env_flag
from halo.kernels.triton_launch import launch_triton_fast

_SUPPORTED_DTYPES = frozenset({torch.bfloat16, torch.float16, torch.float32})
_MAX_HIDDEN = 16384
# Fixed split count covering H200's 132 SMs with one backward binary across all batch/sequence shapes.
_BWD_NUM_SPLITS = 128


def uses_fused_rms_norm() -> bool:
    """Whether the fused Triton RMSNorm kernel is enabled (default on)."""
    return env_flag("HALO_FUSED_RMS_NORM", True)


def validate_fused_rms_norm_inputs(hidden_states: torch.Tensor, weight: torch.Tensor) -> None:
    """Validate CUDA inputs for fused RMSNorm; raises loudly on unsupported shapes or dtypes."""
    if not hidden_states.is_cuda:
        raise ValueError("fused_rms_norm requires CUDA tensors; use the eager path on CPU.")
    if hidden_states.ndim < 1:
        raise ValueError(f"fused_rms_norm requires at least 1D hidden_states, got shape {tuple(hidden_states.shape)}.")
    hidden = hidden_states.shape[-1]
    if hidden < 1 or hidden > _MAX_HIDDEN:
        raise ValueError(f"fused_rms_norm supports 1 <= hidden <= {_MAX_HIDDEN}, got {hidden}.")
    if weight.shape != (hidden,):
        raise ValueError(f"fused_rms_norm weight shape {tuple(weight.shape)} does not match hidden ({hidden},).")
    if hidden_states.dtype not in _SUPPORTED_DTYPES or weight.dtype not in _SUPPORTED_DTYPES:
        raise ValueError(
            f"fused_rms_norm unsupported dtypes hidden_states={hidden_states.dtype}, weight={weight.dtype}."
        )


@triton.jit(do_not_specialize=["n_rows", "eps"])
def _rms_norm_fwd_kernel(
    x_ptr,
    w_ptr,
    out_ptr,
    rstd_ptr,
    n_rows,
    stride_x,
    stride_o,
    eps,
    HIDDEN: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    offs = tl.arange(0, BLOCK_H)
    mask = offs < HIDDEN
    x_row = x_ptr + row * stride_x
    o_row = out_ptr + row * stride_o
    x = tl.load(x_row + offs, mask=mask, other=0.0).to(tl.float32)
    w = tl.load(w_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    var = tl.sum(x * x, axis=0) / HIDDEN
    rstd = tl.rsqrt(var + eps)
    tl.store(rstd_ptr + row, rstd)
    tl.store(o_row + offs, (x * rstd) * w, mask=mask)


@triton.jit(do_not_specialize=["n_rows"])
def _rms_norm_bwd_kernel(
    dy_ptr,
    x_ptr,
    w_ptr,
    rstd_ptr,
    dx_ptr,
    dw_part_ptr,
    n_rows,
    stride_dy,
    stride_x,
    stride_dx,
    HIDDEN: tl.constexpr,
    BLOCK_H: tl.constexpr,
    NUM_SPLITS: tl.constexpr,
):
    split = tl.program_id(0).to(tl.int64)
    offs = tl.arange(0, BLOCK_H)
    mask = offs < HIDDEN
    w = tl.load(w_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    dw_acc = tl.zeros((BLOCK_H,), dtype=tl.float32)

    row = split
    while row < n_rows:
        dy = tl.load((dy_ptr + row * stride_dy) + offs, mask=mask, other=0.0).to(tl.float32)
        x = tl.load((x_ptr + row * stride_x) + offs, mask=mask, other=0.0).to(tl.float32)
        rstd = tl.load(rstd_ptr + row).to(tl.float32)
        x_norm = x * rstd
        dw_acc += dy * x_norm
        dy_w = dy * w
        dot = tl.sum(dy_w * x_norm, axis=0) / HIDDEN
        dx = rstd * (dy_w - x_norm * dot)
        tl.store((dx_ptr + row * stride_dx) + offs, dx, mask=mask)
        row += NUM_SPLITS

    tl.store((dw_part_ptr + split * HIDDEN) + offs, dw_acc, mask=mask)


class _FusedRMSNorm(torch.autograd.Function):
    @staticmethod
    def forward(ctx, hidden_states: torch.Tensor, weight: torch.Tensor, eps: float):
        validate_fused_rms_norm_inputs(hidden_states, weight)
        orig_shape = hidden_states.shape
        hidden = orig_shape[-1]
        x_2d = hidden_states.reshape(-1, hidden).contiguous()
        w_c = weight.contiguous()
        n_rows = x_2d.shape[0]

        out = torch.empty_like(x_2d)
        rstd = torch.empty((n_rows,), device=x_2d.device, dtype=torch.float32)
        block_h = triton.next_power_of_2(hidden)
        num_warps = 8 if block_h >= 2048 else 4
        if n_rows > 0:
            dev_idx = x_2d.device.index if x_2d.device.index is not None else torch.cuda.current_device()
            launch_triton_fast(
                _rms_norm_fwd_kernel,
                (n_rows,),
                (x_2d.dtype, w_c.dtype, hidden, block_h, num_warps),
                (x_2d, w_c, out, rstd, n_rows, x_2d.stride(0), out.stride(0), float(eps)),
                {"HIDDEN": hidden, "BLOCK_H": block_h, "num_warps": num_warps},
                device_index=dev_idx,
                tensor_count=4,
            )

        ctx.save_for_backward(x_2d, w_c, rstd)
        ctx.orig_shape = orig_shape
        ctx.block_h = block_h
        ctx.num_warps = num_warps
        return out.view(orig_shape)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        x_2d, w_c, rstd = ctx.saved_tensors
        hidden = x_2d.shape[-1]
        n_rows = x_2d.shape[0]
        dy_2d = grad_out.reshape(-1, hidden).contiguous()

        dx = torch.empty_like(x_2d)
        if n_rows == 0:
            return dx.view(ctx.orig_shape), torch.zeros_like(w_c), None

        num_splits = _BWD_NUM_SPLITS
        dw_part = torch.empty((num_splits, hidden), device=x_2d.device, dtype=torch.float32)
        dev_idx = x_2d.device.index if x_2d.device.index is not None else torch.cuda.current_device()
        launch_triton_fast(
            _rms_norm_bwd_kernel,
            (num_splits,),
            (dy_2d.dtype, x_2d.dtype, w_c.dtype, hidden, ctx.block_h, num_splits, ctx.num_warps),
            (
                dy_2d,
                x_2d,
                w_c,
                rstd,
                dx,
                dw_part,
                n_rows,
                dy_2d.stride(0),
                x_2d.stride(0),
                dx.stride(0),
            ),
            {"HIDDEN": hidden, "BLOCK_H": ctx.block_h, "NUM_SPLITS": num_splits, "num_warps": ctx.num_warps},
            device_index=dev_idx,
            tensor_count=6,
        )
        dw = dw_part.sum(dim=0).to(w_c.dtype)
        return dx.view(ctx.orig_shape), dw, None


def _eager_rms_norm(hidden_states: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    input_dtype = hidden_states.dtype
    x_fp32 = hidden_states.to(torch.float32)
    variance = x_fp32.pow(2).mean(-1, keepdim=True)
    x_norm = x_fp32 * torch.rsqrt(variance + eps)
    return (weight.to(torch.float32) * x_norm).to(input_dtype)


def fused_rms_norm(hidden_states: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    """Compute Nemotron-H / T5-style RMSNorm with FP32 variance & weight multiply; falls back to eager on CPU."""
    if not hidden_states.is_cuda:
        return _eager_rms_norm(hidden_states, weight, eps)
    return _FusedRMSNorm.apply(hidden_states, weight, eps)


def warm_fused_rms_norm_kernels(
    device: torch.device, hidden: int, weight_dtype: torch.dtype, eps: float = 1e-5
) -> None:
    """Compile forward and backward Triton RMSNorm binaries at load time outside timed steps."""
    if device.type != "cuda":
        return
    w = torch.ones((hidden,), device=device, dtype=weight_dtype, requires_grad=True)
    for x_dtype in dict.fromkeys((weight_dtype, torch.bfloat16, torch.float32)):
        if x_dtype not in _SUPPORTED_DTYPES:
            continue
        x = torch.zeros((4, hidden), device=device, dtype=x_dtype, requires_grad=True)
        out = fused_rms_norm(x, w, eps)
        torch.autograd.grad(out.sum(), (x, w))
