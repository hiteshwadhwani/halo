"""Fused ReLU² for expert MLPs.

The routed Nemotron-H path runs bf16 with autocast off and uses Liger's kernel. The shared expert runs with autocast
on, so a matching Triton pair preserves its fp32 square. CPU and other dtypes use eager.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
import triton
import triton.language as tl
from torch import nn

from halo.kernels.moe_ffn import _relu2_bwd_recompute, _relu2_fwd
from halo.kernels.triton_launch import launch_triton_fast


class _FastReLUSquared(torch.autograd.Function):
    """Bit-exact native-dtype ``relu(x) ** 2`` via Halo's fast-launch vectorized row-based Triton kernel."""

    @staticmethod
    def forward(ctx, x: torch.Tensor) -> torch.Tensor:
        x_c = x.contiguous()
        ctx.save_for_backward(x_c)
        return _relu2_fwd(x_c)

    @staticmethod
    def backward(ctx, dy: torch.Tensor) -> torch.Tensor:
        (x_c,) = ctx.saved_tensors
        _, dx = _relu2_bwd_recompute(x_c, dy.contiguous(), write_act=False)
        return dx


class FusedReLUSquared(nn.Module):
    """``relu(x) ** 2`` as one Triton kernel on CUDA, eager elsewhere; refuses an autocast-enabled call."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.is_cuda:
            if torch.is_autocast_enabled("cuda"):
                raise RuntimeError(
                    "FusedReLUSquared would change autocast's fp32 square; call it with autocast disabled, "
                    "as the routed EP expert path does."
                )
            return _FastReLUSquared.apply(x)
        return F.relu(x).square()


@triton.jit(do_not_specialize=["n_rows"])
def _autocast_relu2_fwd_kernel(x_ptr, out_ptr, n_rows, stride, N_COLS: tl.constexpr, BLOCK_M: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK_M)
    mask = cols < N_COLS
    x = tl.load(x_ptr + row * stride + cols, mask=mask).to(tl.float32)
    relu = tl.maximum(x, 0.0)
    tl.store(out_ptr + row * stride + cols, relu * relu, mask=mask)


@triton.jit(do_not_specialize=["n_rows"])
def _autocast_relu2_bwd_kernel(x_ptr, dy_ptr, dx_ptr, n_rows, stride, N_COLS: tl.constexpr, BLOCK_M: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK_M)
    mask = cols < N_COLS
    x = tl.load(x_ptr + row * stride + cols, mask=mask).to(tl.float32)
    dy = tl.load(dy_ptr + row * stride + cols, mask=mask).to(tl.float32)
    tl.store(dx_ptr + row * stride + cols, dy * 2.0 * tl.maximum(x, 0.0), mask=mask)


class _AutocastReLUSquared(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor) -> torch.Tensor:
        shape = x.shape
        x2 = x.reshape(-1, shape[-1])
        if x2.stride(-1) != 1:
            x2 = x2.contiguous()
        rows, width = x2.shape
        out = torch.empty(x2.shape, device=x.device, dtype=torch.float32)
        block = triton.next_power_of_2(width)
        dev_idx = x.device.index if x.device.index is not None else torch.cuda.current_device()
        launch_triton_fast(
            _autocast_relu2_fwd_kernel,
            (rows,),
            (x2.dtype, width, x2.stride(0), block),
            (x2, out, rows, x2.stride(0)),
            {"N_COLS": width, "BLOCK_M": block, "num_warps": 4},
            device_index=dev_idx,
            tensor_count=2,
        )
        ctx.save_for_backward(x2)
        ctx.shape = shape
        return out.view(shape)

    @staticmethod
    def backward(ctx, dy: torch.Tensor) -> torch.Tensor:
        (x2,) = ctx.saved_tensors
        shape = ctx.shape
        dy2 = dy.reshape(-1, shape[-1])
        if dy2.stride(-1) != 1:
            dy2 = dy2.contiguous()
        rows, width = dy2.shape
        dx = torch.empty(dy2.shape, device=dy.device, dtype=torch.float32)
        block = triton.next_power_of_2(width)
        dev_idx = dy.device.index if dy.device.index is not None else torch.cuda.current_device()
        launch_triton_fast(
            _autocast_relu2_bwd_kernel,
            (rows,),
            (x2.dtype, dy2.dtype, width, x2.stride(0), block),
            (x2, dy2, dx, rows, x2.stride(0)),
            {"N_COLS": width, "BLOCK_M": block, "num_warps": 4},
            device_index=dev_idx,
            tensor_count=3,
        )
        return dx.view(shape)


class AutocastReLUSquared(nn.Module):
    """The shared expert's ReLU²: fp32 output under autocast, bf16 with autocast off, eager on CPU/other dtypes."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not x.is_cuda:
            return F.relu(x).square()
        if torch.is_autocast_enabled("cuda"):
            if x.dtype is not torch.bfloat16:
                return F.relu(x).square()
            return _AutocastReLUSquared.apply(x)
        return _FastReLUSquared.apply(x)


def warm_autocast_relu2(device: torch.device, dtype: torch.dtype, width: int) -> None:
    """Compile the shared activation's forward and backward before the run's first dispatch."""
    if dtype is not torch.bfloat16 or width < 1:
        return
    with torch.inference_mode(False), torch.enable_grad():
        for autocast in (True, False):
            x = torch.zeros(2, width, device=device, dtype=dtype, requires_grad=True)
            with torch.amp.autocast("cuda", dtype=dtype, enabled=autocast):
                out = AutocastReLUSquared()(x)
            out.sum().backward()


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
