"""Memory-efficient MoE FFN kernels for gateless ReLU² experts and shared MLPs.

Dropping the cheap recomputable intermediates (``sorted_tokens`` and ``act_out``) cuts uncheckpointed
Nemotron-H MoE activation memory by ~2.7 GiB per layer at large token counts while recomputing ``act_out``
in the same vectorized row-based Triton pass as ``relu2`` backward (zero extra reads of ``up_out``) and
``sorted_tokens`` via the vectorized gather kernel.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
import triton
import triton.language as tl

from halo.env import env_flag
from halo.kernels.grouped_mm import _materialize_grad_output
from halo.kernels.moe_permute import _gather_rows, gather_reduce_rows
from halo.kernels.triton_launch import launch_triton_fast

# Only drop cheap intermediates above small-batch token counts where every layer already fits uncheckpointed.
MOE_FFN_RECOMPUTE_MIN_SORTED_ROWS = 98_304
SHARED_MLP_RECOMPUTE_MIN_TOKENS = 12_288
_MAX_ROW_BLOCK = 4096


def uses_moe_drop_cheap_intermediates() -> bool:
    """Whether large-batch MoE FFNs drop cheap recomputable intermediates to cut activation VRAM."""
    return env_flag("HALO_MOE_DROP_CHEAP_INTERMEDIATES", True)


def _row_launch_config(n_cols: int) -> tuple[int, int]:
    block = min(max(triton.next_power_of_2(n_cols), 128), _MAX_ROW_BLOCK)
    num_warps = 8 if block >= 1024 else 4
    return block, num_warps


@triton.jit
def _relu2_fwd_row_kernel(x_ptr, y_ptr, N_COLS: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    base = row * N_COLS
    for c0 in range(0, N_COLS, BLOCK):
        cols = c0 + tl.arange(0, BLOCK)
        mask = cols < N_COLS
        x = tl.load(x_ptr + base + cols, mask=mask, other=0)
        r = tl.maximum(x, 0)
        tl.store(y_ptr + base + cols, r * r, mask=mask)


@triton.jit
def _relu2_bwd_recompute_row_kernel(
    x_ptr, dy_ptr, act_ptr, dx_ptr, N_COLS: tl.constexpr, WRITE_ACT: tl.constexpr, BLOCK: tl.constexpr
):
    row = tl.program_id(0).to(tl.int64)
    base = row * N_COLS
    for c0 in range(0, N_COLS, BLOCK):
        cols = c0 + tl.arange(0, BLOCK)
        mask = cols < N_COLS
        x = tl.load(x_ptr + base + cols, mask=mask, other=0)
        dy = tl.load(dy_ptr + base + cols, mask=mask, other=0)
        r = tl.maximum(x, 0)
        if WRITE_ACT:
            tl.store(act_ptr + base + cols, r * r, mask=mask)
        tl.store(dx_ptr + base + cols, dy * 2 * r, mask=mask)


@triton.jit
def _autocast_relu2_fwd_bf16_row_kernel(x_ptr, y_ptr, N_COLS: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    base = row * N_COLS
    for c0 in range(0, N_COLS, BLOCK):
        cols = c0 + tl.arange(0, BLOCK)
        mask = cols < N_COLS
        x = tl.load(x_ptr + base + cols, mask=mask, other=0.0).to(tl.float32)
        r = tl.maximum(x, 0.0)
        tl.store(y_ptr + base + cols, (r * r).to(y_ptr.dtype.element_ty), mask=mask)


@triton.jit
def _autocast_relu2_bwd_recompute_bf16_row_kernel(
    x_ptr, dy_ptr, act_ptr, dx_ptr, N_COLS: tl.constexpr, WRITE_ACT: tl.constexpr, BLOCK: tl.constexpr
):
    row = tl.program_id(0).to(tl.int64)
    base = row * N_COLS
    for c0 in range(0, N_COLS, BLOCK):
        cols = c0 + tl.arange(0, BLOCK)
        mask = cols < N_COLS
        x = tl.load(x_ptr + base + cols, mask=mask, other=0.0).to(tl.float32)
        dy = tl.load(dy_ptr + base + cols, mask=mask, other=0.0).to(tl.float32)
        r = tl.maximum(x, 0.0)
        if WRITE_ACT:
            tl.store(act_ptr + base + cols, (r * r).to(act_ptr.dtype.element_ty), mask=mask)
        tl.store(dx_ptr + base + cols, (dy * 2.0 * r).to(dx_ptr.dtype.element_ty), mask=mask)


def _relu2_fwd(x: torch.Tensor) -> torch.Tensor:
    shape = x.shape
    n_cols = shape[-1]
    x2 = x.reshape(-1, n_cols).contiguous()
    y = torch.empty_like(x2)
    n_rows = x2.shape[0]
    if n_rows == 0 or n_cols == 0:
        return y.view(shape)
    block, num_warps = _row_launch_config(n_cols)
    dev_idx = x2.device.index if x2.device.index is not None else torch.cuda.current_device()
    launch_triton_fast(
        _relu2_fwd_row_kernel,
        (n_rows,),
        (x2.dtype, n_cols, block, num_warps),
        (x2, y),
        {"N_COLS": n_cols, "BLOCK": block, "num_warps": num_warps},
        device_index=dev_idx,
        tensor_count=2,
    )
    return y.view(shape)


def _relu2_bwd_recompute(
    x: torch.Tensor, dy: torch.Tensor, *, write_act: bool
) -> tuple[torch.Tensor | None, torch.Tensor]:
    shape = x.shape
    n_cols = shape[-1]
    x2 = x.reshape(-1, n_cols).contiguous()
    dy2 = dy.reshape(-1, n_cols).contiguous()
    dx = torch.empty_like(dy2)
    act = torch.empty_like(x2) if write_act else None
    n_rows = x2.shape[0]
    if n_rows == 0 or n_cols == 0:
        return (act.view(shape) if act is not None else None), dx.view(shape)
    block, num_warps = _row_launch_config(n_cols)
    dev_idx = x2.device.index if x2.device.index is not None else torch.cuda.current_device()
    act_arg = act if act is not None else dx
    launch_triton_fast(
        _relu2_bwd_recompute_row_kernel,
        (n_rows,),
        (x2.dtype, dy2.dtype, n_cols, write_act, block, num_warps),
        (x2, dy2, act_arg, dx),
        {"N_COLS": n_cols, "WRITE_ACT": write_act, "BLOCK": block, "num_warps": num_warps},
        device_index=dev_idx,
        tensor_count=4,
    )
    return (act.view(shape) if act is not None else None), dx.view(shape)


def _autocast_relu2_fwd_bf16(x: torch.Tensor) -> torch.Tensor:
    shape = x.shape
    n_cols = shape[-1]
    x2 = x.reshape(-1, n_cols).contiguous()
    y = torch.empty_like(x2)
    n_rows = x2.shape[0]
    if n_rows == 0 or n_cols == 0:
        return y.view(shape)
    block, num_warps = _row_launch_config(n_cols)
    dev_idx = x2.device.index if x2.device.index is not None else torch.cuda.current_device()
    launch_triton_fast(
        _autocast_relu2_fwd_bf16_row_kernel,
        (n_rows,),
        (x2.dtype, n_cols, block, num_warps),
        (x2, y),
        {"N_COLS": n_cols, "BLOCK": block, "num_warps": num_warps},
        device_index=dev_idx,
        tensor_count=2,
    )
    return y.view(shape)


def _autocast_relu2_bwd_recompute_bf16(
    x: torch.Tensor, dy: torch.Tensor, *, write_act: bool
) -> tuple[torch.Tensor | None, torch.Tensor]:
    shape = x.shape
    n_cols = shape[-1]
    x2 = x.reshape(-1, n_cols).contiguous()
    dy2 = dy.reshape(-1, n_cols).contiguous()
    dx = torch.empty_like(dy2)
    act = torch.empty_like(x2) if write_act else None
    n_rows = x2.shape[0]
    if n_rows == 0 or n_cols == 0:
        return (act.view(shape) if act is not None else None), dx.view(shape)
    block, num_warps = _row_launch_config(n_cols)
    dev_idx = x2.device.index if x2.device.index is not None else torch.cuda.current_device()
    act_arg = act if act is not None else dx
    launch_triton_fast(
        _autocast_relu2_bwd_recompute_bf16_row_kernel,
        (n_rows,),
        (x2.dtype, dy2.dtype, n_cols, write_act, block, num_warps),
        (x2, dy2, act_arg, dx),
        {"N_COLS": n_cols, "WRITE_ACT": write_act, "BLOCK": block, "num_warps": num_warps},
        device_index=dev_idx,
        tensor_count=4,
    )
    return (act.view(shape) if act is not None else None), dx.view(shape)


class _FusedGatelessReLU2MoEFFN(torch.autograd.Function):
    """Gather-permute -> ``grouped_mm(up_proj)`` -> ``relu2`` -> ``grouped_mm(down_proj)`` saving only
    ``(tokens, up_out)`` instead of ``(tokens, sorted_tokens, up_out, act_out)``."""

    @staticmethod
    def forward(
        ctx,
        tokens: torch.Tensor,
        up_proj: torch.Tensor,
        down_proj: torch.Tensor,
        offs: torch.Tensor,
        sorted_token_idx: torch.Tensor,
        inv_map: torch.Tensor,
        out_dtype: torch.dtype,
    ) -> torch.Tensor:
        offs_i32 = offs.to(torch.int32)
        up_w = up_proj.to(out_dtype)
        down_w = down_proj.to(out_dtype)
        sorted_tokens = _gather_rows(tokens, sorted_token_idx)
        up_out = F.grouped_mm(sorted_tokens, up_w, offs=offs_i32)
        del sorted_tokens
        act_out = _relu2_fwd(up_out)
        expert_out = F.grouped_mm(act_out, down_w, offs=offs_i32)
        del act_out
        ctx.out_dtype = out_dtype
        ctx.up_dtype = up_proj.dtype
        ctx.down_dtype = down_proj.dtype
        ctx.save_for_backward(tokens, up_out, up_proj, down_proj, offs_i32, sorted_token_idx, inv_map)
        return expert_out

    @staticmethod
    def backward(ctx, grad_expert_out: torch.Tensor):
        tokens, up_out, up_proj, down_proj, offs_i32, sorted_token_idx, inv_map = ctx.saved_tensors
        out_dtype = ctx.out_dtype
        needs_tokens, needs_up, needs_down = (
            ctx.needs_input_grad[0],
            ctx.needs_input_grad[1],
            ctx.needs_input_grad[2],
        )
        grad_expert_out = _materialize_grad_output(grad_expert_out)
        if grad_expert_out.dtype != out_dtype:
            grad_expert_out = grad_expert_out.to(out_dtype)
        down_w = down_proj.to(out_dtype)
        up_w = up_proj.to(out_dtype)

        if needs_tokens or needs_up:
            grad_act = F.grouped_mm(grad_expert_out, down_w.transpose(-2, -1), offs=offs_i32)
            act_out, grad_up_out = _relu2_bwd_recompute(up_out, grad_act, write_act=needs_down)
            del grad_act
        elif needs_down:
            act_out = _relu2_fwd(up_out)
            grad_up_out = None
        else:
            act_out = grad_up_out = None

        if needs_down:
            grad_down = F.grouped_mm(act_out.transpose(-2, -1), grad_expert_out, offs=offs_i32)
            if grad_down.dtype != ctx.down_dtype:
                grad_down = grad_down.to(ctx.down_dtype)
            del act_out
        else:
            grad_down = None
        del grad_expert_out

        grad_sorted = F.grouped_mm(grad_up_out, up_w.transpose(-2, -1), offs=offs_i32) if needs_tokens else None
        if needs_up:
            sorted_tokens = _gather_rows(tokens, sorted_token_idx)
            grad_up = F.grouped_mm(sorted_tokens.transpose(-2, -1), grad_up_out, offs=offs_i32)
            if grad_up.dtype != ctx.up_dtype:
                grad_up = grad_up.to(ctx.up_dtype)
            del sorted_tokens
        else:
            grad_up = None
        del grad_up_out

        if needs_tokens:
            grad_tokens = gather_reduce_rows(grad_sorted, inv_map)
            del grad_sorted
        else:
            grad_tokens = None

        return grad_tokens, grad_up, grad_down, None, None, None, None


class _FusedSharedReLU2MLP(torch.autograd.Function):
    """``down_proj(relu2(up_proj(x)))`` saving only ``(x, up_out)``; uses fp32 square under autocast, bf16 otherwise."""

    @staticmethod
    def forward(
        ctx, hidden_states: torch.Tensor, up_weight: torch.Tensor, down_weight: torch.Tensor, autocast_fp32: bool
    ) -> torch.Tensor:
        shape = hidden_states.shape
        x2 = hidden_states.reshape(-1, shape[-1])
        compute_dtype = x2.dtype
        up_w = up_weight.to(compute_dtype)
        down_w = down_weight.to(compute_dtype)
        up_out = F.linear(x2, up_w)
        act = _autocast_relu2_fwd_bf16(up_out) if autocast_fp32 else _relu2_fwd(up_out)
        out = F.linear(act, down_w)
        del act
        ctx.shape = shape
        ctx.compute_dtype = compute_dtype
        ctx.up_dtype = up_weight.dtype
        ctx.down_dtype = down_weight.dtype
        ctx.autocast_fp32 = autocast_fp32
        ctx.save_for_backward(x2, up_out, up_weight, down_weight)
        return out.view(shape)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        x2, up_out, up_weight, down_weight = ctx.saved_tensors
        compute_dtype = ctx.compute_dtype
        dy = grad_out.reshape(-1, grad_out.shape[-1])
        if dy.dtype != compute_dtype:
            dy = dy.to(compute_dtype)
        up_w = up_weight.to(compute_dtype)
        down_w = down_weight.to(compute_dtype)
        needs_x, needs_up, needs_down = (
            ctx.needs_input_grad[0],
            ctx.needs_input_grad[1],
            ctx.needs_input_grad[2],
        )

        if needs_x or needs_up:
            d_act = dy @ down_w
            if ctx.autocast_fp32:
                act, d_up_out = _autocast_relu2_bwd_recompute_bf16(up_out, d_act, write_act=needs_down)
            else:
                act, d_up_out = _relu2_bwd_recompute(up_out, d_act, write_act=needs_down)
            del d_act
        elif needs_down:
            act = _autocast_relu2_fwd_bf16(up_out) if ctx.autocast_fp32 else _relu2_fwd(up_out)
            d_up_out = None
        else:
            act = d_up_out = None

        if needs_down:
            grad_down = dy.transpose(0, 1) @ act
            if grad_down.dtype != ctx.down_dtype:
                grad_down = grad_down.to(ctx.down_dtype)
            del act
        else:
            grad_down = None
        del dy

        grad_x = (d_up_out @ up_w).view(ctx.shape) if needs_x else None
        if needs_up:
            grad_up = d_up_out.transpose(0, 1) @ x2
            if grad_up.dtype != ctx.up_dtype:
                grad_up = grad_up.to(ctx.up_dtype)
        else:
            grad_up = None
        return grad_x, grad_up, grad_down, None


def fused_gateless_relu2_moe_ffn(
    tokens: torch.Tensor,
    up_proj: torch.Tensor,
    down_proj: torch.Tensor,
    offs: torch.Tensor,
    sorted_token_idx: torch.Tensor,
    inv_map: torch.Tensor,
    out_dtype: torch.dtype,
) -> torch.Tensor:
    return _FusedGatelessReLU2MoEFFN.apply(tokens, up_proj, down_proj, offs, sorted_token_idx, inv_map, out_dtype)


def fused_shared_relu2_mlp(
    hidden_states: torch.Tensor, up_weight: torch.Tensor, down_weight: torch.Tensor, *, autocast_fp32: bool = True
) -> torch.Tensor:
    return _FusedSharedReLU2MLP.apply(hidden_states, up_weight, down_weight, autocast_fp32)


def warm_moe_ffn_relu2_kernels(
    device: torch.device, dtype: torch.dtype, *, routed_width: int, shared_width: int | None = None
) -> None:
    """Compile the row-based ReLU² forward and backward+recompute kernels before the run's first dispatch."""
    if device.type != "cuda":
        return
    with torch.inference_mode(False):
        for width in dict.fromkeys(w for w in (routed_width, shared_width) if w is not None and w > 0):
            x = torch.zeros((2, width), device=device, dtype=dtype)
            dy = torch.zeros_like(x)
            _relu2_fwd(x)
            _relu2_bwd_recompute(x, dy, write_act=True)
            _relu2_bwd_recompute(x, dy, write_act=False)
        if dtype is torch.bfloat16 and shared_width is not None and shared_width > 0:
            sx = torch.zeros((2, shared_width), device=device, dtype=dtype)
            sdy = torch.zeros_like(sx)
            _autocast_relu2_fwd_bf16(sx)
            _autocast_relu2_bwd_recompute_bf16(sx, sdy, write_act=True)
            _autocast_relu2_bwd_recompute_bf16(sx, sdy, write_act=False)
