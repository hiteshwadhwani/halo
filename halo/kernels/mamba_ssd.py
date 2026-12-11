"""Independent Mamba-2 structured state-space duality (SSD) chunk scan for CUDA.

Combines Triton kernels for fused scan/decay/layout passes with cuBLAS batched GEMMs over grouped B/C,
avoiding materialized ``[B, C, H, L, L]`` intermediates between forward and backward. Opt-in via
``HALO_MAMBA_SSD_KERNEL`` with contraction precision controlled by ``HALO_MAMBA_SSD_MATMUL_MODE``."""

from __future__ import annotations

import contextlib

import torch
import torch.nn.functional as F
import triton
import triton.language as tl

from halo.env import env_flag, env_str
from halo.kernels.triton_launch import launch_triton_fast

_SUPPORTED_INPUT_DTYPES = frozenset({torch.bfloat16, torch.float16, torch.float32})
_MATMUL_MODES = frozenset({"fp32", "tf32", "bf16"})
_MATMUL_MODE_CODE = {"fp32": 0, "tf32": 1, "bf16": 2}
_MIN_CHUNK_SIZE = 8
_MAX_CHUNK_SIZE = 256
_MAX_HEAD_DIM = 256
_MAX_STATE_SIZE = 256


def uses_mamba_ssd_kernel() -> bool:
    """Whether the independent Mamba-2 SSD CUDA kernel is enabled (default on)."""
    return env_flag("HALO_MAMBA_SSD_KERNEL", True)


def mamba_ssd_matmul_mode() -> str:
    """Matmul contraction precision for the CUDA Mamba SSD kernel: 'fp32' (default), 'tf32', or 'bf16'."""
    mode = env_str("HALO_MAMBA_SSD_MATMUL_MODE", "bf16").lower()
    if mode not in _MATMUL_MODES:
        raise ValueError(f"Invalid HALO_MAMBA_SSD_MATMUL_MODE={mode!r}; expected one of {sorted(_MATMUL_MODES)}.")
    return mode


@contextlib.contextmanager
def _scoped_tf32(enabled: bool):
    """Temporarily set cuBLAS TF32 allowance for SSD contractions without leaking globally."""
    prev = torch.backends.cuda.matmul.allow_tf32
    if prev == enabled:
        yield
        return
    torch.backends.cuda.matmul.allow_tf32 = enabled
    try:
        yield
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prev


def _bmm_out_fp32(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Batched GEMM returning FP32, using native mixed-precision out_dtype for low-precision operands."""
    if a.dtype == torch.float32:
        return torch.bmm(a, b)
    return torch.bmm(a, b, out_dtype=torch.float32)


def validate_mamba_ssd_inputs(
    hidden_states: torch.Tensor,
    dt: torch.Tensor,
    A: torch.Tensor,
    B: torch.Tensor,
    C: torch.Tensor,
    chunk_size: int,
    D: torch.Tensor,
    dt_bias: torch.Tensor,
    initial_states: torch.Tensor | None,
) -> None:
    """Validate shapes, dtypes and autocast state for the CUDA SSD kernel; raises loudly on unsupported inputs."""
    if not hidden_states.is_cuda:
        raise ValueError("mamba_ssd_chunk_scan requires CUDA tensors; call the eager scan on CPU.")
    if torch.is_autocast_enabled("cuda"):
        raise RuntimeError(
            "mamba_ssd_chunk_scan must run with CUDA autocast disabled so fp32 state contractions stay in fp32."
        )
    if hidden_states.ndim != 4 or dt.ndim != 3 or B.ndim != 4 or C.ndim != 4:
        raise ValueError(
            f"mamba_ssd_chunk_scan expects 4D hidden_states/B/C and 3D dt, got shapes "
            f"{tuple(hidden_states.shape)}, {tuple(B.shape)}, {tuple(C.shape)}, {tuple(dt.shape)}."
        )
    batch, length, heads, head_dim = hidden_states.shape
    groups, state_size = B.shape[2], B.shape[3]
    if dt.shape != (batch, length, heads):
        raise ValueError(f"dt shape {tuple(dt.shape)} does not match (B={batch}, T={length}, H={heads}).")
    if B.shape[:2] != (batch, length) or C.shape != B.shape:
        raise ValueError(f"B/C shapes {tuple(B.shape)}/{tuple(C.shape)} do not match (B={batch}, T={length}, G, N).")
    if A.shape != (heads,) or D.shape != (heads,) or dt_bias.shape != (heads,):
        raise ValueError(
            f"A/D/dt_bias shapes {tuple(A.shape)}/{tuple(D.shape)}/{tuple(dt_bias.shape)} must match (H={heads},)."
        )
    if groups < 1 or heads % groups != 0:
        raise ValueError(f"mamba_ssd_chunk_scan requires heads ({heads}) divisible by groups ({groups}).")
    if chunk_size < _MIN_CHUNK_SIZE or chunk_size > _MAX_CHUNK_SIZE or (chunk_size & (chunk_size - 1)) != 0:
        raise ValueError(
            f"mamba_ssd_chunk_scan requires a power-of-two chunk_size in [{_MIN_CHUNK_SIZE}, {_MAX_CHUNK_SIZE}], "
            f"got {chunk_size}."
        )
    if head_dim < 1 or head_dim > _MAX_HEAD_DIM or state_size < 1 or state_size > _MAX_STATE_SIZE:
        raise ValueError(
            f"mamba_ssd_chunk_scan requires head_dim <= {_MAX_HEAD_DIM} and state_size <= {_MAX_STATE_SIZE}, "
            f"got head_dim={head_dim}, state_size={state_size}."
        )
    for name, tensor in (("hidden_states", hidden_states), ("dt", dt), ("B", B), ("C", C)):
        if tensor.dtype not in _SUPPORTED_INPUT_DTYPES:
            raise ValueError(
                f"mamba_ssd_chunk_scan unsupported {name}.dtype={tensor.dtype}; expected bf16, fp16 or fp32."
            )
    if initial_states is not None:
        expected = (batch, heads, head_dim, state_size)
        if initial_states.shape != expected:
            raise ValueError(f"initial_states shape {tuple(initial_states.shape)} does not match expected {expected}.")


@triton.jit(do_not_specialize=["T"])
def _prep_fwd_kernel(
    x_ptr,
    dt_ptr,
    A_ptr,
    dA_cs_ptr,
    u_h_ptr,
    u_dec_g_ptr,
    T,
    P,
    stride_x_b,
    stride_x_t,
    stride_x_h,
    stride_x_p,
    stride_dt_b,
    stride_dt_t,
    stride_dt_h,
    stride_da_b,
    stride_da_h,
    stride_da_c,
    stride_da_l,
    stride_uh_b,
    stride_uh_c,
    stride_uh_h,
    stride_uh_l,
    stride_uh_p,
    stride_ud_b,
    stride_ud_c,
    stride_ud_g,
    stride_ud_l,
    stride_ud_q,
    stride_ud_p,
    CHUNK_SIZE: tl.constexpr,
    HPG: tl.constexpr,
    BLOCK_L: tl.constexpr,
    BLOCK_P: tl.constexpr,
):
    pid_b = tl.program_id(0).to(tl.int64)
    pid_c = tl.program_id(1).to(tl.int64)
    pid_h = tl.program_id(2).to(tl.int64)
    pid_g = pid_h // HPG
    pid_q = pid_h % HPG

    offs_l = tl.arange(0, CHUNK_SIZE).to(tl.int64)
    t = pid_c * CHUNK_SIZE + offs_l
    mask_t = t < T

    a_val = tl.load(A_ptr + pid_h).to(tl.float64)
    dt_l = tl.load(
        dt_ptr + pid_b * stride_dt_b + t * stride_dt_t + pid_h * stride_dt_h,
        mask=mask_t,
        other=0.0,
    ).to(tl.float64)
    da = a_val * dt_l
    da_cs = tl.cumsum(da, axis=0)
    tl.store(
        dA_cs_ptr + pid_b * stride_da_b + pid_h * stride_da_h + pid_c * stride_da_c + offs_l * stride_da_l,
        da_cs,
    )
    da_last = tl.sum(da, axis=0)

    offs_p = tl.arange(0, BLOCK_P).to(tl.int64)
    mask_p = offs_p < P
    running_da = tl.full((), 0.0, dtype=tl.float64)
    for l0 in range(0, CHUNK_SIZE, BLOCK_L):
        ol = (l0 + tl.arange(0, BLOCK_L)).to(tl.int64)
        tl_idx = pid_c * CHUNK_SIZE + ol
        mt = tl_idx < T
        dt_sub = tl.load(
            dt_ptr + pid_b * stride_dt_b + tl_idx * stride_dt_t + pid_h * stride_dt_h,
            mask=mt,
            other=0.0,
        ).to(tl.float32)
        da_sub_inc = a_val * dt_sub.to(tl.float64)
        da_sub = running_da + tl.cumsum(da_sub_inc, axis=0)
        running_da = running_da + tl.sum(da_sub_inc, axis=0)

        x_tile = tl.load(
            x_ptr
            + pid_b * stride_x_b
            + tl_idx[:, None] * stride_x_t
            + pid_h * stride_x_h
            + offs_p[None, :] * stride_x_p,
            mask=mt[:, None] & mask_p[None, :],
            other=0.0,
        ).to(tl.float32)
        u_tile = x_tile * dt_sub[:, None]
        ud_tile = u_tile * tl.exp(tl.minimum((da_last - da_sub).to(tl.float32), 0.0))[:, None]

        tl.store(
            u_h_ptr
            + pid_b * stride_uh_b
            + pid_c * stride_uh_c
            + pid_h * stride_uh_h
            + ol[:, None] * stride_uh_l
            + offs_p[None, :] * stride_uh_p,
            u_tile.to(u_h_ptr.dtype.element_ty),
            mask=mask_p[None, :],
        )
        tl.store(
            u_dec_g_ptr
            + pid_b * stride_ud_b
            + pid_c * stride_ud_c
            + pid_g * stride_ud_g
            + ol[:, None] * stride_ud_l
            + pid_q * stride_ud_q
            + offs_p[None, :] * stride_ud_p,
            ud_tile.to(u_dec_g_ptr.dtype.element_ty),
            mask=mask_p[None, :],
        )


@triton.jit(do_not_specialize=["T"])
def _pack_bc_kernel(
    B_ptr,
    C_ptr,
    Bg_ptr,
    Cg_ptr,
    T,
    N,
    stride_B_b,
    stride_B_t,
    stride_B_g,
    stride_B_n,
    stride_C_b,
    stride_C_t,
    stride_C_g,
    stride_C_n,
    stride_Bg_b,
    stride_Bg_c,
    stride_Bg_g,
    stride_Bg_l,
    stride_Bg_n,
    CHUNK_SIZE: tl.constexpr,
    BLOCK_L: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    pid_b = tl.program_id(0).to(tl.int64)
    pid_c = tl.program_id(1).to(tl.int64)
    pid_gl = tl.program_id(2).to(tl.int64)
    num_l = CHUNK_SIZE // BLOCK_L
    pid_l = pid_gl % num_l
    pid_g = pid_gl // num_l

    offs_l = pid_l * BLOCK_L + tl.arange(0, BLOCK_L).to(tl.int64)
    offs_n = tl.arange(0, BLOCK_N).to(tl.int64)
    t = pid_c * CHUNK_SIZE + offs_l
    mask_t = t < T
    mask_n = offs_n < N
    mask = mask_t[:, None] & mask_n[None, :]

    b_tile = tl.load(
        B_ptr + pid_b * stride_B_b + t[:, None] * stride_B_t + pid_g * stride_B_g + offs_n[None, :] * stride_B_n,
        mask=mask,
        other=0.0,
    ).to(tl.float32)
    c_tile = tl.load(
        C_ptr + pid_b * stride_C_b + t[:, None] * stride_C_t + pid_g * stride_C_g + offs_n[None, :] * stride_C_n,
        mask=mask,
        other=0.0,
    ).to(tl.float32)

    dst = (
        pid_b * stride_Bg_b
        + pid_c * stride_Bg_c
        + pid_g * stride_Bg_g
        + offs_l[:, None] * stride_Bg_l
        + offs_n[None, :] * stride_Bg_n
    )
    tl.store(Bg_ptr + dst, b_tile.to(Bg_ptr.dtype.element_ty), mask=mask_n[None, :])
    tl.store(Cg_ptr + dst, c_tile.to(Cg_ptr.dtype.element_ty), mask=mask_n[None, :])


@triton.jit(do_not_specialize=["T"])
def _unpack_dbc_kernel(
    dBg_ptr,
    dCg_ptr,
    dB_ptr,
    dC_ptr,
    T,
    N,
    stride_Bg_b,
    stride_Bg_c,
    stride_Bg_g,
    stride_Bg_l,
    stride_Bg_n,
    stride_B_b,
    stride_B_t,
    stride_B_g,
    stride_B_n,
    CHUNK_SIZE: tl.constexpr,
    BLOCK_L: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    pid_b = tl.program_id(0).to(tl.int64)
    pid_c = tl.program_id(1).to(tl.int64)
    pid_gl = tl.program_id(2).to(tl.int64)
    num_l = CHUNK_SIZE // BLOCK_L
    pid_l = pid_gl % num_l
    pid_g = pid_gl // num_l

    offs_l = pid_l * BLOCK_L + tl.arange(0, BLOCK_L).to(tl.int64)
    offs_n = tl.arange(0, BLOCK_N).to(tl.int64)
    t = pid_c * CHUNK_SIZE + offs_l
    mask_t = t < T
    mask_n = offs_n < N
    mask = mask_t[:, None] & mask_n[None, :]

    src = (
        pid_b * stride_Bg_b
        + pid_c * stride_Bg_c
        + pid_g * stride_Bg_g
        + offs_l[:, None] * stride_Bg_l
        + offs_n[None, :] * stride_Bg_n
    )
    dst = pid_b * stride_B_b + t[:, None] * stride_B_t + pid_g * stride_B_g + offs_n[None, :] * stride_B_n
    tl.store(
        dB_ptr + dst,
        tl.load(dBg_ptr + src, mask=mask, other=0.0).to(dB_ptr.dtype.element_ty),
        mask=mask,
    )
    tl.store(
        dC_ptr + dst,
        tl.load(dCg_ptr + src, mask=mask, other=0.0).to(dC_ptr.dtype.element_ty),
        mask=mask,
    )


@triton.jit(do_not_specialize=["C_chunks", "stride_in_b", "stride_in_h", "stride_in_p", "stride_in_n"])
def _state_passing_fwd_kernel(
    states_ptr,
    dA_cs_ptr,
    init_ptr,
    prev_states_ptr,
    final_state_ptr,
    C_chunks,
    N,
    P,
    stride_st_b,
    stride_st_c,
    stride_st_g,
    stride_st_n,
    stride_st_q,
    stride_st_p,
    stride_da_b,
    stride_da_h,
    stride_da_c,
    stride_da_l,
    stride_in_b,
    stride_in_h,
    stride_in_p,
    stride_in_n,
    stride_fs_b,
    stride_fs_h,
    stride_fs_p,
    stride_fs_n,
    HAS_INIT: tl.constexpr,
    CHUNK_SIZE: tl.constexpr,
    HPG: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_P: tl.constexpr,
):
    pid_b = tl.program_id(0).to(tl.int64)
    pid_h = tl.program_id(1).to(tl.int64)
    pid_nb = tl.program_id(2).to(tl.int64)
    pid_g = pid_h // HPG
    pid_q = pid_h % HPG

    offs_n = pid_nb * BLOCK_N + tl.arange(0, BLOCK_N).to(tl.int64)
    offs_p = tl.arange(0, BLOCK_P).to(tl.int64)
    mask_n = offs_n < N
    mask_p = offs_p < P
    mask = mask_n[:, None] & mask_p[None, :]

    if HAS_INIT:
        s = tl.load(
            init_ptr
            + pid_b * stride_in_b
            + pid_h * stride_in_h
            + offs_p[None, :] * stride_in_p
            + offs_n[:, None] * stride_in_n,
            mask=mask,
            other=0.0,
        ).to(tl.float32)
    else:
        s = tl.zeros((BLOCK_N, BLOCK_P), dtype=tl.float32)

    da_base = dA_cs_ptr + pid_b * stride_da_b + pid_h * stride_da_h + (CHUNK_SIZE - 1) * stride_da_l
    st_off = (
        pid_b * stride_st_b
        + pid_g * stride_st_g
        + pid_q * stride_st_q
        + offs_n[:, None] * stride_st_n
        + offs_p[None, :] * stride_st_p
    )

    for c in range(C_chunks):
        tl.store(prev_states_ptr + st_off + c * stride_st_c, s.to(prev_states_ptr.dtype.element_ty), mask=mask)
        da_end = tl.load(da_base + c * stride_da_c).to(tl.float32)
        st_c = tl.load(states_ptr + st_off + c * stride_st_c, mask=mask, other=0.0).to(tl.float32)
        s = s * tl.exp(da_end) + st_c

    tl.store(
        final_state_ptr
        + pid_b * stride_fs_b
        + pid_h * stride_fs_h
        + offs_p[None, :] * stride_fs_p
        + offs_n[:, None] * stride_fs_n,
        s,
        mask=mask,
    )


@triton.jit
def _build_decay_mask_kernel(
    G_cb_ptr,
    dA_cs_ptr,
    M_ptr,
    stride_G_b,
    stride_G_c,
    stride_G_g,
    stride_G_l,
    stride_G_s,
    stride_da_b,
    stride_da_h,
    stride_da_c,
    stride_da_l,
    stride_M_b,
    stride_M_c,
    stride_M_h,
    stride_M_l,
    stride_M_s,
    CHUNK_SIZE: tl.constexpr,
    HPG: tl.constexpr,
    BLOCK_L: tl.constexpr,
    BLOCK_S: tl.constexpr,
):
    pid_b = tl.program_id(0).to(tl.int64)
    pid_c = tl.program_id(1).to(tl.int64)
    pid_hls = tl.program_id(2).to(tl.int64)
    num_l = CHUNK_SIZE // BLOCK_L
    num_s = CHUNK_SIZE // BLOCK_S
    pid_s = pid_hls % num_s
    tmp = pid_hls // num_s
    pid_l = tmp % num_l
    pid_h = tmp // num_l
    pid_g = pid_h // HPG

    offs_l = pid_l * BLOCK_L + tl.arange(0, BLOCK_L).to(tl.int64)
    offs_s = pid_s * BLOCK_S + tl.arange(0, BLOCK_S).to(tl.int64)

    m_ptrs = (
        M_ptr
        + pid_b * stride_M_b
        + pid_c * stride_M_c
        + pid_h * stride_M_h
        + offs_l[:, None] * stride_M_l
        + offs_s[None, :] * stride_M_s
    )

    if pid_l * BLOCK_L + BLOCK_L - 1 < pid_s * BLOCK_S:
        tl.store(m_ptrs, tl.zeros((BLOCK_L, BLOCK_S), dtype=M_ptr.dtype.element_ty))
        return

    da_base = dA_cs_ptr + pid_b * stride_da_b + pid_h * stride_da_h + pid_c * stride_da_c
    da_l = tl.load(da_base + offs_l * stride_da_l).to(tl.float64)
    da_s = tl.load(da_base + offs_s * stride_da_l).to(tl.float64)
    g_tile = tl.load(
        G_cb_ptr
        + pid_b * stride_G_b
        + pid_c * stride_G_c
        + pid_g * stride_G_g
        + offs_l[:, None] * stride_G_l
        + offs_s[None, :] * stride_G_s
    ).to(tl.float32)

    causal = offs_l[:, None] >= offs_s[None, :]
    m_tile = tl.where(causal, g_tile * tl.exp(tl.minimum((da_l[:, None] - da_s[None, :]).to(tl.float32), 0.0)), 0.0)
    tl.store(m_ptrs, m_tile.to(M_ptr.dtype.element_ty))


@triton.jit(do_not_specialize=["T"])
def _combine_y_kernel(
    y_diag_ptr,
    y_off_ptr,
    dA_cs_ptr,
    x_ptr,
    D_ptr,
    y_ptr,
    T,
    P,
    stride_yd_b,
    stride_yd_c,
    stride_yd_h,
    stride_yd_l,
    stride_yd_p,
    stride_yo_b,
    stride_yo_c,
    stride_yo_g,
    stride_yo_l,
    stride_yo_q,
    stride_yo_p,
    stride_da_b,
    stride_da_h,
    stride_da_c,
    stride_da_l,
    stride_x_b,
    stride_x_t,
    stride_x_h,
    stride_x_p,
    stride_y_b,
    stride_y_t,
    stride_y_h,
    stride_y_p,
    CHUNK_SIZE: tl.constexpr,
    HPG: tl.constexpr,
    BLOCK_L: tl.constexpr,
    BLOCK_P: tl.constexpr,
):
    pid_b = tl.program_id(0).to(tl.int64)
    pid_c = tl.program_id(1).to(tl.int64)
    pid_hl = tl.program_id(2).to(tl.int64)
    num_l = CHUNK_SIZE // BLOCK_L
    pid_l = pid_hl % num_l
    pid_h = pid_hl // num_l
    pid_g = pid_h // HPG
    pid_q = pid_h % HPG

    offs_l = pid_l * BLOCK_L + tl.arange(0, BLOCK_L).to(tl.int64)
    offs_p = tl.arange(0, BLOCK_P).to(tl.int64)
    t = pid_c * CHUNK_SIZE + offs_l
    mask_t = t < T
    mask_p = offs_p < P
    mask = mask_t[:, None] & mask_p[None, :]

    da_l = tl.load(
        dA_cs_ptr + pid_b * stride_da_b + pid_h * stride_da_h + pid_c * stride_da_c + offs_l * stride_da_l
    ).to(tl.float32)
    d_val = tl.load(D_ptr + pid_h).to(tl.float32)

    yd = tl.load(
        y_diag_ptr
        + pid_b * stride_yd_b
        + pid_c * stride_yd_c
        + pid_h * stride_yd_h
        + offs_l[:, None] * stride_yd_l
        + offs_p[None, :] * stride_yd_p,
        mask=mask,
        other=0.0,
    ).to(tl.float32)
    yo = tl.load(
        y_off_ptr
        + pid_b * stride_yo_b
        + pid_c * stride_yo_c
        + pid_g * stride_yo_g
        + offs_l[:, None] * stride_yo_l
        + pid_q * stride_yo_q
        + offs_p[None, :] * stride_yo_p,
        mask=mask,
        other=0.0,
    ).to(tl.float32)
    xv = tl.load(
        x_ptr + pid_b * stride_x_b + t[:, None] * stride_x_t + pid_h * stride_x_h + offs_p[None, :] * stride_x_p,
        mask=mask,
        other=0.0,
    ).to(tl.float32)

    out = yd + yo * tl.exp(da_l)[:, None] + d_val * xv
    tl.store(
        y_ptr + pid_b * stride_y_b + t[:, None] * stride_y_t + pid_h * stride_y_h + offs_p[None, :] * stride_y_p,
        out,
        mask=mask,
    )


@triton.jit(do_not_specialize=["T"])
def _fused_y_diag_combine_kernel(
    G_cb_ptr,
    dA_cs_ptr,
    u_ptr,
    y_off_ptr,
    x_ptr,
    D_ptr,
    y_ptr,
    T,
    P,
    stride_g_b,
    stride_g_c,
    stride_g_g,
    stride_g_l,
    stride_g_s,
    stride_da_b,
    stride_da_h,
    stride_da_c,
    stride_da_l,
    stride_u_b,
    stride_u_c,
    stride_u_h,
    stride_u_s,
    stride_u_p,
    stride_yo_b,
    stride_yo_c,
    stride_yo_g,
    stride_yo_l,
    stride_yo_q,
    stride_yo_p,
    stride_x_b,
    stride_x_t,
    stride_x_h,
    stride_x_p,
    stride_y_b,
    stride_y_t,
    stride_y_h,
    stride_y_p,
    CHUNK_SIZE: tl.constexpr,
    HPG: tl.constexpr,
    BLOCK_L: tl.constexpr,
    BLOCK_S: tl.constexpr,
    BLOCK_P: tl.constexpr,
    MATMUL_MODE: tl.constexpr,
):
    """Fused lower-triangular ``M @ u + y_off * exp(dA_cs) + D * x`` without materializing ``M``."""
    pid_b = tl.program_id(0).to(tl.int64)
    pid_c = tl.program_id(1).to(tl.int64)
    pid_hl = tl.program_id(2).to(tl.int64)
    num_lb = CHUNK_SIZE // BLOCK_L
    pid_h = pid_hl // num_lb
    pid_lb = pid_hl % num_lb
    pid_g = pid_h // HPG
    pid_q = pid_h % HPG

    offs_l = pid_lb * BLOCK_L + tl.arange(0, BLOCK_L).to(tl.int64)
    offs_p = tl.arange(0, BLOCK_P).to(tl.int64)
    mask_p = offs_p < P

    da_base = dA_cs_ptr + pid_b * stride_da_b + pid_h * stride_da_h + pid_c * stride_da_c
    da_l = tl.load(da_base + offs_l * stride_da_l).to(tl.float64)

    g_base = G_cb_ptr + pid_b * stride_g_b + pid_c * stride_g_c + pid_g * stride_g_g + offs_l[:, None] * stride_g_l
    u_base = u_ptr + pid_b * stride_u_b + pid_c * stride_u_c + pid_h * stride_u_h + offs_p[None, :] * stride_u_p

    acc = tl.zeros((BLOCK_L, BLOCK_P), dtype=tl.float32)
    l_end = (pid_lb + 1) * BLOCK_L
    for s0 in range(0, l_end, BLOCK_S):
        offs_s = s0 + tl.arange(0, BLOCK_S).to(tl.int64)
        da_s = tl.load(da_base + offs_s * stride_da_l).to(tl.float64)
        g_tile = tl.load(g_base + offs_s[None, :] * stride_g_s).to(tl.float32)
        lower = offs_l[:, None] >= offs_s[None, :]
        m_tile = tl.where(lower, g_tile * tl.exp(tl.minimum((da_l[:, None] - da_s[None, :]).to(tl.float32), 0.0)), 0.0)
        u_raw = tl.load(u_base + offs_s[:, None] * stride_u_s, mask=mask_p[None, :], other=0.0)
        if MATMUL_MODE == 0:
            acc = tl.dot(m_tile, u_raw.to(tl.float32), acc=acc, input_precision="ieee")
        elif MATMUL_MODE == 1:
            acc = tl.dot(m_tile, u_raw.to(tl.float32), acc=acc, input_precision="tf32")
        else:
            acc = tl.dot(m_tile.to(tl.bfloat16), u_raw.to(tl.bfloat16), acc=acc)

    t = pid_c * CHUNK_SIZE + offs_l
    mask_t = t < T
    mask = mask_t[:, None] & mask_p[None, :]

    yo = tl.load(
        y_off_ptr
        + pid_b * stride_yo_b
        + pid_c * stride_yo_c
        + pid_g * stride_yo_g
        + offs_l[:, None] * stride_yo_l
        + pid_q * stride_yo_q
        + offs_p[None, :] * stride_yo_p,
        mask=mask,
        other=0.0,
    ).to(tl.float32)
    xv = tl.load(
        x_ptr + pid_b * stride_x_b + t[:, None] * stride_x_t + pid_h * stride_x_h + offs_p[None, :] * stride_x_p,
        mask=mask,
        other=0.0,
    ).to(tl.float32)
    d_val = tl.load(D_ptr + pid_h).to(tl.float32)

    out = acc + yo * tl.exp(da_l.to(tl.float32))[:, None] + d_val * xv
    tl.store(
        y_ptr + pid_b * stride_y_b + t[:, None] * stride_y_t + pid_h * stride_y_h + offs_p[None, :] * stride_y_p,
        out,
        mask=mask,
    )


@triton.jit(do_not_specialize=["T", "stride_dDp_b", "stride_dDp_h", "stride_dDp_c", "stride_dDp_l"])
def _prep_bwd_dy_kernel(
    dy_ptr,
    x_ptr,
    y_off_ptr,
    dA_cs_ptr,
    dy_h_ptr,
    dy_exp_g_ptr,
    ddA_yoff_ptr,
    dD_part_ptr,
    T,
    P,
    stride_dy_b,
    stride_dy_t,
    stride_dy_h,
    stride_dy_p,
    stride_x_b,
    stride_x_t,
    stride_x_h,
    stride_x_p,
    stride_yo_b,
    stride_yo_c,
    stride_yo_g,
    stride_yo_l,
    stride_yo_q,
    stride_yo_p,
    stride_da_b,
    stride_da_h,
    stride_da_c,
    stride_da_l,
    stride_dyh_b,
    stride_dyh_c,
    stride_dyh_h,
    stride_dyh_l,
    stride_dyh_p,
    stride_dyeg_b,
    stride_dyeg_c,
    stride_dyeg_g,
    stride_dyeg_l,
    stride_dyeg_q,
    stride_dyeg_p,
    stride_ddao_b,
    stride_ddao_h,
    stride_ddao_c,
    stride_ddao_l,
    stride_dDp_b,
    stride_dDp_h,
    stride_dDp_c,
    stride_dDp_l,
    CHUNK_SIZE: tl.constexpr,
    HPG: tl.constexpr,
    BLOCK_L: tl.constexpr,
    BLOCK_P: tl.constexpr,
):
    pid_b = tl.program_id(0).to(tl.int64)
    pid_c = tl.program_id(1).to(tl.int64)
    pid_hl = tl.program_id(2).to(tl.int64)
    num_l = CHUNK_SIZE // BLOCK_L
    pid_l = pid_hl % num_l
    pid_h = pid_hl // num_l
    pid_g = pid_h // HPG
    pid_q = pid_h % HPG

    offs_l = pid_l * BLOCK_L + tl.arange(0, BLOCK_L).to(tl.int64)
    offs_p = tl.arange(0, BLOCK_P).to(tl.int64)
    t = pid_c * CHUNK_SIZE + offs_l
    mask_t = t < T
    mask_p = offs_p < P
    mask = mask_t[:, None] & mask_p[None, :]

    da_l = tl.load(
        dA_cs_ptr + pid_b * stride_da_b + pid_h * stride_da_h + pid_c * stride_da_c + offs_l * stride_da_l
    ).to(tl.float32)
    exp_da = tl.where(mask_t, tl.exp(da_l), 0.0)

    dy_t = tl.load(
        dy_ptr + pid_b * stride_dy_b + t[:, None] * stride_dy_t + pid_h * stride_dy_h + offs_p[None, :] * stride_dy_p,
        mask=mask,
        other=0.0,
    ).to(tl.float32)
    x_t = tl.load(
        x_ptr + pid_b * stride_x_b + t[:, None] * stride_x_t + pid_h * stride_x_h + offs_p[None, :] * stride_x_p,
        mask=mask,
        other=0.0,
    ).to(tl.float32)
    yo_t = tl.load(
        y_off_ptr
        + pid_b * stride_yo_b
        + pid_c * stride_yo_c
        + pid_g * stride_yo_g
        + offs_l[:, None] * stride_yo_l
        + pid_q * stride_yo_q
        + offs_p[None, :] * stride_yo_p,
        mask=mask,
        other=0.0,
    ).to(tl.float32)

    dy_exp = dy_t * exp_da[:, None]
    tl.store(
        dy_h_ptr
        + pid_b * stride_dyh_b
        + pid_c * stride_dyh_c
        + pid_h * stride_dyh_h
        + offs_l[:, None] * stride_dyh_l
        + offs_p[None, :] * stride_dyh_p,
        dy_t.to(dy_h_ptr.dtype.element_ty),
        mask=mask_p[None, :],
    )
    tl.store(
        dy_exp_g_ptr
        + pid_b * stride_dyeg_b
        + pid_c * stride_dyeg_c
        + pid_g * stride_dyeg_g
        + offs_l[:, None] * stride_dyeg_l
        + pid_q * stride_dyeg_q
        + offs_p[None, :] * stride_dyeg_p,
        dy_exp.to(dy_exp_g_ptr.dtype.element_ty),
        mask=mask_p[None, :],
    )

    ddA_yo = tl.sum(dy_exp * yo_t, axis=1)
    tl.store(
        ddA_yoff_ptr + pid_b * stride_ddao_b + pid_h * stride_ddao_h + pid_c * stride_ddao_c + offs_l * stride_ddao_l,
        ddA_yo,
    )
    tl.store(
        dD_part_ptr + pid_b * stride_dDp_b + pid_h * stride_dDp_h + pid_c * stride_dDp_c + pid_l * stride_dDp_l,
        tl.sum(dy_t * x_t),
    )


@triton.jit(
    do_not_specialize=[
        "C_chunks",
        "stride_df_b",
        "stride_df_h",
        "stride_df_p",
        "stride_df_n",
        "stride_ddae_b",
        "stride_ddae_h",
        "stride_ddae_c",
        "stride_ddae_nb",
        "stride_di_b",
        "stride_di_h",
        "stride_di_p",
        "stride_di_n",
    ]
)
def _state_passing_bwd_kernel(
    dprev_ptr,
    prev_states_ptr,
    dA_cs_ptr,
    dfinal_ptr,
    dstates_ptr,
    ddA_end_parts_ptr,
    dinit_ptr,
    C_chunks,
    N,
    P,
    stride_st_b,
    stride_st_c,
    stride_st_g,
    stride_st_n,
    stride_st_q,
    stride_st_p,
    stride_da_b,
    stride_da_h,
    stride_da_c,
    stride_da_l,
    stride_df_b,
    stride_df_h,
    stride_df_p,
    stride_df_n,
    stride_ddae_b,
    stride_ddae_h,
    stride_ddae_c,
    stride_ddae_nb,
    stride_di_b,
    stride_di_h,
    stride_di_p,
    stride_di_n,
    HAS_DFINAL: tl.constexpr,
    HAS_DINIT: tl.constexpr,
    CHUNK_SIZE: tl.constexpr,
    HPG: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_P: tl.constexpr,
):
    pid_b = tl.program_id(0).to(tl.int64)
    pid_h = tl.program_id(1).to(tl.int64)
    pid_nb = tl.program_id(2).to(tl.int64)
    pid_g = pid_h // HPG
    pid_q = pid_h % HPG

    offs_n = pid_nb * BLOCK_N + tl.arange(0, BLOCK_N).to(tl.int64)
    offs_p = tl.arange(0, BLOCK_P).to(tl.int64)
    mask_n = offs_n < N
    mask_p = offs_p < P
    mask = mask_n[:, None] & mask_p[None, :]

    if HAS_DFINAL:
        ds = tl.load(
            dfinal_ptr
            + pid_b * stride_df_b
            + pid_h * stride_df_h
            + offs_p[None, :] * stride_df_p
            + offs_n[:, None] * stride_df_n,
            mask=mask,
            other=0.0,
        ).to(tl.float32)
    else:
        ds = tl.zeros((BLOCK_N, BLOCK_P), dtype=tl.float32)

    da_base = dA_cs_ptr + pid_b * stride_da_b + pid_h * stride_da_h + (CHUNK_SIZE - 1) * stride_da_l
    st_off = (
        pid_b * stride_st_b
        + pid_g * stride_st_g
        + pid_q * stride_st_q
        + offs_n[:, None] * stride_st_n
        + offs_p[None, :] * stride_st_p
    )
    ddae_base = ddA_end_parts_ptr + pid_b * stride_ddae_b + pid_h * stride_ddae_h + pid_nb * stride_ddae_nb

    for idx in range(C_chunks):
        c = C_chunks - 1 - idx
        tl.store(dstates_ptr + st_off + c * stride_st_c, ds.to(dstates_ptr.dtype.element_ty), mask=mask)
        da_end = tl.load(da_base + c * stride_da_c).to(tl.float32)
        scale = tl.exp(da_end)
        ps_c = tl.load(prev_states_ptr + st_off + c * stride_st_c, mask=mask, other=0.0).to(tl.float32)
        tl.store(ddae_base + c * stride_ddae_c, tl.sum(tl.where(mask, ds * ps_c * scale, 0.0)))
        dp_c = tl.load(dprev_ptr + st_off + c * stride_st_c, mask=mask, other=0.0).to(tl.float32)
        ds = ds * scale + dp_c

    if HAS_DINIT:
        tl.store(
            dinit_ptr
            + pid_b * stride_di_b
            + pid_h * stride_di_h
            + offs_p[None, :] * stride_di_p
            + offs_n[:, None] * stride_di_n,
            ds,
            mask=mask,
        )


@triton.jit(
    do_not_specialize=[
        "stride_dr_b",
        "stride_dr_h",
        "stride_dr_c",
        "stride_dr_l",
        "stride_dr_sb",
        "stride_dc_b",
        "stride_dc_h",
        "stride_dc_c",
        "stride_dc_s",
        "stride_dc_lb",
    ]
)
def _dM_to_dCB_ddA_kernel(
    dM_raw_ptr,
    G_cb_ptr,
    dA_cs_ptr,
    dCB_g_ptr,
    ddA_row_parts_ptr,
    ddA_col_parts_ptr,
    stride_dM_b,
    stride_dM_c,
    stride_dM_h,
    stride_dM_l,
    stride_dM_s,
    stride_G_b,
    stride_G_c,
    stride_G_g,
    stride_G_l,
    stride_G_s,
    stride_da_b,
    stride_da_h,
    stride_da_c,
    stride_da_l,
    stride_dr_b,
    stride_dr_h,
    stride_dr_c,
    stride_dr_l,
    stride_dr_sb,
    stride_dc_b,
    stride_dc_h,
    stride_dc_c,
    stride_dc_s,
    stride_dc_lb,
    CHUNK_SIZE: tl.constexpr,
    HPG: tl.constexpr,
    BLOCK_L: tl.constexpr,
    BLOCK_S: tl.constexpr,
):
    pid_b = tl.program_id(0).to(tl.int64)
    pid_c = tl.program_id(1).to(tl.int64)
    pid_gls = tl.program_id(2).to(tl.int64)
    num_l = CHUNK_SIZE // BLOCK_L
    num_s = CHUNK_SIZE // BLOCK_S
    pid_s = pid_gls % num_s
    tmp = pid_gls // num_s
    pid_l = tmp % num_l
    pid_g = tmp // num_l

    offs_l = pid_l * BLOCK_L + tl.arange(0, BLOCK_L).to(tl.int64)
    offs_s = pid_s * BLOCK_S + tl.arange(0, BLOCK_S).to(tl.int64)

    g_off = (
        pid_b * stride_G_b
        + pid_c * stride_G_c
        + pid_g * stride_G_g
        + offs_l[:, None] * stride_G_l
        + offs_s[None, :] * stride_G_s
    )
    if pid_l * BLOCK_L + BLOCK_L - 1 < pid_s * BLOCK_S:
        tl.store(dCB_g_ptr + g_off, tl.zeros((BLOCK_L, BLOCK_S), dtype=dCB_g_ptr.dtype.element_ty))
        for q in range(HPG):
            h = pid_g * HPG + q
            tl.store(
                ddA_row_parts_ptr
                + pid_b * stride_dr_b
                + h * stride_dr_h
                + pid_c * stride_dr_c
                + offs_l * stride_dr_l
                + pid_s * stride_dr_sb,
                tl.zeros((BLOCK_L,), dtype=tl.float32),
            )
            tl.store(
                ddA_col_parts_ptr
                + pid_b * stride_dc_b
                + h * stride_dc_h
                + pid_c * stride_dc_c
                + offs_s * stride_dc_s
                + pid_l * stride_dc_lb,
                tl.zeros((BLOCK_S,), dtype=tl.float32),
            )
        return

    g_tile = tl.load(G_cb_ptr + g_off).to(tl.float32)
    causal_ge = offs_l[:, None] >= offs_s[None, :]
    causal_gt = offs_l[:, None] > offs_s[None, :]

    dCB_acc = tl.zeros((BLOCK_L, BLOCK_S), dtype=tl.float32)
    for q in range(HPG):
        h = pid_g * HPG + q
        da_base = dA_cs_ptr + pid_b * stride_da_b + h * stride_da_h + pid_c * stride_da_c
        da_l = tl.load(da_base + offs_l * stride_da_l).to(tl.float64)
        da_s = tl.load(da_base + offs_s * stride_da_l).to(tl.float64)
        L_tile = tl.where(causal_ge, tl.exp(tl.minimum((da_l[:, None] - da_s[None, :]).to(tl.float32), 0.0)), 0.0)

        dM_tile = tl.load(
            dM_raw_ptr
            + pid_b * stride_dM_b
            + pid_c * stride_dM_c
            + h * stride_dM_h
            + offs_l[:, None] * stride_dM_l
            + offs_s[None, :] * stride_dM_s
        ).to(tl.float32)
        dM_L = dM_tile * L_tile
        dCB_acc += dM_L

        ddA_mat = tl.where(causal_gt, dM_L * g_tile, 0.0)
        tl.store(
            ddA_row_parts_ptr
            + pid_b * stride_dr_b
            + h * stride_dr_h
            + pid_c * stride_dr_c
            + offs_l * stride_dr_l
            + pid_s * stride_dr_sb,
            tl.sum(ddA_mat, axis=1),
        )
        tl.store(
            ddA_col_parts_ptr
            + pid_b * stride_dc_b
            + h * stride_dc_h
            + pid_c * stride_dc_c
            + offs_s * stride_dc_s
            + pid_l * stride_dc_lb,
            tl.sum(ddA_mat, axis=0),
        )

    tl.store(dCB_g_ptr + g_off, dCB_acc.to(dCB_g_ptr.dtype.element_ty))


@triton.jit(do_not_specialize=["T"])
def _bwd_dx_state_ddA_kernel(
    du_diag_ptr,
    du_state_ptr,
    x_ptr,
    dy_ptr,
    dt_ptr,
    D_ptr,
    dA_cs_ptr,
    dx_ptr,
    ddt_u_ptr,
    ddA_state_ptr,
    T,
    P,
    stride_dud_b,
    stride_dud_c,
    stride_dud_h,
    stride_dud_l,
    stride_dud_p,
    stride_dus_b,
    stride_dus_c,
    stride_dus_g,
    stride_dus_l,
    stride_dus_q,
    stride_dus_p,
    stride_x_b,
    stride_x_t,
    stride_x_h,
    stride_x_p,
    stride_dy_b,
    stride_dy_t,
    stride_dy_h,
    stride_dy_p,
    stride_dt_b,
    stride_dt_t,
    stride_dt_h,
    stride_da_b,
    stride_da_h,
    stride_da_c,
    stride_da_l,
    stride_dx_b,
    stride_dx_t,
    stride_dx_h,
    stride_dx_p,
    stride_ddt_b,
    stride_ddt_t,
    stride_ddt_h,
    CHUNK_SIZE: tl.constexpr,
    HPG: tl.constexpr,
    BLOCK_L: tl.constexpr,
    BLOCK_P: tl.constexpr,
):
    pid_b = tl.program_id(0).to(tl.int64)
    pid_c = tl.program_id(1).to(tl.int64)
    pid_hl = tl.program_id(2).to(tl.int64)
    num_l = CHUNK_SIZE // BLOCK_L
    pid_l = pid_hl % num_l
    pid_h = pid_hl // num_l
    pid_g = pid_h // HPG
    pid_q = pid_h % HPG

    ol = pid_l * BLOCK_L + tl.arange(0, BLOCK_L).to(tl.int64)
    offs_p = tl.arange(0, BLOCK_P).to(tl.int64)
    t = pid_c * CHUNK_SIZE + ol
    mt = t < T
    mask_p = offs_p < P
    mask = mt[:, None] & mask_p[None, :]

    da_base = dA_cs_ptr + pid_b * stride_da_b + pid_h * stride_da_h + pid_c * stride_da_c
    da_s = tl.load(da_base + ol * stride_da_l).to(tl.float64)
    da_last = tl.load(da_base + (CHUNK_SIZE - 1) * stride_da_l).to(tl.float64)
    dec_end = tl.exp(tl.minimum((da_last - da_s).to(tl.float32), 0.0))

    dt_s = tl.load(
        dt_ptr + pid_b * stride_dt_b + t * stride_dt_t + pid_h * stride_dt_h,
        mask=mt,
        other=0.0,
    ).to(tl.float32)
    d_val = tl.load(D_ptr + pid_h).to(tl.float32)

    dud = tl.load(
        du_diag_ptr
        + pid_b * stride_dud_b
        + pid_c * stride_dud_c
        + pid_h * stride_dud_h
        + ol[:, None] * stride_dud_l
        + offs_p[None, :] * stride_dud_p,
        mask=mask,
        other=0.0,
    ).to(tl.float32)
    dus = (
        tl.load(
            du_state_ptr
            + pid_b * stride_dus_b
            + pid_c * stride_dus_c
            + pid_g * stride_dus_g
            + ol[:, None] * stride_dus_l
            + pid_q * stride_dus_q
            + offs_p[None, :] * stride_dus_p,
            mask=mask,
            other=0.0,
        ).to(tl.float32)
        * dec_end[:, None]
    )
    xv = tl.load(
        x_ptr + pid_b * stride_x_b + t[:, None] * stride_x_t + pid_h * stride_x_h + offs_p[None, :] * stride_x_p,
        mask=mask,
        other=0.0,
    ).to(tl.float32)
    dyv = tl.load(
        dy_ptr + pid_b * stride_dy_b + t[:, None] * stride_dy_t + pid_h * stride_dy_h + offs_p[None, :] * stride_dy_p,
        mask=mask,
        other=0.0,
    ).to(tl.float32)

    du = dud + dus
    dx_tile = du * dt_s[:, None] + d_val * dyv
    tl.store(
        dx_ptr + pid_b * stride_dx_b + t[:, None] * stride_dx_t + pid_h * stride_dx_h + offs_p[None, :] * stride_dx_p,
        dx_tile,
        mask=mask,
    )

    ddt_u = tl.sum(du * xv, axis=1)
    tl.store(ddt_u_ptr + pid_b * stride_ddt_b + t * stride_ddt_t + pid_h * stride_ddt_h, ddt_u, mask=mt)

    st_term = tl.sum((xv * dt_s[:, None]) * dus, axis=1)
    tl.store(
        ddA_state_ptr + pid_b * stride_da_b + pid_h * stride_da_h + pid_c * stride_da_c + ol * stride_da_l,
        st_term,
    )


@triton.jit(do_not_specialize=["T"])
def _fused_du_dx_state_ddA_kernel(
    G_cb_ptr,
    dA_cs_ptr,
    dy_h_ptr,
    du_state_ptr,
    x_ptr,
    dy_ptr,
    dt_ptr,
    D_ptr,
    dx_ptr,
    ddt_u_ptr,
    ddA_state_ptr,
    T,
    P,
    stride_g_b,
    stride_g_c,
    stride_g_g,
    stride_g_l,
    stride_g_s,
    stride_da_b,
    stride_da_h,
    stride_da_c,
    stride_da_l,
    stride_dyh_b,
    stride_dyh_c,
    stride_dyh_h,
    stride_dyh_l,
    stride_dyh_p,
    stride_dus_b,
    stride_dus_c,
    stride_dus_g,
    stride_dus_s,
    stride_dus_q,
    stride_dus_p,
    stride_x_b,
    stride_x_t,
    stride_x_h,
    stride_x_p,
    stride_dy_b,
    stride_dy_t,
    stride_dy_h,
    stride_dy_p,
    stride_dt_b,
    stride_dt_t,
    stride_dt_h,
    stride_dx_b,
    stride_dx_t,
    stride_dx_h,
    stride_dx_p,
    stride_ddt_b,
    stride_ddt_t,
    stride_ddt_h,
    CHUNK_SIZE: tl.constexpr,
    HPG: tl.constexpr,
    BLOCK_S: tl.constexpr,
    BLOCK_L: tl.constexpr,
    BLOCK_P: tl.constexpr,
    MATMUL_MODE: tl.constexpr,
):
    """Fused upper-triangular ``M^T @ dy + du_state`` -> ``(dx, ddt_u, ddA_state)`` without ``M``."""
    pid_b = tl.program_id(0).to(tl.int64)
    pid_c = tl.program_id(1).to(tl.int64)
    pid_hs = tl.program_id(2).to(tl.int64)
    num_sb = CHUNK_SIZE // BLOCK_S
    pid_h = pid_hs // num_sb
    pid_sb = pid_hs % num_sb
    pid_g = pid_h // HPG
    pid_q = pid_h % HPG

    offs_s = pid_sb * BLOCK_S + tl.arange(0, BLOCK_S).to(tl.int64)
    offs_p = tl.arange(0, BLOCK_P).to(tl.int64)
    mask_p = offs_p < P

    da_base = dA_cs_ptr + pid_b * stride_da_b + pid_h * stride_da_h + pid_c * stride_da_c
    da_s = tl.load(da_base + offs_s * stride_da_l).to(tl.float64)

    g_base = G_cb_ptr + pid_b * stride_g_b + pid_c * stride_g_c + pid_g * stride_g_g + offs_s[:, None] * stride_g_s
    dyh_base = (
        dy_h_ptr + pid_b * stride_dyh_b + pid_c * stride_dyh_c + pid_h * stride_dyh_h + offs_p[None, :] * stride_dyh_p
    )

    dud = tl.zeros((BLOCK_S, BLOCK_P), dtype=tl.float32)
    s_start = pid_sb * BLOCK_S
    for l0 in range(s_start, CHUNK_SIZE, BLOCK_L):
        offs_l = l0 + tl.arange(0, BLOCK_L).to(tl.int64)
        da_l = tl.load(da_base + offs_l * stride_da_l).to(tl.float64)
        g_t = tl.load(g_base + offs_l[None, :] * stride_g_l).to(tl.float32)
        valid = offs_l[None, :] >= offs_s[:, None]
        m_t = tl.where(valid, g_t * tl.exp(tl.minimum((da_l[None, :] - da_s[:, None]).to(tl.float32), 0.0)), 0.0)
        dy_raw = tl.load(dyh_base + offs_l[:, None] * stride_dyh_l, mask=mask_p[None, :], other=0.0)
        if MATMUL_MODE == 0:
            dud = tl.dot(m_t, dy_raw.to(tl.float32), acc=dud, input_precision="ieee")
        elif MATMUL_MODE == 1:
            dud = tl.dot(m_t, dy_raw.to(tl.float32), acc=dud, input_precision="tf32")
        else:
            dud = tl.dot(m_t.to(tl.bfloat16), dy_raw.to(tl.bfloat16), acc=dud)

    t = pid_c * CHUNK_SIZE + offs_s
    mt = t < T
    mask = mt[:, None] & mask_p[None, :]

    da_last = tl.load(da_base + (CHUNK_SIZE - 1) * stride_da_l).to(tl.float64)
    dec_end = tl.exp(tl.minimum((da_last - da_s).to(tl.float32), 0.0))

    dt_s = tl.load(
        dt_ptr + pid_b * stride_dt_b + t * stride_dt_t + pid_h * stride_dt_h,
        mask=mt,
        other=0.0,
    ).to(tl.float32)
    d_val = tl.load(D_ptr + pid_h).to(tl.float32)

    dus = (
        tl.load(
            du_state_ptr
            + pid_b * stride_dus_b
            + pid_c * stride_dus_c
            + pid_g * stride_dus_g
            + offs_s[:, None] * stride_dus_s
            + pid_q * stride_dus_q
            + offs_p[None, :] * stride_dus_p,
            mask=mask,
            other=0.0,
        ).to(tl.float32)
        * dec_end[:, None]
    )
    xv = tl.load(
        x_ptr + pid_b * stride_x_b + t[:, None] * stride_x_t + pid_h * stride_x_h + offs_p[None, :] * stride_x_p,
        mask=mask,
        other=0.0,
    ).to(tl.float32)
    dyv = tl.load(
        dy_ptr + pid_b * stride_dy_b + t[:, None] * stride_dy_t + pid_h * stride_dy_h + offs_p[None, :] * stride_dy_p,
        mask=mask,
        other=0.0,
    ).to(tl.float32)

    du = tl.where(mask, dud, 0.0) + dus
    dx_tile = du * dt_s[:, None] + d_val * dyv
    tl.store(
        dx_ptr + pid_b * stride_dx_b + t[:, None] * stride_dx_t + pid_h * stride_dx_h + offs_p[None, :] * stride_dx_p,
        dx_tile,
        mask=mask,
    )

    ddt_u = tl.sum(du * xv, axis=1)
    tl.store(ddt_u_ptr + pid_b * stride_ddt_b + t * stride_ddt_t + pid_h * stride_ddt_h, ddt_u, mask=mt)

    st_term = tl.sum((xv * dt_s[:, None]) * dus, axis=1)
    tl.store(
        ddA_state_ptr + pid_b * stride_da_b + pid_h * stride_da_h + pid_c * stride_da_c + offs_s * stride_da_l,
        st_term,
    )


@triton.jit(
    do_not_specialize=[
        "T",
        "stride_ddae_b",
        "stride_ddae_h",
        "stride_ddae_c",
        "stride_dAp_b",
        "stride_dAp_h",
        "stride_dAp_c",
    ]
)
def _bwd_ddA_rev_cumsum_kernel(
    ddA_yoff_ptr,
    ddA_state_ptr,
    ddA_row_ptr,
    ddA_col_ptr,
    ddA_end_ptr,
    dt_ptr,
    A_ptr,
    ddt_ptr,
    dA_part_ptr,
    T,
    stride_da_b,
    stride_da_h,
    stride_da_c,
    stride_da_l,
    stride_ddae_b,
    stride_ddae_h,
    stride_ddae_c,
    stride_dt_b,
    stride_dt_t,
    stride_dt_h,
    stride_ddt_b,
    stride_ddt_t,
    stride_ddt_h,
    stride_dAp_b,
    stride_dAp_h,
    stride_dAp_c,
    CHUNK_SIZE: tl.constexpr,
):
    pid_b = tl.program_id(0).to(tl.int64)
    pid_h = tl.program_id(1).to(tl.int64)
    pid_c = tl.program_id(2).to(tl.int64)

    offs_l = tl.arange(0, CHUNK_SIZE).to(tl.int64)
    t = pid_c * CHUNK_SIZE + offs_l
    mt = t < T

    off = pid_b * stride_da_b + pid_h * stride_da_h + pid_c * stride_da_c + offs_l * stride_da_l
    st_term = tl.load(ddA_state_ptr + off).to(tl.float64)
    ddacs = (
        tl.load(ddA_yoff_ptr + off).to(tl.float64)
        - st_term
        + tl.load(ddA_row_ptr + off).to(tl.float64)
        - tl.load(ddA_col_ptr + off).to(tl.float64)
    )
    ddae = tl.load(ddA_end_ptr + pid_b * stride_ddae_b + pid_h * stride_ddae_h + pid_c * stride_ddae_c).to(tl.float64)
    state_sum = tl.sum(st_term, axis=0)
    ddacs = tl.where(offs_l == (CHUNK_SIZE - 1), ddacs + state_sum + ddae, ddacs)

    cs = tl.cumsum(ddacs, axis=0)
    total = tl.sum(ddacs, axis=0)
    ddA = (total - cs + ddacs).to(tl.float32)

    a_val = tl.load(A_ptr + pid_h).to(tl.float32)
    dt_l = tl.load(
        dt_ptr + pid_b * stride_dt_b + t * stride_dt_t + pid_h * stride_dt_h,
        mask=mt,
        other=0.0,
    ).to(tl.float32)
    ddt_u = tl.load(
        ddt_ptr + pid_b * stride_ddt_b + t * stride_ddt_t + pid_h * stride_ddt_h,
        mask=mt,
        other=0.0,
    ).to(tl.float32)
    tl.store(ddt_ptr + pid_b * stride_ddt_b + t * stride_ddt_t + pid_h * stride_ddt_h, ddt_u + ddA * a_val, mask=mt)
    tl.store(
        dA_part_ptr + pid_b * stride_dAp_b + pid_h * stride_dAp_h + pid_c * stride_dAp_c,
        tl.sum(tl.where(mt, ddA * dt_l, 0.0), axis=0),
    )


def _stride_sig(t: torch.Tensor) -> int:
    """Compact bitmask of Triton's per-stride specialization classes (``==1``, ``%16==0``, other)."""
    sig = 0
    for s in t.stride():
        sig = (sig << 2) | (2 if s == 1 else (1 if (s & 15) == 0 else 0))
    return sig


class _MambaSSDScan(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, dt_eff, A, B_in, C_in, D, initial_states, chunk_size: int):
        matmul_mode = mamba_ssd_matmul_mode()
        with _scoped_tf32(matmul_mode == "tf32"):
            return _MambaSSDScan._forward_impl(
                ctx, x, dt_eff, A, B_in, C_in, D, initial_states, chunk_size, matmul_mode
            )

    @staticmethod
    def _forward_impl(ctx, x, dt_eff, A, B_in, C_in, D, initial_states, chunk_size: int, matmul_mode: str):
        gemm_dtype = torch.bfloat16 if matmul_mode == "bf16" else torch.float32
        matmul_mode_code = _MATMUL_MODE_CODE[matmul_mode]
        batch, length, heads, head_dim = x.shape
        groups, state_size = B_in.shape[2], B_in.shape[3]
        hpg = heads // groups
        chunks = triton.cdiv(length, chunk_size)
        bcg = batch * chunks * groups
        bch = batch * chunks * heads
        block_l = min(32, chunk_size)
        block_m = min(64, chunk_size)
        block_p = triton.next_power_of_2(head_dim)
        block_n = triton.next_power_of_2(state_size)

        # Triton kernels index x, dt_eff, B_in, and C_in with full outer strides while specializing unit inner stride.
        x_c = x if x.stride(-1) == 1 else x.contiguous()
        dt_c = dt_eff if dt_eff.stride(-1) == 1 else dt_eff.contiguous()
        A_c = A.float().contiguous()
        B_c = B_in if B_in.stride(-1) == 1 else B_in.contiguous()
        C_c = C_in if C_in.stride(-1) == 1 else C_in.contiguous()
        D_c = D.float().contiguous()
        init_c = initial_states.float().contiguous() if initial_states is not None else None

        dev_idx = x.device.index if x.device.index is not None else torch.cuda.current_device()
        x_sig = _stride_sig(x_c)
        dt_sig = _stride_sig(dt_c)
        bc_sig = (_stride_sig(B_c), _stride_sig(C_c))
        dA_cs = torch.empty((batch, heads, chunks, chunk_size), device=x.device, dtype=torch.float64)
        u_h = torch.empty((batch, chunks, heads, chunk_size, head_dim), device=x.device, dtype=gemm_dtype)
        u_dec_g = torch.empty((batch, chunks, groups, chunk_size, hpg, head_dim), device=x.device, dtype=gemm_dtype)
        launch_triton_fast(
            _prep_fwd_kernel,
            (batch, chunks, heads),
            (x_c.dtype, dt_c.dtype, gemm_dtype, head_dim, chunk_size, hpg, block_l, block_p, x_sig, dt_sig),
            (
                x_c,
                dt_c,
                A_c,
                dA_cs,
                u_h,
                u_dec_g,
                length,
                head_dim,
                x_c.stride(0),
                x_c.stride(1),
                x_c.stride(2),
                x_c.stride(3),
                dt_c.stride(0),
                dt_c.stride(1),
                dt_c.stride(2),
                dA_cs.stride(0),
                dA_cs.stride(1),
                dA_cs.stride(2),
                dA_cs.stride(3),
                u_h.stride(0),
                u_h.stride(1),
                u_h.stride(2),
                u_h.stride(3),
                u_h.stride(4),
                u_dec_g.stride(0),
                u_dec_g.stride(1),
                u_dec_g.stride(2),
                u_dec_g.stride(3),
                u_dec_g.stride(4),
                u_dec_g.stride(5),
            ),
            {"CHUNK_SIZE": chunk_size, "HPG": hpg, "BLOCK_L": block_l, "BLOCK_P": block_p},
            device_index=dev_idx,
            tensor_count=6,
        )

        B_g = torch.empty((batch, chunks, groups, chunk_size, state_size), device=x.device, dtype=gemm_dtype)
        C_g = torch.empty_like(B_g)
        launch_triton_fast(
            _pack_bc_kernel,
            (batch, chunks, groups * (chunk_size // block_l)),
            (B_c.dtype, C_c.dtype, gemm_dtype, state_size, chunk_size, block_l, block_n, bc_sig),
            (
                B_c,
                C_c,
                B_g,
                C_g,
                length,
                state_size,
                B_c.stride(0),
                B_c.stride(1),
                B_c.stride(2),
                B_c.stride(3),
                C_c.stride(0),
                C_c.stride(1),
                C_c.stride(2),
                C_c.stride(3),
                B_g.stride(0),
                B_g.stride(1),
                B_g.stride(2),
                B_g.stride(3),
                B_g.stride(4),
            ),
            {"CHUNK_SIZE": chunk_size, "BLOCK_L": block_l, "BLOCK_N": block_n},
            device_index=dev_idx,
            tensor_count=4,
        )

        B_g_3d = B_g.view(bcg, chunk_size, state_size)
        C_g_3d = C_g.view(bcg, chunk_size, state_size)

        G_cb = torch.bmm(C_g_3d, B_g_3d.transpose(1, 2)).view(batch, chunks, groups, chunk_size, chunk_size)
        states_g = _bmm_out_fp32(B_g_3d.transpose(1, 2), u_dec_g.view(bcg, chunk_size, hpg * head_dim)).view(
            batch, chunks, groups, state_size, hpg, head_dim
        )

        prev_states_g = torch.empty(states_g.shape, device=x.device, dtype=gemm_dtype)
        final_state = torch.empty((batch, heads, head_dim, state_size), device=x.device, dtype=torch.float32)
        block_n_sp = min(8, block_n)
        has_init = init_c is not None
        launch_triton_fast(
            _state_passing_fwd_kernel,
            (batch, heads, triton.cdiv(state_size, block_n_sp)),
            (has_init, gemm_dtype, state_size, head_dim, chunk_size, hpg, block_n_sp, block_p),
            (
                states_g,
                dA_cs,
                init_c if has_init else final_state,
                prev_states_g,
                final_state,
                chunks,
                state_size,
                head_dim,
                states_g.stride(0),
                states_g.stride(1),
                states_g.stride(2),
                states_g.stride(3),
                states_g.stride(4),
                states_g.stride(5),
                dA_cs.stride(0),
                dA_cs.stride(1),
                dA_cs.stride(2),
                dA_cs.stride(3),
                init_c.stride(0) if has_init else 0,
                init_c.stride(1) if has_init else 0,
                init_c.stride(2) if has_init else 0,
                init_c.stride(3) if has_init else 0,
                final_state.stride(0),
                final_state.stride(1),
                final_state.stride(2),
                final_state.stride(3),
            ),
            {"HAS_INIT": has_init, "CHUNK_SIZE": chunk_size, "HPG": hpg, "BLOCK_N": block_n_sp, "BLOCK_P": block_p},
            device_index=dev_idx,
            tensor_count=5,
        )
        del states_g

        y_off_noexp = torch.bmm(C_g_3d, prev_states_g.view(bcg, state_size, hpg * head_dim)).view(
            batch, chunks, groups, chunk_size, hpg, head_dim
        )

        y = torch.empty((batch, length, heads, head_dim), device=x.device, dtype=torch.float32)
        if chunk_size >= 16 and head_dim >= 16:
            block_l_f = min(64, chunk_size)
            block_s_f = min(32, chunk_size)
            launch_triton_fast(
                _fused_y_diag_combine_kernel,
                (batch, chunks, heads * (chunk_size // block_l_f)),
                (
                    x_c.dtype,
                    gemm_dtype,
                    matmul_mode_code,
                    head_dim,
                    chunk_size,
                    hpg,
                    block_l_f,
                    block_s_f,
                    block_p,
                    x_sig,
                ),
                (
                    G_cb,
                    dA_cs,
                    u_h,
                    y_off_noexp,
                    x_c,
                    D_c,
                    y,
                    length,
                    head_dim,
                    G_cb.stride(0),
                    G_cb.stride(1),
                    G_cb.stride(2),
                    G_cb.stride(3),
                    G_cb.stride(4),
                    dA_cs.stride(0),
                    dA_cs.stride(1),
                    dA_cs.stride(2),
                    dA_cs.stride(3),
                    u_h.stride(0),
                    u_h.stride(1),
                    u_h.stride(2),
                    u_h.stride(3),
                    u_h.stride(4),
                    y_off_noexp.stride(0),
                    y_off_noexp.stride(1),
                    y_off_noexp.stride(2),
                    y_off_noexp.stride(3),
                    y_off_noexp.stride(4),
                    y_off_noexp.stride(5),
                    x_c.stride(0),
                    x_c.stride(1),
                    x_c.stride(2),
                    x_c.stride(3),
                    y.stride(0),
                    y.stride(1),
                    y.stride(2),
                    y.stride(3),
                ),
                {
                    "CHUNK_SIZE": chunk_size,
                    "HPG": hpg,
                    "BLOCK_L": block_l_f,
                    "BLOCK_S": block_s_f,
                    "BLOCK_P": block_p,
                    "MATMUL_MODE": matmul_mode_code,
                    "num_warps": 4,
                },
                device_index=dev_idx,
                tensor_count=7,
            )
        else:
            M = torch.empty((batch, chunks, heads, chunk_size, chunk_size), device=x.device, dtype=gemm_dtype)
            num_m = chunk_size // block_m
            launch_triton_fast(
                _build_decay_mask_kernel,
                (batch, chunks, heads * num_m * num_m),
                (gemm_dtype, chunk_size, hpg, block_m),
                (
                    G_cb,
                    dA_cs,
                    M,
                    G_cb.stride(0),
                    G_cb.stride(1),
                    G_cb.stride(2),
                    G_cb.stride(3),
                    G_cb.stride(4),
                    dA_cs.stride(0),
                    dA_cs.stride(1),
                    dA_cs.stride(2),
                    dA_cs.stride(3),
                    M.stride(0),
                    M.stride(1),
                    M.stride(2),
                    M.stride(3),
                    M.stride(4),
                ),
                {"CHUNK_SIZE": chunk_size, "HPG": hpg, "BLOCK_L": block_m, "BLOCK_S": block_m},
                device_index=dev_idx,
                tensor_count=3,
            )
            y_diag = _bmm_out_fp32(M.view(bch, chunk_size, chunk_size), u_h.view(bch, chunk_size, head_dim)).view(
                batch, chunks, heads, chunk_size, head_dim
            )
            del M

            launch_triton_fast(
                _combine_y_kernel,
                (batch, chunks, heads * (chunk_size // block_l)),
                (x_c.dtype, gemm_dtype, head_dim, chunk_size, hpg, block_l, block_p, x_sig),
                (
                    y_diag,
                    y_off_noexp,
                    dA_cs,
                    x_c,
                    D_c,
                    y,
                    length,
                    head_dim,
                    y_diag.stride(0),
                    y_diag.stride(1),
                    y_diag.stride(2),
                    y_diag.stride(3),
                    y_diag.stride(4),
                    y_off_noexp.stride(0),
                    y_off_noexp.stride(1),
                    y_off_noexp.stride(2),
                    y_off_noexp.stride(3),
                    y_off_noexp.stride(4),
                    y_off_noexp.stride(5),
                    dA_cs.stride(0),
                    dA_cs.stride(1),
                    dA_cs.stride(2),
                    dA_cs.stride(3),
                    x_c.stride(0),
                    x_c.stride(1),
                    x_c.stride(2),
                    x_c.stride(3),
                    y.stride(0),
                    y.stride(1),
                    y.stride(2),
                    y.stride(3),
                ),
                {"CHUNK_SIZE": chunk_size, "HPG": hpg, "BLOCK_L": block_l, "BLOCK_P": block_p},
                device_index=dev_idx,
                tensor_count=6,
            )

        # Drop u_h, u_dec_g, and y_off_noexp on large token counts (-1.03 GiB/layer at 4096x11) and recompute them
        # cheaply in backward (~0.22 ms/layer) so Adaptive GC can uncheckpoint many more full layers; keep them saved
        # on small token counts (< 8192) where VRAM is plentiful and extra kernel launches hurt host-bound latency.
        save_intermediates = (batch * length) < 8192
        if save_intermediates:
            ctx.save_for_backward(x_c, dt_c, A_c, D_c, dA_cs, B_g, C_g, G_cb, prev_states_g, u_h, u_dec_g, y_off_noexp)
        else:
            del u_h, u_dec_g, y_off_noexp
            ctx.save_for_backward(x_c, dt_c, A_c, D_c, dA_cs, B_g, C_g, G_cb, prev_states_g)
        ctx.save_intermediates = save_intermediates
        ctx.chunk_size = chunk_size
        ctx.matmul_mode = matmul_mode
        ctx.has_init = initial_states is not None
        ctx.in_dtypes = (
            x.dtype,
            B_in.dtype,
            C_in.dtype,
            initial_states.dtype if initial_states is not None else None,
            A.dtype,
            D.dtype,
        )
        return y, final_state

    @staticmethod
    def backward(ctx, dy, dfinal_state):
        matmul_mode = ctx.matmul_mode
        with torch.amp.autocast("cuda", enabled=False), _scoped_tf32(matmul_mode == "tf32"):
            return _MambaSSDScan._backward_impl(ctx, dy, dfinal_state, matmul_mode)

    @staticmethod
    def _backward_impl(ctx, dy, dfinal_state, matmul_mode: str):
        if ctx.save_intermediates:
            x_c, dt_c, A_c, D_c, dA_cs, B_g, C_g, G_cb, prev_states_g, u_h, u_dec_g, y_off_noexp = ctx.saved_tensors
        else:
            x_c, dt_c, A_c, D_c, dA_cs, B_g, C_g, G_cb, prev_states_g = ctx.saved_tensors
            u_h = u_dec_g = y_off_noexp = None
        gemm_dtype = torch.bfloat16 if matmul_mode == "bf16" else torch.float32
        matmul_mode_code = _MATMUL_MODE_CODE[matmul_mode]
        chunk_size = ctx.chunk_size
        batch, length, heads, head_dim = x_c.shape
        groups, state_size = B_g.shape[2], B_g.shape[4]
        hpg = heads // groups
        chunks = B_g.shape[1]
        bcg = batch * chunks * groups
        bch = batch * chunks * heads
        block_l = min(32, chunk_size)
        block_m = min(64, chunk_size)
        block_p = triton.next_power_of_2(head_dim)
        block_n = triton.next_power_of_2(state_size)

        dy_c = dy if (dy.dtype == torch.float32 and dy.stride(-1) == 1) else dy.float().contiguous()
        has_dfinal = dfinal_state is not None
        dfinal_c = dfinal_state.float().contiguous() if has_dfinal else x_c

        B_g_3d = B_g.view(bcg, chunk_size, state_size)
        C_g_3d = C_g.view(bcg, chunk_size, state_size)

        dev_idx = x_c.device.index if x_c.device.index is not None else torch.cuda.current_device()
        x_sig = _stride_sig(x_c)
        dy_sig = _stride_sig(dy_c)
        dt_sig = _stride_sig(dt_c)
        if y_off_noexp is None:
            y_off_noexp = torch.bmm(C_g_3d, prev_states_g.view(bcg, state_size, hpg * head_dim)).view(
                batch, chunks, groups, chunk_size, hpg, head_dim
            )
        dy_h = torch.empty((batch, chunks, heads, chunk_size, head_dim), device=x_c.device, dtype=gemm_dtype)
        dy_exp_g = torch.empty((batch, chunks, groups, chunk_size, hpg, head_dim), device=x_c.device, dtype=gemm_dtype)
        ddA_yoff = torch.empty((batch, heads, chunks, chunk_size), device=x_c.device, dtype=torch.float32)
        num_lb = chunk_size // block_l
        dD_parts = torch.empty((batch, heads, chunks, num_lb), device=x_c.device, dtype=torch.float32)
        launch_triton_fast(
            _prep_bwd_dy_kernel,
            (batch, chunks, heads * num_lb),
            (dy_c.dtype, x_c.dtype, gemm_dtype, head_dim, chunk_size, hpg, block_l, block_p, dy_sig, x_sig),
            (
                dy_c,
                x_c,
                y_off_noexp,
                dA_cs,
                dy_h,
                dy_exp_g,
                ddA_yoff,
                dD_parts,
                length,
                head_dim,
                dy_c.stride(0),
                dy_c.stride(1),
                dy_c.stride(2),
                dy_c.stride(3),
                x_c.stride(0),
                x_c.stride(1),
                x_c.stride(2),
                x_c.stride(3),
                y_off_noexp.stride(0),
                y_off_noexp.stride(1),
                y_off_noexp.stride(2),
                y_off_noexp.stride(3),
                y_off_noexp.stride(4),
                y_off_noexp.stride(5),
                dA_cs.stride(0),
                dA_cs.stride(1),
                dA_cs.stride(2),
                dA_cs.stride(3),
                dy_h.stride(0),
                dy_h.stride(1),
                dy_h.stride(2),
                dy_h.stride(3),
                dy_h.stride(4),
                dy_exp_g.stride(0),
                dy_exp_g.stride(1),
                dy_exp_g.stride(2),
                dy_exp_g.stride(3),
                dy_exp_g.stride(4),
                dy_exp_g.stride(5),
                ddA_yoff.stride(0),
                ddA_yoff.stride(1),
                ddA_yoff.stride(2),
                ddA_yoff.stride(3),
                dD_parts.stride(0),
                dD_parts.stride(1),
                dD_parts.stride(2),
                dD_parts.stride(3),
            ),
            {"CHUNK_SIZE": chunk_size, "HPG": hpg, "BLOCK_L": block_l, "BLOCK_P": block_p},
            device_index=dev_idx,
            tensor_count=8,
        )
        dD = dD_parts.sum(dim=(0, 2, 3))
        del y_off_noexp

        dy_exp_3d = dy_exp_g.view(bcg, chunk_size, hpg * head_dim)
        dprev_g = _bmm_out_fp32(C_g_3d.transpose(1, 2), dy_exp_3d).view(
            batch, chunks, groups, state_size, hpg, head_dim
        )

        dstates_g = torch.empty_like(prev_states_g)
        block_n_sp = min(8, block_n)
        num_nb = triton.cdiv(state_size, block_n_sp)
        ddA_end_parts = torch.empty((batch, heads, chunks, num_nb), device=x_c.device, dtype=torch.float32)
        dinit = (
            torch.empty((batch, heads, head_dim, state_size), device=x_c.device, dtype=torch.float32)
            if ctx.has_init
            else None
        )
        launch_triton_fast(
            _state_passing_bwd_kernel,
            (batch, heads, num_nb),
            (
                dfinal_c.dtype,
                gemm_dtype,
                has_dfinal,
                ctx.has_init,
                state_size,
                head_dim,
                chunk_size,
                hpg,
                block_n_sp,
                block_p,
            ),
            (
                dprev_g,
                prev_states_g,
                dA_cs,
                dfinal_c,
                dstates_g,
                ddA_end_parts,
                dinit if dinit is not None else dprev_g,
                chunks,
                state_size,
                head_dim,
                dprev_g.stride(0),
                dprev_g.stride(1),
                dprev_g.stride(2),
                dprev_g.stride(3),
                dprev_g.stride(4),
                dprev_g.stride(5),
                dA_cs.stride(0),
                dA_cs.stride(1),
                dA_cs.stride(2),
                dA_cs.stride(3),
                dfinal_c.stride(0) if has_dfinal else 0,
                dfinal_c.stride(1) if has_dfinal else 0,
                dfinal_c.stride(2) if has_dfinal else 0,
                dfinal_c.stride(3) if has_dfinal else 0,
                ddA_end_parts.stride(0),
                ddA_end_parts.stride(1),
                ddA_end_parts.stride(2),
                ddA_end_parts.stride(3),
                dinit.stride(0) if dinit is not None else 0,
                dinit.stride(1) if dinit is not None else 0,
                dinit.stride(2) if dinit is not None else 0,
                dinit.stride(3) if dinit is not None else 0,
            ),
            {
                "HAS_DFINAL": has_dfinal,
                "HAS_DINIT": ctx.has_init,
                "CHUNK_SIZE": chunk_size,
                "HPG": hpg,
                "BLOCK_N": block_n_sp,
                "BLOCK_P": block_p,
            },
            device_index=dev_idx,
            tensor_count=7,
        )
        ddA_end = ddA_end_parts.sum(dim=-1)
        del dprev_g

        dstates_3d = dstates_g.view(bcg, state_size, hpg * head_dim)
        du_state_noexp = torch.bmm(B_g_3d, dstates_3d).view(batch, chunks, groups, chunk_size, hpg, head_dim)

        num_lm = chunk_size // block_m
        dy_h_3d = dy_h.view(bch, chunk_size, head_dim)
        use_fused_diag = chunk_size >= 16 and head_dim >= 16
        du_diag = None
        if not use_fused_diag:
            M = torch.empty((batch, chunks, heads, chunk_size, chunk_size), device=x_c.device, dtype=gemm_dtype)
            launch_triton_fast(
                _build_decay_mask_kernel,
                (batch, chunks, heads * num_lm * num_lm),
                (gemm_dtype, chunk_size, hpg, block_m),
                (
                    G_cb,
                    dA_cs,
                    M,
                    G_cb.stride(0),
                    G_cb.stride(1),
                    G_cb.stride(2),
                    G_cb.stride(3),
                    G_cb.stride(4),
                    dA_cs.stride(0),
                    dA_cs.stride(1),
                    dA_cs.stride(2),
                    dA_cs.stride(3),
                    M.stride(0),
                    M.stride(1),
                    M.stride(2),
                    M.stride(3),
                    M.stride(4),
                ),
                {"CHUNK_SIZE": chunk_size, "HPG": hpg, "BLOCK_L": block_m, "BLOCK_S": block_m},
                device_index=dev_idx,
                tensor_count=3,
            )
            du_diag = _bmm_out_fp32(M.view(bch, chunk_size, chunk_size).transpose(1, 2), dy_h_3d).view(
                batch, chunks, heads, chunk_size, head_dim
            )
            del M

        if u_h is None or u_dec_g is None:
            u_h = torch.empty((batch, chunks, heads, chunk_size, head_dim), device=x_c.device, dtype=gemm_dtype)
            u_dec_g = torch.empty(
                (batch, chunks, groups, chunk_size, hpg, head_dim), device=x_c.device, dtype=gemm_dtype
            )
            dA_cs_tmp = torch.empty_like(dA_cs)
            launch_triton_fast(
                _prep_fwd_kernel,
                (batch, chunks, heads),
                (x_c.dtype, dt_c.dtype, gemm_dtype, head_dim, chunk_size, hpg, block_l, block_p, x_sig, dt_sig),
                (
                    x_c,
                    dt_c,
                    A_c,
                    dA_cs_tmp,
                    u_h,
                    u_dec_g,
                    length,
                    head_dim,
                    x_c.stride(0),
                    x_c.stride(1),
                    x_c.stride(2),
                    x_c.stride(3),
                    dt_c.stride(0),
                    dt_c.stride(1),
                    dt_c.stride(2),
                    dA_cs_tmp.stride(0),
                    dA_cs_tmp.stride(1),
                    dA_cs_tmp.stride(2),
                    dA_cs_tmp.stride(3),
                    u_h.stride(0),
                    u_h.stride(1),
                    u_h.stride(2),
                    u_h.stride(3),
                    u_h.stride(4),
                    u_dec_g.stride(0),
                    u_dec_g.stride(1),
                    u_dec_g.stride(2),
                    u_dec_g.stride(3),
                    u_dec_g.stride(4),
                    u_dec_g.stride(5),
                ),
                {"CHUNK_SIZE": chunk_size, "HPG": hpg, "BLOCK_L": block_l, "BLOCK_P": block_p},
                device_index=dev_idx,
                tensor_count=6,
            )
            del dA_cs_tmp

        dM_raw = torch.bmm(dy_h_3d, u_h.view(bch, chunk_size, head_dim).transpose(1, 2)).view(
            batch, chunks, heads, chunk_size, chunk_size
        )
        del u_h
        dCB_g = torch.empty_like(G_cb)
        ddA_row_parts = torch.empty((batch, heads, chunks, chunk_size, num_lm), device=x_c.device, dtype=torch.float32)
        ddA_col_parts = torch.empty((batch, heads, chunks, chunk_size, num_lm), device=x_c.device, dtype=torch.float32)
        launch_triton_fast(
            _dM_to_dCB_ddA_kernel,
            (batch, chunks, groups * num_lm * num_lm),
            (gemm_dtype, chunk_size, hpg, block_m),
            (
                dM_raw,
                G_cb,
                dA_cs,
                dCB_g,
                ddA_row_parts,
                ddA_col_parts,
                dM_raw.stride(0),
                dM_raw.stride(1),
                dM_raw.stride(2),
                dM_raw.stride(3),
                dM_raw.stride(4),
                G_cb.stride(0),
                G_cb.stride(1),
                G_cb.stride(2),
                G_cb.stride(3),
                G_cb.stride(4),
                dA_cs.stride(0),
                dA_cs.stride(1),
                dA_cs.stride(2),
                dA_cs.stride(3),
                ddA_row_parts.stride(0),
                ddA_row_parts.stride(1),
                ddA_row_parts.stride(2),
                ddA_row_parts.stride(3),
                ddA_row_parts.stride(4),
                ddA_col_parts.stride(0),
                ddA_col_parts.stride(1),
                ddA_col_parts.stride(2),
                ddA_col_parts.stride(3),
                ddA_col_parts.stride(4),
            ),
            {"CHUNK_SIZE": chunk_size, "HPG": hpg, "BLOCK_L": block_m, "BLOCK_S": block_m},
            device_index=dev_idx,
            tensor_count=6,
        )
        del dM_raw
        ddA_diag_row = ddA_row_parts.sum(dim=-1)
        ddA_diag_col = ddA_col_parts.sum(dim=-1)

        dCB_3d = dCB_g.view(bcg, chunk_size, chunk_size)
        dC_g = torch.bmm(dy_exp_3d, prev_states_g.view(bcg, state_size, hpg * head_dim).transpose(1, 2))
        dC_g.baddbmm_(dCB_3d, B_g_3d)

        dB_g = torch.bmm(u_dec_g.view(bcg, chunk_size, hpg * head_dim), dstates_3d.transpose(1, 2))
        dB_g.baddbmm_(dCB_3d.transpose(1, 2), C_g_3d)

        x_dt, b_dt, c_dt, init_dt, a_dt, d_dt = ctx.in_dtypes
        dB = torch.empty((batch, length, groups, state_size), device=x_c.device, dtype=b_dt)
        dC = torch.empty((batch, length, groups, state_size), device=x_c.device, dtype=c_dt)
        dB_g_5d = dB_g.view(batch, chunks, groups, chunk_size, state_size)
        dC_g_5d = dC_g.view(batch, chunks, groups, chunk_size, state_size)
        launch_triton_fast(
            _unpack_dbc_kernel,
            (batch, chunks, groups * (chunk_size // block_l)),
            (gemm_dtype, b_dt, c_dt, state_size, chunk_size, block_l, block_n),
            (
                dB_g_5d,
                dC_g_5d,
                dB,
                dC,
                length,
                state_size,
                dB_g_5d.stride(0),
                dB_g_5d.stride(1),
                dB_g_5d.stride(2),
                dB_g_5d.stride(3),
                dB_g_5d.stride(4),
                dB.stride(0),
                dB.stride(1),
                dB.stride(2),
                dB.stride(3),
            ),
            {"CHUNK_SIZE": chunk_size, "BLOCK_L": block_l, "BLOCK_N": block_n},
            device_index=dev_idx,
            tensor_count=4,
        )

        dx = torch.empty((batch, length, heads, head_dim), device=x_c.device, dtype=x_dt)
        ddt = torch.empty((batch, length, heads), device=x_c.device, dtype=torch.float32)
        ddA_state = torch.empty((batch, heads, chunks, chunk_size), device=x_c.device, dtype=torch.float32)
        if use_fused_diag:
            block_s_f = min(32, chunk_size)
            block_l_f = min(32, chunk_size)
            launch_triton_fast(
                _fused_du_dx_state_ddA_kernel,
                (batch, chunks, heads * (chunk_size // block_s_f)),
                (
                    x_c.dtype,
                    dy_c.dtype,
                    dt_c.dtype,
                    dx.dtype,
                    gemm_dtype,
                    matmul_mode_code,
                    head_dim,
                    chunk_size,
                    hpg,
                    block_s_f,
                    block_l_f,
                    block_p,
                    x_sig,
                    dy_sig,
                    dt_sig,
                ),
                (
                    G_cb,
                    dA_cs,
                    dy_h,
                    du_state_noexp,
                    x_c,
                    dy_c,
                    dt_c,
                    D_c,
                    dx,
                    ddt,
                    ddA_state,
                    length,
                    head_dim,
                    G_cb.stride(0),
                    G_cb.stride(1),
                    G_cb.stride(2),
                    G_cb.stride(3),
                    G_cb.stride(4),
                    dA_cs.stride(0),
                    dA_cs.stride(1),
                    dA_cs.stride(2),
                    dA_cs.stride(3),
                    dy_h.stride(0),
                    dy_h.stride(1),
                    dy_h.stride(2),
                    dy_h.stride(3),
                    dy_h.stride(4),
                    du_state_noexp.stride(0),
                    du_state_noexp.stride(1),
                    du_state_noexp.stride(2),
                    du_state_noexp.stride(3),
                    du_state_noexp.stride(4),
                    du_state_noexp.stride(5),
                    x_c.stride(0),
                    x_c.stride(1),
                    x_c.stride(2),
                    x_c.stride(3),
                    dy_c.stride(0),
                    dy_c.stride(1),
                    dy_c.stride(2),
                    dy_c.stride(3),
                    dt_c.stride(0),
                    dt_c.stride(1),
                    dt_c.stride(2),
                    dx.stride(0),
                    dx.stride(1),
                    dx.stride(2),
                    dx.stride(3),
                    ddt.stride(0),
                    ddt.stride(1),
                    ddt.stride(2),
                ),
                {
                    "CHUNK_SIZE": chunk_size,
                    "HPG": hpg,
                    "BLOCK_S": block_s_f,
                    "BLOCK_L": block_l_f,
                    "BLOCK_P": block_p,
                    "MATMUL_MODE": matmul_mode_code,
                    "num_warps": 4,
                },
                device_index=dev_idx,
                tensor_count=11,
            )
        else:
            assert du_diag is not None
            launch_triton_fast(
                _bwd_dx_state_ddA_kernel,
                (batch, chunks, heads * num_lb),
                (
                    x_c.dtype,
                    dy_c.dtype,
                    dt_c.dtype,
                    dx.dtype,
                    gemm_dtype,
                    head_dim,
                    chunk_size,
                    hpg,
                    block_l,
                    block_p,
                    x_sig,
                    dy_sig,
                    dt_sig,
                ),
                (
                    du_diag,
                    du_state_noexp,
                    x_c,
                    dy_c,
                    dt_c,
                    D_c,
                    dA_cs,
                    dx,
                    ddt,
                    ddA_state,
                    length,
                    head_dim,
                    du_diag.stride(0),
                    du_diag.stride(1),
                    du_diag.stride(2),
                    du_diag.stride(3),
                    du_diag.stride(4),
                    du_state_noexp.stride(0),
                    du_state_noexp.stride(1),
                    du_state_noexp.stride(2),
                    du_state_noexp.stride(3),
                    du_state_noexp.stride(4),
                    du_state_noexp.stride(5),
                    x_c.stride(0),
                    x_c.stride(1),
                    x_c.stride(2),
                    x_c.stride(3),
                    dy_c.stride(0),
                    dy_c.stride(1),
                    dy_c.stride(2),
                    dy_c.stride(3),
                    dt_c.stride(0),
                    dt_c.stride(1),
                    dt_c.stride(2),
                    dA_cs.stride(0),
                    dA_cs.stride(1),
                    dA_cs.stride(2),
                    dA_cs.stride(3),
                    dx.stride(0),
                    dx.stride(1),
                    dx.stride(2),
                    dx.stride(3),
                    ddt.stride(0),
                    ddt.stride(1),
                    ddt.stride(2),
                ),
                {"CHUNK_SIZE": chunk_size, "HPG": hpg, "BLOCK_L": block_l, "BLOCK_P": block_p},
                device_index=dev_idx,
                tensor_count=10,
            )

        dA_parts = torch.empty((batch, heads, chunks), device=x_c.device, dtype=torch.float32)
        launch_triton_fast(
            _bwd_ddA_rev_cumsum_kernel,
            (batch, heads, chunks),
            (dt_c.dtype, chunk_size, dt_sig),
            (
                ddA_yoff,
                ddA_state,
                ddA_diag_row,
                ddA_diag_col,
                ddA_end,
                dt_c,
                A_c,
                ddt,
                dA_parts,
                length,
                dA_cs.stride(0),
                dA_cs.stride(1),
                dA_cs.stride(2),
                dA_cs.stride(3),
                ddA_end.stride(0),
                ddA_end.stride(1),
                ddA_end.stride(2),
                dt_c.stride(0),
                dt_c.stride(1),
                dt_c.stride(2),
                ddt.stride(0),
                ddt.stride(1),
                ddt.stride(2),
                dA_parts.stride(0),
                dA_parts.stride(1),
                dA_parts.stride(2),
            ),
            {"CHUNK_SIZE": chunk_size},
            device_index=dev_idx,
            tensor_count=9,
        )
        dA = dA_parts.sum(dim=(0, 2))

        return (
            dx,
            ddt,
            dA.to(a_dt),
            dB,
            dC,
            dD.to(d_dt),
            dinit.to(init_dt) if dinit is not None else None,
            None,
        )


def mamba_ssd_chunk_scan(
    hidden_states: torch.Tensor,
    dt: torch.Tensor,
    A: torch.Tensor,
    B: torch.Tensor,
    C: torch.Tensor,
    chunk_size: int,
    D: torch.Tensor,
    dt_bias: torch.Tensor,
    initial_states: torch.Tensor | None,
    dt_softplus: bool,
    dt_limit: tuple[float, float],
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact-fp32 CUDA SSD chunk scan with grouped B/C; raises loudly on unsupported shapes/dtypes or active autocast."""
    validate_mamba_ssd_inputs(hidden_states, dt, A, B, C, chunk_size, D, dt_bias, initial_states)
    batch, length, heads, head_dim = hidden_states.shape
    state_size = B.shape[3]
    if batch == 0 or length == 0:
        empty_y = torch.empty((batch, length, heads, head_dim), device=hidden_states.device, dtype=torch.float32)
        if initial_states is not None:
            return empty_y, initial_states.float()
        return empty_y, torch.zeros(
            (batch, heads, head_dim, state_size), device=hidden_states.device, dtype=torch.float32
        )

    dt_eff = dt + dt_bias.to(dt.dtype)
    if dt_softplus:
        dt_eff = F.softplus(dt_eff)
    dt_eff = torch.clamp(dt_eff, min=dt_limit[0], max=dt_limit[1]).float()
    return _MambaSSDScan.apply(hidden_states, dt_eff, A, B, C, D, initial_states, chunk_size)


def mamba_ssd_compiled_kernel_counts() -> dict[str, int]:
    """Number of compiled Triton binaries per SSD kernel across devices (for warmup/no-recompile checks)."""
    kernels = (
        _prep_fwd_kernel,
        _pack_bc_kernel,
        _unpack_dbc_kernel,
        _state_passing_fwd_kernel,
        _build_decay_mask_kernel,
        _combine_y_kernel,
        _fused_y_diag_combine_kernel,
        _prep_bwd_dy_kernel,
        _state_passing_bwd_kernel,
        _dM_to_dCB_ddA_kernel,
        _bwd_dx_state_ddA_kernel,
        _fused_du_dx_state_ddA_kernel,
        _bwd_ddA_rev_cumsum_kernel,
    )
    return {kernel.__name__: sum(len(entry[0]) for entry in kernel.device_caches.values()) for kernel in kernels}


def warm_mamba_ssd_kernels(
    device: torch.device,
    dtype: torch.dtype,
    heads: int,
    head_dim: int,
    groups: int,
    state_size: int,
    chunk_size: int,
) -> None:
    """Compile all forward and backward Triton SSD kernels once before the first training step."""
    if device.type != "cuda" or dtype not in _SUPPORTED_INPUT_DTYPES:
        return
    with torch.inference_mode(False), torch.enable_grad(), torch.amp.autocast("cuda", enabled=False):
        for has_init, grad_final in ((False, False), (False, True), (True, True)):
            x = torch.zeros((1, chunk_size, heads, head_dim), device=device, dtype=dtype, requires_grad=True)
            dt = torch.zeros((1, chunk_size, heads), device=device, dtype=dtype, requires_grad=True)
            A = -torch.ones((heads,), device=device, dtype=torch.float32, requires_grad=True)
            B = torch.zeros((1, chunk_size, groups, state_size), device=device, dtype=dtype, requires_grad=True)
            C = torch.zeros((1, chunk_size, groups, state_size), device=device, dtype=dtype, requires_grad=True)
            D = torch.zeros((heads,), device=device, dtype=torch.float32, requires_grad=True)
            dt_bias = torch.zeros((heads,), device=device, dtype=torch.float32, requires_grad=True)
            init = (
                torch.zeros((1, heads, head_dim, state_size), device=device, dtype=torch.float32, requires_grad=True)
                if has_init
                else None
            )
            y, fs = mamba_ssd_chunk_scan(x, dt, A, B, C, chunk_size, D, dt_bias, init, True, (0.0, float("inf")))
            loss = y.sum() + (fs.sum() if grad_final else 0.0)
            targets = (x, dt, A, B, C, D, dt_bias) + ((init,) if has_init else ())
            torch.autograd.grad(loss, targets)
