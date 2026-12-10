"""Fused vectorized Triton last-dim zero-padding for DeepEP wire alignment (``HALO_DEEPEP_TRITON_PAD``).

Replaces PyTorch's two-pass non-contiguous ``out[..., :H].copy_(t); out[..., H:].zero_()`` (~250 GB/s scalar copy)
with a single coalesced 128-bit vectorized pass (~4 TB/s on Hopper), bit-exact to the two-pass eager path."""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from halo.env import env_flag
from halo.kernels.triton_launch import launch_triton_fast


def uses_deepep_triton_pad() -> bool:
    """Whether DeepEP wire-width zero-padding uses the fused vectorized Triton kernel."""
    return env_flag("HALO_DEEPEP_TRITON_PAD", False)


@triton.jit(do_not_specialize=["num_rows"])
def _pad_last_dim_zero_kernel(
    in_ptr,
    out_ptr,
    num_rows,
    in_row_stride,
    HIDDEN_DIM: tl.constexpr,
    PADDED_DIM: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    if row >= num_rows:
        return
    in_base = in_ptr + row * in_row_stride
    out_base = out_ptr + row * PADDED_DIM
    for d0 in tl.static_range(0, PADDED_DIM, BLOCK_D):
        offs = d0 + tl.arange(0, BLOCK_D)
        val = tl.load(in_base + offs, mask=offs < HIDDEN_DIM, other=0.0)
        tl.store(out_base + offs, val, mask=offs < PADDED_DIM)


def _stride_class(stride: int) -> int:
    return 2 if stride == 1 else (1 if (stride & 15) == 0 else 0)


def pad_last_dim_zero(tensor: torch.Tensor, padded_dim: int) -> torch.Tensor:
    """Zero-pad ``tensor``'s trailing dimension from ``H`` to ``padded_dim`` in one coalesced Triton pass."""
    hidden = tensor.shape[-1]
    if padded_dim == hidden:
        return tensor
    if padded_dim < hidden:
        raise ValueError(f"pad_last_dim_zero requires padded_dim ({padded_dim}) >= hidden ({hidden}).")
    out = tensor.new_empty((*tensor.shape[:-1], padded_dim))
    flat_in = tensor.reshape(-1, hidden)
    num_rows = flat_in.shape[0]
    if num_rows == 0:
        return out
    if not flat_in.is_cuda or flat_in.stride(-1) != 1:
        out[..., :hidden].copy_(tensor)
        out[..., hidden:].zero_()
        return out
    in_row_stride = flat_in.stride(0)
    block_d = min(1024, triton.next_power_of_2(padded_dim))
    dev_idx = flat_in.device.index if flat_in.device.index is not None else torch.cuda.current_device()
    launch_triton_fast(
        _pad_last_dim_zero_kernel,
        (num_rows,),
        (flat_in.dtype, hidden, padded_dim, block_d, _stride_class(in_row_stride)),
        (flat_in, out, num_rows, in_row_stride),
        {"HIDDEN_DIM": hidden, "PADDED_DIM": padded_dim, "BLOCK_D": block_d, "num_warps": 4},
        device_index=dev_idx,
        tensor_count=2,
    )
    return out


def warm_pad_last_dim_zero(device: torch.device, dtype: torch.dtype, hidden: int, padded_dim: int) -> None:
    """Compile the Triton wire-padding binary once before the first dispatch."""
    if device.type != "cuda" or padded_dim <= hidden:
        return
    pad_last_dim_zero(torch.zeros((16, hidden), device=device, dtype=dtype), padded_dim)
