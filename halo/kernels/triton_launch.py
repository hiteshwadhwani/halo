"""Zero-overhead cached C-launcher wrapper for already-compiled Triton ``JITFunction`` kernels.

When ``HALO_FAST_TRITON_LAUNCH=1``, captures Triton's ``CompiledKernel`` on first launch per specialization key and
invokes its native ``CudaLauncher.run`` directly. Falls back to normal ``kernel[grid](*args, **kwargs)`` on any cache
miss, unaligned tensor pointer, or non-CUDA device."""

from __future__ import annotations

from typing import Any

import torch

from halo.env import env_flag

_launcher_cache: dict[tuple, Any] = {}
_get_raw_stream = getattr(torch._C, "_cuda_getCurrentRawStream", None)


def uses_fast_triton_launch() -> bool:
    """Whether hot Triton kernels bypass Python JITFunction dispatch once compiled (default on)."""
    return env_flag("HALO_FAST_TRITON_LAUNCH", True)


def clear_triton_launch_cache() -> None:
    """Clear cached ``CompiledKernel`` launchers (for tests or device resets)."""
    _launcher_cache.clear()


def _pointers_aligned_16(runtime_args: tuple, tensor_count: int | None) -> bool:
    if tensor_count is not None:
        return all(not (runtime_args[i].data_ptr() & 15) for i in range(tensor_count))
    return all(not (isinstance(arg, torch.Tensor) and (arg.data_ptr() & 15)) for arg in runtime_args)


def launch_triton_fast(
    kernel: Any,
    grid: tuple[int, ...],
    cache_key: tuple,
    runtime_args: tuple,
    constexpr_kwargs: dict[str, Any],
    *,
    device_index: int,
    tensor_count: int | None = None,
) -> None:
    """Launch ``kernel`` via Triton's compiled ``CudaLauncher`` when cached and opted in, else via ``kernel[grid]``."""
    if not uses_fast_triton_launch() or not _pointers_aligned_16(runtime_args, tensor_count):
        kernel[grid](*runtime_args, **constexpr_kwargs)
        return

    full_key = (id(kernel), device_index, cache_key)
    entry = _launcher_cache.get(full_key)
    if entry is not None:
        run_fn, fn_handle, packed_meta = entry
        n = len(grid)
        if n == 1:
            gx, gy, gz = int(grid[0]), 1, 1
        elif n == 2:
            gx, gy, gz = int(grid[0]), int(grid[1]), 1
        elif n == 3:
            gx, gy, gz = int(grid[0]), int(grid[1]), int(grid[2])
        else:
            raise ValueError(f"Triton grid must have 1-3 dimensions, got {grid!r}")
        stream = (
            _get_raw_stream(device_index)
            if _get_raw_stream is not None
            else torch.cuda.current_stream(device_index).cuda_stream
        )
        run_fn(gx, gy, gz, stream, fn_handle, packed_meta, None, None, None, *runtime_args)
        return

    compiled = kernel[grid](*runtime_args, **constexpr_kwargs)
    if (
        compiled is not None
        and hasattr(compiled, "run")
        and hasattr(compiled, "function")
        and hasattr(compiled, "packed_metadata")
    ):
        _launcher_cache[full_key] = (compiled.run, compiled.function, compiled.packed_metadata)
