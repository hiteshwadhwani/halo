"""CPU unit tests for the opt-in Nemotron-H Mamba SSD, grouped gated RMSNorm, and bounded/filtered FLCE helpers."""

import pytest
import torch
import transformers.models.nemotron_h.modeling_nemotron_h as nm

from halo.distributed.fsdp import fsdp_forward_prefetch_count, layers_per_shard_group
from halo.distributed.grad_reduce import uses_ep_bucketed_router_sync
from halo.kernels.fp32_out_linear import uses_fast_router_mm
from halo.kernels.gated_rms_norm import (
    fused_gated_rms_norm,
    uses_nemotron_fused_gated_norm,
    validate_gated_rms_norm_inputs,
)
from halo.kernels.grouped_mm import uses_ep_bw_overlap
from halo.kernels.mamba_ssd import mamba_ssd_matmul_mode, uses_mamba_ssd_kernel, validate_mamba_ssd_inputs
from halo.kernels.pad_last_dim import uses_deepep_triton_pad
from halo.kernels.triton_launch import uses_fast_triton_launch
from halo.model_loading.liger.cross_entropy import (
    resolve_flce_chunk_mem_const,
    resolve_flce_target_chunk_rows,
    uses_flce_bounded_filter,
)
from halo.models.families.nemotron_h import _document_chunk_scan, apply_nemotron_h_patches
from halo.models.gradient_checkpointing_plan import uses_adaptive_gc_plan


def test_opt_in_flags_default_on_and_opt_out(monkeypatch):
    monkeypatch.delenv("HALO_MAMBA_SSD_KERNEL", raising=False)
    monkeypatch.delenv("HALO_NEMOTRON_FUSED_GATED_NORM", raising=False)
    monkeypatch.delenv("HALO_FLCE_BOUNDED_FILTER", raising=False)
    monkeypatch.delenv("HALO_FLCE_TARGET_CHUNK_ROWS", raising=False)
    monkeypatch.delenv("HALO_EP_BUCKETED_ROUTER_SYNC", raising=False)
    monkeypatch.delenv("HALO_FAST_TRITON_LAUNCH", raising=False)
    monkeypatch.delenv("HALO_MAMBA_SSD_MATMUL_MODE", raising=False)
    monkeypatch.delenv("HALO_ADAPTIVE_GC_PLAN", raising=False)
    monkeypatch.delenv("HALO_DEEPEP_TRITON_PAD", raising=False)
    monkeypatch.delenv("HALO_FAST_ROUTER_MM", raising=False)
    monkeypatch.delenv("HALO_FSDP_LAYERS_PER_UNIT", raising=False)
    monkeypatch.delenv("HALO_FSDP_FORWARD_PREFETCH", raising=False)
    monkeypatch.delenv("HALO_EP_BW_OVERLAP", raising=False)

    assert uses_mamba_ssd_kernel()
    assert uses_nemotron_fused_gated_norm()
    assert uses_flce_bounded_filter()
    assert uses_ep_bucketed_router_sync()
    assert uses_fast_triton_launch()
    assert resolve_flce_target_chunk_rows() == 2048
    assert mamba_ssd_matmul_mode() == "bf16"
    assert uses_adaptive_gc_plan()
    assert uses_deepep_triton_pad()
    assert uses_fast_router_mm()
    assert layers_per_shard_group(reshard_after_forward=False) == 16
    assert layers_per_shard_group(reshard_after_forward=True) == 1
    assert fsdp_forward_prefetch_count() == 2
    assert not uses_ep_bw_overlap()

    monkeypatch.setenv("HALO_MAMBA_SSD_KERNEL", "0")
    monkeypatch.setenv("HALO_NEMOTRON_FUSED_GATED_NORM", "0")
    monkeypatch.setenv("HALO_FLCE_BOUNDED_FILTER", "0")
    monkeypatch.setenv("HALO_FLCE_TARGET_CHUNK_ROWS", "4096")
    monkeypatch.setenv("HALO_EP_BUCKETED_ROUTER_SYNC", "0")
    monkeypatch.setenv("HALO_FAST_TRITON_LAUNCH", "0")
    monkeypatch.setenv("HALO_MAMBA_SSD_MATMUL_MODE", "fp32")
    monkeypatch.setenv("HALO_ADAPTIVE_GC_PLAN", "0")
    monkeypatch.setenv("HALO_DEEPEP_TRITON_PAD", "0")
    monkeypatch.setenv("HALO_FAST_ROUTER_MM", "0")
    monkeypatch.setenv("HALO_FSDP_LAYERS_PER_UNIT", "2")
    monkeypatch.setenv("HALO_FSDP_FORWARD_PREFETCH", "0")
    monkeypatch.setenv("HALO_EP_BW_OVERLAP", "1")

    assert not uses_mamba_ssd_kernel()
    assert not uses_nemotron_fused_gated_norm()
    assert not uses_flce_bounded_filter()
    assert not uses_ep_bucketed_router_sync()
    assert not uses_fast_triton_launch()
    assert resolve_flce_target_chunk_rows() == 4096
    assert mamba_ssd_matmul_mode() == "fp32"
    assert not uses_adaptive_gc_plan()
    assert not uses_deepep_triton_pad()
    assert not uses_fast_router_mm()
    assert layers_per_shard_group(reshard_after_forward=False) == 2
    assert fsdp_forward_prefetch_count() == 0
    assert uses_ep_bw_overlap()


def test_mamba_ssd_cpu_fallback_and_loud_validation(monkeypatch):
    monkeypatch.setenv("HALO_MAMBA_SSD_KERNEL", "1")
    x = torch.randn(1, 32, 4, 8, dtype=torch.bfloat16, requires_grad=True)
    dt = torch.randn(1, 32, 4, dtype=torch.bfloat16, requires_grad=True)
    A = -torch.ones(4, dtype=torch.float32, requires_grad=True)
    B = torch.randn(1, 32, 2, 8, dtype=torch.bfloat16, requires_grad=True)
    C = torch.randn(1, 32, 2, 8, dtype=torch.bfloat16, requires_grad=True)
    D = torch.ones(4, dtype=torch.float32, requires_grad=True)
    dt_bias = torch.zeros(4, dtype=torch.float32, requires_grad=True)

    # _document_chunk_scan falls back to eager on CPU even when the CUDA kernel flag is enabled.
    out = _document_chunk_scan(
        x, dt, A, B, C, chunk_size=16, D=D, dt_bias=dt_bias, initial_states=None,
        dt_softplus=True, dt_limit=(0.0, float("inf")), return_final_states=False,
    )
    assert out.shape == x.shape
    out.sum().backward()
    assert x.grad is not None

    # Direct CUDA kernel validator refuses CPU tensors loudly.
    with pytest.raises(ValueError, match="CUDA"):
        validate_mamba_ssd_inputs(x, dt, A, B, C, 16, D, dt_bias, None)


def test_gated_rms_norm_cpu_fallback_matches_upstream(monkeypatch):
    apply_nemotron_h_patches()
    monkeypatch.setenv("HALO_NEMOTRON_FUSED_GATED_NORM", "1")

    for x_dtype in (torch.float32, torch.bfloat16):
        for use_gate in (True, False):
            ref_mod = nm.NemotronHRMSNormGated(32, group_size=8, eps=1e-5).to(dtype=torch.bfloat16)
            ref_mod.weight.data.normal_(1.0, 0.2)
            x = torch.randn(2, 5, 32, dtype=x_dtype, requires_grad=True)
            gate = torch.randn(2, 5, 32, dtype=torch.bfloat16, requires_grad=True) if use_gate else None

            xr = x.detach().clone().requires_grad_(True)
            gr = gate.detach().clone().requires_grad_(True) if use_gate else None
            wr = ref_mod.weight.detach().clone().requires_grad_(True)

            y_fused = fused_gated_rms_norm(x, gate, ref_mod.weight, 8, 1e-5)
            y_eager = nm.NemotronHRMSNormGated.forward(
                type("_Stub", (), {"weight": wr, "group_size": 8, "variance_epsilon": 1e-5})(),
                xr,
                gate=gr,
            )
            assert y_fused.dtype == y_eager.dtype
            assert torch.allclose(y_fused.float(), y_eager.float(), atol=1e-6, rtol=1e-6)
            seed = torch.randn_like(y_fused)
            y_fused.backward(seed)
            y_eager.backward(seed)
            assert torch.allclose(x.grad.float(), xr.grad.float(), atol=1e-6, rtol=1e-6)
            assert torch.allclose(ref_mod.weight.grad.float(), wr.grad.float(), atol=1e-5, rtol=1e-5)
            if use_gate:
                assert torch.allclose(gate.grad.float(), gr.grad.float(), atol=1e-5, rtol=1e-5)

    with pytest.raises(ValueError, match="CUDA"):
        validate_gated_rms_norm_inputs(torch.zeros(2, 32), None, torch.ones(32), 8)


def test_resolve_flce_chunk_mem_const_bounds_chunks():
    vocab, hidden = 131072, 2688
    # At 1k-2k tokens, 1 chunk desired -> C covers V/H = 49.
    assert resolve_flce_chunk_mem_const(1024, vocab, hidden, 2048) == 49
    assert resolve_flce_chunk_mem_const(2048, vocab, hidden, 2048) == 49
    # At 4k tokens (~3105 supervised), 2 chunks desired -> C = ceil(131072 / (2688 * 2)) = 25.
    assert resolve_flce_chunk_mem_const(3105, vocab, hidden, 2048) == 25
    # At 34k supervised tokens (~4k*11*0.758), 17 chunks desired -> C = ceil(131072 / (2688 * 17)) = 3.
    assert resolve_flce_chunk_mem_const(34152, vocab, hidden, 2048) == 3
    assert resolve_flce_chunk_mem_const(0, vocab, hidden, 2048) == 1


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
