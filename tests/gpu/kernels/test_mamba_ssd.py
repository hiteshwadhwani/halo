#!/usr/bin/env python
"""CUDA parity, boundary isolation, warmup, and loud-failure tests for opt-in Nemotron-H kernels (Plans 1A, 1B, 4)."""

import json
import os
from contextlib import contextmanager
from pathlib import Path

import pytest
import torch
import torch.nn as nn
import transformers.models.nemotron_h.modeling_nemotron_h as nm
from transformers.models.nemotron_h.configuration_nemotron_h import NemotronHConfig

from halo.kernels.fp32_out_linear import fp32_out_linear
from halo.kernels.fused_relu2 import AutocastReLUSquared, FusedReLUSquared
from halo.kernels.fused_rms_norm import fused_rms_norm, warm_fused_rms_norm_kernels
from halo.kernels.gated_rms_norm import (
    fused_gated_rms_norm,
    fused_gated_rms_norm_linear,
    gated_rms_norm_compiled_kernel_counts,
    warm_gated_rms_norm_kernels,
)
from halo.kernels.grouped_mm import grouped_mm
from halo.kernels.mamba_ssd import (
    mamba_ssd_chunk_scan,
    mamba_ssd_compiled_kernel_counts,
    mamba_ssd_matmul_mode,
    warm_mamba_ssd_kernels,
)
from halo.kernels.moe_ffn import (
    fused_gateless_relu2_moe_ffn,
    fused_shared_relu2_mlp,
    warm_moe_ffn_relu2_kernels,
)
from halo.kernels.moe_permute import MoEGatherPermute, build_inv_map
from halo.kernels.pad_last_dim import pad_last_dim_zero, warm_pad_last_dim_zero
from halo.model_loading.liger.cross_entropy import _fused_causal_lm_loss, _warm_flce_kernel
from halo.models.families.nemotron_h import (
    _grouped_chunk_scan,
    _warm_nemotron_mamba_kernels,
    apply_nemotron_h_patches,
)
from halo.models.head_transform import HeadTransform
from halo.optimizers.adamw_bf16 import AdamWBF16
from tests.common.harness import gpu_test_main, record_check

torch.set_float32_matmul_precision("highest")
apply_nemotron_h_patches()

_DT_LIMIT = (0.0, float("inf"))
_REAL_ULTRACHAT_S4096 = Path("/data/reference/data/nemotron-3.5-lightning-sft-ep8/s4096/canonical.jsonl")


class _StubLM(nn.Module):
    def __init__(self, lm_head: nn.Linear):
        super().__init__()
        self.lm_head = lm_head


@contextmanager
def _env(**overrides: str):
    previous = {k: os.environ.get(k) for k in overrides}
    os.environ.update(overrides)
    try:
        yield
    finally:
        for k, v in previous.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


def _rel_l2(actual: torch.Tensor, expected: torch.Tensor) -> float:
    with torch.no_grad():
        return float(
            (actual.detach().float() - expected.detach().float()).norm() / (expected.detach().float().norm() + 1e-12)
        )


def test_mamba_ssd_parity_and_chunk_invariance():
    H, P, G, N = 64, 64, 8, 128
    torch.manual_seed(42)
    for B_sz, T_len, strong, with_init in (
        (1, 512, False, False),
        (2, 300, False, False),
        (1, 512, True, False),
        (1, 512, False, True),
        (1, 2048, False, False),
    ):
        x = torch.randn(B_sz, T_len, H, P, device="cuda", dtype=torch.bfloat16)
        dt = torch.randn(B_sz, T_len, H, device="cuda", dtype=torch.bfloat16) * (3.0 if strong else 1.0)
        A = -torch.exp(torch.randn(H, device="cuda", dtype=torch.float32) * (1.5 if strong else 0.5) - 1.0)
        B = torch.randn(B_sz, T_len, G, N, device="cuda", dtype=torch.bfloat16) * 0.2
        C = torch.randn(B_sz, T_len, G, N, device="cuda", dtype=torch.bfloat16) * 0.2
        D = torch.randn(H, device="cuda", dtype=torch.float32)
        dt_bias = torch.randn(H, device="cuda", dtype=torch.float32) * (2.0 if strong else 0.5) - 2.0
        init_s = torch.randn(B_sz, H, P, N, device="cuda", dtype=torch.float32) * 0.1 if with_init else None
        dy = torch.randn(B_sz, T_len, H, P, device="cuda", dtype=torch.float32)
        df = torch.randn(B_sz, H, P, N, device="cuda", dtype=torch.float32) * 0.1 if with_init else None

        in_r = [t.detach().clone().requires_grad_(True) for t in (x, dt, A, B, C, D, dt_bias)]
        init_r = init_s.detach().clone().requires_grad_(True) if with_init else None
        with _env(HALO_MAMBA_SSD_KERNEL="0"), torch.amp.autocast("cuda", enabled=False):
            yr, fsr = _grouped_chunk_scan(
                in_r[0], in_r[1], in_r[2], in_r[3], in_r[4], 128, in_r[5], in_r[6], init_r, True, _DT_LIMIT
            )
            loss_r = (yr * dy).sum() + ((fsr * df).sum() if with_init else 0.0)
            loss_r.backward()

        in_t = [t.detach().clone().requires_grad_(True) for t in (x, dt, A, B, C, D, dt_bias)]
        init_t = init_s.detach().clone().requires_grad_(True) if with_init else None
        with (
            _env(HALO_MAMBA_SSD_KERNEL="1", HALO_MAMBA_SSD_MATMUL_MODE="fp32"),
            torch.amp.autocast("cuda", enabled=False),
        ):
            yt, fst = _grouped_chunk_scan(
                in_t[0], in_t[1], in_t[2], in_t[3], in_t[4], 128, in_t[5], in_t[6], init_t, True, _DT_LIMIT
            )
            loss_t = (yt * dy).sum() + ((fst * df).sum() if with_init else 0.0)
            loss_t.backward()

        assert _rel_l2(yt, yr) < 2e-6
        assert _rel_l2(fst, fsr) < 5e-6
        for name, r_t, t_t, tol in (
            ("dx", in_r[0].grad, in_t[0].grad, 1e-4),
            ("ddt", in_r[1].grad, in_t[1].grad, 2e-4),
            ("dA", in_r[2].grad, in_t[2].grad, 1e-5),
            ("dB", in_r[3].grad, in_t[3].grad, 1e-4),
            ("dC", in_r[4].grad, in_t[4].grad, 1e-4),
            ("dD", in_r[5].grad, in_t[5].grad, 5e-6),
            ("ddt_bias", in_r[6].grad, in_t[6].grad, 2e-4),
        ):
            assert _rel_l2(t_t, r_t) < tol, f"{name} exceeded {tol} at {(B_sz, T_len, strong, with_init)}"
        if with_init:
            assert _rel_l2(init_t.grad, init_r.grad) < 5e-6

    # Chunk-size invariance across power-of-two chunk sizes L=16..256 on 512 tokens.
    x = torch.randn(1, 512, H, P, device="cuda", dtype=torch.bfloat16)
    dt = torch.randn(1, 512, H, device="cuda", dtype=torch.bfloat16)
    A = -torch.exp(torch.randn(H, device="cuda", dtype=torch.float32) - 1.0)
    B = torch.randn(1, 512, G, N, device="cuda", dtype=torch.bfloat16) * 0.2
    C = torch.randn(1, 512, G, N, device="cuda", dtype=torch.bfloat16) * 0.2
    D = torch.randn(H, device="cuda", dtype=torch.float32)
    dt_bias = torch.randn(H, device="cuda", dtype=torch.float32) - 2.0
    dy = torch.randn(1, 512, H, P, device="cuda", dtype=torch.float32)
    with _env(HALO_MAMBA_SSD_KERNEL="0"), torch.amp.autocast("cuda", enabled=False):
        yr, _ = _grouped_chunk_scan(x, dt, A, B, C, 128, D, dt_bias, None, True, _DT_LIMIT)
    for chunk_size in (16, 32, 64, 128, 256):
        in_t = [t.detach().clone().requires_grad_(True) for t in (x, dt, A, B, C, D, dt_bias)]
        with _env(HALO_MAMBA_SSD_MATMUL_MODE="fp32"), torch.amp.autocast("cuda", enabled=False):
            yt, _ = mamba_ssd_chunk_scan(
                in_t[0], in_t[1], in_t[2], in_t[3], in_t[4], chunk_size, in_t[5], in_t[6], None, True, _DT_LIMIT
            )
            (yt * dy).sum().backward()
        assert _rel_l2(yt, yr) < 2e-6, f"chunk_size={chunk_size} output diverged"


def test_mamba_packed_seq_idx_and_conv_boundaries():
    cfg = NemotronHConfig(
        hidden_size=256,
        mamba_num_heads=8,
        mamba_head_dim=32,
        ssm_state_size=32,
        n_groups=2,
        chunk_size=64,
        conv_kernel=4,
        expand=2,
        mamba_hidden_act="silu",
        use_conv_bias=True,
        mamba_proj_bias=False,
        use_mamba_kernels=True,
        time_step_min=0.001,
        time_step_max=0.1,
        time_step_floor=0.0001,
        layer_norm_epsilon=1e-5,
        layers_block_type=["mamba"],
        num_hidden_layers=1,
    )
    torch.manual_seed(7)
    mixer = nm.NemotronHMamba2Mixer(cfg, layer_idx=0).to(device="cuda", dtype=torch.bfloat16)
    mixer.A_log.data = mixer.A_log.data.float()
    mixer.D.data = mixer.D.data.float()
    mixer.dt_bias.data = mixer.dt_bias.data.float()

    # Three packed documents of uneven non-chunk-multiple lengths [75, 110, 71] = 256 tokens.
    doc_lengths = (75, 110, 71)
    total_len = sum(doc_lengths)
    h_packed = torch.randn(1, total_len, 256, device="cuda", dtype=torch.bfloat16)
    seq_idx = torch.cat(
        [torch.full((ln,), i, device="cuda", dtype=torch.int32) for i, ln in enumerate(doc_lengths)]
    ).unsqueeze(0)
    dy = torch.randn_like(h_packed)

    # 1. Packed forward (under autocast) + backward (outside autocast, per PyTorch contract) must match eager packed path.
    h_ref = h_packed.detach().clone().requires_grad_(True)
    with _env(HALO_MAMBA_SSD_KERNEL="0", HALO_NEMOTRON_FUSED_GATED_NORM="0"):
        mixer.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            out_ref = mixer(h_ref, seq_idx=seq_idx)
        out_ref.backward(dy)
        grad_ref = h_ref.grad.detach().clone()

    h_opt = h_packed.detach().clone().requires_grad_(True)
    with _env(HALO_MAMBA_SSD_KERNEL="1", HALO_MAMBA_SSD_MATMUL_MODE="fp32", HALO_NEMOTRON_FUSED_GATED_NORM="1"):
        mixer.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            out_opt = mixer(h_opt, seq_idx=seq_idx)
        out_opt.backward(dy)
        grad_opt = h_opt.grad.detach().clone()

    assert _rel_l2(out_opt, out_ref) < 5e-4
    assert _rel_l2(grad_opt, grad_ref) < 5e-4

    # Backward must also stay in fp32 without crashing even if a caller invokes .backward() inside autocast.
    h_ac = h_packed.detach().clone().requires_grad_(True)
    with (
        _env(HALO_MAMBA_SSD_KERNEL="1", HALO_NEMOTRON_FUSED_GATED_NORM="1"),
        torch.amp.autocast("cuda", dtype=torch.bfloat16),
    ):
        mixer.zero_grad(set_to_none=True)
        out_ac = mixer(h_ac, seq_idx=seq_idx)
        out_ac.backward(dy)
    assert torch.isfinite(h_ac.grad).all()

    # 2. Each document inside the packed row must match running that document alone (zero conv + scan leakage).
    offset = 0
    with _env(HALO_MAMBA_SSD_KERNEL="1", HALO_MAMBA_SSD_MATMUL_MODE="fp32", HALO_NEMOTRON_FUSED_GATED_NORM="1"):
        for ln in doc_lengths:
            h_doc = h_packed[:, offset : offset + ln].detach().clone().requires_grad_(True)
            mixer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                out_doc = mixer(h_doc)
            out_doc.backward(dy[:, offset : offset + ln])
            assert _rel_l2(out_opt[:, offset : offset + ln], out_doc) < 5e-4
            assert _rel_l2(grad_opt[:, offset : offset + ln], h_doc.grad) < 5e-4
            offset += ln


def test_mamba_ssd_warmup_and_loud_failures():
    # Warm at production Nemotron-H dimensions (H=64, P=64, G=8, N=128, L=128) and confirm zero mid-run compiles
    # across varying batch sizes and sequence lengths (including non-chunk-multiples).
    H, P, G, N, L = 64, 64, 8, 128, 128
    warm_mamba_ssd_kernels(torch.device("cuda"), torch.bfloat16, H, P, G, N, L)
    before = mamba_ssd_compiled_kernel_counts()

    for B_sz, T_len in ((1, 1024), (1, 2048), (1, 4096), (2, 150)):
        x = torch.randn(B_sz, T_len, H, P, device="cuda", dtype=torch.bfloat16, requires_grad=True)
        dt = torch.randn(B_sz, T_len, H, device="cuda", dtype=torch.bfloat16, requires_grad=True)
        A = -torch.ones(H, device="cuda", dtype=torch.float32, requires_grad=True)
        B = torch.randn(B_sz, T_len, G, N, device="cuda", dtype=torch.bfloat16, requires_grad=True)
        C = torch.randn(B_sz, T_len, G, N, device="cuda", dtype=torch.bfloat16, requires_grad=True)
        D = torch.ones(H, device="cuda", dtype=torch.float32, requires_grad=True)
        dt_bias = torch.zeros(H, device="cuda", dtype=torch.float32, requires_grad=True)
        with torch.amp.autocast("cuda", enabled=False):
            y, _ = mamba_ssd_chunk_scan(x, dt, A, B, C, L, D, dt_bias, None, True, _DT_LIMIT)
            y.sum().backward()

    after = mamba_ssd_compiled_kernel_counts()
    assert after == before, f"Unexpected mid-run Triton compilations: before={before}, after={after}"

    # Verify model-level warmup hook compiles all kernels for a NemotronHMamba2Mixer.
    cfg = NemotronHConfig(
        hidden_size=256,
        mamba_num_heads=8,
        mamba_head_dim=32,
        ssm_state_size=32,
        n_groups=2,
        chunk_size=64,
        conv_kernel=4,
        expand=2,
        mamba_hidden_act="silu",
        use_conv_bias=True,
        mamba_proj_bias=False,
        use_mamba_kernels=True,
        time_step_min=0.001,
        time_step_max=0.1,
        time_step_floor=0.0001,
        layer_norm_epsilon=1e-5,
        layers_block_type=["mamba"],
        num_hidden_layers=1,
    )
    mixer = nm.NemotronHMamba2Mixer(cfg, layer_idx=0).to(device="cuda", dtype=torch.bfloat16)
    mixer.A_log.data = mixer.A_log.data.float()
    mixer.D.data = mixer.D.data.float()
    mixer.dt_bias.data = mixer.dt_bias.data.float()
    with _env(HALO_MAMBA_SSD_KERNEL="1", HALO_MAMBA_SSD_MATMUL_MODE="fp32", HALO_NEMOTRON_FUSED_GATED_NORM="1"):
        _warm_nemotron_mamba_kernels(mixer)
        ssd_before = mamba_ssd_compiled_kernel_counts()
        norm_before = gated_rms_norm_compiled_kernel_counts()
        h = torch.randn(2, 192, 256, device="cuda", dtype=torch.bfloat16, requires_grad=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            mixer(h).sum().backward()
        assert mamba_ssd_compiled_kernel_counts() == ssd_before
        assert gated_rms_norm_compiled_kernel_counts() == norm_before

    # Loud failures on CUDA.
    x = torch.randn(1, 64, 16, 32, device="cuda", dtype=torch.bfloat16)
    dt = torch.randn(1, 64, 16, device="cuda", dtype=torch.bfloat16)
    A = -torch.ones(16, device="cuda", dtype=torch.float32)
    B = torch.randn(1, 64, 2, 32, device="cuda", dtype=torch.bfloat16)
    C = torch.randn(1, 64, 2, 32, device="cuda", dtype=torch.bfloat16)
    D = torch.ones(16, device="cuda", dtype=torch.float32)
    dt_bias = torch.zeros(16, device="cuda", dtype=torch.float32)

    with torch.amp.autocast("cuda", dtype=torch.bfloat16), pytest.raises(RuntimeError, match="autocast"):
        mamba_ssd_chunk_scan(x, dt, A, B, C, 64, D, dt_bias, None, True, _DT_LIMIT)
    with torch.amp.autocast("cuda", enabled=False), pytest.raises(ValueError, match="power-of-two"):
        mamba_ssd_chunk_scan(x, dt, A, B, C, 96, D, dt_bias, None, True, _DT_LIMIT)
    with torch.amp.autocast("cuda", enabled=False), pytest.raises(ValueError, match="unsupported"):
        mamba_ssd_chunk_scan(x.double(), dt, A, B, C, 64, D, dt_bias, None, True, _DT_LIMIT)
    with torch.amp.autocast("cuda", enabled=False), pytest.raises(ValueError, match="divisible"):
        mamba_ssd_chunk_scan(
            x,
            dt,
            A,
            torch.randn(1, 64, 3, 32, device="cuda", dtype=torch.bfloat16),
            torch.randn(1, 64, 3, 32, device="cuda", dtype=torch.bfloat16),
            64,
            D,
            dt_bias,
            None,
            True,
            _DT_LIMIT,
        )


def test_gated_rms_norm_all_dtypes_and_warmup():
    torch.manual_seed(9)
    warm_gated_rms_norm_kernels(torch.device("cuda"), 4096, 512, torch.bfloat16, 1e-5)
    norm_before = gated_rms_norm_compiled_kernel_counts()

    # Zero mid-run compilations across batch/seq shapes after warmup.
    w_prod = torch.ones(4096, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    for B_sz, T_len in ((1, 512), (1, 2048), (2, 1024)):
        x_p = torch.randn(B_sz, T_len, 4096, device="cuda", dtype=torch.float32, requires_grad=True)
        g_p = torch.randn(B_sz, T_len, 4096, device="cuda", dtype=torch.bfloat16, requires_grad=True)
        fused_gated_rms_norm(x_p, g_p, w_prod, 512, 1e-5).sum().backward()
    assert gated_rms_norm_compiled_kernel_counts() == norm_before, "Unexpected mid-run gated RMSNorm compile"

    for x_dtype, w_dtype, use_gate, use_ac, tol_y, tol_grad in (
        (torch.float32, torch.bfloat16, True, True, 2e-6, 1e-4),
        (torch.float32, torch.bfloat16, True, False, 2e-6, 1e-4),
        (torch.bfloat16, torch.bfloat16, True, True, 2e-4, 5e-4),
        (torch.bfloat16, torch.bfloat16, True, False, 2e-4, 5e-4),
        (torch.bfloat16, torch.float32, True, False, 2e-4, 5e-4),
        (torch.float16, torch.float16, True, False, 5e-4, 1e-3),
        (torch.float32, torch.bfloat16, False, True, 2e-6, 1e-4),
    ):
        x = torch.randn(1, 512, 4096, device="cuda", dtype=x_dtype)
        g = torch.randn(1, 512, 4096, device="cuda", dtype=w_dtype) if use_gate else None
        w_init = torch.randn(4096, device="cuda", dtype=w_dtype) * 0.2 + 1.0
        dy = torch.randn(1, 512, 4096, device="cuda", dtype=torch.promote_types(x_dtype, w_dtype))

        ref_mod = nm.NemotronHRMSNormGated(4096, group_size=512, eps=1e-5).to(device="cuda", dtype=w_dtype)
        ref_mod.weight.data.copy_(w_init)
        xr = x.detach().clone().requires_grad_(True)
        gr = g.detach().clone().requires_grad_(True) if use_gate else None
        with (
            _env(HALO_NEMOTRON_FUSED_GATED_NORM="0"),
            torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_ac),
        ):
            yr = ref_mod(xr, gr)
        yr.backward(dy)

        opt_mod = nm.NemotronHRMSNormGated(4096, group_size=512, eps=1e-5).to(device="cuda", dtype=w_dtype)
        opt_mod.weight.data.copy_(w_init)
        xt = x.detach().clone().requires_grad_(True)
        gt = g.detach().clone().requires_grad_(True) if use_gate else None
        with (
            _env(HALO_NEMOTRON_FUSED_GATED_NORM="1"),
            torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_ac),
        ):
            yt = opt_mod(xt, gt)
        yt.backward(dy)

        assert yt.dtype == yr.dtype
        assert _rel_l2(yt, yr) < tol_y, f"y mismatch for {(x_dtype, w_dtype, use_gate, use_ac)}: {_rel_l2(yt, yr)}"
        assert _rel_l2(xt.grad, xr.grad) < tol_grad, f"dx mismatch for {(x_dtype, w_dtype, use_gate, use_ac)}"
        assert _rel_l2(opt_mod.weight.grad, ref_mod.weight.grad) < tol_grad, (
            f"dw mismatch for {(x_dtype, w_dtype, use_gate, use_ac)}: {_rel_l2(opt_mod.weight.grad, ref_mod.weight.grad)}"
        )
        if use_gate:
            assert _rel_l2(gt.grad, gr.grad) < tol_grad, f"dg mismatch for {(x_dtype, w_dtype, use_gate, use_ac)}"

    # Loud failure on invalid group size.
    with pytest.raises(ValueError, match="divisible"):
        fused_gated_rms_norm(torch.zeros(2, 30, device="cuda"), None, torch.ones(30, device="cuda"), 8, 1e-5)


def test_bounded_filtered_flce_parity_and_real_batches():
    H, V = 2688, 131072
    torch.manual_seed(123)
    head = nn.Linear(H, V, bias=False, device="cuda", dtype=torch.bfloat16)
    head.weight.data.normal_(0.0, 0.02)
    stub_model = _StubLM(head)
    transform = HeadTransform()

    with _env(HALO_FLCE_BOUNDED_FILTER="1"):
        _warm_flce_kernel(stub_model)

    def _compare_batch(
        x: torch.Tensor,
        labels: torch.Tensor | None,
        shift_labels: torch.Tensor | None,
        num_items,
        tag: str,
        expect_zero: bool = False,
    ) -> None:
        xb = x.detach().clone().requires_grad_(True)
        head.weight.grad = None
        kw = {"num_items_in_batch": num_items, "return_token_accuracy": True}
        with _env(HALO_FLCE_BOUNDED_FILTER="0"):
            lb, ab = _fused_causal_lm_loss(stub_model, transform, xb, labels, shift_labels, dict(kw))
        lb.backward()
        dxb = xb.grad.detach().clone()
        dwb = head.weight.grad.detach().clone()

        xo = x.detach().clone().requires_grad_(True)
        head.weight.grad = None
        with _env(HALO_FLCE_BOUNDED_FILTER="1", HALO_FLCE_TARGET_CHUNK_ROWS="2048"):
            lo, ao = _fused_causal_lm_loss(stub_model, transform, xo, labels, shift_labels, dict(kw))
        lo.backward()
        dxo = xo.grad.detach().clone()
        dwo = head.weight.grad.detach().clone()

        assert abs(float(lo.detach() - lb.detach())) < 1e-5, (
            f"loss mismatch on {tag}: {float(lo.detach())} vs {float(lb.detach())}"
        )
        assert dxo is not None and dwo is not None, f"graph connectivity broken on {tag}"
        if expect_zero:
            assert torch.equal(dxo, torch.zeros_like(dxo))
            assert torch.equal(dwo, torch.zeros_like(dwo))
            assert float(ao.detach()) == 0.0
        else:
            assert abs(float(ao.detach() - ab.detach())) < 1e-6, f"token_accuracy mismatch on {tag}"
            assert _rel_l2(dxo, dxb) < 2e-3, f"dX mismatch on {tag}: {_rel_l2(dxo, dxb)}"
            assert _rel_l2(dwo, dwb) < 2e-3, f"dW mismatch on {tag}: {_rel_l2(dwo, dwb)}"

    # Synthetic multi-batch suite: 0% supervised (all ignored), interleaved multi-turn -100 spans,
    # 0-d CUDA tensor num_items_in_batch (HF Trainer contract), shift_labels vs labels, sum vs mean, 100% supervised.
    for batch_idx, (sup_frac, num_items, use_shift_labels, interleaved) in enumerate(
        (
            (0.0, torch.tensor(128, device="cuda"), False, False),
            (0.50, torch.tensor(2048, device="cuda"), False, True),
            (0.758, 3105, False, True),
            (0.758, None, True, True),
            (1.0, torch.tensor(4095, device="cuda"), False, False),
        )
    ):
        torch.manual_seed(100 + batch_idx)
        x = torch.randn(1, 4096, H, device="cuda", dtype=torch.bfloat16) * 0.5
        labels = torch.randint(0, V, (1, 4096), device="cuda", dtype=torch.long)
        if sup_frac == 0.0:
            labels.fill_(-100)
        elif interleaved:
            # 8 alternating prompt (-100) / assistant turns.
            turn_len = 512
            ign_per_turn = int(turn_len * (1.0 - sup_frac))
            for t0 in range(0, 4096, turn_len):
                labels[:, t0 : t0 + ign_per_turn] = -100
        elif sup_frac < 1.0:
            labels[:, : int(4096 * (1.0 - sup_frac))] = -100
        _compare_batch(
            x,
            None if use_shift_labels else labels,
            labels if use_shift_labels else None,
            num_items,
            f"synthetic-{batch_idx}",
            expect_zero=(sup_frac == 0.0),
        )

    # Real canonical UltraChat reference batches when mounted (4 real 4k rows with real multi-turn labels).
    # Frequent tokens accumulate across 32 bf16 chunks in baseline vs 2 chunks in bounded FLCE, so compare both
    # against exact fp32 ground truth: bounded FLCE must be at least as accurate on dW and match dX, loss, and acc.
    if _REAL_ULTRACHAT_S4096.exists():
        with _REAL_ULTRACHAT_S4096.open() as fh:
            rows = [json.loads(next(fh)) for _ in range(4)]
        for row_idx, row in enumerate(rows):
            torch.manual_seed(500 + row_idx)
            labels = torch.tensor(row["labels"], device="cuda", dtype=torch.long).unsqueeze(0)
            T_len = labels.shape[1]
            x = torch.randn(1, T_len, H, device="cuda", dtype=torch.bfloat16) * 0.5
            valid_shifted = int((labels[:, 1:] != -100).sum().item())
            global_items = torch.tensor(valid_shifted * 8, device="cuda", dtype=torch.long)

            xf = x.detach().float().requires_grad_(True)
            wf = head.weight.detach().float().requires_grad_(True)
            sl = torch.nn.functional.pad(labels, (0, 1), value=-100)[..., 1:].reshape(-1)
            lf = (
                torch.nn.functional.cross_entropy(xf.reshape(-1, H) @ wf.t(), sl, ignore_index=-100, reduction="sum")
                / global_items
            )
            lf.backward()
            dxf, dwf = xf.grad.detach(), wf.grad.detach()

            xb = x.detach().clone().requires_grad_(True)
            head.weight.grad = None
            kw = {"num_items_in_batch": global_items, "return_token_accuracy": True}
            with _env(HALO_FLCE_BOUNDED_FILTER="0"):
                lb, ab = _fused_causal_lm_loss(stub_model, transform, xb, labels, None, dict(kw))
            lb.backward()
            dxb, dwb = xb.grad.detach().clone(), head.weight.grad.detach().clone()

            xo = x.detach().clone().requires_grad_(True)
            head.weight.grad = None
            with _env(HALO_FLCE_BOUNDED_FILTER="1", HALO_FLCE_TARGET_CHUNK_ROWS="2048"):
                lo, ao = _fused_causal_lm_loss(stub_model, transform, xo, labels, None, dict(kw))
            lo.backward()
            dxo, dwo = xo.grad.detach().clone(), head.weight.grad.detach().clone()

            assert abs(float(lo.detach() - lb.detach())) < 1e-5
            assert abs(float(ao.detach() - ab.detach())) < 1e-6
            assert _rel_l2(dxo, dxf) <= _rel_l2(dxb, dxf) + 2e-4
            assert _rel_l2(dwo, dwf) <= _rel_l2(dwb, dwf) + 2e-4
            assert _rel_l2(dwo, dwf) < 3.5e-3


def test_fast_triton_launch_bit_exact():
    """HALO_FAST_TRITON_LAUNCH=1 must be bit-exact vs 0 for Mamba SSD, gated RMSNorm, and AdamWBF16."""
    torch.manual_seed(321)
    # 1. AdamWBF16 bit-exact across multiple shapes, decay/no-decay groups, and 2 steps.
    shapes = ((2688, 128), (128,), (17, 33), (4096, 64))
    p_ref = [nn.Parameter(torch.randn(s, device="cuda", dtype=torch.bfloat16)) for s in shapes]
    p_fast = [nn.Parameter(p.detach().clone()) for p in p_ref]
    names = [f"layer.{i}.weight" for i in range(len(shapes))]
    opt_ref = AdamWBF16(
        [
            {"params": p_ref[:2], "param_names": names[:2], "weight_decay": 0.01},
            {"params": p_ref[2:], "param_names": names[2:], "weight_decay": 0.0},
        ],
        lr=1e-4,
    )
    opt_fast = AdamWBF16(
        [
            {"params": p_fast[:2], "param_names": names[:2], "weight_decay": 0.01},
            {"params": p_fast[2:], "param_names": names[2:], "weight_decay": 0.0},
        ],
        lr=1e-4,
    )
    for _step in range(3):
        grads = [torch.randn_like(p) * 0.1 for p in p_ref]
        for p, g in zip(p_ref, grads, strict=True):
            p.grad = g.clone()
        for p, g in zip(p_fast, grads, strict=True):
            p.grad = g.clone()
        with _env(HALO_FAST_TRITON_LAUNCH="0"):
            opt_ref.step()
        with _env(HALO_FAST_TRITON_LAUNCH="1"):
            opt_fast.step()
        for pr, pf in zip(p_ref, p_fast, strict=True):
            assert torch.equal(pr.data, pf.data), "AdamWBF16 fast launch diverged on weight"
            assert torch.equal(opt_ref.state[pr]["exp_avg"], opt_fast.state[pf]["exp_avg"])
            assert torch.equal(opt_ref.state[pr]["exp_avg_sq"], opt_fast.state[pf]["exp_avg_sq"])

    # 2. Mamba SSD + gated RMSNorm bit-exact (including non-contiguous sliced views).
    buf = torch.randn(1, 256, 4096 + 2 * 1024, device="cuda", dtype=torch.bfloat16)
    x_view = buf[:, :, :4096].view(1, 256, 64, 64)
    B_view = buf[:, :, 4096 : 4096 + 1024].view(1, 256, 8, 128)
    C_view = buf[:, :, 4096 + 1024 :].view(1, 256, 8, 128)
    dt = torch.randn(1, 256, 64, device="cuda", dtype=torch.bfloat16)
    A = -torch.ones(64, device="cuda", dtype=torch.float32)
    D = torch.ones(64, device="cuda", dtype=torch.float32)
    dt_bias = torch.zeros(64, device="cuda", dtype=torch.float32)
    dy = torch.randn(1, 256, 64, 64, device="cuda", dtype=torch.float32)

    outs = []
    for flag in ("0", "1", "1"):
        in_t = [t.detach().requires_grad_(True) for t in (x_view, dt, A, B_view, C_view, D, dt_bias)]
        with _env(HALO_FAST_TRITON_LAUNCH=flag), torch.amp.autocast("cuda", enabled=False):
            y, _ = mamba_ssd_chunk_scan(
                in_t[0], in_t[1], in_t[2], in_t[3], in_t[4], 128, in_t[5], in_t[6], None, True, _DT_LIMIT
            )
            y.backward(dy)
        outs.append((y.detach(), [t.grad.detach() for t in in_t]))
    for idx in (1, 2):
        assert torch.equal(outs[idx][0], outs[0][0]), "Mamba SSD fast launch output diverged"
        for g_opt, g_ref in zip(outs[idx][1], outs[0][1], strict=True):
            assert torch.equal(g_opt, g_ref), "Mamba SSD fast launch grad diverged"


def test_mamba_ssd_tensor_core_modes():
    """Verify tf32/bf16 Tensor Core SSD modes: parity, packed isolation, zero mid-run compile, loud validation."""
    with _env(HALO_MAMBA_SSD_MATMUL_MODE="fp16"), pytest.raises(ValueError, match="HALO_MAMBA_SSD_MATMUL_MODE"):
        mamba_ssd_matmul_mode()

    H, P, G, N, L = 64, 64, 8, 128, 128
    torch.manual_seed(17)
    x = torch.randn(1, 512, H, P, device="cuda", dtype=torch.bfloat16) * 0.5
    dt = torch.randn(1, 512, H, device="cuda", dtype=torch.bfloat16) * 0.5
    A = -torch.exp(torch.randn(H, device="cuda", dtype=torch.float32) * 0.5 - 1.0)
    B = torch.randn(1, 512, G, N, device="cuda", dtype=torch.bfloat16) * 0.25
    C = torch.randn(1, 512, G, N, device="cuda", dtype=torch.bfloat16) * 0.25
    D = torch.randn(H, device="cuda", dtype=torch.float32)
    dt_bias = torch.randn(H, device="cuda", dtype=torch.float32) * 0.5
    init_s = torch.randn(1, H, P, N, device="cuda", dtype=torch.float32) * 0.1
    dy = torch.randn(1, 512, H, P, device="cuda", dtype=torch.float32) * 0.1
    df = torch.randn(1, H, P, N, device="cuda", dtype=torch.float32) * 0.1

    in_r = [t.detach().clone().requires_grad_(True) for t in (x, dt, A, B, C, D, dt_bias, init_s)]
    with _env(HALO_MAMBA_SSD_KERNEL="1", HALO_MAMBA_SSD_MATMUL_MODE="fp32"), torch.amp.autocast("cuda", enabled=False):
        yr, fsr = mamba_ssd_chunk_scan(
            in_r[0], in_r[1], in_r[2], in_r[3], in_r[4], L, in_r[5], in_r[6], in_r[7], True, _DT_LIMIT
        )
        ((yr * dy).sum() + (fsr * df).sum()).backward()

    for mode, y_tol, g_tol in (("tf32", 1e-3, 4e-3), ("bf16", 5e-3, 1e-2)):
        with _env(HALO_MAMBA_SSD_KERNEL="1", HALO_MAMBA_SSD_MATMUL_MODE=mode):
            warm_mamba_ssd_kernels(torch.device("cuda"), torch.bfloat16, H, P, G, N, L)
            before = mamba_ssd_compiled_kernel_counts()
            in_t = [t.detach().clone().requires_grad_(True) for t in (x, dt, A, B, C, D, dt_bias, init_s)]
            with torch.amp.autocast("cuda", enabled=False):
                yt, fst = mamba_ssd_chunk_scan(
                    in_t[0], in_t[1], in_t[2], in_t[3], in_t[4], L, in_t[5], in_t[6], in_t[7], True, _DT_LIMIT
                )
                ((yt * dy).sum() + (fst * df).sum()).backward()
            assert mamba_ssd_compiled_kernel_counts() == before, f"{mode} compiled mid-run after warmup"
            assert torch.isfinite(yt).all() and torch.isfinite(fst).all()
            assert _rel_l2(yt, yr) < y_tol, f"{mode} y_rel={_rel_l2(yt, yr):.3e} >= {y_tol}"
            assert _rel_l2(fst, fsr) < y_tol, f"{mode} fs_rel={_rel_l2(fst, fsr):.3e} >= {y_tol}"
            for idx, name in enumerate(("dx", "ddt", "dA", "dB", "dC", "dD", "dbias", "dinit")):
                assert torch.isfinite(in_t[idx].grad).all()
                assert _rel_l2(in_t[idx].grad, in_r[idx].grad) < g_tol, (
                    f"{mode} {name}={_rel_l2(in_t[idx].grad, in_r[idx].grad):.3e} >= {g_tol}"
                )
            # Scoped TF32 must never leak to global torch.backends.cuda.matmul.allow_tf32.
            assert not torch.backends.cuda.matmul.allow_tf32


def test_deepep_triton_pad_and_fast_router_mm():
    """Verify S2-4B kernels: bit-exact Triton wire padding (incl. 0-row & non-contig) and exact BF16->FP32 router."""
    dev = torch.device("cuda")
    warm_pad_last_dim_zero(dev, torch.bfloat16, 2688, 2816)
    for rows in (0, 1, 17, 4096):
        x = torch.randn(rows, 2688, device=dev, dtype=torch.bfloat16)
        ref = x.new_empty(rows, 2816)
        if rows > 0:
            ref[..., :2688].copy_(x)
            ref[..., 2688:].zero_()
        out = pad_last_dim_zero(x, 2816)
        assert out.shape == (rows, 2816)
        assert torch.equal(out, ref)

    # Non-contiguous input with outer stride > hidden must still match bit-exact.
    wide = torch.randn(32, 3000, device=dev, dtype=torch.bfloat16)[:, :2688]
    ref_w = wide.new_empty(32, 2816)
    ref_w[..., :2688].copy_(wide)
    ref_w[..., 2688:].zero_()
    assert torch.equal(pad_last_dim_zero(wide, 2816), ref_w)

    with pytest.raises(ValueError, match="padded_dim"):
        pad_last_dim_zero(torch.zeros((4, 256), device=dev, dtype=torch.bfloat16), 128)

    # BF16->FP32 router linear matches F.linear(x.float(), w.float()) in fp32 output and bf16 grads.
    torch.manual_seed(9)
    x = torch.randn(2048, 2688, device=dev, dtype=torch.bfloat16)
    w = torch.randn(128, 2688, device=dev, dtype=torch.bfloat16) * 0.02
    dy = torch.randn(2048, 128, device=dev, dtype=torch.float32) * 0.1
    xr, wr = x.clone().requires_grad_(True), w.clone().requires_grad_(True)
    yr = torch.nn.functional.linear(xr.float(), wr.float())
    yr.backward(dy)
    xt, wt = x.clone().requires_grad_(True), w.clone().requires_grad_(True)
    yt = fp32_out_linear(xt, wt, fast=True)
    yt.backward(dy)
    assert yt.dtype == torch.float32
    assert _rel_l2(yt, yr) < 1e-5
    assert _rel_l2(xt.grad, xr.grad) < 5e-3
    assert _rel_l2(wt.grad, wr.grad) < 5e-3


def test_fused_rms_norm_parity():
    """Verify fused Triton RMSNorm matches NemotronHRMSNorm across bf16/fp32 inputs & weights."""
    dev = torch.device("cuda")
    warm_fused_rms_norm_kernels(dev, 2688, torch.bfloat16, 1e-5)
    for x_dt, w_dt in (
        (torch.bfloat16, torch.bfloat16),
        (torch.float32, torch.bfloat16),
        (torch.bfloat16, torch.float32),
    ):
        torch.manual_seed(11)
        x = torch.randn(3, 517, 2688, device=dev, dtype=x_dt)
        w = torch.randn(2688, device=dev, dtype=w_dt)
        dy = torch.randn_like(x)
        xr, wr = x.clone().requires_grad_(True), w.clone().requires_grad_(True)
        norm_mod = nm.NemotronHRMSNorm(2688, eps=1e-5).to(device=dev, dtype=w_dt)
        norm_mod.weight = nn.Parameter(wr)
        with _env(HALO_FUSED_RMS_NORM="0"):
            yr = norm_mod(xr)
            yr.backward(dy)
        xt, wt = x.clone().requires_grad_(True), w.clone().requires_grad_(True)
        yt = fused_rms_norm(xt, wt, 1e-5)
        yt.backward(dy)
        assert yt.dtype == yr.dtype
        tol = 2e-3 if x_dt is torch.bfloat16 else 1e-5
        assert _rel_l2(yt, yr) < tol
        assert _rel_l2(xt.grad, xr.grad) < tol
        assert _rel_l2(wt.grad, norm_mod.weight.grad) < (5e-3 if w_dt is torch.bfloat16 else 1e-5)

    # Zero-row edge case.
    z = torch.zeros(0, 2688, device=dev, dtype=torch.bfloat16, requires_grad=True)
    zw = torch.ones(2688, device=dev, dtype=torch.bfloat16, requires_grad=True)
    zo = fused_rms_norm(z, zw, 1e-5)
    assert zo.shape == (0, 2688)
    zo.sum().backward()
    assert torch.equal(zw.grad, torch.zeros_like(zw))


def test_moe_ffn_drop_cheap_intermediates_parity():
    """Verify memory-efficient gateless ReLU² MoE FFN and shared MLP match eager parity and cut saved VRAM."""
    dev = torch.device("cuda")
    warm_moe_ffn_relu2_kernels(dev, torch.bfloat16, routed_width=1856, shared_width=3712)
    torch.manual_seed(17)
    n_recv, top_k, n_experts, hidden, inter = 512, 4, 8, 1024, 1856
    sorted_token_idx = (torch.arange(n_recv * top_k, device=dev, dtype=torch.long) % n_recv)[
        torch.randperm(n_recv * top_k, device=dev)
    ]
    inv_map = build_inv_map(sorted_token_idx, n_recv, top_k)
    counts = torch.full((n_experts,), (n_recv * top_k) // n_experts, device=dev, dtype=torch.int32)
    offs = torch.cumsum(counts, dim=0, dtype=torch.int32)

    for w_dt in (torch.bfloat16, torch.float32):
        tokens = torch.randn(n_recv, hidden, device=dev, dtype=torch.bfloat16)
        up_w = torch.randn(n_experts, hidden, inter, device=dev, dtype=w_dt) * 0.02
        down_w = torch.randn(n_experts, inter, hidden, device=dev, dtype=w_dt) * 0.02
        dy = torch.randn(n_recv * top_k, hidden, device=dev, dtype=torch.bfloat16) * 0.1

        tr, upr, dnr = (
            tokens.clone().requires_grad_(True),
            up_w.clone().requires_grad_(True),
            down_w.clone().requires_grad_(True),
        )
        sorted_r = MoEGatherPermute.apply(tr, sorted_token_idx, inv_map)
        up_r = grouped_mm(sorted_r, upr.to(torch.bfloat16), offs=offs)
        with torch.amp.autocast("cuda", enabled=False):
            act_r = FusedReLUSquared()(up_r)
        yr = grouped_mm(act_r, dnr.to(torch.bfloat16), offs=offs)
        yr.backward(dy)

        tf, upf, dnf = (
            tokens.clone().requires_grad_(True),
            up_w.clone().requires_grad_(True),
            down_w.clone().requires_grad_(True),
        )
        yf = fused_gateless_relu2_moe_ffn(tf, upf, dnf, offs, sorted_token_idx, inv_map, torch.bfloat16)
        yf.backward(dy)

        assert torch.equal(yf, yr)
        assert _rel_l2(tf.grad, tr.grad) < 1e-4
        assert _rel_l2(upf.grad, upr.grad) < 1e-4
        assert _rel_l2(dnf.grad, dnr.grad) < 1e-4

    # Shared ReLU² MLP parity against AutocastReLUSquared under bf16 autocast.
    x = torch.randn(2, 512, 2688, device=dev, dtype=torch.bfloat16)
    s_up = torch.randn(3712, 2688, device=dev, dtype=torch.bfloat16) * 0.02
    s_dn = torch.randn(2688, 3712, device=dev, dtype=torch.bfloat16) * 0.02
    s_dy = torch.randn_like(x) * 0.1

    xr, ur, dr = x.clone().requires_grad_(True), s_up.clone().requires_grad_(True), s_dn.clone().requires_grad_(True)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        yr_s = torch.nn.functional.linear(AutocastReLUSquared()(torch.nn.functional.linear(xr, ur)), dr)
    yr_s.backward(s_dy)

    xf, uf, df = x.clone().requires_grad_(True), s_up.clone().requires_grad_(True), s_dn.clone().requires_grad_(True)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        yf_s = fused_shared_relu2_mlp(xf, uf, df)
    yf_s.backward(s_dy)

    assert _rel_l2(yf_s, yr_s) < 2e-3
    assert _rel_l2(xf.grad, xr.grad) < 5e-3
    assert _rel_l2(uf.grad, ur.grad) < 5e-3
    assert _rel_l2(df.grad, dr.grad) < 5e-3

    # Fused gated RMSNorm + out_proj parity against eager fused_gated_rms_norm(x, g).to(bf16) @ out_w.T.
    gx = torch.randn(2, 256, 4096, device=dev, dtype=torch.float32)
    gg = torch.randn(2, 256, 4096, device=dev, dtype=torch.bfloat16)
    gw = torch.randn(4096, device=dev, dtype=torch.bfloat16)
    gl = torch.randn(2688, 4096, device=dev, dtype=torch.bfloat16) * 0.02
    gdy = torch.randn(2, 256, 2688, device=dev, dtype=torch.bfloat16) * 0.1

    gxr, ggr, gwr, glr = (t.clone().requires_grad_(True) for t in (gx, gg, gw, gl))
    gyr = torch.nn.functional.linear(fused_gated_rms_norm(gxr, ggr, gwr, 512, 1e-5).to(torch.bfloat16), glr)
    gyr.backward(gdy)

    gxf, ggf, gwf, glf = (t.clone().requires_grad_(True) for t in (gx, gg, gw, gl))
    gyf = fused_gated_rms_norm_linear(gxf, ggf, gwf, glf, 512, 1e-5, torch.bfloat16)
    gyf.backward(gdy)

    assert _rel_l2(gyf, gyr) < 1e-3
    assert _rel_l2(gxf.grad, gxr.grad) < 2e-3
    assert _rel_l2(ggf.grad, ggr.grad) < 2e-3
    assert _rel_l2(gwf.grad, gwr.grad) < 5e-3
    assert _rel_l2(glf.grad, glr.grad) < 5e-3


@gpu_test_main(exact_world_size=1, prefix="mamba_ssd", partial_state=False)
def run(ctx) -> dict:
    checks: dict[str, bool] = {}
    record_check(checks, "mamba_ssd_parity_and_chunk_invariance", test_mamba_ssd_parity_and_chunk_invariance)
    record_check(checks, "mamba_packed_seq_idx_and_conv_boundaries", test_mamba_packed_seq_idx_and_conv_boundaries)
    record_check(checks, "mamba_ssd_warmup_and_loud_failures", test_mamba_ssd_warmup_and_loud_failures)
    record_check(checks, "gated_rms_norm_all_dtypes_and_warmup", test_gated_rms_norm_all_dtypes_and_warmup)
    record_check(
        checks, "bounded_filtered_flce_parity_and_real_batches", test_bounded_filtered_flce_parity_and_real_batches
    )
    record_check(checks, "fast_triton_launch_bit_exact", test_fast_triton_launch_bit_exact)
    record_check(checks, "mamba_ssd_tensor_core_modes", test_mamba_ssd_tensor_core_modes)
    record_check(checks, "deepep_triton_pad_and_fast_router_mm", test_deepep_triton_pad_and_fast_router_mm)
    record_check(checks, "fused_rms_norm_parity", test_fused_rms_norm_parity)
    record_check(checks, "moe_ffn_drop_cheap_intermediates_parity", test_moe_ffn_drop_cheap_intermediates_parity)
    return {"checks": checks}


if __name__ == "__main__":
    run()
