#!/usr/bin/env python
"""Fused ReLU² on CUDA: exact against eager in the EP expert path's autocast-off contract."""

import pytest
import torch
import torch.nn.functional as F

from halo.kernels.fused_relu2 import AutocastReLUSquared, FusedReLUSquared
from tests.common.harness import gpu_test_main, record_check


def test_bf16_forward_and_backward_match_eager():
    for shape in ((4096, 3712), (24576, 1856), (32, 1856)):
        x = torch.randn(shape, device="cuda", dtype=torch.bfloat16, requires_grad=True)
        ref_x = x.detach().clone().requires_grad_(True)
        seed = torch.randn(shape, device="cuda", dtype=torch.bfloat16)
        actual = FusedReLUSquared()(x)
        expected = F.relu(ref_x).square()
        assert torch.equal(actual, expected), f"forward differs at {shape}"
        actual.backward(seed)
        expected.backward(seed)
        assert torch.equal(x.grad, ref_x.grad), f"backward differs at {shape}"


def test_autocast_shared_activation_matches_eager_forward_and_backward():
    for shape in ((4096, 3712), (16384, 3712), (32, 1856)):
        x = torch.randn(shape, device="cuda", dtype=torch.bfloat16, requires_grad=True)
        ref_x = x.detach().clone().requires_grad_(True)
        seed = torch.randn(shape, device="cuda", dtype=torch.float32)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            actual = AutocastReLUSquared()(x)
            expected = F.relu(ref_x).square()
        assert actual.dtype == torch.float32
        assert torch.equal(actual, expected), f"autocast forward differs at {shape}"
        actual.backward(seed)
        expected.backward(seed)
        assert x.grad.dtype == torch.bfloat16
        assert torch.equal(x.grad, ref_x.grad), f"autocast backward differs at {shape}"


def test_autocast_activation_with_autocast_off_matches_eager():
    x = torch.randn(4096, 3712, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    ref_x = x.detach().clone().requires_grad_(True)
    seed = torch.randn(4096, 3712, device="cuda", dtype=torch.bfloat16)
    actual = AutocastReLUSquared()(x)
    expected = F.relu(ref_x).square()
    assert torch.equal(actual, expected)
    actual.backward(seed)
    expected.backward(seed)
    assert torch.equal(x.grad, ref_x.grad)


def test_non_contiguous_input_matches_eager():
    base = torch.randn(32, 2 * 1856, device="cuda", dtype=torch.bfloat16)
    x = base[:, ::2]
    assert not x.is_contiguous()
    assert torch.equal(FusedReLUSquared()(x), F.relu(x).square())


def test_autocast_enabled_is_refused():
    x = torch.randn(16, 1856, device="cuda", dtype=torch.bfloat16)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16), pytest.raises(RuntimeError, match="autocast"):
        FusedReLUSquared()(x)


@gpu_test_main(exact_world_size=1, prefix="fused_relu2", partial_state=False)
def run(ctx) -> dict:
    checks: dict[str, bool] = {}
    record_check(checks, "bf16_forward_and_backward_match_eager", test_bf16_forward_and_backward_match_eager)
    record_check(
        checks, "autocast_shared_activation_matches_eager_forward_and_backward",
        test_autocast_shared_activation_matches_eager_forward_and_backward,
    )
    record_check(
        checks, "autocast_activation_with_autocast_off_matches_eager",
        test_autocast_activation_with_autocast_off_matches_eager,
    )
    record_check(checks, "non_contiguous_input_matches_eager", test_non_contiguous_input_matches_eager)
    record_check(checks, "autocast_enabled_is_refused", test_autocast_enabled_is_refused)
    return {"checks": checks}


if __name__ == "__main__":
    run()
