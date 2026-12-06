"""Fused ReLU²: the eager CPU contract and the activation detector."""

import pytest
import torch
import torch.nn.functional as F
from transformers.activations import ACT2FN

from halo.kernels.fused_relu2 import AutocastReLUSquared, FusedReLUSquared, is_relu2_activation


def test_cpu_forward_matches_eager():
    x = torch.randn(8, 37, dtype=torch.float32)
    assert torch.equal(FusedReLUSquared()(x), F.relu(x).square())


def test_autocast_wrapper_cpu_forward_matches_eager():
    x = torch.randn(8, 37, dtype=torch.float32)
    assert torch.equal(AutocastReLUSquared()(x), F.relu(x).square())


def test_detects_relu2_and_rejects_other_activations():
    assert is_relu2_activation(ACT2FN["relu2"])
    assert not is_relu2_activation(ACT2FN["silu"])
    assert not is_relu2_activation(lambda x: x)
    assert not is_relu2_activation(None)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
