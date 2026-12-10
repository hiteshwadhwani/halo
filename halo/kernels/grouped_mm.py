"""``torch.nn.functional.grouped_mm`` with a backward that materializes the broadcast (zero-stride) grads SM100+
rejects (``"Invalid strides/sizes, got [0, 0, 0]"``), offsets cast to int32, and optional deferred weight-gradient
execution for overlapping expert ``dW`` with async DeepEP dispatch backward (``HALO_EP_BW_OVERLAP``)."""

from __future__ import annotations

import contextlib
import threading
from collections.abc import Callable

import torch
import torch.nn.functional as F
from torch.autograd import Function

from halo.env import env_flag

# torch's grouped GEMM reads every operand's trailing stride as a multiple of this; a rank or width below it is refused
# with a stride error at the first matmul, not at construction.
GROUPED_MM_STRIDE_ALIGNMENT_BYTES = 16
# torch's bf16 grouped GEMM (GroupMM.cu, SM 9.x and 10.x) takes a small CUTLASS tile where the rows per group (for the
# weight gradient, the weight's input width) or the output width is at most this, else a large one: two per layout.
GROUPED_MM_SMALL_TILE_DIM = 128

_wgrad_tls = threading.local()


def uses_ep_bw_overlap() -> bool:
    """Whether to defer expert grouped_mm weight gradients into async DeepEP dispatch backward."""
    return env_flag("HALO_EP_BW_OVERLAP", False)


def _active_wgrad_queue() -> list[Callable[[], None]] | None:
    stack = getattr(_wgrad_tls, "stack", None)
    return stack[-1] if stack else None


@contextlib.contextmanager
def defer_grouped_mm_wgrad(queue: list[Callable[[], None]] | None):
    """Scope inside which leaf-parameter ``grouped_mm`` weight gradients enqueue onto ``queue`` instead of
    running inline during backward, so DeepEP dispatch backward can overlap them on the compute stream."""
    if queue is None:
        yield
        return
    stack = getattr(_wgrad_tls, "stack", None)
    if stack is None:
        stack = _wgrad_tls.stack = []
    stack.append(queue)
    try:
        yield
    finally:
        stack.pop()


def _materialize_grad_output(grad_output: torch.Tensor) -> torch.Tensor:
    if any(s == 0 for s in grad_output.stride()):
        if grad_output.numel() == 0:
            # ``contiguous()`` keeps a 0-element broadcast grad's [0, 0] strides, and the kernel validates strides even
            # at M == 0, which an EP rank routed zero tokens reaches.
            return torch.empty(grad_output.shape, dtype=grad_output.dtype, device=grad_output.device)
        return grad_output.contiguous()
    return grad_output


def grouped_mm_grads(mat_a, mat_b, grad_output, offs, needs_a: bool, needs_b: bool):
    """``grad_output`` and the operands must already share a dtype, as mixed-dtype ``grouped_mm`` raises."""
    grad_output = _materialize_grad_output(grad_output)
    grad_a = F.grouped_mm(grad_output, mat_b.transpose(-2, -1), offs=offs) if needs_a else None
    grad_b = F.grouped_mm(mat_a.transpose(-2, -1), grad_output, offs=offs) if needs_b else None
    return grad_a, grad_b


def _can_defer_wgrad_param(param: torch.Tensor) -> bool:
    return (
        isinstance(param, torch.nn.Parameter)
        and param.is_leaf
        and param.requires_grad
        and not getattr(param, "_post_accumulate_grad_hooks", None)
        and not getattr(param, "_backward_hooks", None)
    )


class _GroupedMMFunction(Function):
    """``aten::_grouped_mm`` registers no autocast kernel, so the output carries ``mat_a``'s dtype even
    inside the expert compute's ``autocast`` scope, and ``backward`` hands ``grad_output`` on uncast."""

    @staticmethod
    def forward(ctx, mat_a, mat_b, offs):
        if offs is not None:
            offs = offs.to(torch.int32)
        ctx.save_for_backward(mat_a, mat_b, offs)
        queue = _active_wgrad_queue()
        if queue is not None and _can_defer_wgrad_param(mat_b):
            ctx.wgrad_queue = queue
            ctx.wgrad_param = mat_b
        else:
            ctx.wgrad_queue = None
            ctx.wgrad_param = None
        return F.grouped_mm(mat_a, mat_b, offs=offs)

    @staticmethod
    def backward(ctx, grad_output):
        mat_a, mat_b, offs = ctx.saved_tensors
        queue = ctx.wgrad_queue
        if queue is not None and ctx.needs_input_grad[1]:
            grad_out = _materialize_grad_output(grad_output)
            grad_mat_a = F.grouped_mm(grad_out, mat_b.transpose(-2, -1), offs=offs) if ctx.needs_input_grad[0] else None
            param = ctx.wgrad_param

            def _compute_and_accumulate_wgrad(
                a: torch.Tensor = mat_a, go: torch.Tensor = grad_out, o: torch.Tensor | None = offs, p=param
            ) -> None:
                dw = F.grouped_mm(a.transpose(-2, -1), go, offs=o)
                if p.grad is None:
                    p.grad = dw
                else:
                    p.grad.add_(dw)

            queue.append(_compute_and_accumulate_wgrad)
            return grad_mat_a, None, None
        grad_mat_a, grad_mat_b = grouped_mm_grads(
            mat_a, mat_b, grad_output, offs, ctx.needs_input_grad[0], ctx.needs_input_grad[1]
        )
        return grad_mat_a, grad_mat_b, None


def grouped_mm(mat_a, mat_b, *, offs=None):
    return _GroupedMMFunction.apply(mat_a, mat_b, offs)
