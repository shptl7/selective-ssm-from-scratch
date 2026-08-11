"""
In Core concept of SSM uses RNN, RNN are not parallelizabe due to their seuqntil nature.
In SSM the operations are linear, we can use associative property, forming a tree structure,
reducing the steps from L to log(L).

====
This is implementaion of Parallel Scan Via Doubling (Hillis-Steele).
===

Memory note. The doubling loop produces ~2*log2(L) intermediate tensors of shape
(B, L, D). Letting autograd differentiate through it therefore costs O(L log L)
activation memory - at L=16384 that is 28 saved tensors, not 2.

_SelectiveScan fixes this: it runs the scan with grad disabled, saves only `a`
and the output `h`, and reconstructs the gradients in backward from the reverse
recurrence. Activation memory becomes O(L) (exactly 2 saved tensors) at the cost
of one extra scan during backward. This is the same recompute-instead-of-store
trade that makes the reference Mamba CUDA kernel "hardware-aware".
"""

import torch
import torch.nn.functional as F
from torch.autograd.function import once_differentiable


def _hillis_steele(a, x):
    """Raw doubling scan for h_t = a_t * h_{t-1} + x_t, h_{-1} = 0.

    Differentiable, but differentiating through it costs O(L log L) memory -
    call parallel_scan() instead unless you specifically want that.
    """
    L = a.size(1)

    # With L == 1 the loop never runs, so return a fresh tensor rather than
    # aliasing the input (h_0 = x_0 because h_{-1} = 0).
    if L == 1:
        return x.clone()

    # No .clone() needed below: L > 1 guarantees at least one iteration, and
    # every operation in the loop rebinds to a freshly allocated tensor.
    a_curr, x_curr = a, x

    i = 1
    while i < L:
        # Shift by 2^i steps, padding with the identity element of each
        # operation: 1 for the multiplicative decay, 0 for the additive input.
        a_prev = torch.cat(
            [torch.ones_like(a_curr[:, :i]), a_curr[:, :-i]],
            dim=1
        )

        x_prev = torch.cat(
            [torch.zeros_like(x_curr[:, :i]), x_curr[:, :-i]],
            dim=1
        )

        # combine the transition matrices and accumulate input
        x_curr = a_curr * x_prev + x_curr
        a_curr = a_curr * a_prev

        i *= 2

    return x_curr


class _SelectiveScan(torch.autograd.Function):
    """O(L)-memory autograd wrapper around the doubling scan.

    Saves 2 tensors (a, h) instead of the ~2*log2(L) the naive graph would keep.

    Backward derivation. With h_t = a_t*h_{t-1} + x_t and g_t = dLoss/dh_t
    accumulated over every path, h_t reaches the loss directly (grad_h_t) and
    through h_{t+1} (whose coefficient on h_t is a_{t+1}):

        g_t = grad_h_t + a_{t+1} * g_{t+1},        a_L := 0

    which is the *same* recurrence run in reverse - so the identical scan can
    compute it on flipped inputs. Then, elementwise:

        dL/dx_t = g_t
        dL/da_t = g_t * h_{t-1},                   h_{-1} := 0
    """

    @staticmethod
    def forward(ctx, a, x):
        # Explicit no_grad so no graph is built even if a caller invokes this
        # outside the usual .apply() path.
        with torch.no_grad():
            h = _hillis_steele(a, x)
        ctx.save_for_backward(a, h)
        return h

    @staticmethod
    @once_differentiable  # first-order only; double-backward errors instead of lying
    def backward(ctx, grad_h):
        a, h = ctx.saved_tensors
        grad_h = grad_h.contiguous()

        # a_next[t] = a[t+1], with a_next[L-1] = 0 so the reverse scan starts
        # from g_{L-1} = grad_h_{L-1} with nothing carried in.
        a_next = torch.cat([a[:, 1:], torch.zeros_like(a[:, :1])], dim=1)

        # Reverse scan: flip, reuse the forward recurrence, flip back.
        g = _hillis_steele(a_next.flip(1), grad_h.flip(1)).flip(1)

        # h_prev[t] = h[t-1], h_prev[0] = 0
        grad_a = None
        if ctx.needs_input_grad[0]:
            h_prev = torch.cat([torch.zeros_like(h[:, :1]), h[:, :-1]], dim=1)
            grad_a = g * h_prev

        grad_x = g if ctx.needs_input_grad[1] else None
        return grad_a, grad_x


def parallel_scan(a, x, recompute=True):
    """
    Simulates a parallel scan operation for recurrence:
    h_t = a_t * h_(t-1) + X_T

    Args:
        a: Tensor of shape (Batch, length, dim), The decay or transition term.
        x: Tensor of shape (Batch, lenght, dim), Input
        recompute: If True (default), use the O(L)-memory custom autograd path
            that reconstructs gradients in backward. If False, let autograd
            differentiate through the doubling loop directly, which costs
            O(L log L) memory. The two must agree numerically - test_engine.py
            asserts that, so keep False available as the reference.

    Returns:
        h: Tensor fo shape (Batch, length, dim), The hidden states
    """
    if recompute:
        return _SelectiveScan.apply(a, x)
    return _hillis_steele(a, x)


def sequential_scan(a, x):
    """
    Just for testing purposes, a sequential scan implementation
    """
    B, L, D = x.size()
    h = torch.zeros(B, D, device = x.device, dtype = x.dtype)
    h_all = []

    for t in range(L):
        h = a[:, t] * h + x[:, t]
        h_all.append(h)

    return torch.stack(h_all, dim =1)
