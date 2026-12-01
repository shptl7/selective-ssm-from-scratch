"""
Parallel scan for the SSM recurrence h_t = a_t * h_{t-1} + x_t.

An RNN cannot be parallelized over time because its update is nonlinear. This update
is linear, so combining two steps is associative and the steps can be combined as a
tree, cutting the sequential depth from L to log2(L). The tree here is the doubling
(Hillis-Steele) scan.

Memory note. The doubling loop produces ~2*log2(L) intermediate tensors of shape
(B, L, D). Letting autograd differentiate through it therefore costs O(L log L)
activation memory - at L=16384 that is 28 saved tensors, not 2.

_SelectiveScan fixes this: it runs the scan with grad disabled, saves only `a`
and the output `h`, and reconstructs the gradients in backward from the reverse
recurrence. Activation memory becomes O(L) (exactly 2 saved tensors) at the cost
of one extra scan during backward. This is the same recompute-instead-of-store
trade that makes the reference Mamba CUDA kernel "hardware-aware".

Speed note. Doubling does O(L log L) work, re-reading the whole (B, L, D) tensor
log2(L) times, and the scan is bandwidth-bound, so that factor is the cost.
_SelectiveScan therefore runs _chunked_scan: a plain recurrence inside chunks of
CHUNK steps (all chunks advance together), doubling only over the L/CHUNK chunk
end states. O(L) work at depth CHUNK + log2(L/CHUNK). On a laptop CPU at the
enwik8 config (batch 8, L=1024) the scan is ~10x faster than doubling and a full
training step ~3x faster (4.3x on an L4); experiments/scan_speed.py measures both.
_hillis_steele stays as the differentiable reference (recompute=False).
"""

import torch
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


# On CPU, 16-64 are within ~1.5x of each other for the scan alone and ~1.1x for a
# full training step. On an L4 at the enwik8 config, 64 is 3% faster than 32 and
# 16 is 13% slower.
CHUNK = 32


def _chunked_scan(a, x):
    """Same recurrence and contract as _hillis_steele, in O(L) work.

    Writes through out= and in place, so it is not differentiable; only
    _SelectiveScan calls it, with grad disabled.
    """
    B, L = a.shape[:2]
    rest = a.shape[2:]
    T = min(CHUNK, L)
    n = -(-L // T)
    pad = n * T - L
    if pad:  # identity elements: a=1, x=0 leave the state unchanged
        a = torch.cat([a, a.new_ones(B, pad, *rest)], 1)
        x = torch.cat([x, x.new_zeros(B, pad, *rest)], 1)
    a, x = a.reshape(B, n, T, -1), x.reshape(B, n, T, -1)

    # Local states from a zero start, and decay[t] = a_0 * ... * a_t within each chunk.
    h, decay = torch.empty_like(x), torch.empty_like(a)
    h[:, :, 0], decay[:, :, 0] = x[:, :, 0], a[:, :, 0]
    for t in range(1, T):
        torch.addcmul(x[:, :, t], a[:, :, t], h[:, :, t - 1], out=h[:, :, t])
        torch.mul(a[:, :, t], decay[:, :, t - 1], out=decay[:, :, t])

    if n > 1:
        # True state after each chunk, then carry chunk k's into chunk k+1.
        end = _hillis_steele(decay[:, :, -1], h[:, :, -1])
        h[:, 1:] += decay[:, 1:] * end[:, :-1].unsqueeze(2)

    h = h.view(B, n * T, *rest)
    return h[:, :L].contiguous() if pad else h


class _SelectiveScan(torch.autograd.Function):
    """O(L)-memory autograd wrapper around the chunked scan.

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
            h = _chunked_scan(a, x)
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
        g = _chunked_scan(a_next.flip(1), grad_h.flip(1)).flip(1)

        # h_prev[t] = h[t-1], h_prev[0] = 0
        grad_a = None
        if ctx.needs_input_grad[0]:
            h_prev = torch.cat([torch.zeros_like(h[:, :1]), h[:, :-1]], dim=1)
            grad_a = g * h_prev

        grad_x = g if ctx.needs_input_grad[1] else None
        return grad_a, grad_x


def parallel_scan(a, x, recompute=True):
    """
    Parallel scan for the recurrence h_t = a_t * h_{t-1} + x_t, with h_{-1} = 0.

    Args:
        a: Tensor of shape (Batch, Length, Dim), the decay or transition term.
        x: Tensor of shape (Batch, Length, Dim), the input.
        recompute: If True (default), use the O(L)-memory custom autograd path
            that reconstructs gradients in backward. If False, let autograd
            differentiate through the doubling loop directly, which costs
            O(L log L) memory. The two must agree numerically - test_engine.py
            asserts that, so keep False available as the reference.

    Returns:
        h: Tensor of shape (Batch, Length, Dim), the hidden states.
    """
    if recompute:
        return _SelectiveScan.apply(a, x)
    return _hillis_steele(a, x)


def sequential_scan(a, x):
    """Reference loop over the sequence, one step at a time. Used by the tests."""
    B, L, D = x.size()
    h = torch.zeros(B, D, device = x.device, dtype = x.dtype)
    h_all = []

    for t in range(L):
        h = a[:, t] * h + x[:, t]
        h_all.append(h)

    return torch.stack(h_all, dim =1)
