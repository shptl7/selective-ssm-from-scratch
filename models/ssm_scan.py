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

Fused note. parallel_scan still needs bar_A = exp(dt*A) and dt*B*x materialized at
(B, L, d_inner*d_state), and autograd keeps those plus h for backward: three tensors per
layer, d_state times wider than anything else in the layer. selective_scan takes the
undiscretized (B, L, d_inner) and (B, L, d_state) inputs instead, builds bar_A and h only
inside forward, keeps just those inputs for backward, and rebuilds bar_A and h there. It
trades one extra forward scan per backward for no scan-sized activations between the
passes. models/ssm_triton.py is the same op as Triton kernels.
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


def _discretize(x, dt, A, Bm):
    """bar_A = exp(dt*A) and the scan input dt*B*x, each as (B, L, D*N)."""
    Bsz, L, _ = x.shape
    bar_A = torch.exp(dt.unsqueeze(-1) * A)
    u = (dt * x).unsqueeze(-1) * Bm.unsqueeze(2)
    return bar_A.view(Bsz, L, -1), u.view(Bsz, L, -1)


class _FusedSelectiveScan(torch.autograd.Function):
    """y = selective_scan(x, dt, A, Bm, Cm); see the Fused note above.

    With u_t = dt_t*B_t*x_t, bar_A_t = exp(dt_t*A) and g_t = dLoss/dh_t,

        g_t = C_t * dLoss/dy_t + bar_A_{t+1} * g_{t+1}      (the reverse recurrence)
        dLoss/du_t = g_t
        dLoss/d(dt_t*A) = g_t * bar_A_t * h_{t-1} = g_t * (h_t - u_t)

    and everything else is a contraction of those. The last identity is why backward
    needs no shifted copy of h.
    """

    @staticmethod
    def forward(ctx, x, dt, A, Bm, Cm):
        with torch.no_grad():
            h = _chunked_scan(*_discretize(x, dt, A, Bm)).view(*x.shape, -1)
            y = (h @ Cm.unsqueeze(-1)).squeeze(-1)
        ctx.save_for_backward(x, dt, A, Bm, Cm)
        return y

    @staticmethod
    @once_differentiable
    def backward(ctx, gy):
        x, dt, A, Bm, Cm = ctx.saved_tensors
        gy = gy.contiguous()
        Bsz, L, D = x.shape
        bar_A, u = _discretize(x, dt, A, Bm)
        h = _chunked_scan(bar_A, u).view(Bsz, L, D, -1)
        del bar_A
        grad_C = (gy.unsqueeze(-2) @ h).squeeze(-2)

        # The reverse recurrence in flipped time: step s of the flip multiplies by bar_A at
        # flipped step s-1, and by 0 at s=0 (nothing comes after the last token).
        dt_r = dt.flip(1)
        dt_next = torch.cat([torch.zeros_like(dt_r[:, :1]), dt_r[:, :-1]], 1)
        coef = torch.exp(dt_next.unsqueeze(-1) * A)
        coef[:, 0] = 0
        direct = gy.flip(1).unsqueeze(-1) * Cm.flip(1).unsqueeze(2)
        g = _chunked_scan(coef.view(Bsz, L, -1), direct.view(Bsz, L, -1))
        g = g.view(Bsz, L, D, -1).flip(1)
        del coef, direct

        gd = h.sub_(u.view_as(h)).mul_(g)  # dLoss/d(dt*A), written over h
        del u
        grad_A = torch.einsum("bldn,bld->dn", gd, dt)
        gBx = (g @ Bm.unsqueeze(-1)).squeeze(-1)
        grad_dt = gd.mul_(A).sum(-1) + gBx * x
        grad_x = gBx * dt
        grad_B = ((dt * x).unsqueeze(-2) @ g).squeeze(-2)
        # A may be float32 under a float64 model (the layer computes it with .float()).
        return grad_x, grad_dt, grad_A.to(A.dtype), grad_B, grad_C


def selective_scan(x, dt, A, Bm, Cm):
    """The S6 recurrence with its discretization folded in, as one autograd op.

        h_t = exp(dt_t * A) * h_{t-1} + dt_t * B_t * x_t,   h_{-1} = 0
        y_t = C_t . h_t

    Args:
        x, dt: (Batch, Length, D). dt is the positive step size (softplus output).
        A: (D, N), negative.
        Bm, Cm: (Batch, Length, N).

    Returns:
        y: (Batch, Length, D). Autograd keeps only the five inputs for backward.
    """
    return _FusedSelectiveScan.apply(x, dt, A, Bm, Cm)


def sequential_scan(a, x):
    """Reference loop over the sequence, one step at a time. Used by the tests."""
    B, L, D = x.size()
    h = torch.zeros(B, D, device = x.device, dtype = x.dtype)
    h_all = []

    for t in range(L):
        h = a[:, t] * h + x[:, t]
        h_all.append(h)

    return torch.stack(h_all, dim =1)
