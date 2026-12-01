"""
selective_scan (models/ssm_scan.py) as Triton kernels: same inputs, outputs and gradients.

Forward. One program per (batch row, block of BLOCK_D channels) walks the sequence with
that block's (BLOCK_D, d_state) state in registers. Per step it reads dt, x (BLOCK_D
floats each) and B, C (d_state each) and writes BLOCK_D outputs, so bar_A and h never
reach global memory. It also writes the state at the start of every CHUNK steps, 1/CHUNK
of the full state, which is all backward keeps besides the inputs.

Backward walks the chunks in reverse. For each one it replays the chunk forward from its
saved start state into a small per-program scratch buffer (CHUNK x BLOCK_D x d_state),
then runs the reverse recurrence g_t = C_t*dy_t + bar_A_{t+1}*g_{t+1} back through it,
using bar_A_t*h_{t-1} = h_t - u_t as the fused PyTorch op does. Gradients that sum over
channels (B, C) are written per channel block and summed afterwards, and A's per batch
row, so the result does not depend on atomic ordering.

The wrapper pads the sequence to whole chunks, so the kernels need no time masks. The
sequence is walked one step at a time, so the work is parallel over batch x channel
blocks only. float32 only; d_state must be a power of two. Runs on CUDA, or on CPU tensors
with TRITON_INTERPRET=1 set before this module is imported, which is how the tests run it.
"""

import torch
import torch.nn.functional as F
import triton
import triton.language as tl
from torch.autograd.function import once_differentiable

BLOCK_D = 16
CHUNK = 32
NUM_WARPS = 2


@triton.jit
def _fwd_kernel(X, DT, A, Bm, Cm, Y, S, L, D, n_chunks,
                N: tl.constexpr, T: tl.constexpr, BD: tl.constexpr):
    b = tl.program_id(0)
    d = tl.program_id(1) * BD + tl.arange(0, BD)
    n = tl.arange(0, N)
    dm = d < D
    a = tl.load(A + d[:, None] * N + n[None, :], mask=dm[:, None], other=0.0)
    h = tl.zeros((BD, N), dtype=tl.float32)
    for k in range(n_chunks):
        tl.store(S + ((b * n_chunks + k) * D + d[:, None]) * N + n[None, :], h, mask=dm[:, None])
        for s in range(T):
            t = k * T + s
            row = b * L + t
            dt = tl.load(DT + row * D + d, mask=dm, other=0.0)
            x = tl.load(X + row * D + d, mask=dm, other=0.0)
            bt = tl.load(Bm + row * N + n)
            ct = tl.load(Cm + row * N + n)
            h = tl.exp(dt[:, None] * a) * h + (dt * x)[:, None] * bt[None, :]
            tl.store(Y + row * D + d, tl.sum(h * ct[None, :], axis=1), mask=dm)


@triton.jit
def _bwd_kernel(X, DT, A, Bm, Cm, GY, S, H, GX, GDT, GA, GB, GC, L, D, n_chunks, NDB,
                N: tl.constexpr, T: tl.constexpr, BD: tl.constexpr):
    b = tl.program_id(0)
    pd = tl.program_id(1)
    d = pd * BD + tl.arange(0, BD)
    n = tl.arange(0, N)
    dm = d < D
    a = tl.load(A + d[:, None] * N + n[None, :], mask=dm[:, None], other=0.0)
    slab = tl.arange(0, BD)[:, None] * N + n[None, :]
    H = H + (b * NDB + pd) * T * BD * N
    part = (b * NDB + pd) * L  # row offset into the per-block partials of dB and dC

    g = tl.zeros((BD, N), dtype=tl.float32)       # dLoss/dh at the step after the current one
    a_next = tl.zeros((BD, N), dtype=tl.float32)  # bar_A at that step; 0 past the end
    ga = tl.zeros((BD, N), dtype=tl.float32)
    for kk in range(n_chunks):
        k = n_chunks - 1 - kk
        h = tl.load(S + ((b * n_chunks + k) * D + d[:, None]) * N + n[None, :], mask=dm[:, None], other=0.0)
        for s in range(T):
            t = k * T + s
            row = b * L + t
            dt = tl.load(DT + row * D + d, mask=dm, other=0.0)
            x = tl.load(X + row * D + d, mask=dm, other=0.0)
            bt = tl.load(Bm + row * N + n)
            h = tl.exp(dt[:, None] * a) * h + (dt * x)[:, None] * bt[None, :]
            tl.store(H + s * BD * N + slab, h)
        tl.debug_barrier()
        for ss in range(T):
            s = T - 1 - ss
            t = k * T + s
            row = b * L + t
            dt = tl.load(DT + row * D + d, mask=dm, other=0.0)
            x = tl.load(X + row * D + d, mask=dm, other=0.0)
            bt = tl.load(Bm + row * N + n)
            ct = tl.load(Cm + row * N + n)
            gy = tl.load(GY + row * D + d, mask=dm, other=0.0)
            h = tl.load(H + s * BD * N + slab)
            dtx = dt * x
            g = gy[:, None] * ct[None, :] + a_next * g
            gd = g * (h - dtx[:, None] * bt[None, :])  # dLoss/d(dt*A)
            gbx = tl.sum(g * bt[None, :], axis=1)
            tl.store(GX + row * D + d, gbx * dt, mask=dm)
            tl.store(GDT + row * D + d, tl.sum(gd * a, axis=1) + gbx * x, mask=dm)
            tl.store(GB + (part + t) * N + n, tl.sum(g * dtx[:, None], axis=0))
            tl.store(GC + (part + t) * N + n, tl.sum(h * gy[:, None], axis=0))
            ga += gd * dt[:, None]
            a_next = tl.exp(dt[:, None] * a)
        tl.debug_barrier()  # the next chunk overwrites the scratch buffer
    tl.store(GA + (b * D + d[:, None]) * N + n[None, :], ga, mask=dm[:, None])


class _TritonSelectiveScan(torch.autograd.Function):

    @staticmethod
    def forward(ctx, x, dt, A, Bm, Cm):
        x, dt, A, Bm, Cm = (t.contiguous() for t in (x, dt, A, Bm, Cm))
        for t in (x, dt, A, Bm, Cm):
            if t.dtype != torch.float32:
                raise TypeError(f"the Triton scan is float32 only, got {t.dtype}")
        Bsz, L, D = x.shape
        N = A.shape[1]
        if N & (N - 1):
            raise ValueError(f"d_state must be a power of two, got {N}")
        n_chunks = triton.cdiv(L, CHUNK)
        pad = n_chunks * CHUNK - L
        if pad:  # dt = x = 0 makes bar_A = 1 and the input 0, so the state passes through
            x, dt, Bm, Cm = (F.pad(t, (0, 0, 0, pad)) for t in (x, dt, Bm, Cm))
        y = torch.empty_like(x)
        states = x.new_empty(Bsz, n_chunks, D, N)
        _fwd_kernel[(Bsz, triton.cdiv(D, BLOCK_D))](
            x, dt, A, Bm, Cm, y, states, L + pad, D, n_chunks,
            N=N, T=CHUNK, BD=BLOCK_D, num_warps=NUM_WARPS)
        ctx.save_for_backward(x, dt, A, Bm, Cm, states)
        ctx.L = L
        return y[:, :L].contiguous() if pad else y

    @staticmethod
    @once_differentiable
    def backward(ctx, gy):
        x, dt, A, Bm, Cm, states = ctx.saved_tensors  # padded to whole chunks
        Bsz, Lp, D = x.shape
        L, N = ctx.L, A.shape[1]
        gy = F.pad(gy, (0, 0, 0, Lp - L)) if Lp > L else gy.contiguous()
        ndb = triton.cdiv(D, BLOCK_D)
        gx, gdt = torch.empty_like(x), torch.empty_like(dt)
        gA = x.new_empty(Bsz, D, N)
        gB = x.new_empty(Bsz, ndb, Lp, N)
        gC = torch.empty_like(gB)
        scratch = x.new_empty(Bsz, ndb, CHUNK, BLOCK_D, N)
        _bwd_kernel[(Bsz, ndb)](
            x, dt, A, Bm, Cm, gy, states, scratch, gx, gdt, gA, gB, gC, Lp, D, states.shape[1], ndb,
            N=N, T=CHUNK, BD=BLOCK_D, num_warps=NUM_WARPS)
        return gx[:, :L], gdt[:, :L], gA.sum(0), gB.sum(1)[:, :L], gC.sum(1)[:, :L]


def selective_scan_triton(x, dt, A, Bm, Cm):
    """Drop-in for models.ssm_scan.selective_scan; see the module docstring."""
    return _TritonSelectiveScan.apply(x, dt, A, Bm, Cm)
