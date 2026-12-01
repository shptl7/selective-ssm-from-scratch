"""The Triton scan against the fused PyTorch op it replaces.

Without a GPU the kernels run in Triton's interpreter, which must be switched on before
models.ssm_triton is imported, so that import happens inside _triton_scan(). Skipped where
triton is not installed (the lockfile has it on Linux only).
"""

import os

import pytest
import torch

from models.selective_ssm import SelectiveSSM
from models.ssm_scan import selective_scan

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
if DEVICE == "cpu":
    os.environ.setdefault("TRITON_INTERPRET", "1")
pytest.importorskip("triton")


def _triton_scan():
    from models.ssm_triton import selective_scan_triton
    return selective_scan_triton


# The largest error over the reference's largest entry, or the largest error itself where the
# reference is all zeros. A's gradient at L=1 is (no earlier state to decay), and there a GPU
# fuses h_t - u_t into one fma, which returns the rounding error of u_t (~1e-8) instead of 0.
def _rel(got, ref):
    scale = ref.abs().max()
    return ((got.double() - ref).abs().max() / (scale if scale > 0 else 1)).item()


@pytest.mark.parametrize("L", [1, 32, 70])  # one step, exactly one chunk, chunks plus a padded tail
def test_triton_scan_matches_fused(L):
    torch.manual_seed(0)
    B, D, N = 2, 24, 8  # 24 channels: one full block of 16 and one masked
    x = torch.randn(B, L, D)
    dt = torch.rand(B, L, D) * 0.5 + 0.01
    A = -torch.rand(D, N) * 3 - 0.1
    Bm, Cm = torch.randn(B, L, N), torch.randn(B, L, N)
    w = torch.randn(B, L, D)

    ins = [t.to(DEVICE).requires_grad_(True) for t in (x, dt, A, Bm, Cm)]
    y = _triton_scan()(*ins)
    grads = torch.autograd.grad((y * w.to(DEVICE)).sum(), ins)

    ref_ins = [t.double().requires_grad_(True) for t in (x, dt, A, Bm, Cm)]
    y_ref = selective_scan(*ref_ins)
    grads_ref = torch.autograd.grad((y_ref * w.double()).sum(), ref_ins)

    assert _rel(y.cpu(), y_ref) < 1e-5, "forward differs"
    for name, g, r in zip(("x", "dt", "A", "B", "C"), grads, grads_ref):
        err = _rel(g.cpu(), r)
        assert err < 1e-5, f"L={L}: grad wrt {name} off by {err:.2e} relative"


def test_triton_layer_matches_fused():
    torch.manual_seed(0)
    layer = SelectiveSSM(d_model=16, d_state=8).to(DEVICE)
    u = torch.randn(2, 40, 16, device=DEVICE)
    results = {}
    for scan in ("fused", "triton"):
        layer.scan = scan
        layer.zero_grad()
        out = layer(u)
        out.pow(2).sum().backward()
        results[scan] = (out.detach(), [p.grad.clone() for p in layer.parameters()])
    (out, grads), (ref_out, ref_grads) = results["triton"], results["fused"]
    assert _rel(out, ref_out.double()) < 1e-5
    worst = max(_rel(g, r.double()) for g, r in zip(grads, ref_grads))
    assert worst < 1e-5, f"worst parameter gradient off by {worst:.2e} relative"
