import torch

from models.ssm_scan import parallel_scan, selective_scan, sequential_scan


def test_scan_correctness():
    """Parallel scan must match the sequential recurrence at any length."""
    torch.manual_seed(42)

    # Non-powers-of-2 included on purpose: the doubling loop pads with the
    # identity (1 for a, 0 for x), and a ragged length is where that goes wrong.
    for L in [1, 2, 3, 5, 8, 16, 17, 31, 64, 127, 512]:
        B, D = 2, 4
        a = torch.rand(B, L, D)
        x = torch.rand(B, L, D)

        diff = (sequential_scan(a, x) - parallel_scan(a, x)).abs().max().item()
        assert diff < 1e-5, f"L={L}: max diff {diff:.3e}"
        print(f"  L={L:<5} max diff {diff:.3e}")


def test_scan_decay_regime():
    """The regime the SSM actually uses: a = exp(dt*A) close to 1, long L."""
    torch.manual_seed(0)
    for L in [1024, 4096]:
        a = torch.exp(-torch.rand(1, L, 8) * 0.5)
        x = torch.randn(1, L, 8)
        diff = (sequential_scan(a, x) - parallel_scan(a, x)).abs().max().item()
        assert diff < 1e-4, f"L={L}: max diff {diff:.3e}"
        print(f"  decay L={L:<5} max diff {diff:.3e}")


def test_scan_gradients_match():
    """Backward through the scan must match the sequential reference too."""
    torch.manual_seed(0)
    B, L, D = 2, 32, 4
    a0 = torch.rand(B, L, D)
    x0 = torch.rand(B, L, D)

    grads = []
    for fn in (sequential_scan, parallel_scan):
        a = a0.clone().requires_grad_(True)
        x = x0.clone().requires_grad_(True)
        fn(a, x).sum().backward()
        grads.append((a.grad, x.grad))

    for name, g_seq, g_par in [("a", grads[0][0], grads[1][0]),
                               ("x", grads[0][1], grads[1][1])]:
        diff = (g_seq - g_par).abs().max().item()
        assert diff < 1e-4, f"grad wrt {name}: max diff {diff:.3e}"
        print(f"  grad wrt {name}: max diff {diff:.3e}")


def test_custom_backward_gradcheck():
    """Gold standard: numerical jacobian vs the hand-written backward, float64."""
    torch.manual_seed(0)
    for L in [1, 2, 5, 16, 23, 70]:  # 70: several chunks plus a padded tail
        a = (torch.rand(2, L, 3, dtype=torch.float64) * 0.9 + 0.05).requires_grad_(True)
        x = torch.randn(2, L, 3, dtype=torch.float64, requires_grad=True)
        assert torch.autograd.gradcheck(
            lambda a_, x_: parallel_scan(a_, x_, recompute=True),
            (a, x), eps=1e-6, atol=1e-8, rtol=1e-5,
        ), f"gradcheck failed at L={L}"
        print(f"  L={L:<4} gradcheck OK")


def test_custom_backward_matches_reference_paths():
    """Recompute backward == autograd-through-the-loop == sequential reference."""
    torch.manual_seed(0)
    B, L, D = 2, 64, 4
    a0 = torch.rand(B, L, D, dtype=torch.float64) * 0.9 + 0.05
    x0 = torch.randn(B, L, D, dtype=torch.float64)
    w = torch.randn(B, L, D, dtype=torch.float64)  # non-uniform upstream grad

    def grads_of(fn):
        a = a0.clone().requires_grad_(True)
        x = x0.clone().requires_grad_(True)
        (fn(a, x) * w).sum().backward()
        return a.grad, x.grad

    ga_new, gx_new = grads_of(lambda a, x: parallel_scan(a, x, recompute=True))
    ga_ref, gx_ref = grads_of(lambda a, x: parallel_scan(a, x, recompute=False))
    ga_seq, gx_seq = grads_of(sequential_scan)

    for label, ref_a, ref_x in [("autograd-loop", ga_ref, gx_ref),
                                ("sequential", ga_seq, gx_seq)]:
        da = (ga_new - ref_a).abs().max().item()
        dx = (gx_new - ref_x).abs().max().item()
        assert da < 1e-10 and dx < 1e-10, f"vs {label}: da={da:.3e} dx={dx:.3e}"
        print(f"  vs {label:<14} da={da:.3e} dx={dx:.3e}")


def test_saved_tensor_count_is_constant():
    """The O(L) memory claim, measured directly by counting saved tensors.

    The naive graph saves ~2*log2(L) tensors of shape (B,L,D); the custom
    Function must save exactly 2 (a and h) regardless of L.
    """
    def count_saved(fn, L):
        saved = []
        a = (torch.rand(1, L, 2) * 0.9 + 0.05).requires_grad_(True)
        x = torch.randn(1, L, 2, requires_grad=True)
        with torch.autograd.graph.saved_tensors_hooks(
            lambda t: (saved.append(tuple(t.shape)), t)[1], lambda t: t
        ):
            fn(a, x)
        return saved

    for L in [64, 512, 4096]:
        new = count_saved(lambda a, x: parallel_scan(a, x, recompute=True), L)
        old = count_saved(lambda a, x: parallel_scan(a, x, recompute=False), L)
        print(f"  L={L:<6} recompute saves {len(new):<3} | naive graph saves {len(old)}")
        assert len(new) == 2, f"L={L}: expected 2 saved tensors, got {len(new)}"
        assert len(old) > len(new), "naive path should save strictly more"


def test_double_backward_errors_loudly():
    """once_differentiable: a second-order call must raise, not return garbage."""
    a = (torch.rand(1, 8, 2) * 0.9 + 0.05).requires_grad_(True)
    x = torch.randn(1, 8, 2, requires_grad=True)
    h = parallel_scan(a, x, recompute=True)
    (g,) = torch.autograd.grad(h.sum(), x, create_graph=True)
    try:
        torch.autograd.grad(g.sum(), x)
    except RuntimeError:
        return
    raise AssertionError("double backward silently produced a value")



def _s6_inputs(B, L, D, N, dtype=torch.float64):
    """x, dt, A, Bm, Cm in the ranges the layer produces: dt > 0, A < 0."""
    x = torch.randn(B, L, D, dtype=dtype)
    dt = torch.rand(B, L, D, dtype=dtype) * 0.5 + 0.01
    A = -torch.rand(D, N, dtype=dtype) * 3 - 0.1
    Bm, Cm = torch.randn(B, L, N, dtype=dtype), torch.randn(B, L, N, dtype=dtype)
    return [t.requires_grad_(True) for t in (x, dt, A, Bm, Cm)]


def _s6_materialized(x, dt, A, Bm, Cm):
    """The same recurrence with bar_A and dt*B*x built at full size, one step at a time."""
    bar_A = torch.exp(dt.unsqueeze(-1) * A)
    u = dt.unsqueeze(-1) * Bm.unsqueeze(2) * x.unsqueeze(-1)
    B, L, D, N = bar_A.shape
    h = sequential_scan(bar_A.reshape(B, L, -1), u.reshape(B, L, -1)).view(B, L, D, N)
    return (h * Cm.unsqueeze(2)).sum(-1)


def test_selective_scan_matches_materialized():
    """Folding the discretization in must not change y or any of the five gradients."""
    torch.manual_seed(0)
    for L in [1, 5, 32, 70]:  # one step, a partial chunk, exactly one chunk, chunks plus a padded tail
        ins = _s6_inputs(2, L, 3, 4)
        w = torch.randn(2, L, 3, dtype=torch.float64)
        y, y_ref = selective_scan(*ins), _s6_materialized(*ins)
        grads = torch.autograd.grad((y * w).sum(), ins)
        grads_ref = torch.autograd.grad((y_ref * w).sum(), ins)
        assert (y - y_ref).abs().max() < 1e-12, f"L={L}: forward differs"
        for name, g, r in zip(("x", "dt", "A", "B", "C"), grads, grads_ref):
            diff = (g - r).abs().max().item()
            assert diff < 1e-12, f"L={L}: grad wrt {name} differs by {diff:.3e}"


def test_selective_scan_gradcheck():
    torch.manual_seed(0)
    for L in [1, 5, 70]:
        assert torch.autograd.gradcheck(selective_scan, _s6_inputs(2, L, 3, 4),
                                        eps=1e-6, atol=1e-8, rtol=1e-5), f"gradcheck failed at L={L}"


def test_selective_scan_keeps_no_scan_sized_tensor():
    """The point of fusing: nothing of shape (B, L, D*N) survives until backward."""
    B, L, D, N = 1, 256, 8, 16
    saved = []
    with torch.autograd.graph.saved_tensors_hooks(lambda t: (saved.append(t.numel()), t)[1], lambda t: t):
        selective_scan(*_s6_inputs(B, L, D, N, dtype=torch.float32))
    assert saved and max(saved) < B * L * D * N, f"saved numels {saved}; scan-sized is {B * L * D * N}"
