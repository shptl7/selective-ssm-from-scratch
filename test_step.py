"""
Parallel/recurrent equivalence: the standard SSM correctness check.

forward() computes all L positions with a parallel scan. step() computes one
position at a time with an explicit recurrence. They share the projections but
NOT the temporal machinery, so agreement is independent evidence that the
discretization (bar_A, bar_B), the causal conv indexing, and the scan are all
mutually consistent. test_engine.py only compares the scan to another scan.

Run:  python test_step.py     (or: pytest test_step.py)
"""

import torch

from models.network import SSMNet
from models.selective_ssm import SelectiveSSM


def _max_diff(a, b):
    return (a - b).abs().max().item()


def test_layer_recurrent_equivalence():
    """SelectiveSSM.step over a sequence == SelectiveSSM.forward on it."""
    torch.manual_seed(0)
    B, L, D = 2, 40, 16
    layer = SelectiveSSM(d_model=D, d_state=8, d_conv=4).double().eval()
    u = torch.randn(B, L, D, dtype=torch.float64)

    with torch.no_grad():
        parallel = layer(u)

        h, conv_state = layer.allocate_inference_cache(B, dtype=torch.float64)
        steps = []
        for t in range(L):
            out, (h, conv_state) = layer.step(u[:, t], h, conv_state)
            steps.append(out)
        recurrent = torch.stack(steps, dim=1)

    diff = _max_diff(parallel, recurrent)
    print(f"  layer  max diff {diff:.3e}")
    assert diff < 1e-9, f"step() diverges from forward(): {diff:.3e}"


def test_network_recurrent_equivalence():
    """Full-stack check, including residual stream and both norms."""
    torch.manual_seed(0)
    B, L, V = 2, 48, 32
    model = SSMNet(vocab_size=V, d_model=24, n_layers=3, d_state=8).double().eval()
    tokens = torch.randint(0, V, (B, L))

    with torch.no_grad():
        parallel = model(tokens)

        caches = model.allocate_inference_cache(B, dtype=torch.float64)
        steps = []
        for t in range(L):
            logits, caches = model.step(tokens[:, t], caches)
            steps.append(logits)
        recurrent = torch.stack(steps, dim=1)

    diff = _max_diff(parallel, recurrent)
    print(f"  network max diff {diff:.3e}")
    assert diff < 1e-9, f"step() diverges from forward(): {diff:.3e}"


def test_equivalence_float32():
    """Same check in the dtype actually used at inference time."""
    torch.manual_seed(0)
    B, L, V = 1, 64, 32
    model = SSMNet(vocab_size=V, d_model=32, n_layers=2, d_state=16).eval()
    tokens = torch.randint(0, V, (B, L))

    with torch.no_grad():
        parallel = model(tokens)
        caches = model.allocate_inference_cache(B)
        steps = []
        for t in range(L):
            logits, caches = model.step(tokens[:, t], caches)
            steps.append(logits)
        recurrent = torch.stack(steps, dim=1)

    diff = _max_diff(parallel, recurrent)
    print(f"  float32 max diff {diff:.3e}")
    assert diff < 2e-4, f"float32 divergence {diff:.3e} exceeds accumulation noise"


def test_equivalence_various_d_conv():
    """d_conv drives the conv_state window size - the easiest thing to off-by-one."""
    for d_conv in [2, 3, 4, 8]:
        torch.manual_seed(0)
        B, L, D = 1, 24, 16
        layer = SelectiveSSM(d_model=D, d_state=4, d_conv=d_conv).double().eval()
        u = torch.randn(B, L, D, dtype=torch.float64)

        with torch.no_grad():
            parallel = layer(u)
            h, conv_state = layer.allocate_inference_cache(B, dtype=torch.float64)
            steps = []
            for t in range(L):
                out, (h, conv_state) = layer.step(u[:, t], h, conv_state)
                steps.append(out)
            recurrent = torch.stack(steps, dim=1)

        diff = _max_diff(parallel, recurrent)
        print(f"  d_conv={d_conv} max diff {diff:.3e}")
        assert diff < 1e-9, f"d_conv={d_conv}: {diff:.3e}"


def test_cache_shapes_and_growth():
    """The cache must not grow with position - that is the whole point."""
    B, L = 2, 30
    layer = SelectiveSSM(d_model=16, d_state=8, d_conv=4).eval()
    h, conv_state = layer.allocate_inference_cache(B)

    assert h.shape == (B, layer.d_inner, layer.d_state)
    assert conv_state.shape == (B, layer.d_inner, layer.d_conv - 1)

    with torch.no_grad():
        for t in range(L):
            _, (h, conv_state) = layer.step(torch.randn(B, 16), h, conv_state)
            assert h.shape == (B, layer.d_inner, layer.d_state), f"h grew at t={t}"
            assert conv_state.shape == (B, layer.d_inner, layer.d_conv - 1), \
                f"conv_state grew at t={t}"


def test_conv_state_warmup_matches_left_padding():
    """A zero conv_state must reproduce forward()'s zero left-padding.

    Checks the first d_conv positions specifically, which is where a wrong
    initial cache would show up and then be masked by later positions.
    """
    torch.manual_seed(0)
    d_conv = 4
    layer = SelectiveSSM(d_model=16, d_state=4, d_conv=d_conv).double().eval()
    u = torch.randn(1, 12, 16, dtype=torch.float64)

    with torch.no_grad():
        parallel = layer(u)
        h, conv_state = layer.allocate_inference_cache(1, dtype=torch.float64)
        for t in range(d_conv):
            out, (h, conv_state) = layer.step(u[:, t], h, conv_state)
            diff = _max_diff(parallel[:, t], out)
            assert diff < 1e-9, f"position {t} (inside the padded region): {diff:.3e}"


if __name__ == "__main__":
    tests = [(n, f) for n, f in sorted(globals().items())
             if n.startswith("test_") and callable(f)]
    failures = []
    for name, fn in tests:
        print(f"🔬 {name}")
        try:
            fn()
            print("  ✅ passed")
        except Exception as e:
            print(f"  ❌ {type(e).__name__}: {e}")
            failures.append(name)

    print(f"\n{len(tests) - len(failures)}/{len(tests)} passed")
    if failures:
        raise SystemExit(1)
