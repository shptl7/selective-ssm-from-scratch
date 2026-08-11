import torch

from models.selective_ssm import SelectiveSSM


def test_layer_shape():
    B, L, D = 2, 32, 16
    layer = SelectiveSSM(d_model=D, d_state=8)
    y = layer(torch.randn(B, L, D))
    assert y.shape == (B, L, D), f"expected {(B, L, D)}, got {tuple(y.shape)}"


def test_layer_backward_reaches_every_parameter():
    B, L, D = 2, 32, 16
    layer = SelectiveSSM(d_model=D, d_state=8)
    layer(torch.randn(B, L, D)).sum().backward()

    dead = [n for n, p in layer.named_parameters() if p.grad is None]
    assert not dead, f"no gradient reached: {dead}"

    nonfinite = [n for n, p in layer.named_parameters() if not torch.isfinite(p.grad).all()]
    assert not nonfinite, f"non-finite gradients in: {nonfinite}"


def test_layer_internals_shapes():
    B, L, D, N = 2, 12, 16, 8
    layer = SelectiveSSM(d_model=D, d_state=N)
    out, internals = layer(torch.randn(B, L, D), return_internals=True)

    d_inner = layer.d_inner
    assert out.shape == (B, L, D)
    assert internals["delta"].shape == (B, L, d_inner)
    assert internals["state"].shape == (B, L, d_inner, N)
    assert internals["z"].shape == (B, L, d_inner)
    assert (internals["delta"] > 0).all(), "delta comes from softplus, must be positive"


def test_layer_handles_length_one():
    layer = SelectiveSSM(d_model=16, d_state=8)
    assert layer(torch.randn(1, 1, 16)).shape == (1, 1, 16)


if __name__ == "__main__":
    tests = [(n, f) for n, f in sorted(globals().items())
             if n.startswith("test_") and callable(f)]
    failures = []
    for name, fn in tests:
        try:
            fn()
            print(f"  ✅ {name}")
        except Exception as e:
            print(f"  ❌ {name}\n       {type(e).__name__}: {e}")
            failures.append(name)

    print(f"\n{len(tests) - len(failures)}/{len(tests)} passed")
    if failures:
        raise SystemExit(1)
