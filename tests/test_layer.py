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



def test_scan_modes_agree():
    """fused, chunked and naive compute the same layer, forward and backward."""
    torch.manual_seed(0)
    layer = SelectiveSSM(d_model=16, d_state=8).double()
    u = torch.randn(2, 70, 16, dtype=torch.float64)
    results = {}
    for scan in ("fused", "chunked", "naive"):
        layer.scan = scan
        layer.zero_grad()
        out = layer(u)
        out.pow(2).sum().backward()
        results[scan] = (out.detach(), [p.grad.clone() for p in layer.parameters()])
    ref_out, ref_grads = results["chunked"]
    for scan in ("fused", "naive"):
        out, grads = results[scan]
        assert (out - ref_out).abs().max() < 1e-10, f"{scan}: output differs"
        worst = max((g - r).abs().max().item() for g, r in zip(grads, ref_grads))
        assert worst < 1e-9, f"{scan}: worst gradient difference {worst:.3e}"


def test_unknown_scan_is_an_error():
    layer = SelectiveSSM(d_model=16, d_state=8)
    layer.scan = "chunk"
    try:
        layer(torch.randn(1, 4, 16))
    except ValueError:
        return
    raise AssertionError("a misspelled scan mode ran silently")
