"""
Regression tests. Each one fails on the pre-fix code and passes after.

Run:  python test_regressions.py     (or: pytest test_regressions.py)
"""

import torch

from models.transformer_baseline import PositionalEncoding, TransformerBaseline


# --- Bug 1: positional encoding broadcast ------------------------------------

def test_positional_encoding_preserves_shape():
    """The (L,D) + (L,B,D) broadcast silently produced (L,L,D) when B==1."""
    pe = PositionalEncoding(d_model=32, max_len=128)
    for B, L in [(1, 64), (4, 64), (1, 1), (3, 17)]:
        x = torch.zeros(B, L, 32)
        out = pe(x)
        assert out.shape == (B, L, 32), f"B={B} L={L}: got {tuple(out.shape)}"


def test_transformer_output_shape_batch_one():
    """batch_size=1 is exactly the case that used to blow up into (L, L, D)."""
    model = TransformerBaseline(vocab_size=16, d_model=32, n_layers=1, n_head=2)
    x = torch.randint(0, 16, (1, 48))
    assert model(x).shape == (1, 48, 16)


def test_transformer_positions_differ():
    """A real positional signal must distinguish position 0 from position 1."""
    pe = PositionalEncoding(d_model=32, max_len=128)
    out = pe(torch.zeros(1, 64, 32))
    assert not torch.allclose(out[0, 0], out[0, 1])


def test_transformer_is_causal():
    """Changing a later token must not change an earlier prediction."""
    torch.manual_seed(0)
    model = TransformerBaseline(vocab_size=16, d_model=32, n_layers=2, n_head=2).eval()
    x = torch.randint(0, 16, (2, 24))
    with torch.no_grad():
        a = model(x)
        x2 = x.clone()
        x2[:, -1] = (x2[:, -1] + 1) % 16     # perturb only the final token
        b = model(x2)
    torch.testing.assert_close(a[:, :-1], b[:, :-1], rtol=1e-4, atol=1e-4)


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
