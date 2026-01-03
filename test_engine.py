import torch

from models.ssm_scan import parallel_scan, sequential_scan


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


if __name__ == "__main__":
    test_scan_correctness()
    test_scan_gradients_match()
    print("✅ parallel scan matches the sequential reference")
