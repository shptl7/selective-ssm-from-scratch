"""
Regression tests. Each one fails on the pre-fix code and passes after.

Run:  python test_regressions.py     (or: pytest test_regressions.py)
"""

import math

import torch
import torch.nn.functional as F

from models.checkpoint import infer_config
from models.network import SSMNet
from models.selective_ssm import SelectiveSSM
from models.transformer_baseline import PositionalEncoding, TransformerBaseline
from tasks.haystack import NeedleHaystackDataset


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


# --- Bug 2: duplicated conv block --------------------------------------------

def test_conv_applied_once():
    """The conv block used to be pasted twice, giving receptive field 7 not 4.

    Probe it: perturb position 0 and find the furthest position that changes.
    A single causal depthwise conv of width d_conv can propagate influence at
    most d_conv-1 positions forward through the conv itself.
    """
    torch.manual_seed(0)
    d_conv = 4
    layer = SelectiveSSM(d_model=8, d_state=4, d_conv=d_conv).eval()

    # Neutralize the SSM/state path so only the conv's reach is under test:
    # zeroing A_log's exp -> we instead zero the paths that mix across time.
    with torch.no_grad():
        layer.x_proj.weight.zero_()      # B, C, dt become constant -> no state mixing via input
        layer.dt_proj.weight.zero_()
    # With B == 0, scan input is 0, so y = D * x and the only temporal mixing left
    # is the causal conv itself.

    L = 24
    x = torch.zeros(1, L, 8)
    with torch.no_grad():
        base = layer(x)
        x2 = x.clone()
        x2[0, 0, :] = 1.0
        pert = layer(x2)

    changed = (~torch.isclose(base, pert, rtol=1e-5, atol=1e-6)).any(dim=-1)[0]
    reach = int(changed.nonzero().max())
    assert reach == d_conv - 1, (
        f"conv reach from position 0 is {reach}, expected {d_conv - 1}. "
        f"A reach of {2 * (d_conv - 1)} means the conv block is applied twice."
    )


def test_selective_ssm_is_causal():
    """Output at t must not depend on inputs after t."""
    torch.manual_seed(0)
    layer = SelectiveSSM(d_model=8, d_state=4).eval()
    x = torch.randn(1, 20, 8)
    with torch.no_grad():
        a = layer(x)
        x2 = x.clone()
        x2[0, 15:] += 5.0
        b = layer(x2)
    torch.testing.assert_close(a[:, :15], b[:, :15], rtol=1e-4, atol=1e-5)


# --- Bug 3: dt_proj bias init ------------------------------------------------

def test_dt_init_gives_long_memory():
    """A constant bias of 1.0 gave dt~1.31, i.e. a memory horizon < 1 token."""
    torch.manual_seed(0)
    layer = SelectiveSSM(d_model=64, d_state=16)
    dt = F.softplus(layer.dt_proj.bias)

    assert dt.min() >= 5e-4, f"min dt {dt.min():.4g} below the 1e-3 target range"
    assert dt.max() <= 2e-1, f"max dt {dt.max():.4g} above the 1e-1 target range"

    # The slowest state channel (A = -1) must retain information for many steps.
    slowest_decay = math.exp(-dt.min().item() * 1.0)
    horizon = -1.0 / math.log(slowest_decay)
    assert horizon > 100, f"memory horizon only {horizon:.1f} tokens; long context impossible"


def test_dt_init_spans_timescales():
    """Log-uniform init should give channels a spread of horizons, not one value."""
    torch.manual_seed(0)
    layer = SelectiveSSM(d_model=64, d_state=16)
    dt = F.softplus(layer.dt_proj.bias)
    assert dt.max() / dt.min() > 10, "dt values are nearly identical across channels"


# --- Bug 4: checkpoint config inference --------------------------------------

def test_infer_config_roundtrip():
    """generate.py hard-coded d_model=256 against a d_model=128 checkpoint."""
    config = dict(vocab_size=256, d_model=128, n_layers=4, d_state=32, d_conv=4, expand=2)
    model = SSMNet(**config)
    recovered = infer_config(model.state_dict())
    assert recovered == config, f"{recovered} != {config}"


def test_infer_config_roundtrip_nondefault():
    config = dict(vocab_size=64, d_model=48, n_layers=2, d_state=8, d_conv=3, expand=3)
    model = SSMNet(**config)
    assert infer_config(model.state_dict()) == config


def test_infer_config_rejects_junk():
    try:
        infer_config({"not.a.real.key": torch.zeros(2, 2)})
    except ValueError:
        return
    raise AssertionError("infer_config accepted a non-SSMNet state_dict")


def test_strict_load_rejects_mismatch():
    """The old bare `except:` hid exactly this error and printed 'no weights found'."""
    good = SSMNet(vocab_size=256, d_model=128, n_layers=2)
    wrong = SSMNet(vocab_size=256, d_model=256, n_layers=2)
    try:
        wrong.load_state_dict(good.state_dict())
    except RuntimeError:
        return
    raise AssertionError("a d_model mismatch loaded without error")


# --- Bug: haystack sequence length ------------------------------------------

def test_haystack_length_is_exact():
    """seq_len - 5 noise + 3 special tokens returned seq_len - 2."""
    for seq_len in [16, 128, 501]:
        ds = NeedleHaystackDataset(num_samples=1, seq_len=seq_len, vocab_size=64)
        x, y = ds[0]
        assert len(x) == seq_len, f"asked {seq_len}, got {len(x)}"
        assert len(y) == seq_len


def test_haystack_target_masks_all_but_last():
    ds = NeedleHaystackDataset(num_samples=1, seq_len=64, vocab_size=64)
    x, y = ds[0]
    assert (y[:-1] == -100).all(), "only the final position should be supervised"
    key_pos = (x == ds.key_indicator).nonzero()
    assert len(key_pos) == 1, "key indicator should appear exactly once"
    assert y[-1] == x[key_pos[0, 0] + 1], "target must equal the token after the indicator"


# --- Gradient checkpointing --------------------------------------------------

def _logits_and_grads(grad_checkpoint):
    torch.manual_seed(0)
    model = SSMNet(vocab_size=32, d_model=32, n_layers=3, d_state=8,
                   grad_checkpoint=grad_checkpoint)
    model.train()
    torch.manual_seed(1)
    x = torch.randint(0, 32, (2, 24))
    logits = model(x)
    logits.pow(2).sum().backward()          # non-uniform upstream gradient
    grads = {n: p.grad.clone() for n, p in model.named_parameters()}
    return logits.detach(), grads


def test_grad_checkpoint_matches_plain_forward():
    """Recomputing a block in backward must not change what the model computes."""
    ref_logits, ref_grads = _logits_and_grads(False)
    ckpt_logits, ckpt_grads = _logits_and_grads(True)

    d = (ref_logits - ckpt_logits).abs().max().item()
    assert d < 1e-5, f"checkpointed forward differs by {d:.3e}"

    worst_name, worst = None, 0.0
    for name in ref_grads:
        diff = (ref_grads[name] - ckpt_grads[name]).abs().max().item()
        scale = max(ref_grads[name].abs().max().item(), 1e-8)
        if diff / scale > worst:
            worst, worst_name = diff / scale, name
    assert worst < 1e-4, f"gradient mismatch on {worst_name}: rel {worst:.3e}"


def test_grad_checkpoint_is_noop_in_eval():
    """Checkpointing is a training-only device; eval must be unaffected."""
    torch.manual_seed(0)
    model = SSMNet(vocab_size=32, d_model=32, n_layers=2, d_state=8,
                   grad_checkpoint=True).eval()
    x = torch.randint(0, 32, (2, 16))
    with torch.no_grad():
        a = model(x)
        model.grad_checkpoint = False
        b = model(x)
    torch.testing.assert_close(a, b)


# --- End-to-end --------------------------------------------------------------

def test_ssmnet_forward_backward():
    model = SSMNet(vocab_size=32, d_model=16, n_layers=2, d_state=4)
    x = torch.randint(0, 32, (2, 20))
    logits = model(x)
    assert logits.shape == (2, 20, 32)
    logits.sum().backward()
    missing = [n for n, p in model.named_parameters() if p.grad is None]
    assert not missing, f"no gradient reached: {missing}"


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
