"""
End-to-end tests: data -> model -> scan -> custom backward -> optimizer -> convergence.

Every other test file checks a component in isolation. These check that the
assembled system actually *learns*, which is the only way to catch failures where
each piece is individually correct but the whole does not work - a gradient that
flows but points the wrong way, an init that makes the task unlearnable, or a
target/logit misalignment that unit tests happily agree on.

Slower than the unit suites (a few minutes on CPU, much less on GPU).

Run:  python test_e2e.py
      QUICK=1 python test_e2e.py     # skip the two convergence tests
"""

import math
import os
import random
import subprocess
import sys
import tempfile

import torch
import torch.nn as nn

from models.checkpoint import infer_config, load_ssmnet
from models.network import SSMNet
from tasks.haystack import NeedleHaystackDataset

REPO_ROOT = os.path.dirname(os.path.abspath(__file__))
QUICK = os.environ.get("QUICK") == "1"


def _seed(n=0):
    torch.manual_seed(n)
    random.seed(n)


def _haystack_batch(dataset, batch_size):
    xs, ys = zip(*[dataset[i] for i in range(batch_size)])
    return torch.stack(xs), torch.stack(ys)


# --- Convergence -------------------------------------------------------------

def test_e2e_overfit_single_haystack_batch():
    """The model must be able to drive a fixed batch to ~zero loss.

    This is the sharpest gradient-correctness check in the repo: memorizing 4
    sequences requires only that gradients point downhill. If the custom scan
    backward had a sign or index error, this would plateau instead of converge.
    """
    if QUICK:
        print("  skipped (QUICK=1)")
        return
    _seed(0)
    V, L, B, STEPS = 32, 64, 4, 400

    dataset = NeedleHaystackDataset(num_samples=B, seq_len=L, vocab_size=V)
    x, y = _haystack_batch(dataset, B)

    model = SSMNet(vocab_size=V, d_model=64, n_layers=2, d_state=16)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3)
    criterion = nn.CrossEntropyLoss()   # ignores the -100 filler targets

    first_loss = None
    for _ in range(STEPS):
        opt.zero_grad()
        logits = model(x)
        loss = criterion(logits.view(-1, V), y.view(-1))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if first_loss is None:
            first_loss = loss.item()

    final_loss = loss.item()
    correct = (logits[:, -1].argmax(-1) == y[:, -1]).sum().item()
    print(f"  loss {first_loss:.3f} -> {final_loss:.4f}, retrieved {correct}/{B}")

    assert final_loss < 0.1, f"failed to overfit 4 sequences: loss {final_loss:.4f}"
    assert correct == B, f"only retrieved {correct}/{B} needles"


def test_e2e_generalizes_on_haystack():
    """Held-out retrieval well above chance - the actual capability claim.

    Every batch is freshly generated, so the eval sequences were never trained
    on. Chance is 1/(vocab-5) ~= 3.7%.
    """
    if QUICK:
        print("  skipped (QUICK=1)")
        return
    _seed(0)
    V, L, B, STEPS = 32, 32, 32, 500

    dataset = NeedleHaystackDataset(num_samples=B, seq_len=L, vocab_size=V)
    model = SSMNet(vocab_size=V, d_model=64, n_layers=2, d_state=16)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3)
    criterion = nn.CrossEntropyLoss()

    model.train()
    for _ in range(STEPS):
        x, y = _haystack_batch(dataset, B)      # fresh samples every step
        opt.zero_grad()
        loss = criterion(model(x).view(-1, V), y.view(-1))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

    model.eval()
    correct = total = 0
    with torch.no_grad():
        for _ in range(8):
            x, y = _haystack_batch(dataset, B)  # held out: never seen
            pred = model(x)[:, -1].argmax(-1)
            correct += (pred == y[:, -1]).sum().item()
            total += len(pred)

    acc = correct / total
    chance = 1.0 / (V - 5)
    print(f"  held-out recall {acc:.1%} (chance {chance:.1%}, {correct}/{total})")
    assert acc > 0.5, f"held-out recall {acc:.1%} - model is not retrieving"


def test_e2e_language_modeling_learns():
    """Next-token loss at every position - a different loss shape from haystack.

    Uses a deterministic successor map so the target is perfectly predictable
    from the previous byte; loss should collapse far below the uniform baseline.
    """
    _seed(0)
    V, L, B, STEPS = 32, 64, 8, 200

    # data[i+1] = (data[i]*7 + 3) % V  -> fully determined by the previous token
    seq = [1]
    for _ in range(L * 4):
        seq.append((seq[-1] * 7 + 3) % V)
    data = torch.tensor(seq)

    starts = torch.randint(0, len(data) - L - 1, (B,))
    x = torch.stack([data[s:s + L] for s in starts])
    y = torch.stack([data[s + 1:s + L + 1] for s in starts])

    model = SSMNet(vocab_size=V, d_model=48, n_layers=2, d_state=8)
    opt = torch.optim.AdamW(model.parameters(), lr=5e-3)
    criterion = nn.CrossEntropyLoss()

    for _ in range(STEPS):
        opt.zero_grad()
        loss = criterion(model(x).view(-1, V), y.reshape(-1))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

    uniform = math.log(V)
    print(f"  loss {loss.item():.4f} vs uniform baseline {uniform:.4f} "
          f"(BPC {loss.item()/math.log(2):.3f})")
    assert loss.item() < 0.2 * uniform, \
        f"LM loss {loss.item():.3f} not meaningfully below uniform {uniform:.3f}"


def test_e2e_delta_holds_memory_on_filler():
    """The selection mechanism must do what a fixed Delta can't - a tested mechanistic claim.

    Delta starts in [0.1, 1], so every channel initially forgets within ~10 tokens,
    less than the 32-token sequence. With input-dependent Delta the model learns to
    drive Delta to ~0 on filler tokens in a few channels (bar_A = exp(Delta*A) ~ 1,
    so their state is held), and recall then survives 4x the training length.

    Guards against high accuracy by another route. With Delta frozen to its bias
    (train.py --fixed_dt) the same training also solves L=32, by stretching the
    bias, but its longest memory reaches only 14-25 tokens and recall at 128 falls
    to 50-64%. The input-dependent model's reached 2.3k-125k tokens across 6 seeds.

    Not asserted: a Delta spike at the key. In the longest-memory channel it ranged
    0.3x-170x across those seeds, and averaged over channels it is ~1x in most
    trained models, so it is not a reliable signature.
    """
    if QUICK:
        print("  skipped (QUICK=1)")
        return
    _seed(0)
    V, L, B = 32, 32, 32

    dataset = NeedleHaystackDataset(num_samples=B, seq_len=L, vocab_size=V)
    model = SSMNet(vocab_size=V, d_model=64, n_layers=2, d_state=16, dt_min=0.1, dt_max=1.0)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3)
    criterion = nn.CrossEntropyLoss()

    # The loss plateaus at chance for 250-1250 steps depending on the seed, then drops
    # within ~250, so train until solved plus a margin rather than a fixed count.
    solved_at = None
    for step in range(1, 2001):
        x, y = _haystack_batch(dataset, B)
        opt.zero_grad()
        loss = criterion(model(x).view(-1, V), y.view(-1))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if solved_at is None and step % 250 == 0:
            with torch.no_grad():
                x, y = _haystack_batch(dataset, 128)
                if (model(x)[:, -1].argmax(-1) == y[:, -1]).float().mean() >= 0.99:
                    solved_at = step
        if solved_at is not None and step >= solved_at + 250:
            break
    assert solved_at is not None, "model did not learn the task in 2000 steps; the memory check is moot"

    model.eval()
    with torch.no_grad():
        x, _ = _haystack_batch(dataset, B)
        h, horizon = model.embedding(x), 0.0
        for norm, layer in model.layers:
            out, internals = layer(norm(h), return_internals=True)
            # Median over positions is Delta on filler (30 of 32 tokens). The slowest state
            # of channel c then decays as exp(-Delta * min|A_c|) per token.
            filler = internals["delta"].median(1).values                         # (B, C)
            per_channel = 1 / (filler * torch.exp(layer.A_log).min(1).values)     # tokens
            horizon = max(horizon, per_channel.median(0).values.max().item())
            h = h + out

        long = NeedleHaystackDataset(num_samples=64, seq_len=4 * L, vocab_size=V)
        x, y = _haystack_batch(long, 64)
        recall = (model(x)[:, -1].argmax(-1) == y[:, -1]).float().mean().item()

    print(f"  solved at step {solved_at} | longest filler memory {horizon:,.0f} tokens "
          f"(starts ~10) | recall at L={4 * L}: {recall:.0%}")
    assert horizon > 1000, f"longest filler memory only {horizon:.0f} tokens - Delta never closed on filler"
    assert recall > 0.9, f"recall at {4 * L} only {recall:.0%} - memory does not extend past training length"


# --- Persistence and inference ----------------------------------------------

def test_e2e_checkpoint_roundtrip():
    """Train briefly, save, reload via infer_config, expect identical outputs."""
    _seed(0)
    V = 64
    config = dict(vocab_size=V, d_model=48, n_layers=2, d_state=8, d_conv=4, expand=2)
    model = SSMNet(**config)

    x = torch.randint(0, V, (2, 24))
    y = torch.randint(0, V, (2, 24))
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    for _ in range(3):
        opt.zero_grad()
        nn.CrossEntropyLoss()(model(x).view(-1, V), y.view(-1)).backward()
        opt.step()

    model.eval()
    with torch.no_grad():
        before = model(x)

    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "ckpt.pth")
        torch.save(model.state_dict(), path)

        assert infer_config(torch.load(path, map_location="cpu")) == config

        reloaded, recovered = load_ssmnet(path, device="cpu")
        reloaded.eval()
        with torch.no_grad():
            after = reloaded(x)

    assert recovered == config, f"{recovered} != {config}"
    diff = (before - after).abs().max().item()
    print(f"  reload max logit diff {diff:.3e}, config {recovered}")
    assert diff == 0.0, f"reloaded model differs by {diff:.3e}"


def test_e2e_decoding_modes_agree():
    """Greedy decode via step() must match greedy decode via full re-feed.

    This is the O(1) inference path exercised through a real generation loop,
    not just a single-shot equivalence check.
    """
    _seed(0)
    V, N = 64, 24
    model = SSMNet(vocab_size=V, d_model=32, n_layers=2, d_state=8).eval()
    prompt = torch.randint(0, V, (1, 12))

    with torch.no_grad():
        # Re-feed the whole prefix each step.
        refeed, ctx = [], prompt.clone()
        for _ in range(N):
            nxt = model(ctx)[0, -1].argmax().view(1, 1)
            refeed.append(nxt.item())
            ctx = torch.cat([ctx, nxt], dim=1)

        # Recurrent: carry (h, conv_state) forward.
        caches = model.allocate_inference_cache(1)
        for t in range(prompt.shape[1]):
            logits, caches = model.step(prompt[:, t], caches)
        recurrent = []
        for _ in range(N):
            nxt = logits[0].argmax().view(1)
            recurrent.append(nxt.item())
            logits, caches = model.step(nxt, caches)

    print(f"  {N} tokens, first 8: refeed={refeed[:8]} recurrent={recurrent[:8]}")
    assert refeed == recurrent, "decoding modes diverged"


def test_e2e_generate_cli():
    """The generate.py script itself runs, in both modes, and exits cleanly."""
    _seed(0)
    # vocab 256 so the default byte-level prompt is representable.
    model = SSMNet(vocab_size=256, d_model=16, n_layers=1, d_state=4)

    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "cli.pth")
        torch.save(model.state_dict(), path)

        for mode in ["recurrent", "refeed"]:
            proc = subprocess.run(
                [sys.executable, "generate.py", "--checkpoint", path,
                 "--tokens", "10", "--mode", mode, "--seed", "0"],
                cwd=REPO_ROOT, capture_output=True, text=True, timeout=300,
            )
            assert proc.returncode == 0, \
                f"generate.py --mode {mode} exited {proc.returncode}:\n{proc.stderr}"
            assert "ms/token" in proc.stdout, f"no timing reported:\n{proc.stdout}"
            print(f"  --mode {mode}: exit 0, timing reported")


def test_e2e_missing_checkpoint_fails_loudly():
    """A missing checkpoint must be a non-zero exit, not gibberish output."""
    proc = subprocess.run(
        [sys.executable, "generate.py", "--checkpoint", "does_not_exist.pth"],
        cwd=REPO_ROOT, capture_output=True, text=True, timeout=300,
    )
    assert proc.returncode != 0, "generate.py succeeded with no checkpoint"
    print(f"  exit {proc.returncode} on missing checkpoint (correct)")


# --- Memory ------------------------------------------------------------------

def test_e2e_training_memory_is_linear():
    """Saved-tensor count across a full training step must not grow with L.

    Counts every tensor the graph stashes for backward. The scan's contribution
    used to grow as log(L); with the recompute Function the whole-model count
    should be flat.
    """
    V = 32
    model = SSMNet(vocab_size=V, d_model=32, n_layers=2, d_state=8)

    counts = {}
    for L in [64, 256, 1024]:
        saved = []
        x = torch.randint(0, V, (1, L))
        with torch.autograd.graph.saved_tensors_hooks(
            lambda t: (saved.append(t.numel()), t)[1], lambda t: t
        ):
            model(x).sum()
        counts[L] = len(saved)
        print(f"  L={L:<5} saved tensors: {len(saved)}")

    assert len(set(counts.values())) == 1, \
        f"saved-tensor count grows with L: {counts} (scan is not O(L) memory)"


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
        print("failed: " + ", ".join(failures))
        raise SystemExit(1)
