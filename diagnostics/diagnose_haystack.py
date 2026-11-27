"""
Localize why haystack training fails at seq_len=1024 when it succeeds at 32.

Two candidate causes make DIFFERENT predictions, so one sweep separates them:

  H1 - init memory horizon.
       The slowest state channel decays as exp(-dt), giving a horizon of ~1/dt
       tokens. With dt_min=1e-3 the longest horizon available at init is ~1000
       tokens, and only the small fraction of channels sampled near dt_min get
       it. Prediction: accuracy falls off a CLIFF as L approaches ~1000, and
       lowering dt_min moves the cliff right.

  H2 - undertraining.
       Only the final token is supervised, so each sequence yields one gradient
       signal no matter how long it is. Prediction: accuracy degrades GRADUALLY
       with L, and the dt_min arm changes nothing.

Both arms get an identical step budget, so the comparison is like-for-like.

    uv run python -m diagnostics.diagnose_haystack                     # default sweep
    uv run python -m diagnostics.diagnose_haystack --steps 1200        # more budget per point
    uv run python -m diagnostics.diagnose_haystack --lengths 512 1024  # focus on the failure
"""

import argparse
import math
import random
import time

import torch
import torch.nn as nn

from models.network import SSMNet
from tasks.haystack import NeedleHaystackDataset

parser = argparse.ArgumentParser()
parser.add_argument("--lengths", type=int, nargs="+", default=[64, 128, 256, 512, 1024])
parser.add_argument("--steps", type=int, default=600)
parser.add_argument("--batch_size", type=int, default=16)
parser.add_argument("--lr", type=float, default=3e-3)
parser.add_argument("--vocab_size", type=int, default=64)
parser.add_argument("--d_model", type=int, default=64)
parser.add_argument("--n_layers", type=int, default=2)
parser.add_argument("--d_state", type=int, default=16)
parser.add_argument("--eval_batches", type=int, default=8)
args = parser.parse_args()

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def batch(dataset, n):
    xs, ys = zip(*[dataset[i] for i in range(n)])
    return torch.stack(xs).to(device), torch.stack(ys).to(device)


def run(seq_len, dt_min, dt_max, seed=0):
    torch.manual_seed(seed)
    random.seed(seed)

    dataset = NeedleHaystackDataset(
        num_samples=args.batch_size, seq_len=seq_len, vocab_size=args.vocab_size
    )
    model = SSMNet(
        vocab_size=args.vocab_size, d_model=args.d_model, n_layers=args.n_layers,
        d_state=args.d_state, dt_min=dt_min, dt_max=dt_max,
    ).to(device)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr)
    criterion = nn.CrossEntropyLoss()

    model.train()
    losses = []
    for _ in range(args.steps):
        x, y = batch(dataset, args.batch_size)
        opt.zero_grad()
        loss = criterion(model(x).view(-1, args.vocab_size), y.view(-1))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        losses.append(loss.item())

    model.eval()
    correct = total = 0
    with torch.no_grad():
        for _ in range(args.eval_batches):
            x, y = batch(dataset, args.batch_size)
            correct += (model(x)[:, -1].argmax(-1) == y[:, -1]).sum().item()
            total += x.shape[0]

    # Fraction of channels whose init horizon (1/dt, slowest state dim) covers L.
    dt = torch.nn.functional.softplus(model.layers[0][1].dt_proj.bias.detach())
    covers = (1.0 / dt > seq_len).float().mean().item()

    return {
        "acc": correct / total,
        "final_loss": sum(losses[-50:]) / 50,
        "init_loss": sum(losses[:10]) / 10,
        "covers": covers,
    }


chance = 1.0 / (args.vocab_size - 5)
print(f"🔬 Haystack length sweep on {device}")
print(f"   steps={args.steps} batch={args.batch_size} lr={args.lr} "
      f"d_model={args.d_model} n_layers={args.n_layers} d_state={args.d_state}")
print(f"   chance accuracy = {chance:.1%}, uniform loss = {math.log(args.vocab_size-5):.3f}\n")

print(f"{'L':>6} | {'arm':<16} | {'acc':>7} | {'loss':>7} | {'chans cover L':>13} | {'time':>6}")
print("-" * 76)

results = []
for L in args.lengths:
    arms = [
        ("dt_min=1e-3", 1e-3, 1e-1),                     # H1 baseline (current default)
        (f"dt_min={1/(4*L):.0e}", 1.0 / (4 * L), 1e-1),  # H1 test: horizons scaled to L
    ]
    for name, dt_min, dt_max in arms:
        t0 = time.time()
        r = run(L, dt_min, dt_max)
        elapsed = time.time() - t0
        flag = "" if r["acc"] > 0.5 else ("  <-- at chance" if r["acc"] < 3 * chance else "  <-- weak")
        print(f"{L:>6} | {name:<16} | {r['acc']:>6.1%} | {r['final_loss']:>7.3f} | "
              f"{r['covers']:>12.0%} | {elapsed:>5.0f}s{flag}")
        results.append((L, name, r))
    print()

print("=" * 76)
print("READING THE RESULT")
print("=" * 76)
print("""
  Both arms collapse at the same L, dt_min arm does NOT help
      -> H2 (undertraining). Raise --steps and/or supervise more positions.
         Cost per gradient signal grows with L, so the budget must grow too.

  dt_min arm holds where the baseline collapses
      -> H1 (init horizon). Fix by scaling dt_min with the target context
         length: SSMNet(..., dt_min=1/(4*seq_len)).

  Baseline holds but accuracy decays smoothly in L, dt_min arm ~identical
      -> capacity/optimization. Try more layers, larger d_state, or a warmup+
         cosine LR schedule before blaming the architecture.

  Neither arm learns at ANY length, including 64
      -> stop; that contradicts test_e2e.py passing at L=32, so something in
         the config differs from the test. Compare against test_e2e.py directly.
""")
