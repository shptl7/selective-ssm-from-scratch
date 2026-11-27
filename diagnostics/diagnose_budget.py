"""
Is the L=128 cliff a budget wall or a capability wall?

Established so far (diagnose_control.py, vocab 32 / batch 32 / lr 3e-3):
    L=32   500 steps -> 100%, loss 0.002
    L=64   500 steps -> 100%, loss 0.064   (still converging at 500)
    L=64  1500 steps -> 100%, loss 0.000
    L=128  500 steps ->   3%, loss 3.290 == ln(27), i.e. exactly uniform

Two readings, distinguished by the LOSS TRAJECTORY rather than the final number:

  BUDGET  - the loss is descending, just slowly. Then more steps fix it, and the
            requirement grows with L because each sequence yields exactly one
            supervised token no matter how long it is.
  WALL    - the loss is dead flat at ln(27) for thousands of steps. Then it is
            not a budget problem and brute force will not fix it.

Part B tests whether a curriculum reaches the same place for less total compute,
by warm-starting each length from the previous one.

    uv run python -m diagnostics.diagnose_budget
    uv run python -m diagnostics.diagnose_budget --lengths 128 256 --budgets 12000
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
parser.add_argument("--lengths", type=int, nargs="+", default=[128])
parser.add_argument("--budgets", type=int, nargs="+", default=[2000, 8000])
parser.add_argument("--curriculum", type=int, nargs="+", default=[32, 64, 128])
parser.add_argument("--curriculum_steps", type=int, default=1000)
parser.add_argument("--vocab_size", type=int, default=32)
parser.add_argument("--batch_size", type=int, default=32)
parser.add_argument("--lr", type=float, default=3e-3)
parser.add_argument("--d_model", type=int, default=64)
parser.add_argument("--n_layers", type=int, default=2)
parser.add_argument("--d_state", type=int, default=16)
args = parser.parse_args()

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
UNIFORM = math.log(args.vocab_size - 5)
CHANCE = 1.0 / (args.vocab_size - 5)


def make_model():
    return SSMNet(vocab_size=args.vocab_size, d_model=args.d_model,
                  n_layers=args.n_layers, d_state=args.d_state).to(device)


def batches(seq_len):
    ds = NeedleHaystackDataset(num_samples=args.batch_size, seq_len=seq_len,
                               vocab_size=args.vocab_size)

    def get():
        xs, ys = zip(*[ds[i] for i in range(args.batch_size)])
        return torch.stack(xs).to(device), torch.stack(ys).to(device)
    return get


def train(model, seq_len, steps, opt=None):
    """Returns (loss trajectory sampled at 5 points, final accuracy)."""
    get = batches(seq_len)
    opt = opt or torch.optim.AdamW(model.parameters(), lr=args.lr)
    criterion = nn.CrossEntropyLoss()

    model.train()
    window, traj = [], []
    marks = {max(1, int(steps * f)) for f in (0.05, 0.25, 0.5, 0.75, 1.0)}

    for step in range(1, steps + 1):
        x, y = get()
        opt.zero_grad()
        loss = criterion(model(x).view(-1, args.vocab_size), y.view(-1))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        window.append(loss.item())
        if step in marks:
            traj.append((step, sum(window[-100:]) / len(window[-100:])))

    model.eval()
    correct = total = 0
    with torch.no_grad():
        for _ in range(8):
            x, y = get()
            correct += (model(x)[:, -1].argmax(-1) == y[:, -1]).sum().item()
            total += x.shape[0]
    return traj, correct / total, opt


def fmt_traj(traj):
    return "  ".join(f"{s}:{l:.3f}" for s, l in traj)


print(f"🔬 Budget vs capability on {device}")
print(f"   vocab={args.vocab_size} batch={args.batch_size} lr={args.lr} "
      f"d_model={args.d_model} n_layers={args.n_layers}")
print(f"   uniform loss = {UNIFORM:.3f} (flat here == learning nothing), "
      f"chance = {CHANCE:.1%}\n")

print("=" * 82)
print("PART A - more budget at the failing length")
print("=" * 82)
results_a = []
for L in args.lengths:
    for steps in args.budgets:
        torch.manual_seed(0)
        random.seed(0)
        t0 = time.time()
        traj, acc, _ = train(make_model(), L, steps)
        elapsed = time.time() - t0
        final = traj[-1][1]
        descending = traj[0][1] - final > 0.05
        verdict = ("LEARNED" if acc > 0.5 else
                   ("descending" if descending else "FLAT at uniform"))
        print(f"  L={L} steps={steps:<6} acc {acc:>6.1%}  final loss {final:.3f}  {verdict}")
        print(f"    trajectory: {fmt_traj(traj)}   ({elapsed:.0f}s)")
        results_a.append((L, steps, acc, final, descending))
    print()

print("=" * 82)
print("PART B - curriculum: warm-start each length from the previous one")
print("=" * 82)
torch.manual_seed(0)
random.seed(0)
model = make_model()
opt = torch.optim.AdamW(model.parameters(), lr=args.lr)
total_steps = 0
t0 = time.time()
for L in args.curriculum:
    traj, acc, opt = train(model, L, args.curriculum_steps, opt=opt)
    total_steps += args.curriculum_steps
    print(f"  stage L={L:<5} ({args.curriculum_steps} steps, {total_steps} cumulative)  "
          f"acc {acc:>6.1%}  final loss {traj[-1][1]:.3f}")
    print(f"    trajectory: {fmt_traj(traj)}")
curriculum_acc = acc
print(f"  -> curriculum reached L={args.curriculum[-1]} at {curriculum_acc:.1%} "
      f"in {total_steps} total steps ({time.time()-t0:.0f}s)")
print()

print("=" * 82)
print("VERDICT")
print("=" * 82)
best_direct = max((r for r in results_a if r[0] == args.curriculum[-1]),
                  key=lambda r: r[2], default=None)
if best_direct and best_direct[2] > 0.5:
    print(f"  BUDGET WALL: direct training solves L={best_direct[0]} at "
          f"{best_direct[1]} steps ({best_direct[2]:.1%}).")
    print("  The architecture is fine; the budget must grow with sequence length")
    print("  because each sequence supplies exactly one supervised token.")
elif any(r[4] for r in results_a):
    print("  Loss is descending but has not converged. Increase --max budgets;")
    print("  this looks like budget, not capability.")
else:
    print("  Loss is FLAT at the uniform value across every budget tried.")
    print("  That is NOT a budget problem. Next suspects, in order:")
    print("    1. depth - 2 layers may be too few for detect/carry/emit")
    print("    2. d_state - 16 may be too small to hold the key across L")
    print("    3. one supervised token per sequence may be too sparse a signal")
    print("  Test depth and d_state before touching the scan or the init.")

if curriculum_acc > 0.5:
    direct_cost = best_direct[1] if (best_direct and best_direct[2] > 0.5) else None
    note = f" vs {direct_cost} direct" if direct_cost else ""
    print(f"\n  Curriculum reached {curriculum_acc:.1%} in {total_steps} steps{note}.")
