"""
Train on Needle-in-a-Haystack with a length curriculum.

Why a curriculum. Direct training at the target length hits a long plateau: the
loss sits at ln(vocab-5) for ~1000+ steps before collapsing to ~0 in a few
hundred (a grokking-style transition). The plateau lengthens with sequence
length, so a fixed budget that works at L=32 reads as total failure at L=128 or
1024 even though nothing is wrong.

Warm-starting sidesteps it. Measured on a T4, vocab 32 / batch 32 / lr 3e-3:

    direct  L=128, 500 steps  -> 3.1%  (loss 3.290 == ln(27), still on plateau)
    direct  L=128, 2000 steps -> 100%  (transition fires between 1000 and 1500)
    curriculum 32 -> 64 -> 128         -> 100%, and loss was already 0.000 by
                                          step 50 of each stage after the first

The solution transfers across lengths, so each doubling costs ~50 steps once the
first stage is solved.

    python train.py                      # curriculum up to seq_len 1024
    python train.py --seq_len 4096
    python train.py --no_curriculum      # direct training, for comparison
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
parser.add_argument("--seq_len", type=int, default=1024, help="Target length.")
parser.add_argument("--vocab_size", type=int, default=64)
parser.add_argument("--d_model", type=int, default=64)
parser.add_argument("--n_layers", type=int, default=2)
parser.add_argument("--d_state", type=int, default=16)
parser.add_argument("--batch_size", type=int, default=32)
parser.add_argument("--lr", type=float, default=3e-3)
parser.add_argument("--start_len", type=int, default=32,
                    help="First curriculum stage. Must be past the plateau cheaply.")
parser.add_argument("--max_steps_per_stage", type=int, default=4000)
parser.add_argument("--solved_loss", type=float, default=0.02,
                    help="Advance to the next stage once loss stays under this.")
parser.add_argument("--no_curriculum", action="store_true",
                    help="Train directly at --seq_len. Expect a long plateau.")
parser.add_argument("--fixed_dt", action="store_true",
                    help="Ablation: zero and freeze dt_proj.weight, so Delta comes only from its "
                         "bias and never depends on the input. B and C stay input-dependent.")
parser.add_argument("--checkpoint", default="best_haystack_model.pth")
parser.add_argument("--seed", type=int, default=0)
args = parser.parse_args()

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
torch.manual_seed(args.seed)
random.seed(args.seed)

UNIFORM = math.log(args.vocab_size - 5)
CHANCE = 1.0 / (args.vocab_size - 5)

# Stages double until they reach the target, e.g. 32, 64, ..., 1024.
if args.no_curriculum:
    stages = [args.seq_len]
else:
    stages, L = [], min(args.start_len, args.seq_len)
    while L < args.seq_len:
        stages.append(L)
        L *= 2
    stages.append(args.seq_len)

print(f"🚀 Running on {device}")
print(f"   target seq_len={args.seq_len} vocab={args.vocab_size} "
      f"d_model={args.d_model} n_layers={args.n_layers} d_state={args.d_state}")
print(f"   curriculum: {' -> '.join(map(str, stages))}")
print(f"   uniform loss = {UNIFORM:.3f} (a flat loss here means still on the plateau)\n")

model = SSMNet(vocab_size=args.vocab_size, d_model=args.d_model,
               n_layers=args.n_layers, d_state=args.d_state).to(device)
print(f"🧠 {sum(p.numel() for p in model.parameters()):,} parameters")
if args.fixed_dt:
    # A frozen param gets no grad, so AdamW skips it and weight decay can't move it off zero.
    for _, layer in model.layers:
        nn.init.zeros_(layer.dt_proj.weight)
        layer.dt_proj.weight.requires_grad_(False)
    print("   fixed_dt: Delta is input-independent (dt_proj.weight frozen at 0)")

# One optimizer across all stages so momentum carries over with the weights.
optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
criterion = nn.CrossEntropyLoss()


def sampler(seq_len):
    ds = NeedleHaystackDataset(num_samples=args.batch_size, seq_len=seq_len,
                               vocab_size=args.vocab_size)

    def get():
        xs, ys = zip(*[ds[i] for i in range(args.batch_size)])
        return torch.stack(xs).to(device), torch.stack(ys).to(device)
    return get


@torch.no_grad()
def evaluate(seq_len, batches=8):
    """Held-out accuracy: every sequence is freshly generated."""
    get = sampler(seq_len)
    model.eval()
    correct = total = 0
    for _ in range(batches):
        x, y = get()
        correct += (model(x)[:, -1].argmax(-1) == y[:, -1]).sum().item()
        total += x.shape[0]
    model.train()
    return correct / total


print("\n🔥 Starting Training...")
model.train()
total_steps = 0
t_start = time.time()

for stage_idx, seq_len in enumerate(stages):
    get = sampler(seq_len)
    stage_start = time.time()
    window = []
    solved_at = None

    for step in range(1, args.max_steps_per_stage + 1):
        x, y = get()
        optimizer.zero_grad()
        loss = criterion(model(x).view(-1, args.vocab_size), y.view(-1))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        total_steps += 1
        window.append(loss.item())
        if len(window) > 100:
            window.pop(0)
        avg = sum(window) / len(window)

        if step % 250 == 0 or step == 1:
            on_plateau = " (still on plateau)" if avg > 0.9 * UNIFORM else ""
            print(f"   [L={seq_len}] step {step:<5} loss {avg:.4f}{on_plateau}")

        # Advance early once the stage is solved - after the transition the loss
        # drops to ~0 and further steps at this length buy nothing.
        if len(window) == 100 and avg < args.solved_loss:
            solved_at = step
            break

    acc = evaluate(seq_len)
    elapsed = time.time() - stage_start
    status = f"solved at step {solved_at}" if solved_at else "hit step cap"
    print(f"✅ [L={seq_len}] {status} | held-out recall {acc:.1%} "
          f"(chance {CHANCE:.1%}) | {elapsed:.0f}s")

    torch.save(model.state_dict(), args.checkpoint)
    print(f"💾 Saved {args.checkpoint}\n")

    if solved_at is None and stage_idx < len(stages) - 1:
        print(f"⚠️  L={seq_len} did not converge within {args.max_steps_per_stage} "
              f"steps; later stages start from an unsolved model.")

print("=" * 62)
final_acc = evaluate(args.seq_len, batches=16)
print(f"🔎 Final held-out recall at seq_len={args.seq_len}: {final_acc:.1%} "
      f"(chance {CHANCE:.1%})")
print(f"   {total_steps} total steps in {(time.time()-t_start)/60:.1f} min")

if final_acc > 0.9:
    print("🎉 SUCCESS: Needle retrieval solved at the target length.")
elif final_acc > 3 * CHANCE:
    print("⚠️  PARTIAL: above chance but not solved. Raise --max_steps_per_stage.")
else:
    print("❌ FAILURE: at chance. Check whether the loss was still on the plateau "
          "- if so this is a budget problem, not an architecture one.")
