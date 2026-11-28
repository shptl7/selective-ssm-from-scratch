"""
Resolve the contradiction: test_e2e.py gets 100% at L=32, diagnose_haystack.py
gets chance at L=64. Both use the same model code, so one of these is true:

  (A) The diagnostic harness has a bug and the model is fine.
  (B) Both harnesses are fine, and one of the config deltas (vocab 32->64,
      batch 32->16, L 32->64) crosses a sharp learning threshold.
  (C) test_e2e.py's pass was seed luck and the capability is not robust.

Strategy: start from the EXACT e2e config, confirm it reproduces here, then
change ONE variable at a time. Whichever change drops accuracy to chance is the
cause. Also re-run the e2e config across seeds to test (C) directly.

    uv run python -m diagnostics.diagnose_control
"""

import random
import time

import torch
from torch import nn

from models.network import SSMNet
from tasks.haystack import NeedleHaystackDataset

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Exactly test_e2e.test_e2e_generalizes_on_haystack.
BASE = {"vocab_size": 32, "seq_len": 32, "batch_size": 32, "steps": 500, "lr": 3e-3,
        "d_model": 64, "n_layers": 2, "d_state": 16}


def run(seed=0, **cfg):
    c = {**BASE, **cfg}
    torch.manual_seed(seed)
    random.seed(seed)

    dataset = NeedleHaystackDataset(
        num_samples=c["batch_size"], seq_len=c["seq_len"], vocab_size=c["vocab_size"]
    )
    model = SSMNet(vocab_size=c["vocab_size"], d_model=c["d_model"],
                   n_layers=c["n_layers"], d_state=c["d_state"]).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=c["lr"])
    criterion = nn.CrossEntropyLoss()

    def batch():
        xs, ys = zip(*[dataset[i] for i in range(c["batch_size"])])
        return torch.stack(xs).to(device), torch.stack(ys).to(device)

    model.train()
    for _ in range(c["steps"]):
        x, y = batch()
        opt.zero_grad()
        loss = criterion(model(x).view(-1, c["vocab_size"]), y.view(-1))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

    model.eval()
    correct = total = 0
    with torch.no_grad():
        for _ in range(8):
            x, y = batch()
            correct += (model(x)[:, -1].argmax(-1) == y[:, -1]).sum().item()
            total += x.shape[0]
    return correct / total, loss.item()


def show(label, acc, loss, vocab, elapsed):
    chance = 1.0 / (vocab - 5)
    verdict = "LEARNED" if acc > 0.5 else ("chance" if acc < 3 * chance else "weak")
    print(f"  {label:<38} acc {acc:>6.1%}  loss {loss:>6.3f}  "
          f"(chance {chance:.1%})  {verdict:<8} {elapsed:>4.0f}s")


print(f"Control + one-variable-at-a-time bisection on {device}")
print(f"   BASE = test_e2e config: {BASE}\n")

# --- Step 1: does the known-good config reproduce in THIS harness? -----------
print("STEP 1 - reproduce the e2e result here (if this fails, the harness differs)")
t = time.time()
acc, loss = run()
show("BASE (= e2e config)", acc, loss, BASE["vocab_size"], time.time() - t)
base_ok = acc > 0.5
print()

# --- Step 2: is the e2e pass seed-robust? ------------------------------------
print("STEP 2 - seed robustness of the BASE config (tests 'it was seed luck')")
accs = []
for seed in [0, 1, 2]:
    t = time.time()
    a, l = run(seed=seed)
    accs.append(a)
    show(f"BASE, seed={seed}", a, l, BASE["vocab_size"], time.time() - t)
print(f"    -> mean {sum(accs)/len(accs):.1%}, min {min(accs):.1%}, max {max(accs):.1%}")
if min(accs) < 0.5:
    print("    WARNING: BASE is NOT seed-robust - test_e2e.py is flaky, not a solid result.")
print()

# --- Step 3: change exactly one variable at a time ---------------------------
print("STEP 3 - one variable at a time from BASE")
ablations = [
    ("vocab_size: 32 -> 64", {"vocab_size": 64}),
    ("batch_size: 32 -> 16", {"batch_size": 16}),
    ("seq_len:    32 -> 64", {"seq_len": 64}),
    ("seq_len:    32 -> 128", {"seq_len": 128}),
]
for label, cfg in ablations:
    t = time.time()
    a, l = run(**cfg)
    show(label, a, l, cfg.get("vocab_size", BASE["vocab_size"]), time.time() - t)
print()

# --- Step 4: if length is the culprit, does budget rescue it? ---------------
print("STEP 4 - does more budget rescue the shortest failing length?")
for steps in [1500, 4000]:
    t = time.time()
    a, l = run(seq_len=64, steps=steps)
    show(f"seq_len=64, steps={steps}", a, l, BASE["vocab_size"], time.time() - t)
print()

print("=" * 78)
print("HOW TO READ THIS")
print("=" * 78)
print("""
  STEP 1 fails (BASE at chance here)
      -> the diagnostic harness differs from test_e2e.py in some way not listed
         in BASE. Diff the two run loops directly; do not tune anything.

  STEP 2 shows large seed variance
      -> test_e2e.py's 100% was partly luck. The README claim needs softening
         to a mean-over-seeds, and the test needs a seed-robust threshold.

  STEP 3 isolates one variable that drops to chance
      -> that is the cause. If it is seq_len, the capability is genuinely
         length-limited and STEP 4 says whether budget alone fixes it.

  STEP 3 shows no single variable causes it, but the combination did
      -> the task has a sharp threshold and the config sits near it; the honest
         claim is "solved at L=32 under these exact settings", nothing broader.
""")
