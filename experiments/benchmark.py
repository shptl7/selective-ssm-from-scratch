"""
Memory and step-time scaling: SSMNet vs a causal Transformer baseline.

Measures a full forward+backward training step.

Memory expectation: the scan uses a custom autograd Function that saves 2 tensors
regardless of L (models/ssm_scan.py), so SSM memory should be linear in L. Compare
against --naive-scan, which differentiates through the doubling loop instead and
should show the O(L log L) growth this replaced.
"""

import argparse
import gc
import time

import matplotlib.pyplot as plt
import pandas as pd
import torch

from models.network import SSMNet
from models.transformer_baseline import TransformerBaseline

parser = argparse.ArgumentParser()
parser.add_argument("--d_model", type=int, default=128)
parser.add_argument("--n_layers", type=int, default=2)
parser.add_argument("--vocab_size", type=int, default=64)
parser.add_argument("--batch_size", type=int, default=1)
parser.add_argument("--warmup", type=int, default=2, help="Discarded iterations before timing.")
parser.add_argument("--repeats", type=int, default=3, help="Timed iterations; the min is reported.")
parser.add_argument(
    "--lengths", type=int, nargs="+", default=[1024, 2048, 4096, 8192, 16384, 32768]
)
parser.add_argument("--out", default="benchmark_results.png")
parser.add_argument(
    "--naive-scan",
    action="store_true",
    help="Differentiate through the doubling loop (O(L log L) memory) instead of "
         "using the recompute Function. For measuring what the fix bought.",
)
args = parser.parse_args()

CUDA = torch.cuda.is_available()
device = torch.device("cuda" if CUDA else "cpu")


def sync():
    if CUDA:
        torch.cuda.synchronize()


def reset_memory():
    gc.collect()
    if CUDA:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()


def peak_memory_mb():
    """Peak allocated MB. None on CPU, where torch has no equivalent counter."""
    if not CUDA:
        return None
    return torch.cuda.max_memory_allocated() / (1024 ** 2)


def benchmark_model(model_name, seq_len):
    """Returns (peak_mb_or_None, seconds) or (None, None) on OOM."""
    reset_memory()

    model = None
    x = None
    try:
        if model_name == "SSM":
            model = SSMNet(args.vocab_size, args.d_model, args.n_layers).to(device)
            if args.naive_scan:
                for _, layer in model.layers:
                    layer.scan_recompute = False
        else:
            model = TransformerBaseline(args.vocab_size, args.d_model, args.n_layers).to(device)

        model.train()  # Enable gradients to measure training memory
        x = torch.randint(0, args.vocab_size, (args.batch_size, seq_len), device=device)

        def step():
            model.zero_grad(set_to_none=True)
            out = model(x)
            out.mean().backward()

        # Warm up first: the initial iteration pays for CUDA context creation,
        # kernel autotuning and allocator growth, none of which is what we want
        # to measure.
        for _ in range(args.warmup):
            step()
        sync()

        # Peak memory is measured over the steady-state iterations only.
        reset_memory()

        timings = []
        for _ in range(args.repeats):
            sync()                      # don't absorb prior async work into t0
            start = time.perf_counter()
            step()
            sync()                      # wait for the step to actually finish
            timings.append(time.perf_counter() - start)

        return peak_memory_mb(), min(timings)

    except torch.cuda.OutOfMemoryError:
        return None, None
    except RuntimeError as e:
        if "out of memory" in str(e).lower():
            return None, None
        raise
    finally:
        # Drop references before the next measurement. Without this the dead
        # model's activations stay reachable and inflate the next peak reading.
        model = x = None
        reset_memory()


results = []

print(f"🚀 Benchmarking on {device}")
if not CUDA:
    print("⚠️  No CUDA: memory column unavailable (CPU has no peak-allocated counter).")
print(f"   d_model={args.d_model} n_layers={args.n_layers} batch={args.batch_size}")
print(f"   scan: {'naive graph (O(L log L) memory)' if args.naive_scan else 'recompute (O(L) memory)'}")
print(f"{'Length':<10} | {'Model':<12} | {'Memory (MB)':<12} | {'Time (s)':<10}")
print("-" * 55)

for L in args.lengths:
    for name, label in (("SSM", "SSM"), ("Transformer", "Transf")):
        mem, t = benchmark_model(name, L)

        # Compare against None explicitly: 0.0 MB is a valid reading, OOM is not.
        if t is None:
            print(f"{L:<10} | {label:<12} | {'OOM':<12} | {'-':<10}")
            continue

        mem_str = f"{mem:.1f}" if mem is not None else "n/a"
        print(f"{L:<10} | {label:<12} | {mem_str:<12} | {t:<10.3f}")
        results.append({"Length": L, "Model": name, "Memory": mem, "Time": t})

df = pd.DataFrame(results)
if df.empty:
    print("\n⚠️  No successful measurements; nothing to plot.")
    raise SystemExit(0)

has_memory = df["Memory"].notna().any()
n_panels = 2 if has_memory else 1
fig, axes = plt.subplots(1, n_panels, figsize=(6 * n_panels, 5), squeeze=False)
axes = axes[0]
panel = 0

if has_memory:
    ax = axes[panel]
    for name, group in df.dropna(subset=["Memory"]).groupby("Model"):
        ax.plot(group["Length"], group["Memory"], marker="o", label=name)
    ax.set_title("Peak Memory vs Sequence Length")
    ax.set_xlabel("Sequence Length")
    ax.set_ylabel("Peak Memory (MB)")
    ax.set_xscale("log", base=2)
    ax.set_yscale("log", base=2)
    ax.legend()
    ax.grid(True, which="both", alpha=0.3)
    panel += 1

ax = axes[panel]
for name, group in df.groupby("Model"):
    ax.plot(group["Length"], group["Time"], marker="o", label=name)
ax.set_title("Training Step Time vs Sequence Length")
ax.set_xlabel("Sequence Length")
ax.set_ylabel("Time (s)")
ax.set_xscale("log", base=2)
ax.set_yscale("log", base=2)
ax.legend()
ax.grid(True, which="both", alpha=0.3)

plt.tight_layout()
plt.savefig(args.out)
print(f"\n✅ Plots saved to '{args.out}'")

csv_path = args.out.rsplit(".", 1)[0] + ".csv"
df.to_csv(csv_path, index=False)
print(f"✅ Raw numbers saved to '{csv_path}'")
