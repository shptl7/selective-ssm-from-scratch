import time

import matplotlib.pyplot as plt
import pandas as pd
import torch

from models.network import SSMNet
from models.transformer_baseline import TransformerBaseline

# Config
device = torch.device("cuda")
D_MODEL = 128
N_LAYERS = 2
VOCAB_SIZE = 64
BATCH_SIZE = 1
LENGTHS = [1024, 2048, 4096, 8192, 16384, 32768]


def benchmark_model(model_name, seq_len):
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()

    try:
        if model_name == "SSM":
            model = SSMNet(VOCAB_SIZE, D_MODEL, N_LAYERS).to(device)
        else:
            model = TransformerBaseline(VOCAB_SIZE, D_MODEL, N_LAYERS).to(device)

        model.train()  # Enable gradients to measure training memory
        x = torch.randint(0, VOCAB_SIZE, (BATCH_SIZE, seq_len), device=device)

        start = time.time()
        out = model(x)
        out.mean().backward()
        elapsed = time.time() - start

        return torch.cuda.max_memory_allocated() / (1024 ** 2), elapsed

    except torch.cuda.OutOfMemoryError:
        return None, None


results = []

print(f"🚀 Benchmarking on {device}")
print(f"{'Length':<10} | {'Model':<12} | {'Memory (MB)':<12} | {'Time (s)':<10}")
print("-" * 55)

for L in LENGTHS:
    for name in ("SSM", "Transformer"):
        mem, t = benchmark_model(name, L)
        if not mem:
            print(f"{L:<10} | {name:<12} | {'OOM':<12} | {'-':<10}")
            continue
        print(f"{L:<10} | {name:<12} | {mem:<12.1f} | {t:<10.3f}")
        results.append({"Length": L, "Model": name, "Memory": mem, "Time": t})

df = pd.DataFrame(results)

fig, axes = plt.subplots(1, 2, figsize=(12, 5))
for name, group in df.groupby("Model"):
    axes[0].plot(group["Length"], group["Memory"], marker="o", label=name)
    axes[1].plot(group["Length"], group["Time"], marker="o", label=name)

axes[0].set_title("Peak Memory vs Sequence Length")
axes[0].set_ylabel("Peak Memory (MB)")
axes[1].set_title("Training Step Time vs Sequence Length")
axes[1].set_ylabel("Time (s)")
for ax in axes:
    ax.set_xlabel("Sequence Length")
    ax.set_xscale("log", base=2)
    ax.set_yscale("log", base=2)
    ax.legend()
    ax.grid(True, which="both", alpha=0.3)

plt.tight_layout()
plt.savefig("benchmark_results.png")
print("\n✅ Plots saved to 'benchmark_results.png'")
