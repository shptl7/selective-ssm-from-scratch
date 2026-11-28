"""
Plot the selection mechanism (Delta) over a Needle-in-a-Haystack sequence.

Requires a TRAINED checkpoint. An untrained SSMNet has Delta driven almost
entirely by dt_proj.bias, so its "gate" is near-constant across positions and
any structure you read into the plot is noise. Pass --allow-untrained only to
sanity-check the plumbing, never to make a claim about learned behaviour.
"""

import argparse
import random
import sys

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import torch

from models.checkpoint import load_ssmnet
from models.network import SSMNet
from tasks.haystack import NeedleHaystackDataset

parser = argparse.ArgumentParser()
parser.add_argument("--checkpoint", default="best_haystack_model.pth")
parser.add_argument("--seq_len", type=int, default=128)
parser.add_argument("--layer", type=int, default=0)
parser.add_argument("--out", default="interpretability_plot.png")
parser.add_argument("--seed", type=int, default=0, help="Picks the haystack sequence, so a plot can be redrawn.")
parser.add_argument(
    "--allow-untrained",
    action="store_true",
    help="Plot from random init. Output is NOT evidence of learned behaviour.",
)
args = parser.parse_args()

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

if args.allow_untrained:
    print("WARNING: UNTRAINED MODEL - plot shows random init, not learned gating.")
    vocab_size = 64
    model = SSMNet(vocab_size, d_model=64, n_layers=2).to(device)
    title_suffix = " [UNTRAINED - not evidence]"
else:
    try:
        model, config = load_ssmnet(args.checkpoint, device)
    except FileNotFoundError:
        sys.exit(
            f"No checkpoint at '{args.checkpoint}'.\n"
            f"   Train and save one first, or pass --allow-untrained to test the plumbing\n"
            f"   (the resulting plot proves nothing about what the model learned)."
        )
    except (RuntimeError, ValueError) as e:
        sys.exit(f"Could not load '{args.checkpoint}':\n{e}")
    print(f"Loaded {args.checkpoint}\n   config: {config}")
    vocab_size = config["vocab_size"]
    title_suffix = ""

# Sample from the same task the model was trained on.
torch.manual_seed(args.seed)
random.seed(args.seed)
dataset = NeedleHaystackDataset(num_samples=1, seq_len=args.seq_len, vocab_size=vocab_size)
x, y = dataset[0]
x = x.unsqueeze(0).to(device)

# Reach into one block directly: layers[i][0] is the norm, layers[i][1] the SSM.
norm, layer = model.layers[args.layer]

model.eval()
with torch.no_grad():
    h = model.embedding(x)
    # Replay the residual stream up to the target layer so Delta reflects the
    # input this layer actually sees during a real forward pass.
    for prev_norm, prev_layer in list(model.layers)[: args.layer]:
        h = h + prev_layer(prev_norm(h))
    out, internals = layer(norm(h), return_internals=True)

# Delta (the gate): (1, L, d_inner) -> average over channels for a per-token score
delta = internals["delta"].squeeze(0).float().cpu().numpy()
delta_avg = delta.mean(axis=1)
tokens = x.squeeze(0).cpu().numpy()

# Token 3 is the key indicator; noise tokens start at 5, so it is unambiguous.
# The key itself is the very next token - that is the one worth remembering.
needle_idx = (tokens == dataset.key_indicator).nonzero()[0]
indicator_pos = int(needle_idx[0]) if len(needle_idx) > 0 else None
key_pos = indicator_pos + 1 if indicator_pos is not None else None

# Quantify the selectivity so the figure carries a number, not just a shape.
selectivity = None
if key_pos is not None and key_pos < len(delta_avg):
    baseline = float(np.median(delta_avg))
    peak = float(delta_avg[key_pos])
    selectivity = peak / baseline if baseline > 0 else float("inf")
    print(f"Gate selectivity: Delta={peak:.4f} at the key (position {key_pos}) "
          f"vs median Delta={baseline:.4f} -> {selectivity:.1f}x")
    print(f"   Delta at the indicator (position {indicator_pos}): {delta_avg[indicator_pos]:.4f}")

plt.figure(figsize=(15, 6))

plt.subplot(2, 1, 1)
plt.plot(delta_avg, label=r"Average Gate ($\Delta$)", color="orange", linewidth=2)

headline = rf"The SSM 'Gate' ($\Delta$), layer {args.layer}"
if selectivity is not None:
    headline += rf": {selectivity:.0f}$\times$ selectivity at the key"
plt.title(headline + title_suffix)
plt.ylabel(r"Gate Openness ($\Delta$)")
plt.xlabel("Sequence Position")

if indicator_pos is not None:
    # Mark both: the trigger the model reads, and the token it must store.
    plt.axvline(x=indicator_pos, color="r", linestyle="--", alpha=0.8,
                label=f"KEY_INDICATOR (pos {indicator_pos})")
    plt.axvline(x=key_pos, color="green", linestyle=":", linewidth=2,
                label=f"KEY - the token to remember (pos {key_pos})")
    plt.annotate("gate opens here", xy=(key_pos, delta_avg[key_pos]),
                 xytext=(key_pos + len(delta_avg) * 0.06, delta_avg[key_pos] * 0.9),
                 color="green", fontweight="bold",
                 arrowprops={"arrowstyle": "->", "color": "green"})

plt.legend(loc="upper left")
plt.grid(True, alpha=0.3)

plt.subplot(2, 1, 2)
sns.heatmap(delta.T, cmap="viridis", cbar_kws={"label": "Gate Magnitude"})
plt.title("Fine-Grained Gating Activity (Channels vs Time)")
plt.xlabel("Sequence Position")
plt.ylabel("Channel Index")

plt.tight_layout()
plt.savefig(args.out)
print(f"Created '{args.out}'")
