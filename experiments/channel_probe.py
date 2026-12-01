"""
Where does the gate hold memory? For each trained haystack model, per layer and channel:
Delta on filler, the memory horizon it gives, and Delta at the key over filler.

    uv run python -m experiments.channel_probe CKPT [CKPT ...] --out channel_probe.json

Measured on seeded haystack sequences at the training length, with the per-channel
statistics of diagnostics/delta_memory.py. A memory channel is one whose filler horizon
outlasts the longest sequence the recall probe tests (--horizon, 16,384 tokens).

For fixed-Delta models it also rebuilds the initialization from the seed in the file name,
as train.py does, and reports the longest horizon at init next to the trained one. Training
moves both Delta (the bias) and A, so the horizon is the quantity to compare.
"""

import argparse
import json
import pathlib
import random
import re

import torch
import torch.nn.functional as F

from diagnostics.delta_memory import channel_stats
from models.checkpoint import load_ssmnet
from models.network import SSMNet
from tasks.haystack import NeedleHaystackDataset

parser = argparse.ArgumentParser()
parser.add_argument("checkpoints", nargs="+")
parser.add_argument("--length", type=int, default=1024, help="the training length")
parser.add_argument("--n", type=int, default=256, help="sequences")
parser.add_argument("--batch", type=int, default=16)
parser.add_argument("--seed", type=int, default=0)
parser.add_argument("--horizon", type=float, default=16384, help="memory-channel threshold, tokens")
parser.add_argument("--out", default="channel_probe.json")
args = parser.parse_args()


@torch.no_grad()
def per_channel(model, vocab):
    """Per layer: (filler Delta, horizon, key spike), each a (C,) median over the sequences."""
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    ds = NeedleHaystackDataset(num_samples=args.n, seq_len=args.length, vocab_size=vocab)
    parts = [[] for _ in model.layers]
    for i in range(0, args.n, args.batch):
        x = torch.stack([ds[j][0] for j in range(min(args.batch, args.n - i))])
        key_pos = (x == ds.key_indicator).float().argmax(1) + 1
        h = model.embedding(x)
        for k, (norm, layer) in enumerate(model.layers):
            out, internals = layer(norm(h), return_internals=True)
            parts[k].append(channel_stats(layer, internals["delta"], key_pos))
            h = h + out
    return [[torch.cat(s).median(0).values for s in zip(*layer_parts)] for layer_parts in parts]


models = []
for path in args.checkpoints:
    model, config = load_ssmnet(path)
    model.eval()
    name = pathlib.Path(path).name
    fixed = all(layer.dt_proj.weight.abs().max().item() == 0 for _, layer in model.layers)
    seed = re.search(r"seed(\d+)", name)
    init = None
    if fixed and seed:  # train.py seeds both generators, then builds the model
        torch.manual_seed(int(seed.group(1)))
        random.seed(int(seed.group(1)))
        init = SSMNet(**config)

    layers = []
    for k, (filler, horizon, spike) in enumerate(per_channel(model, config["vocab_size"])):
        slow = int(horizon.argmax())
        entry = {
            "layer": k,
            "slowest_channel": slow,
            "slowest_horizon": horizon[slow].item(),
            "min_filler_delta": filler.min().item(),
            "memory_channels": [
                {"channel": c, "horizon": horizon[c].item(), "filler_delta": filler[c].item(),
                 "key_spike": spike[c].item()}
                for c in (horizon > args.horizon).nonzero().flatten().tolist()
            ],
        }
        if init is not None:  # a fixed Delta is softplus(bias), the same at every position
            first = init.layers[k][1]
            at_init = 1 / (F.softplus(first.dt_proj.bias.detach()) * torch.exp(first.A_log.detach()).min(1).values)
            entry["slowest_horizon_at_init"] = at_init.max().item()
        layers.append(entry)
    models.append({"checkpoint": name, "fixed_dt": fixed, "layers": layers})

    mem = [(e["layer"], m) for e in layers for m in e["memory_channels"]]
    line = (f"{name:<32} {'fixed' if fixed else 'input-dependent':<15} slowest "
            + " ".join(f"L{e['layer']} {e['slowest_horizon']:,.0f}" for e in layers)
            + f" tokens | {len(mem)} memory channels")
    if mem:
        line += (f" in layer {sorted({k for k, _ in mem})}, horizon {min(m['horizon'] for _, m in mem):,.0f}"
                 f" to {max(m['horizon'] for _, m in mem):,.0f}, key spike {min(m['key_spike'] for _, m in mem):.3g}x"
                 f" to {max(m['key_spike'] for _, m in mem):.3g}x")
    if init is not None:
        line += " | at init " + " ".join(f"L{e['layer']} {e['slowest_horizon_at_init']:,.0f}" for e in layers)
    print(line, flush=True)

with open(args.out, "w") as f:
    json.dump({"length": args.length, "n": args.n, "seed": args.seed, "horizon_threshold": args.horizon,
               "models": models}, f, indent=1)
print(f"wrote {args.out}")
