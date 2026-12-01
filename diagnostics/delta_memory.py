"""
Does Delta learn to hold memory on filler, where a fixed Delta can't?

Trains SSMNet on the haystack task at L=32 with Delta started in [0.1, 1], so every
channel first forgets within ~10 tokens, until held-out recall reaches 99% plus a
margin. Then it measures the longest filler memory (the slowest channel's horizon,
from Delta's median over positions) and recall at 4x the training length.

--fixed_dt freezes Delta to its bias, as train.py --fixed_dt does: B and C stay
input-dependent, so the task is still learnable, but only by stretching the bias.

    uv run python -m diagnostics.delta_memory                      # seeds 0-5, both variants
    uv run python -m diagnostics.delta_memory --seeds 0 --out d.json

tests/test_e2e.py::test_e2e_delta_holds_memory_on_filler runs seed 0 of the
input-dependent variant through run() and asserts on the result.
"""

import argparse
import json
import random

import torch
from torch import nn

from models.network import SSMNet
from tasks.haystack import NeedleHaystackDataset


def _batch(dataset, n):
    xs, ys = zip(*[dataset[i] for i in range(n)])
    return torch.stack(xs), torch.stack(ys)


def channel_stats(layer, delta, key_pos):
    """Per sequence and channel, each (B, C): Delta on filler, the memory horizon it gives, and
    Delta at the key over filler.

    delta is the layer's (B, L, C) Delta. Its median over positions is Delta on filler, since
    only the indicator, the key and the query are not filler, and the slowest state of channel
    c then decays as exp(-Delta * min|A_c|) per token. Callers take the median over sequences.
    """
    filler = delta.median(1).values                                  # (B, C)
    horizon = 1 / (filler * torch.exp(layer.A_log).min(1).values)   # (B, C), in tokens
    spike = delta[torch.arange(len(delta)), key_pos] / filler        # (B, C)
    return filler, horizon, spike


def run(seed=0, fixed_dt=False):
    """One training run. Returns its results as a dict; solved_at is None if unsolved."""
    torch.manual_seed(seed)
    random.seed(seed)
    V, L, B = 32, 32, 32

    dataset = NeedleHaystackDataset(num_samples=B, seq_len=L, vocab_size=V)
    model = SSMNet(vocab_size=V, d_model=64, n_layers=2, d_state=16, dt_min=0.1, dt_max=1.0)
    if fixed_dt:
        for _, layer in model.layers:
            nn.init.zeros_(layer.dt_proj.weight)
            layer.dt_proj.weight.requires_grad_(False)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3)
    criterion = nn.CrossEntropyLoss()

    # The loss plateaus at chance for 250-1250 steps depending on the seed, then drops
    # within ~250, so train until solved plus a margin rather than a fixed count.
    solved_at = None
    for step in range(1, 2001):
        x, y = _batch(dataset, B)
        opt.zero_grad()
        loss = criterion(model(x).view(-1, V), y.view(-1))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if solved_at is None and step % 250 == 0:
            with torch.no_grad():
                x, y = _batch(dataset, 128)
                if (model(x)[:, -1].argmax(-1) == y[:, -1]).float().mean() >= 0.99:
                    solved_at = step
        if solved_at is not None and step >= solved_at + 250:
            break

    model.eval()
    with torch.no_grad():
        x, _ = _batch(dataset, B)
        key_pos = (x == dataset.key_indicator).float().argmax(1) + 1
        h, best = model.embedding(x), (0.0, None, None, None)
        for i, (norm, layer) in enumerate(model.layers):
            out, internals = layer(norm(h), return_internals=True)
            _, horizons, spikes = (s.median(0).values for s in channel_stats(layer, internals["delta"], key_pos))
            c = int(horizons.argmax())
            if horizons[c].item() > best[0]:
                best = (horizons[c].item(), i, c, spikes[c].item())
            h = h + out

        long = NeedleHaystackDataset(num_samples=64, seq_len=4 * L, vocab_size=V)
        x, y = _batch(long, 64)
        recall = (model(x)[:, -1].argmax(-1) == y[:, -1]).float().mean().item()

    horizon, layer_idx, channel, spike = best
    return {"seed": seed, "fixed_dt": fixed_dt, "solved_at": solved_at,
            "longest_filler_memory": horizon, "layer": layer_idx, "channel": channel,
            "key_spike": spike, "recall_4x": recall}


def _span(runs, key, fmt):
    vals = [r[key] for r in runs]
    return f"{fmt.format(min(vals))} to {fmt.format(max(vals))}"


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4, 5])
    parser.add_argument("--out", default="delta_memory.json")
    args = parser.parse_args()

    runs = []
    for fixed_dt in (False, True):
        for seed in args.seeds:
            r = run(seed, fixed_dt)
            runs.append(r)
            print(f"{'fixed' if fixed_dt else 'input-dependent':<15} seed {seed} | solved at "
                  f"{r['solved_at']} | longest filler memory {r['longest_filler_memory']:,.1f} tokens "
                  f"(layer {r['layer']} channel {r['channel']}) | Delta at the key "
                  f"{r['key_spike']:.2f}x filler | recall at 128: {r['recall_4x']:.1%}", flush=True)

    summary = {}
    for fixed_dt, name in ((False, "input_dependent"), (True, "fixed")):
        group = [r for r in runs if r["fixed_dt"] == fixed_dt]
        summary[name] = {k: [min(r[k] for r in group), max(r[k] for r in group)]
                         for k in ("longest_filler_memory", "key_spike", "recall_4x")}
        summary[name]["unsolved_seeds"] = [r["seed"] for r in group if r["solved_at"] is None]
        print(f"{name}: memory {_span(group, 'longest_filler_memory', '{:,.1f}')} tokens | "
              f"key spike {_span(group, 'key_spike', '{:.2f}')}x | "
              f"recall at 128 {_span(group, 'recall_4x', '{:.1%}')} | "
              f"unsolved seeds {summary[name]['unsolved_seeds']}")
    with open(args.out, "w") as f:
        json.dump({"seeds": args.seeds, "runs": runs, "summary": summary}, f, indent=1)
    print(f"wrote {args.out}")
