"""
Held-out needle recall of trained haystack models at several lengths, and the gate's
selectivity per layer. This re-implements the probe behind the Delta ablation in the
README; the original script was lost, and its outputs are results/haystack_*.json.

    uv run python -m experiments.haystack_probe CKPT [CKPT ...] --out haystack_probe

Every model sees the same seeded needles at a given length. A model counts as fixed-Delta
when every dt_proj.weight is exactly zero, which is what train.py --fixed_dt leaves.

Selectivity: in each layer, the channel-mean Delta at the key over its median along the
sequence, averaged over the sequences at the first length. A fixed Delta gives exactly 1.

Each model's file also records every needle's distance from the query and whether it was
found, and summary.json pools recall by distance band for each variant.
"""

import argparse
import itertools
import json
import pathlib
import random

import torch

from models.checkpoint import load_ssmnet
from tasks.haystack import NeedleHaystackDataset

parser = argparse.ArgumentParser()
parser.add_argument("checkpoints", nargs="+")
parser.add_argument("--lengths", type=int, nargs="+", default=[1024, 4096, 16384])
parser.add_argument("--n", type=int, default=256, help="needles per length")
parser.add_argument("--batch_tokens", type=int, default=2 ** 14, help="tokens per forward pass")
parser.add_argument("--seed", type=int, default=0)
parser.add_argument("--out", default="haystack_probe", help="directory for the JSON files")
args = parser.parse_args()
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def batches(ds, L):
    bs = max(1, args.batch_tokens // L)
    for i in range(0, args.n, bs):
        xs, ys = zip(*[ds[j] for j in range(min(bs, args.n - i))])
        yield torch.stack(xs).to(dev), torch.stack(ys)[:, -1].to(dev)


@torch.no_grad()
def probe(model, vocab):
    recall, needles, ratio_sum = {}, {}, None
    for k, L in enumerate(args.lengths):
        torch.manual_seed(args.seed)
        random.seed(args.seed)
        ds = NeedleHaystackDataset(num_samples=args.n, seq_len=L, vocab_size=vocab)
        hits, dists = [], []
        for x, key in batches(ds, L):
            key_pos = (x == ds.key_indicator).float().argmax(1) + 1
            dists += (L - 1 - key_pos).tolist()  # tokens from the key to the query
            if k:
                logits = model(x)[:, -1]
            else:  # replay the residual stream so each layer's Delta can be read
                h, ratios = model.embedding(x), []
                for norm, layer in model.layers:
                    out, internals = layer(norm(h), return_internals=True)
                    h = h + out
                    d = internals["delta"].mean(-1)  # (B, L): channel mean
                    ratios.append(d.gather(1, key_pos[:, None]).squeeze(1) / d.median(1).values)
                logits = model.head(model.norm_f(h))[:, -1]
                r = torch.stack(ratios, 1).sum(0)
                ratio_sum = r if ratio_sum is None else ratio_sum + r
            hits += (logits.argmax(-1) == key).int().tolist()
        recall[str(L)] = sum(hits) / args.n
        needles[str(L)] = {"distance": dists, "hit": hits}
    return recall, (ratio_sum / args.n).tolist(), needles


BANDS = [0, 1024, 2048, 4096, 8192, 16384, 2 ** 31]  # needle-to-query distance, in tokens
out_dir = pathlib.Path(args.out)
out_dir.mkdir(parents=True, exist_ok=True)
rows = []
for path in args.checkpoints:
    model, config = load_ssmnet(path, dev)
    model.eval()
    fixed = all(layer.dt_proj.weight.abs().max().item() == 0 for _, layer in model.layers)
    recall, selectivity, needles = probe(model, config["vocab_size"])
    name = pathlib.Path(path).name
    row = {"checkpoint": name, "fixed_dt": fixed, "chance": 1 / (config["vocab_size"] - 5),
           "n": args.n, "seed": args.seed, "recall": recall, "selectivity": selectivity,
           "needles": needles}
    rows.append(row)
    (out_dir / (pathlib.Path(path).stem + ".json")).write_text(json.dumps(row, indent=1))
    print(f"{name:<32} {'fixed' if fixed else 'input-dependent':<15} "
          + "  ".join(f"L={L} {v:6.1%}" for L, v in recall.items())
          + " | selectivity " + " ".join(f"{s:.2f}x" for s in selectivity), flush=True)

summary = {}
for fixed, label in ((False, "input_dependent"), (True, "fixed")):
    group = [r for r in rows if r["fixed_dt"] == fixed]
    if not group:
        continue
    summary[label] = {"models": len(group), "recall": {}, "recall_by_distance": {}}
    for L in group[0]["recall"]:
        vals = [r["recall"][L] for r in group]
        summary[label]["recall"][L] = {"mean": sum(vals) / len(vals), "min": min(vals), "max": max(vals)}
        print(f"{label:<15} L={L:<6} mean {sum(vals) / len(vals):6.1%}  range {min(vals):.1%} to {max(vals):.1%}")
        # Recall by how far the key sits from the query, pooled over the group's models.
        bands = {}
        for lo, hi in itertools.pairwise(BANDS):
            got = [h for r in group for d, h in zip(r["needles"][L]["distance"], r["needles"][L]["hit"])
                   if lo <= d < hi]
            if got:
                bands[f"{lo}-{hi}"] = {"needles": len(got), "recall": sum(got) / len(got)}
        summary[label]["recall_by_distance"][L] = bands
        print("    by distance: " + " | ".join(f"{k} {v['recall']:.0%}" for k, v in bands.items()))
(out_dir / "summary.json").write_text(json.dumps(summary, indent=1))
print(f"wrote {len(rows)} probe files and summary.json to {out_dir}")
