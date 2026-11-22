"""
Evaluate a finished enwik8 model on the test split (--split val for validation).

    python -m experiments.eval_enwik8 --checkpoint results/train_state.pth --out eval.json

1. SSM only: mean Delta per input byte class, per layer, relative to the layer mean.
2. SSM only: ms per generated token at several positions, for step() (recurrent
   state) vs one full forward over the prefix (what re-feeding costs there).
3. Test BPC at several context lengths. Every length scores the same bytes, each
   chunk from a zero state, so the numbers differ only in how much context the
   model gets. The model was trained at 1024: does more context help, or break it?
   Also BPC by position inside the window, in 64-byte bins.
4. With --sliding W: BPC with windows of W bytes overlapping by half, scoring each
   window's second half, so every byte past the first W/2 sees at least W/2 of
   context instead of the 0..W-1 a fresh chunk gives.

Results are rewritten to --out after every measurement, so a timeout keeps what
finished. Accepts a bare SSMNet state_dict or a train_state.pth; a transformer
run (train_enwiki.py --arch transformer) must be its train_state.pth, since only
that records the architecture. Parts 1 and 2 are skipped for it.
"""

import argparse
import json
import math
import time

import torch
import torch.nn.functional as F

from models.checkpoint import load_ssmnet
from models.transformer_baseline import TransformerBaseline
from tasks.enwik8 import Enwik8Dataset

parser = argparse.ArgumentParser()
parser.add_argument("--checkpoint", required=True)
parser.add_argument("--out", default="enwik8_eval.json")
parser.add_argument("--contexts", type=int, nargs="+", default=[1024, 2048, 4096, 8192])
parser.add_argument("--batch_tokens", type=int, default=2 ** 15)
parser.add_argument("--positions", type=int, nargs="+", default=[1024, 4096, 16384, 65536])
parser.add_argument("--delta_chunks", type=int, default=32, help="1024-byte chunks for part 1")
parser.add_argument("--split", choices=["test", "val"], default="test")
parser.add_argument("--sliding", type=int, help="window length for part 4; even, and dividing max(--contexts)")
args = parser.parse_args()
if args.sliding and (args.sliding % 2 or max(args.contexts) % args.sliding):
    parser.error("--sliding must be even and divide max(--contexts)")

dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
BIN = 64
WIN = 256  # tokens timed at each position
# Bytes as they appear in enwik8's wiki markup: [[links]], {{templates|args}}, <xml>.
CLASSES = {"space": b" ", "newline": b"\n", "[": b"[", "]": b"]", "|": b"|", "<>": b"<>",
           "digit": b"0123456789", "letter": bytes(range(65, 91)) + bytes(range(97, 123))}


def sync() -> None:
    if dev.type == "cuda":
        torch.cuda.synchronize()


def save() -> None:
    with open(args.out, "w") as f:
        json.dump(res, f, indent=1)


ck = torch.load(args.checkpoint, map_location=dev, weights_only=True)
targs = ck.get("args", {})
if targs.get("arch") == "transformer":
    model = TransformerBaseline(targs["vocab_size"], targs["d_model"], targs["n_layers"],
                                n_head=targs["n_head"], dropout=0.0, norm_first=True).to(dev)
    model.load_state_dict(ck["model"])
else:
    model, _ = load_ssmnet(args.checkpoint, dev)
model.eval()
SSM = hasattr(model, "step")
res = {"checkpoint": args.checkpoint, "step": ck.get("step"), "arch": targs.get("arch", "ssm"),
       "split": args.split}
data = Enwik8Dataset(args.split, seq_len=max(args.contexts), verbose=False).data

if SSM:
    x = data[:args.delta_chunks * 1024].view(-1, 1024).long().to(dev)
    masks = {k: torch.isin(x, torch.tensor(list(v), device=dev)) for k, v in CLASSES.items()}
    masks["other"] = ~torch.stack(list(masks.values())).any(0)
    res["delta_by_byte"] = {}
    with torch.no_grad():
        h = model.embedding(x)
        for i, (norm, layer) in enumerate(model.layers):
            o, internals = layer(norm(h), return_internals=True)
            h = h + o
            d = internals["delta"].mean(-1)
            res["delta_by_byte"][f"layer{i}"] = {k: (d[m].mean() / d.mean()).item() for k, m in masks.items()}
    del x, h, o, internals, d
    save()
    print("mean Delta by input byte, relative to the layer mean:")
    for k in masks:
        print(f"  {k:<8}" + "".join(f"  L{i} {row[k]:5.2f}" for i, row in enumerate(res["delta_by_byte"].values())))

    P = sorted(set(args.positions))
    toks = data[:P[-1] + 1].long().to(dev)
    res["ms_per_token"] = {"recurrent": {}, "refeed": {}}
    with torch.no_grad():
        caches = model.allocate_inference_cache(1)
        t = 0
        for p in P:
            # The state is advanced through every byte before p, so it is a real position-p state.
            while t < max(0, p - WIN):
                _, caches = model.step(toks[t:t + 1], caches)
                t += 1
            n = p - t
            sync()
            t0 = time.perf_counter()
            while t < p:
                _, caches = model.step(toks[t:t + 1], caches)
                t += 1
            sync()
            rec = res["ms_per_token"]["recurrent"][p] = 1000 * (time.perf_counter() - t0) / n

            # One forward over the whole prefix is what re-feeding pays for token p. generate.py's
            # refeed clips at --max_context, so this is the unclipped cost.
            try:
                model(toks[None, :p])
                sync()
                times = []
                for _ in range(3):
                    t0 = time.perf_counter()
                    model(toks[None, :p])
                    sync()
                    times.append(time.perf_counter() - t0)
                ref = f"{1000 * min(times):9.2f}"
                res["ms_per_token"]["refeed"][p] = 1000 * min(times)
            except torch.cuda.OutOfMemoryError:
                ref = res["ms_per_token"]["refeed"][p] = "OOM"
                torch.cuda.empty_cache()
            save()
            print(f"position {p:>6}  recurrent {rec:7.2f} ms/token | refeed {ref} ms/token", flush=True)

# Largest multiple of the longest context, so every context length scores these exact bytes.
n_bytes = (len(data) - 1) // max(args.contexts) * max(args.contexts)
res.update(bytes=n_bytes, bpc_by_context={}, bpc_by_position={"bin": BIN})
with torch.no_grad():
    for L in sorted(args.contexts):
        x_all = data[:n_bytes].view(-1, L)
        y_all = data[1:n_bytes + 1].view(-1, L)
        bs = max(1, args.batch_tokens // L)
        pos = torch.zeros(L, dtype=torch.float64, device=dev)
        t0 = time.time()
        try:
            for i in range(0, len(x_all), bs):
                x, y = x_all[i:i + bs].long().to(dev), y_all[i:i + bs].long().to(dev)
                pos += F.cross_entropy(model(x).transpose(1, 2), y, reduction="none").sum(0).double()
        except torch.cuda.OutOfMemoryError:
            res["bpc_by_context"][L] = "OOM"
            save()
            print(f"context {L:>5}  OOM at batch {bs}", flush=True)
            torch.cuda.empty_cache()
            continue
        pos = pos / len(x_all) / math.log(2)
        res["bpc_by_context"][L] = pos.mean().item()
        res["bpc_by_position"][L] = pos.view(-1, BIN).mean(1).tolist() if L % BIN == 0 else pos.tolist()
        save()
        split = f" | first 1024 {pos[:1024].mean():.4f} | after {pos[1024:].mean():.4f}" if L > 1024 else ""
        print(f"context {L:>5}  {args.split} BPC {pos.mean():.4f}{split}  ({time.time() - t0:.0f}s)", flush=True)

    if args.sliding:
        W, S = args.sliding, args.sliding // 2
        # Windows start every S bytes and score their last S; the first also scores its first S.
        # That covers exactly the n_bytes the context lengths above score.
        win = data[:n_bytes + 1].unfold(0, W + 1, S)
        bs, total, t0 = max(1, args.batch_tokens // W), 0.0, time.time()
        for i in range(0, len(win), bs):
            w = win[i:i + bs].long().to(dev)
            nll = F.cross_entropy(model(w[:, :-1]).transpose(1, 2), w[:, 1:], reduction="none")
            total += nll[:, S:].sum().item() + (nll[0, :S].sum().item() if i == 0 else 0.0)
        res["bpc_sliding"] = {W: total / n_bytes / math.log(2)}
        save()
        print(f"sliding {W:>5}  {args.split} BPC {res['bpc_sliding'][W]:.4f}  ({time.time() - t0:.0f}s)", flush=True)

print(f"wrote {args.out}")
