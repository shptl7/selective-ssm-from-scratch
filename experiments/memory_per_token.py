"""
Activation memory of one training step, per token: SSMNet against the causal Transformer at the
benchmark config (d_model=128, 2 layers, batch 1). The SSM is measured twice: with the default
fused scan, and with bar_A and scan_x materialized ("ssm_materialized", scan="chunked").

    uv run python -m experiments.memory_per_token --out memory_per_token.json

It counts what autograd keeps for backward: every distinct storage the forward pass saves,
measured through saved_tensors_hooks, so it needs no GPU and is exact. Fitting
bytes = c + a*L + b*L^2 over several lengths separates the per-token cost a from the
Transformer's attention term b. Peak memory on a GPU also includes transient buffers, so the
T4 table in the README reads higher than these counts.
"""

import argparse
import json

import numpy as np
import torch

from models.network import SSMNet
from models.transformer_baseline import TransformerBaseline

parser = argparse.ArgumentParser()
parser.add_argument("--lengths", type=int, nargs="+", default=[256, 512, 1024, 2048, 4096])
parser.add_argument("--d_model", type=int, default=128)
parser.add_argument("--n_layers", type=int, default=2)
parser.add_argument("--vocab_size", type=int, default=64)
parser.add_argument("--out", default="memory_per_token.json")
args = parser.parse_args()
STATE = 2 * args.d_model * 16  # d_inner * d_state at expand=2, d_state=16: the scan's width per token


def saved_bytes(model, L):
    """Bytes autograd keeps for backward after one forward pass, and how many of those
    storages are scan-shaped: d_inner * d_state floats per token, as (L, d_inner * d_state)
    or (L, d_inner, d_state)."""
    storages, scan = {}, set()

    def pack(t):
        s = t.untyped_storage()
        storages[s.data_ptr()] = s.nbytes()
        if t.numel() == L * STATE and t.shape[-1] in (STATE, 16):
            scan.add(s.data_ptr())
        return t

    torch.manual_seed(0)
    x = torch.randint(0, args.vocab_size, (1, L))
    with torch.autograd.graph.saved_tensors_hooks(pack, lambda t: t):
        model(x).mean()
    return sum(storages.values()), len(scan)


def ssm(scan):
    model = SSMNet(args.vocab_size, args.d_model, args.n_layers)
    for _, layer in model.layers:
        layer.scan = scan
    return model


res = {"config": vars(args), "models": {}}
for name, model in (("ssm", ssm("fused")), ("ssm_materialized", ssm("chunked")),
                    ("transformer", TransformerBaseline(args.vocab_size, args.d_model, args.n_layers))):
    model.train()
    rows = [(L, *saved_bytes(model, L)) for L in args.lengths]
    Ls = np.array([r[0] for r in rows], dtype=float)
    total = np.array([r[1] for r in rows], dtype=float)
    (c, a, b), *_ = np.linalg.lstsq(np.stack([np.ones_like(Ls), Ls, Ls ** 2], 1), total, rcond=None)
    res["models"][name] = {
        "saved_bytes": {int(L): int(t) for L, t in zip(Ls, total)},
        "scan_sized_storages": {int(r[0]): r[2] for r in rows},
        "fit": {"bytes_constant": c, "bytes_per_token": a, "bytes_per_token_squared": b},
        "floats_per_token_per_layer": a / 4 / args.n_layers,
    }
    print(f"{name:<12} per token {a / 2 ** 20:.4f} MB = {a / 4 / args.n_layers:,.0f} floats per layer"
          f" | per token^2 {b:.3g} bytes | storages the scan's width per token: "
          + ", ".join(f"{r[2]} at L={r[0]}" for r in rows), flush=True)

tf = res["models"]["transformer"]["fit"]
for name, key in (("ssm", ""), ("ssm_materialized", "_materialized")):
    fit = res["models"][name]["fit"]
    res["ratio_per_token" + key] = fit["bytes_per_token"] / tf["bytes_per_token"]
    # Where the Transformer's attention term catches up with the SSM's per-token cost;
    # negative means the SSM keeps less at every length.
    res["crossover_tokens" + key] = (fit["bytes_per_token"] - tf["bytes_per_token"]) / tf["bytes_per_token_squared"]
    print(f"{name} / Transformer per token: {res['ratio_per_token' + key]:.2f}x | crossover at "
          f"L = {res['crossover_tokens' + key]:,.0f} tokens (saved tensors only)")
with open(args.out, "w") as f:
    json.dump(res, f, indent=1)
print(f"wrote {args.out}")
