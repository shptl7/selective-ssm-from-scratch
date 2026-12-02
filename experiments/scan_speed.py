"""
Doubling scan against the chunked scan at the enwik8 SSM config, on whatever device is
available: the scan alone, and a full training step (forward and backward).

    uv run python -m experiments.scan_speed --out scan_speed.json

The doubling path is timed by swapping _chunked_scan for _hillis_steele inside the
recompute Function, so the two paths share everything except the scan itself, and the
chunked path's gradients are compared against it. Those rows run the layer with
scan="chunked" (bar_A and scan_x materialized). The step is then timed with the default
fused scan and, on CUDA with triton installed, the Triton kernels at each --blocks
BLOCK_D, all checked against the same reference gradients. The L4 numbers in
results/scan_speed.json come from notebooks/l4x4_runs.ipynb.
"""

import argparse
import importlib.util
import json
import platform
import time

import torch
import torch.nn.functional as F

import models.ssm_scan as S
from models.network import SSMNet

parser = argparse.ArgumentParser()
parser.add_argument("--shapes", nargs="+", default=["8x1024", "1x8192"], help="BATCHxLENGTH")
parser.add_argument("--chunks", type=int, nargs="+", default=[16, 32, 64])
parser.add_argument("--blocks", type=int, nargs="+", default=[8, 16, 32], help="Triton BLOCK_D values")
parser.add_argument("--steps", type=int, default=3, help="timed repeats, after one warm-up")
parser.add_argument("--out", default="scan_speed.json")
args = parser.parse_args()
CUDA = torch.cuda.is_available()
TRITON = CUDA and importlib.util.find_spec("triton") is not None
dev = "cuda" if CUDA else "cpu"
chunked, default_chunk = S._chunked_scan, S.CHUNK


def timed(fn):
    """Mean ms per call after a warm-up call, and peak GB on CUDA (None on CPU)."""
    fn()
    if CUDA:
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    for _ in range(args.steps):
        fn()
    if CUDA:
        torch.cuda.synchronize()
    ms = 1000 * (time.perf_counter() - t0) / args.steps
    return ms, (torch.cuda.max_memory_allocated() / 2 ** 30 if CUDA else None)


def scan_alone(B, L, r):
    """The scan alone, forward, on inputs of the shape the model scans: (B, L, d_inner * d_state)."""
    torch.manual_seed(0)
    a = torch.rand(B, L, 512 * 16, device=dev) * 0.1 + 0.9
    x = torch.randn(B, L, 512 * 16, device=dev)
    with torch.no_grad():
        r["scan_doubling_ms"] = timed(lambda: S._hillis_steele(a, x))[0]
        for c in args.chunks:
            S.CHUNK = c
            r[f"scan_chunk{c}_ms"] = timed(lambda: chunked(a, x))[0]
            print(f"  scan alone      CHUNK={c:<3} {r['scan_doubling_ms'] / r[f'scan_chunk{c}_ms']:5.1f}x faster "
                  f"({r['scan_doubling_ms']:.0f} -> {r[f'scan_chunk{c}_ms']:.0f} ms)", flush=True)


def measure(B, L):
    r = {}
    print(f"batch {B} x seq {L}", flush=True)
    scan_alone(B, L, r)  # in its own frame, so its 2 scan-wide inputs are freed before the steps' peaks are read

    torch.manual_seed(0)
    model = SSMNet(256, 256, 4, d_state=16).to(dev)
    tok = torch.randint(0, 256, (B, L + 1), device=dev)

    def grads():
        model.zero_grad()
        F.cross_entropy(model(tok[:, :-1]).reshape(-1, 256), tok[:, 1:].reshape(-1)).backward()
        return [p.grad.clone() for p in model.parameters()]

    def use(scan):
        for _, layer in model.layers:
            layer.scan = scan

    def row(name, ref):
        err = max(((g - h).abs().max() / (h.abs().max() + 1e-12)).item() for g, h in zip(grads(), ref))
        ms, gb = timed(grads)
        r[name] = {"ms": ms, "peak_gb": gb, "max_rel_grad_diff": err,
                   "speedup": r["step_doubling"]["ms"] / ms}
        print(f"  training step   {name[5:]:<10} {r[name]['speedup']:5.2f}x faster "
              f"({r['step_doubling']['ms']:.0f} -> {ms:.0f} ms) | max relative grad diff {err:.1e}", flush=True)

    use("chunked")
    S._chunked_scan = S._hillis_steele
    ref = grads()
    ms, gb = timed(grads)
    r["step_doubling"] = {"ms": ms, "peak_gb": gb}
    S._chunked_scan = chunked
    for c in args.chunks:
        S.CHUNK = c
        row(f"step_chunk{c}", ref)
    S.CHUNK = default_chunk
    use("fused")
    row("step_fused", ref)
    if TRITON:
        import models.ssm_triton as K
        use("triton")
        default_block = K.BLOCK_D
        for bd in args.blocks:
            K.BLOCK_D = bd
            row(f"step_triton_bd{bd}", ref)
        K.BLOCK_D = default_block
    use("fused")
    return r


res = {"device": torch.cuda.get_device_name(0) if CUDA else platform.processor(),
       "torch": torch.__version__, "threads": torch.get_num_threads(), "steps": args.steps,
       "shapes": {shape: measure(*map(int, shape.split("x"))) for shape in args.shapes}}
with open(args.out, "w") as f:
    json.dump(res, f, indent=1)
print(f"wrote {args.out}")
