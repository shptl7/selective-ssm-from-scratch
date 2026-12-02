"""
Byte-level language modelling on enwik8. Single-GPU or multi-GPU (DDP).

    # 1 GPU
    python train_enwiki.py

    # 2 GPUs
    torchrun --nproc_per_node=2 train_enwiki.py

    # resume either way
    torchrun --nproc_per_node=2 train_enwiki.py --resume train_state.pth

Step-based, not epoch-based. enwik8 is 90M tokens; at ~4.5 s/step with batch 8 x
1024 one epoch is ~14 hours, so "save at the end of the epoch" means a time-limited
session saves nothing. This checkpoints on a step interval, resumes, and stops
cleanly before a wall-clock budget.

DDP notes for this model specifically. Parameters are tiny (~2M = 8 MB of
gradients) while activations are huge, so the all-reduce is negligible next to
the compute - scaling should be near-linear. static_graph=True is required
because gradient checkpointing otherwise makes DDP mark parameters ready twice.

--batch_size is PER GPU. Effective batch = batch_size * world_size.
"""

import argparse
import math
import os
import time

import torch
import torch.distributed as dist
from torch import nn, optim
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler

from models.network import SSMNet
from models.selective_ssm import SCANS
from models.transformer_baseline import TransformerBaseline
from tasks.enwik8 import Enwik8Dataset

parser = argparse.ArgumentParser()
parser.add_argument("--arch", choices=["ssm", "transformer"], default="ssm",
                    help="transformer: the causal baseline from models/transformer_baseline.py, "
                         "pre-norm and without dropout, since the SSM has none either.")
parser.add_argument("--n_head", type=int, default=4, help="transformer only")
parser.add_argument("--vocab_size", type=int, default=256)   # bytes 0-255
parser.add_argument("--d_model", type=int, default=256)
parser.add_argument("--n_layers", type=int, default=4)
parser.add_argument("--d_state", type=int, default=16,
                    help="Reference Mamba uses 16. 32 is ~2x slower for little gain.")
parser.add_argument("--expand", type=int, default=2)
parser.add_argument("--seq_len", type=int, default=1024)
parser.add_argument("--batch_size", type=int, default=8, help="PER GPU.")
parser.add_argument("--lr", type=float, default=4e-4)
parser.add_argument("--scale_lr", action="store_true",
                    help="Multiply lr by world_size (effective batch is larger).")
parser.add_argument("--weight_decay", type=float, default=0.01)
parser.add_argument("--grad_checkpoint", action="store_true", default=True)
parser.add_argument("--no_grad_checkpoint", dest="grad_checkpoint", action="store_false")
parser.add_argument("--compile", action="store_true",
                    help="torch.compile the model. May fuse the scan's elementwise "
                         "ops (we are bandwidth-bound), but validate with the tests.")
parser.add_argument("--scan", choices=SCANS, default="fused",
                    help="ssm only: how each layer runs the recurrence; see SelectiveSSM.scan.")
parser.add_argument("--seq_warmup_steps", type=int, default=0,
                    help="Context-length warmup: train on shorter rows for this many steps, "
                         "doubling from --seq_warmup_start to --seq_len in equal stages. "
                         "Each batch is the same tokens reshaped, so tokens per step are unchanged.")
parser.add_argument("--seq_warmup_start", type=int, default=1024)

parser.add_argument("--max_steps", type=int, default=200_000)
parser.add_argument("--warmup_steps", type=int, default=500)
parser.add_argument("--eval_every", type=int, default=1000)
parser.add_argument("--save_every", type=int, default=250)
parser.add_argument("--eval_batches", type=int, default=50)
parser.add_argument("--log_every", type=int, default=100)
parser.add_argument("--time_budget", type=float, default=39600,
                    help="Seconds before stopping cleanly. Default 11h; keep it under the "
                         "machine's wall-clock limit so the final save completes.")

parser.add_argument("--checkpoint", default="best_enwik8_model.pth",
                    help="Best-val weights only; what generate.py loads.")
parser.add_argument("--state", default="train_state.pth",
                    help="Full resumable state (model+optimizer+step).")
parser.add_argument("--resume", default=None)
args = parser.parse_args()
if args.seq_warmup_steps:
    ratio = args.seq_len // args.seq_warmup_start
    if args.seq_len % args.seq_warmup_start or ratio & (ratio - 1):
        parser.error("--seq_len must be --seq_warmup_start times a power of two")


# --- DISTRIBUTED SETUP -------------------------------------------------------
# torchrun sets RANK/WORLD_SIZE/LOCAL_RANK; without them this is a normal run.
IS_DDP = "RANK" in os.environ and "WORLD_SIZE" in os.environ
if IS_DDP:
    dist.init_process_group(backend="nccl" if torch.cuda.is_available() else "gloo")
    RANK = dist.get_rank()
    WORLD = dist.get_world_size()
    LOCAL_RANK = int(os.environ.get("LOCAL_RANK", RANK))
    torch.cuda.set_device(LOCAL_RANK)
    device = torch.device(f"cuda:{LOCAL_RANK}")
else:
    RANK, WORLD, LOCAL_RANK = 0, 1, 0
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

MAIN = RANK == 0          # only rank 0 logs, evaluates and writes files


def log(*a, **k):
    if MAIN:
        print(*a, **k)


d_inner = args.expand * args.d_model
chan = d_inner * args.d_state
per_tensor_gb = args.batch_size * args.seq_len * chan * 4 / 1024 ** 3
lr = args.lr * (WORLD if args.scale_lr else 1)

log(f"{'DDP on ' + str(WORLD) + ' GPUs' if IS_DDP else 'Single device'}: {device}")
if IS_DDP and MAIN:
    for i in range(torch.cuda.device_count()):
        print(f"   cuda:{i} = {torch.cuda.get_device_name(i)}")
log(f"   context {args.seq_len} | batch {args.batch_size}/GPU "
    f"= {args.batch_size * WORLD} effective | lr {lr:.2e}")
log(f"   {args.arch}: d_model={args.d_model} n_layers={args.n_layers} "
    + (f"n_head={args.n_head}" if args.arch == "transformer" else f"d_state={args.d_state} scan={args.scan}"))
if args.seq_warmup_steps:
    log(f"   context-length warmup: {args.seq_warmup_start} -> {args.seq_len} over "
        f"{args.seq_warmup_steps} steps")
if args.arch == "ssm" and args.scan != "triton":  # the Triton kernels never build one
    log(f"   scan channels = {chan:,} -> one intermediate is {per_tensor_gb*1024:.0f} MB")
log(f"   grad_checkpoint={args.grad_checkpoint} | budget {args.time_budget/3600:.1f}h")

# --- DATA --------------------------------------------------------------------
# Rank 0 downloads and extracts first; the other ranks block until it is done and
# then hit a warm cache. Without this every rank races to write the same
# enwik8.zip concurrently, which can leave a corrupt archive behind.
if IS_DDP and not MAIN:
    dist.barrier()

train_dataset = Enwik8Dataset(split='train', seq_len=args.seq_len, verbose=MAIN)
val_dataset = Enwik8Dataset(split='val', seq_len=args.seq_len, verbose=MAIN)

if IS_DDP and MAIN:
    dist.barrier()      # releases the waiting ranks now that the data exists

NUM_WORKERS = 0 if os.name == 'nt' else 2
train_sampler = (DistributedSampler(train_dataset, shuffle=True, drop_last=True)
                 if IS_DDP else None)
train_loader = DataLoader(train_dataset, batch_size=args.batch_size,
                          shuffle=(train_sampler is None), sampler=train_sampler,
                          num_workers=NUM_WORKERS, drop_last=True, pin_memory=True)
# Validation runs on rank 0 only, so it is never distributed.
val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False,
                        num_workers=NUM_WORKERS, pin_memory=True)

# --- MODEL -------------------------------------------------------------------
if args.arch == "transformer":
    model = TransformerBaseline(args.vocab_size, args.d_model, args.n_layers, n_head=args.n_head,
                                dropout=0.0, norm_first=True).to(device)
else:
    model = SSMNet(
        vocab_size=args.vocab_size, d_model=args.d_model, n_layers=args.n_layers,
        d_state=args.d_state, d_conv=4, expand=args.expand,
        grad_checkpoint=args.grad_checkpoint,
    ).to(device)
    for _, layer in model.layers:
        layer.scan = args.scan
log(f"Model Parameters: {sum(p.numel() for p in model.parameters()):,}")

if args.compile:
    model = torch.compile(model)
    log("   torch.compile enabled (first steps will be slow while it traces)")

raw_model = model            # unwrapped handle for eval and saving
if IS_DDP:
    # static_graph=True: without it, gradient checkpointing makes DDP see some
    # parameters become ready twice per iteration and it errors out.
    model = DDP(model, device_ids=[LOCAL_RANK], static_graph=True)
    raw_model = model.module

decay, no_decay = [], []
for p in raw_model.parameters():
    (no_decay if getattr(p, "_no_weight_decay", False) else decay).append(p)
log(f"Weight decay on {len(decay)} tensors, excluded from {len(no_decay)}")

optimizer = optim.AdamW(
    [{"params": decay, "weight_decay": args.weight_decay},
     {"params": no_decay, "weight_decay": 0.0}],
    lr=lr,
)
criterion = nn.CrossEntropyLoss()


def lr_at(step):
    """Linear warmup then cosine decay."""
    if step < args.warmup_steps:
        return lr * step / max(1, args.warmup_steps)
    progress = (step - args.warmup_steps) / max(1, args.max_steps - args.warmup_steps)
    return lr * 0.5 * (1 + math.cos(math.pi * min(progress, 1.0)))


def train_len(step):
    """Row length at this step: --seq_len, or a power-of-two fraction of it during warmup."""
    if step >= args.seq_warmup_steps:
        return args.seq_len
    stages = (args.seq_len // args.seq_warmup_start).bit_length() - 1
    return args.seq_warmup_start << (step * stages // args.seq_warmup_steps)


# --- RESUME ------------------------------------------------------------------
start_step = 0
best_val_loss = float('inf')
if args.resume:
    ckpt = torch.load(args.resume, map_location=device)
    raw_model.load_state_dict(ckpt["model"])
    optimizer.load_state_dict(ckpt["optimizer"])
    start_step = ckpt["step"]
    best_val_loss = ckpt.get("best_val_loss", float('inf'))
    log(f"Resumed from {args.resume} at step {start_step} "
        f"(best val loss {best_val_loss:.4f})")


@torch.no_grad()
def evaluate():
    """Rank 0 only, on the unwrapped model - no collectives, so no desync risk."""
    raw_model.eval()
    total, n = 0.0, 0
    for i, (x, y) in enumerate(val_loader):
        if i >= args.eval_batches:
            break
        x, y = x.to(device), y.to(device)
        total += criterion(raw_model(x).view(-1, args.vocab_size), y.view(-1)).item()
        n += 1
    raw_model.train()
    return total / max(n, 1)


def save_state(step, tag=""):
    if not MAIN:
        return
    torch.save({"model": raw_model.state_dict(), "optimizer": optimizer.state_dict(),
                "step": step, "best_val_loss": best_val_loss,
                "world_size": WORLD, "args": vars(args)}, args.state)
    if tag:
        print(tag)


def should_stop(elapsed):
    """Every rank must agree, or one exits and the rest hang on the next
    all-reduce. Decide on rank 0 and broadcast."""
    flag = torch.tensor([1 if elapsed > args.time_budget else 0], device=device)
    if IS_DDP:
        dist.broadcast(flag, src=0)
    return bool(flag.item())


log("\nTraining...\n")
model.train()
t_start = time.time()
step = start_step
epoch = 0
window, tokens = [], 0
row_len = args.seq_len if not args.seq_warmup_steps else None  # logs the first warmup stage
stop_reason = "reached --max_steps"

while step < args.max_steps:
    if train_sampler is not None:
        train_sampler.set_epoch(epoch)      # reshuffle differently each pass

    for x, y in train_loader:
        if step >= args.max_steps:
            break
        if should_stop(time.time() - t_start):
            stop_reason = f"time budget ({args.time_budget/3600:.1f}h) reached"
            break

        for g in optimizer.param_groups:
            g["lr"] = lr_at(step)

        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        rows = train_len(step)
        if rows != row_len:
            row_len = rows
            log(f"   step {step}: training on {rows}-token rows")
        if rows < args.seq_len:
            # Splitting a row keeps every target the true next byte of its input.
            x, y = x.reshape(-1, rows), y.reshape(-1, rows)
        optimizer.zero_grad(set_to_none=True)
        try:
            loss = criterion(model(x).view(-1, args.vocab_size), y.view(-1))
            loss.backward()
        except torch.cuda.OutOfMemoryError:
            raise SystemExit(
                f"\nCUDA OOM at step {step} (rank {RANK}). One scan intermediate "
                f"is {per_tensor_gb*1024:.0f} MB ({chan:,} channels).\n"
                f"   Try: --batch_size {max(1, args.batch_size//2)} | "
                f"--d_state {max(8, args.d_state//2)} | --seq_len {args.seq_len//2}"
                + ("" if args.grad_checkpoint else " | --grad_checkpoint")
            )

        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        step += 1
        window.append(loss.item())
        tokens += x.numel() * WORLD          # count all ranks' tokens

        if step % args.log_every == 0:
            avg = sum(window) / len(window)
            window = []
            mem = torch.cuda.max_memory_allocated() / 1024**3 if torch.cuda.is_available() else 0
            el = time.time() - t_start
            eta = (args.max_steps - step) * el / max(step - start_step, 1)
            log(f"   step {step:<7} loss {avg:.4f} | BPC {avg/math.log(2):.4f} "
                f"| lr {lr_at(step):.2e} | {tokens/el/1000:.1f}k tok/s"
                + (f" | peak {mem:.1f} GB" if mem else "")
                + f" | eta {eta/3600:.1f}h")

        if step % args.save_every == 0:
            save_state(step)

        if step % args.eval_every == 0:
            if MAIN:
                val = evaluate()
                print(f"step {step} | val loss {val:.4f} | "
                      f"val BPC {val/math.log(2):.4f}"
                      + ("  (best)" if val < best_val_loss else ""))
                if val < best_val_loss:
                    best_val_loss = val
                    torch.save(raw_model.state_dict(), args.checkpoint)
                    print(f"Saved {args.checkpoint} (val BPC {val/math.log(2):.4f})")
                save_state(step)
            # Other ranks idle here; regroup before resuming.
            if IS_DDP:
                dist.barrier()
    else:
        epoch += 1
        continue
    break

save_state(step, tag=f"final state at step {step} -> {args.state}")
elapsed = time.time() - t_start
log(f"\nStopped: {stop_reason}")
log(f"   {step - start_step} steps in {elapsed/3600:.2f}h "
    f"({tokens/1e6:.1f}M tokens, {tokens/elapsed/1000:.1f}k tok/s"
    + (f", {WORLD} GPUs)" if IS_DDP else ")"))
if best_val_loss < float('inf'):
    log(f"   best val BPC {best_val_loss/math.log(2):.4f} -> {args.checkpoint}")
log(f"   resume with:  {f'torchrun --nproc_per_node={WORLD} ' if IS_DDP else 'python '}"
    f"train_enwiki.py --resume {args.state}")

if IS_DDP:
    dist.barrier()
    dist.destroy_process_group()
