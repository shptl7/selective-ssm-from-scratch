# Runbook: multi-GPU runs

How the runs behind the README numbers were launched, and what to check before
spending GPU hours on one. They ran on 4× L4 (24 GB each) with no internet access.
An earlier run used 2× T4. The outputs are in [`results/`](results/).

## Setup

```bash
uv sync                        # the locked environment
uv run pytest -m "not slow"    # the suite never touches CUDA, so this is CPU work
```

Put `enwik8.zip` in `data/`, or point `MAMBA_DATA_DIR` at a directory that has it.
`tasks/enwik8.py` uses an extracted `enwik8` first, then the zip, and downloads only as
a last resort, so an offline machine works as long as the zip is there. Extraction
writes the 100 MB file next to the zip, so the directory must be writable.

## 1. Smoke-test DDP first

```bash
uv run torchrun --nproc_per_node=4 train_enwiki.py \
    --max_steps 200 --eval_every 100 --save_every 100 --log_every 20
```

Check the output for:

- `DDP on 4 GPUs`, with every `cuda:N` named
- `batch 8/GPU = 32 effective`
- `Saved best_enwik8_model.pth` after step 100, so checkpointing works
- `tok/s` close to four times the single-GPU figure

A DDP misconfiguration that hangs otherwise costs the whole session.

## 2. The SSM run

```bash
uv run torchrun --nproc_per_node=4 train_enwiki.py \
    --max_steps 25000 --no_grad_checkpoint --log_every 50 --time_budget <seconds>
```

The defaults supply the rest, and match the arguments saved in the run's
`train_state.pth`: `d_model=256`, 4 layers, `d_state=16`, context 1,024, batch 8 per
GPU (32 effective), lr 4e-4 with 500 warmup steps and cosine decay to zero at
`--max_steps`, and weight decay 0.01 on everything except `A_log` and `D`.

`--scan` (default `fused`) changes how each layer computes the recurrence, not what it
computes. The reported run predates it and materialized `bar_A` and `h`, which
`--scan chunked` still does. `--scan triton` runs the Triton kernels, which are the one to
use on a GPU: 744k tok/s on 4× L4 against 107k for `fused`
([`results/throughput.json`](results/throughput.json)).

`--no_grad_checkpoint` because a 24 GB card holds the activations (peak 6.3 GB per GPU)
and checkpointing recomputes every block in backward. Checkpointing is on by default,
and the 2× T4 run kept it on.

`--time_budget` stops the run cleanly, saving first. Keep it under the machine's
wall-clock limit. A state file is also written every 250 steps, so a killed run loses
at most that much.

## 3. Resuming

```bash
uv run torchrun --nproc_per_node=4 train_enwiki.py --resume train_state.pth \
    --max_steps 25000 --no_grad_checkpoint --log_every 50 --time_budget <seconds>
```

The step count, optimizer state and best validation loss carry over, so the cosine
schedule continues instead of restarting. The flags do not: pass the same ones again,
since the schedule is computed from `--max_steps`. The reported model took three
sessions; [`results/logs/`](results/logs/) has the last two.

## 4. The matched Transformer

```bash
uv run torchrun --nproc_per_node=4 train_enwiki.py --arch transformer --d_model 192 \
    --max_steps 25000 --no_grad_checkpoint --log_every 50 \
    --checkpoint best_tf_model.pth --state tf_train_state.pth
```

1,878,400 parameters: 4 layers, 4 heads, pre-norm, no dropout. For the 8,192-context
runs, keep the tokens per step the same with `--seq_len 8192 --batch_size 1`. Without a
warmup the Transformer stalled (see the README). `--seq_warmup_steps 5000` trains on 1k,
then 2k, then 4k rows for the first 5,000 steps, splitting each batch so tokens per step
stay the same. The README's 8k rows, 0.70 h and 0.59 h on 4× L4:

```bash
uv run torchrun --nproc_per_node=4 train_enwiki.py --arch transformer --d_model 192 \
    --seq_len 8192 --batch_size 1 --lr 0.0032 --seq_warmup_steps 5000 \
    --max_steps 25000 --no_grad_checkpoint --log_every 50 \
    --checkpoint best_tf8k_warmup_model.pth --state tf8k_warmup_train_state.pth
uv run torchrun --nproc_per_node=4 train_enwiki.py --scan triton \
    --seq_len 8192 --batch_size 1 --lr 0.0064 --seq_warmup_steps 5000 \
    --max_steps 25000 --no_grad_checkpoint --log_every 50 \
    --checkpoint best_ssm8k_warmup_model.pth --state ssm8k_warmup_train_state.pth
```

## 5. Haystack runs

One GPU each, about 2.5 to 3 minutes on an L4:

```bash
uv run python train.py --seq_len 1024 --max_steps_per_stage 1500 --seed 0
uv run python train.py --seq_len 1024 --max_steps_per_stage 1500 --seed 0 --fixed_dt
```

The ablation used seeds 0 to 7 of each. Then measure recall at 1k, 4k and 16k, with every
model on the same needles (CPU is fine: about 2 minutes per model on a laptop):

```bash
uv run python -m experiments.haystack_probe haystack_*_seed*.pth --out haystack_probe
uv run python -m experiments.channel_probe haystack_*_seed*.pth --out channel_probe.json
```

## 6. Evaluation

```bash
uv run python -m experiments.eval_enwik8 --checkpoint train_state.pth --out enwik8_eval_ssm.json
uv run python -m experiments.eval_enwik8 --checkpoint tf_train_state.pth \
    --contexts 1024 --sliding 1024 --out enwik8_eval_transformer_sliding.json
```

Add `--split val` for the validation split. A Transformer must be evaluated from its
`train_state.pth`, since only that file records the architecture.

[`notebooks/l4x4_runs.ipynb`](notebooks/l4x4_runs.ipynb) drove the last three sessions: the
throughput and step benchmarks, both learning-rate sweeps with one run per GPU and their
evaluations, and the 8k warmup runs on all four, under a wall-clock budget, skipping finished
work and resuming interrupted runs in the next session. The session-5 version, which ran the
validation and sliding-window evaluations, the chunked-scan re-score and the first 8k
Transformer, is in the git history.

## 7. Learning-rate sweeps

Each rate is one full run on one L4. Batch 32 on one GPU keeps the 4-GPU runs' effective
batch and tokens per step, so only `--lr` changes:

```bash
uv run python train_enwiki.py --scan triton --no_grad_checkpoint --batch_size 32 --lr 0.0128 \
    --max_steps 25000 --eval_every 1000000000 --log_every 500 --state ssm_lr0.0128_25000_state.pth
uv run python train_enwiki.py --arch transformer --d_model 192 --batch_size 32 --lr 0.0032 \
    --max_steps 25000 --eval_every 1000000000 --log_every 500 --state tf_lr0.0032_25000_state.pth
uv run python -m experiments.eval_enwik8 --checkpoint ssm_lr0.0128_25000_state.pth \
    --split val --contexts 1024 --positions 1024 --out ssm_lr0.0128_25000_val.json
```

`--eval_every 1000000000` skips the evaluation during training, which scores only the first
400 validation chunks; each run is scored on the whole split afterwards. `--positions 1024`
times decoding at one position only. An SSM run takes 1.3 h with `--scan triton`, a
Transformer run 0.95 h. `train_enwiki.py` sets no seed, so a second run at the same rate is a
new initialization and data order, which is how the README's rerun gaps were measured. The
Transformer's rates were first tried for 5,000 steps each (`--max_steps 5000`), and that
short sweep picked the same rate as the full one.

## Troubleshooting

| Symptom | Fix |
| :--- | :--- |
| `torchrun: command not found` | `uv run python -m torch.distributed.run --nproc_per_node=4 ...` |
| Hangs at startup with no output | `export NCCL_P2P_DISABLE=1`. P2P over PCIe occasionally stalls, and the gradients are only ~8 MB, so it buys nothing here |
| No output until the process exits | `export PYTHONUNBUFFERED=1` |
| `CUDA OOM` | `--batch_size 4`, then drop `--no_grad_checkpoint`, then `--seq_len 512`. The error message prints the size of one scan intermediate |
| `enwik8 not found ... download failed` | The zip is not where `MAMBA_DATA_DIR` points |
| One rank errors and the job hangs | Kill it. DDP cannot recover from a dead rank. Resume from the last `train_state.pth` |
| `parameter marked ready twice` | Only if `static_graph=True` was removed. Gradient checkpointing requires it |

## Throughput

| Config | tokens/step | s/step | tok/s |
| :--- | ---: | ---: | ---: |
| 1× T4, `d_state=32`, batch 8 | 8,192 | 4.5 | 1.8k |
| 2× T4, `d_state=16`, batch 16/GPU | 32,768 | 4.7 | 7.0k |
| 4× L4, `d_state=16`, batch 8/GPU, no checkpointing | 32,768 | 1.5 | 21.5k |

The L4 row predates the chunked scan. On one L4 a training step at that config dropped
from 1,482 ms to 344 ms ([`results/scan_speed.json`](results/scan_speed.json)). Training at
that config now runs at 93.9k tok/s with `--scan chunked`, 107k with `fused` and 744k with
`triton` ([`results/throughput.json`](results/throughput.json)).
