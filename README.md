# Interpretable State Space Models for Long-Horizon Sequence Modeling

**Status:** Core implementation verified by tests; enwik8 training in progress.
**Tech Stack:** PyTorch

## 🚀 Project Overview
A **Selective State Space Model (Mamba / S6-style)** written from scratch: input-dependent
`Δ`, `B`, `C`; S4D-real initialization of `A`; a causal depthwise convolution for local
context; and a **parallel associative scan** so the linear recurrence
`h_t = Ā h_{t-1} + B̄ x_t` trains without a Python loop over the sequence.

## 🛠️ Technical Implementation
1. **Parallel Scan Engine** ([`models/ssm_scan.py`](models/ssm_scan.py)): a Hillis-Steele
   doubling scan, `O(log L)` sequential depth and `O(L log L)` total work, with a custom
   backward that keeps training memory `O(L)`. Verified against a sequential reference in
   [`test_engine.py`](test_engine.py) (forward and backward, ragged lengths included).
2. **Selective Mechanism** ([`models/selective_ssm.py`](models/selective_ssm.py)):
   `Δ_t` is projected from the input and acts as an input-dependent forget gate.
3. **Mechanistic Interpretability** ([`interpretability/visualize.py`](interpretability/visualize.py)):
   plots per-token and per-channel `Δ` against the needle position, and reports a
   selectivity ratio. See [What the gate learned](#what-the-gate-learned).

## 📊 Results

> **⚠️ Early results here were invalid.**
> The first README said the Transformer baseline runs out of memory at 16k tokens. That
> claim, and the early needle-recall and inference-speed numbers, came from code with
> three bugs that invalidated them, all now fixed:
>
> - The Transformer baseline's positional encoding broadcast `(L, D)` against
>   `(L, B, D)`, allocating an **`L×L×D`** tensor. Its "OOM at 16k" was that bug, not
>   quadratic attention. (It only broadcast silently because `batch_size=1`.)
> - The baseline had no causal mask, so it could read a needle positioned *after* the
>   query. The accuracy comparison was not like-for-like.
> - The interpretability figure was generated from **randomly initialized weights**
>   (`load_state_dict` was commented out), so it showed nothing learned.
>
> The table below is from the fixed [`experiments/benchmark.py`](experiments/benchmark.py).
> It now warms up before timing, synchronizes on both sides of the measurement, and
> writes raw numbers to CSV alongside the plot.

Measured on a Tesla T4, `d_model=128`, 2 layers, batch 1, forward+backward
(`experiments/benchmark.py`, raw numbers in `benchmark_results.csv`):

| Seq len | SSM mem | Transformer mem | SSM time | Transformer time |
| ---: | ---: | ---: | ---: | ---: |
| 1,024 | 295.6 MB | **66.4 MB** | 0.050 s | **0.006 s** |
| 4,096 | 1,127 MB | **180.5 MB** | 0.215 s | **0.026 s** |
| 16,384 | 4,453 MB | **2,099 MB** | 0.971 s | **0.366 s** |
| 32,768 | 8,887 MB | **8,252 MB** | 2.067 s | **1.453 s** |

**The Transformer wins at every length tested.** Reporting this rather than burying it,
because it is the honest result and it has a clear explanation:

- SSM memory is **linear** and confirmed so: 0.271 MB/token, flat across a 32× range.
- Transformer memory is **quadratic**: 3.93× growth per 2× length.
- They cross at **L ≈ 35,000**. At 128k the projection is ~35 GB (SSM) vs ~132 GB
  (Transformer).

Linearity is not the same as being cheaper. The SSM's constant factor is large because it
materializes `bar_A`, `scan_x` and `h`, each `d_inner × d_state` = **4,096 floats per token
per layer**, against roughly 1,280 for the Transformer. It pays ~13× per token to buy
linear scaling, and that only pays off past ~35k tokens.

The fused Mamba kernel avoids exactly this: it keeps the `(L, d_inner, d_state)` state in
SRAM and writes only `(L, d_inner)`. Folding the discretization into `_SelectiveScan` and
recomputing `bar_A`/`h` in backward would recover most of that `d_state` = **16× factor**
and move the crossover down to a few thousand tokens. That is the highest-value remaining
optimization.

### enwik8 (byte-level LM)

A first run on 2× T4 reached 1.7096 validation BPC (800 sequences) in 8,445 steps
before its time budget ran out.

#### Throughput: 3.85× from two changes

| Config | tokens/step | s/step | tok/s |
| :--- | ---: | ---: | ---: |
| 1× T4, `d_state=32`, batch 8 | 8,192 | 4.5 | 1.8k |
| 2× T4, `d_state=16`, batch 16/GPU | 32,768 | 4.7 | **7.0k** |

Two independent ~2× wins. DDP scales near-linearly here because the model is tiny (~8 MB
of gradients) while activations are huge, so the all-reduce is negligible against 4.7 s of
compute. And the scan is bandwidth-bound on `(B, L, d_inner·d_state)` tensors, so halving
`d_state` to the reference Mamba value of 16 halves the traffic.

| Metric | Status |
| :--- | :--- |
| Inference speed / token | `generate.py` reports ms/token for both modes |

**Verified so far** (`test_e2e.py`, Tesla T4, full log reproducible via `run_all_tests.py`):

| Check | Result |
| :--- | :--- |
| Held-out needle recall, `seq_len=32`, 500 steps, seeds 0/1/2 | **100% / 100% / 100%** (chance 3.7%) |
| Held-out needle recall, `seq_len=64`, 500 steps | **100%** (loss 0.064, still converging) |
| Held-out needle recall, `seq_len=128`, 500 steps | **3.1%**, loss 3.290 = `ln(27)`, exactly uniform |
| Held-out needle recall, `seq_len=1024`, 630 steps | **at chance** |
| Overfit 4 haystack sequences, 400 steps | loss 3.806 → **0.0003**, 4/4 needles |
| Byte-LM on a deterministic successor map | loss **0.0007** vs 3.466 uniform baseline |
| Saved tensors per training step, `L` = 64 / 256 / 1024 | **79 / 79 / 79** (flat in `L`) |
| `forward()` vs `step()` logits, float64 | agree to **8e-17** |

These establish that the pipeline learns and that the memory and inference claims hold.
They do **not** establish the long-context claims the first README made.

### The retrieval cliff: diagnosed and fixed

Retrieval appeared to collapse at `seq_len=128`. It was a **grokking-style phase
transition**, not a capability limit. The loss sits at `ln(vocab-5)` for over a thousand
steps and then falls to ~0 within a few hundred:

```
L=128, 2000 steps:  100:3.352   500:3.323   1000:3.313   1500:0.002   2000:0.001
                    |------------ plateau -----------|  |-- transition --|
```

Every earlier run sampled inside the plateau and read it as failure. The plateau lengthens
with sequence length, so a budget tuned at `L=32` looks like total failure at 128 or 1024.

Ruled out by bisection first (`diagnose_control.py`, one variable at a time from a
known-good config): **not** seed luck (100% at seeds 0/1/2), **not** `vocab_size` (32→64
still 100%), **not** `batch_size` (32→16 still 100%), and **not** the `Δ` init horizon:
raising `dt_min` coverage from 0%→27% of channels at `L=1024` changed accuracy by exactly
nothing.

**A length curriculum removes the plateau entirely.** Warm-starting each length from the
previous one, loss is already 0.000 by *step 50* of every stage after the first:

| Approach | Steps to solve `L=128` |
| :--- | ---: |
| Direct | ~1500 (plateau, then transition) |
| Curriculum 32 → 64 → 128 | ~600 (≈500 + 50 + 50) |

The solution transfers across lengths, so each doubling costs ~50 steps once the first
stage is solved. `train.py` now runs this curriculum by default (`--no_curriculum` to
compare), advancing a stage as soon as its loss drops below a threshold.

### What the gate learned

![Interpretability Heatmap](interpretability_plot.png)

A large `Δ` shrinks `bar_A = exp(Δ·A)` (flushing the state) and grows `bar_B = Δ·B`
(writing this input). A near-zero `Δ` makes `bar_A ≈ 1` and `bar_B ≈ 0`, which carries the
state through untouched. That is the selective-copy mechanism the layer is built for, and
the plot shows `Δ` per token and per channel over a haystack sequence to look for it.

It needs a trained checkpoint. The same plot from an untrained model is flat at
`Δ = 0.0202 ± 0.0002` with no structure, which is exactly what the first version of this
figure showed, since `load_state_dict` was commented out.

### Honest complexity accounting

| | This repo | Reference Mamba |
| :--- | :--- | :--- |
| Scan sequential depth | `O(log L)` | `O(L)`, but fused |
| Scan total work | `O(L log L)` | `O(L)` |
| Training activation memory | `O(L)` ✅ | `O(L)` |
| Autoregressive inference | `O(1)` per token ✅ | `O(1)` per token |

**Recurrent inference is implemented.** `SelectiveSSM.step(u_t, h, conv_state)` and
`SSMNet.step(token, caches)` advance one timestep at constant cost, carrying the SSM state
`h` and a `d_conv-1` convolution buffer instead of recomputing from the prefix. The cache
is ~19 KB/layer at `d_inner=256, d_state=16` regardless of position.

This also serves as an **independent correctness oracle**: `forward()` and `step()` share
the projections but not the temporal machinery, so their agreement checks the
discretization, the causal conv indexing, and the scan against each other.
[`test_step.py`](test_step.py) asserts equivalence to `<1e-9` in float64.

**Training memory is now `O(L)`.** Differentiating through the doubling loop kept
`4·log₂L` intermediate tensors of shape `(B, L, d_inner·d_state)` alive, measured at 24 /
36 / 48 for `L` = 64 / 512 / 4096, extrapolating to **56** at `L=16384`.
`_SelectiveScan` ([`models/ssm_scan.py`](models/ssm_scan.py)) instead runs the scan under
`no_grad`, saves only `a` and the output `h`, and reconstructs gradients from the reverse
recurrence:

```
g_t = grad_h_t + a_{t+1} · g_{t+1}        (the same recurrence, run backwards)
dL/dx_t = g_t
dL/da_t = g_t · h_{t-1}
```

Saved tensors drop from `4·log₂L` to exactly **2**, independent of `L`: a **28× reduction**
at `L=16384`, for the cost of one extra scan in backward. Same recompute-instead-of-store
trade the reference Mamba CUDA kernel makes.

`parallel_scan(..., recompute=False)` keeps the naive path available as a reference.
[`test_engine.py`](test_engine.py) runs `torch.autograd.gradcheck` against a numerical
Jacobian in float64, asserts the recompute and naive paths give identical gradients
(agreement to 4e-15), and measures the saved-tensor counts above directly.

What's left against reference Mamba is the doubling scan's `O(L log L)` total work and the
constant factor: this still materializes `bar_A`, `scan_x` and `h` at
`(B, L, d_inner·d_state)`, which a fused kernel never writes out.

## 💻 Usage

```bash
# Tests (no GPU needed) - run everything with one command:
python run_all_tests.py
QUICK=1 python run_all_tests.py   # skip the slow convergence tests

# ...or individually:
python test_engine.py        # scan correctness, gradcheck, O(L) memory
python test_layer.py         # layer shapes / gradients
python test_step.py          # forward() vs step() equivalence (correctness oracle)
python test_regressions.py   # regression tests for the bugs listed above
python test_e2e.py           # does the assembled system actually learn

# 1. Train on Needle in a Haystack (saves best_haystack_model.pth)
python train.py

# 2. Train a byte-level LM on enwik8 (saves best_enwik8_model.pth)
python train_enwiki.py                                  # 1 GPU
torchrun --nproc_per_node=2 train_enwiki.py             # 2 GPUs (DDP)
torchrun --nproc_per_node=2 train_enwiki.py --resume train_state.pth

# 3. Benchmarks -> benchmark_results.png + benchmark_results.csv
python -m experiments.benchmark

# 4. Interpretability plot (requires a trained checkpoint)
python -m interpretability.visualize --checkpoint best_haystack_model.pth

# 5. Sample from the enwik8 model (recurrent O(1) decoding by default)
python generate.py --checkpoint best_enwik8_model.pth

# Compare per-token cost against re-feeding the whole prefix
python generate.py --mode refeed --tokens 500
python generate.py --mode recurrent --tokens 500
```

> **Note on checkpoints:** none are included. Scripts recover their config from the
> checkpoint's own tensor shapes ([`models/checkpoint.py`](models/checkpoint.py)) and fail
> loudly on a mismatch, rather than silently falling back to random weights.
