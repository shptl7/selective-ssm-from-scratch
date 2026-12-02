# Interpretable State Space Models for Long-Horizon Sequence Modeling

[![CI](https://github.com/shptl7/selective-ssm-from-scratch/actions/workflows/ci.yml/badge.svg)](https://github.com/shptl7/selective-ssm-from-scratch/actions/workflows/ci.yml)

**Status:** Implementation complete. enwik8 results against a matched Transformer and a haystack ablation of `Δ` are below.
**Tech Stack:** PyTorch, uv

## Overview
A **Selective State Space Model (Mamba / S6-style)** written from scratch: input-dependent
`Δ`, `B`, `C`; S4D-real initialization of `A`; a causal depthwise convolution for local
context; and a **parallel associative scan** so the linear recurrence
`h_t = Ā h_{t-1} + B̄ x_t` trains without a Python loop over the sequence.

## Implementation
1. **Parallel Scan Engine** ([`models/ssm_scan.py`](models/ssm_scan.py)): a chunked scan.
   It runs the plain recurrence inside chunks of 32 steps, with every chunk advancing at once, and
   a Hillis-Steele doubling scan over the chunk boundaries. **`O(L)` total work** at a
   sequential depth of `32 + log₂(L/32)`. The pure doubling scan (`O(log L)` depth,
   `O(L log L)` work) stays as the differentiable reference. Both are verified against a
   sequential reference in [`tests/test_engine.py`](tests/test_engine.py) (forward and backward, ragged
   lengths included). The layer calls it through `selective_scan`, which folds the
   discretization into the scan's autograd Function, so no `(B, L, d_inner·d_state)` tensor is
   kept for backward. [`models/ssm_triton.py`](models/ssm_triton.py) is the same op as Triton kernels.
2. **Selective Mechanism** ([`models/selective_ssm.py`](models/selective_ssm.py)):
   `Δ_t` is projected from the input and acts as an input-dependent forget gate.
3. **Mechanistic Interpretability** ([`interpretability/visualize.py`](interpretability/visualize.py)):
   plots per-token and per-channel `Δ` against the needle position, and reports a
   selectivity ratio. See [What the gate learned](#what-the-gate-learned).

## Results

> **Early results here were invalid.**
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

Measured on a Tesla T4, `d_model=128`, 2 layers, batch 1, forward+backward. These SSM times
use the doubling scan with `bar_A`, `scan_x` and `h` materialized: the chunked and fused
scans below came later and have not been re-measured on a T4.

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

Linearity is not the same as being cheaper. The SSM's constant factor was large because it
materialized `bar_A`, `scan_x` and `h`, each `d_inner × d_state` = **4,096 floats per token
per layer**. Counting what a training step keeps for backward
([JSON](results/memory_per_token.json), from
[`experiments/memory_per_token.py`](experiments/memory_per_token.py)), that path holds 15,210
floats per token per layer against 3,141 for the Transformer outside its attention. It paid
~4.8× per token to buy linear scaling, and on the T4 that only paid off past ~35k tokens.
How far out depends on the attention kernel: on CPU, where attention keeps its `L × L`
weights for backward, the Transformer's saved memory passed the SSM's at about 1k tokens.

The fused Mamba kernel avoids exactly this: it keeps the `(L, d_inner, d_state)` state in
SRAM and writes only `(L, d_inner)`. The default path here, `selective_scan`, now folds the
discretization into the scan's autograd Function and rebuilds `bar_A` and `h` in backward
(details under [Honest complexity accounting](#honest-complexity-accounting)). The same count
gives it **2,922 floats per token per layer, 0.93× the Transformer's**, with no
scan-width tensor kept at all, so in what it keeps for backward the SSM is now cheaper at
every length. Peak GPU memory also counts what each pass builds while it runs, and the T4
table above has not been re-measured.

### enwik8 (byte-level LM)

The logs and JSON behind every number from here on are in [`results/`](results/), and
[RUNBOOK.md](RUNBOOK.md) has the commands that produced them.

| | |
| :--- | :--- |
| Model | 1,888,512 params: `d_model=256`, 4 layers, `d_state=16`, context 1024 |
| Hardware | 4× L4 via DDP, effective batch 32, no gradient checkpointing |
| Training | 25,000 steps = 819M tokens (~9 epochs), lr 4e-4 with the full cosine schedule, in ~10.6 h over three resumed sessions |
| **Test BPC** | **1.606** on the full 5 MB test split (1024-byte chunks, each from a zero state; [JSON](results/enwik8_eval_ssm.json)) |
| Validation BPC | 1.605 on the full 5 MB validation split ([JSON](results/enwik8_eval_ssm_val.json)); 1.5905 on the 400 sequences training scores |
| Peak memory | 6.3 GB/GPU |
| Throughput | 21.5k tok/s |
| **Tuned LR** | **1.436** test BPC: the same model and 819M tokens at lr 1.28e-2, trained on one L4 with the Triton scan in 1.3 h ([JSON](results/enwik8_eval_ssm_tuned.json); the sweep is [below](#against-a-parameter-matched-transformer)) |

Val BPC every 1k steps over the last 10k: 1.6175 → 1.6097 → 1.6048 → 1.6005 → 1.5975 →
1.5938 → 1.5924 → 1.5913 → 1.5907 → **1.5905**. It has converged at this learning rate: the last
3k steps gained 2 mBPC as the learning rate reached zero, and the train-val gap held at ~0.06,
so it isn't overfitting. What held it back was the learning rate, not the model's size: at
1.28e-2 the same model and token budget reach 1.436 test BPC.

An earlier run on 2× T4 reached 1.7096 validation BPC (800 sequences) in 8,445 steps
before its time budget ran out. The first L4 session's log (steps 0 to 7,000) was not
kept; the other two are in `results/logs/`.

#### Against a parameter-matched Transformer

`train_enwiki.py --arch transformer`: `d_model=192`, 4 layers, 4 heads, pre-norm, no dropout,
sinusoidal positions, 1,878,400 parameters. Same data, 819M tokens, effective batch, warmup
and cosine schedule, and weight decay as the SSM. Both first trained at the default lr 4e-4,
and each model's peak rate was then swept, one 25,000-step run per L4 at batch 32 (below).
Test BPC from [`experiments/eval_enwik8.py`](experiments/eval_enwik8.py), each chunk from a
zero state. A row scores the same bytes at every context length: the test split cut to a
whole number of its longest chunk, 4,997,120 bytes, or 4,999,168 for rows scored at 1k only.
The last column slides a window as long as the training context, with stride half of it, and
scores each window's second half, so at 1k every byte past the first window sees 512 to 1,023
bytes of context:

| Model | Peak LR | 1k | 2k | 4k | 8k | Sliding |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| SSM, trained at 1k | 4e-4 | 1.606 | 1.595 | 1.590 | 1.588 | |
| Transformer, trained at 1k | 4e-4 | 1.592 | 3.75 | 4.90 | 5.51 | 1.535 |
| SSM, trained at 1k | 1.28e-2 | 1.436 | 1.416 | 1.406 | 1.401 | |
| Transformer, trained at 1k | 3.2e-3 | **1.398** | | | | 1.339 |
| SSM, trained at 8k with warmup | 6.4e-3 | 1.472 | 1.447 | 1.434 | 1.427 | |
| Transformer, trained at 8k with warmup | 3.2e-3 | 1.457 | **1.408** | **1.375** | **1.354** | **1.332** |

Validation BPC over the full split at 1k context, for each peak rate. In parentheses, a
second run at the same rate. The SSM's 4e-4 is its original 4-GPU run, and every other entry
is one run on one L4 ([SSM](results/ssm_lr_sweep.json), [Transformer](results/tf_lr_sweep.json)):

| Peak LR | 4e-4 | 8e-4 | 1.6e-3 | 3.2e-3 | 6.4e-3 | 1.28e-2 | 2.56e-2 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| SSM | 1.605 | | 1.492 | 1.470 | 1.450 (1.456) | **1.442** | diverged |
| Transformer | 1.622 | 1.522 | 1.465 | **1.427** (1.429) | 1.430 | | |

- Tuning moved both models a long way: 0.170 test BPC at 1k for the SSM and 0.194 for the
  Transformer. The SSM's best rate is 32× the default and the Transformer's 8×. At 2.56e-2 the
  SSM diverged between steps 5,000 and 5,500 and never recovered, ending at 7.74 validation
  BPC, near the 8.0 of a uniform guess.
- `train_enwiki.py` sets no seed, so every run is a new initialization and data order. Run
  again at the same rate, the SSM moved 0.006 on validation and 0.012 on test (1.441 against
  1.453), the Transformer 0.003 and 0.0001. The Transformer's two 4e-4 runs, on four GPUs and
  on one, differ by 0.007 on validation. Each model's best rate beats its runner-up, 6.4e-3 for
  both, by about one rerun gap (0.007 and 0.003 on validation), so each pair is close to tied.
  The 0.038 between the models at 1k is three times the largest rerun gap.
- On isolated 1k chunks the Transformer is better by 0.038 BPC. That understates its lead,
  because each chunk starts cold and the Transformer is worse with little context: 1.80 BPC
  on a chunk's first 64 bytes against the SSM's 1.74, but 1.33 against 1.40 past byte 640.
- Sliding windows remove the cold start. At 1.339 the Transformer is 0.062 BPC ahead of the
  SSM's best at any context length.
- The SSM holds up past the length it was trained at but gets nothing measurable from the
  extra context. Bytes past position 1,024 score 1.3956 on test, against 1.3958 for bytes 640
  to 1,023 of a 1k chunk. At 4e-4 they scored 1.584 on test and 1.581 on validation, against
  1.581 and 1.583. Longer chunks score better only because they pay the cold start less
  often. Holding up past 1k and flat-cost decoding (below) are its advantages here, not BPC.
- The Transformer's collapse past 1k comes from positions its encoding never saw, not from
  attention.
- Trained from scratch at 8k with the same recipe, lr 4e-4 and the same tokens per step
  (4 × 8,192), the Transformer did worse everywhere: 2.07 test BPC at 8k, 2.09 at 1k
  ([JSON](results/enwik8_eval_transformer_8k.json)). By step 500 the 1k and 8k runs were at
  3.73 and 3.95 train BPC, and at step 2,900 at 2.11 and 3.36. The likely cause is attention
  dilution: attention starts near-uniform over 8× as many positions, so the signal to attend
  to recent bytes is weaker. The 8k rows add a context-length warmup
  (`--seq_warmup_steps 5000`: 1k, then 2k, then 4k rows for the first 5,000 steps) and use
  each model's best 1k rate at the time they ran. For the Transformer the two came together,
  so their shares of the fix aren't separated.
- The 8k Transformer is the best model here: 1.332 with 8k sliding windows, 0.007 ahead of
  the 1k Transformer's sliding score, against the 0.001 its rerun moved.
- The 8k SSM is worse than the 1k-trained SSM at every context length and in every span of
  positions: 1.427 at 8k, against 1.407 for the 1k-trained SSM at the same rate
  ([JSON](results/enwik8_eval_ssm_lr0.0064.json)) and 1.419 for its rerun. At 1.28e-2 it was
  worse still: 1.473 on test at 8k, and 1.475 on validation against 1.438 at 6.4e-3
  ([JSON](results/enwik8_eval_ssm_8k_warmup_lr0.0128.json)). Neither 8k model was tuned at
  8k, and the SSM did better at the lower of its two rates, so its best 8k rate may be lower.
- At 4e-4 the SSM took 10.6 h to train on 4× L4, at 21.5k tok/s, and the Transformer 0.28 h
  at 828k. That 38× gap was this repo's pure-PyTorch scan, not the architecture. With the
  Triton kernels the SSM trains at 0.86× the Transformer's speed; see
  [Honest complexity accounting](#honest-complexity-accounting).

At 4e-4 the validation split ranked the isolated-chunk scores the other way: SSM 1.605,
Transformer 1.629. With sliding windows the Transformer led the SSM's best there by only
0.009 ([SSM](results/enwik8_eval_ssm_val_contexts.json),
[Transformer](results/enwik8_eval_transformer_val_sliding.json), both measured on CPU).
Tuned, the Transformer leads on validation too, by 0.016 at 1k (1.427 against 1.442), against
0.038 on test. Both models score a chunk's first 64 bytes about the same on both splits, but
the test split rewards context more: past byte 640 the Transformer gets 1.371 on validation
and 1.332 on test, the SSM 1.408 and 1.396. `train_enwiki.py`'s "best val" exaggerated the
4e-4 ranking further. It scores only the first 400 validation chunks (410 KB), where the SSM
gets 1.5905 and the Transformer 1.668, so the sweep scored every run on the full split.

**Recurrent decoding is flat.** On one L4, `step()` costs 2.8 ms/token at every position from
1k to 64k, while one forward over the whole prefix costs 77 ms at 1k and 8.1 s at 64k with
the doubling scan, and 13 ms and 1.0 s with the chunked scan
([JSON](results/enwik8_eval_ssm_chunked.json)).

**Where Δ opens in real text.** Mean `Δ` by input byte, relative to each layer's mean: newline
1.07-1.43× in all four layers and `[` 1.06-1.17×, against 0.69-0.85× for `]` and `|`. A large `Δ`
overwrites the state, so this reads as resetting at line starts and link openings and holding
the state through link and table internals. That's an interpretation; it hasn't been tested.

#### Throughput: 3.85× from two changes

| Config | tokens/step | s/step | tok/s |
| :--- | ---: | ---: | ---: |
| 1× T4, `d_state=32`, batch 8 | 8,192 | 4.5 | 1.8k |
| 2× T4, `d_state=16`, batch 16/GPU | 32,768 | 4.7 | **7.0k** |
| 4× L4, `d_state=16`, batch 8/GPU, no checkpointing | 32,768 | 1.5 | **21.5k** |

Two independent ~2× wins. DDP scales near-linearly here because the model is tiny (~8 MB
of gradients) while activations are huge, so the all-reduce is negligible against 4.7 s of
compute. And the scan is bandwidth-bound on `(B, L, d_inner·d_state)` tensors, so halving
`d_state` to the reference Mamba value of 16 halves the traffic. The scan was the rest of
the cost: the same L4 config now trains at 744k tok/s with the Triton kernels (see
[Honest complexity accounting](#honest-complexity-accounting)).

| Metric | Status |
| :--- | :--- |
| Inference speed / token | `generate.py` reports ms/token for both modes |

**Verified so far** ([`tests/test_e2e.py`](tests/test_e2e.py) and [`diagnostics/`](diagnostics/),
on a Tesla T4):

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

Ruled out by bisection first
([`diagnostics/diagnose_control.py`](diagnostics/diagnose_control.py), one variable at a
time from a known-good config): **not** seed luck (100% at seeds 0/1/2), **not** `vocab_size` (32→64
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

![Δ per token (top) and per channel (bottom) over a haystack sequence, seed 0, layer 0](assets/interpretability_plot.png)

**An input-dependent `Δ` is what lets recall extrapolate.** Sixteen models were trained with
the length curriculum to 1,024 on 4× L4. Eight used `Δ` as usual and eight used
`train.py --fixed_dt`, which zeroes and freezes `dt_proj.weight`. That makes `Δ` a learned
per-channel constant, while `B` and `C` stay input-dependent. Held-out recall over 256
needles per length, from [`experiments/haystack_probe.py`](experiments/haystack_probe.py)
run on the saved checkpoints, with every model on the same needles
([summary](results/haystack_probe/summary.json); per-model JSON next to it, training logs in
[`results/logs/`](results/logs/)):

| | 1,024 (trained) | 4,096 | 16,384 |
| :--- | ---: | ---: | ---: |
| Input-dependent `Δ`, 8 seeds | 100% | 99.7% (98.8-100) | 85.9% (44.5-99.6) |
| Fixed `Δ`, 8 seeds | 100% | 48.9% (45.7-57.0) | 14.9% (13.7-17.6) |

The probe is a re-implementation: the original script was lost, but its outputs are in
`results/haystack_*.json`, and the two agree except for fixed `Δ` at 16k, where the original
measured 11.1%. That cell depends on the needle draw. Fixed `Δ` at 16k finds every needle
within 1k tokens of the query, 78% of those 1k to 2k away, and about 2% beyond that (chance
is 1.7%), so its recall is set by how many needles land near the query: 14.8% of this draw's
are within 2k, against 12.5% for uniform positions.

At the training length the gate is optional. Beyond it, fixed `Δ` has a hard memory horizon.
On seed 0 at `L=4,096` it finds 101 of 102 needles within 1.5k tokens of the query, 21 of 60
between 1.5k and 2.5k, and 3 of 94 beyond that. Its slowest channel forgets within 690 to
1,229 tokens in every seed and layer. At initialization the longest horizon is 854 to 999
tokens, capped by `1/dt_min` = 1,000, and training moves it by only -30% to +29%
([JSON](results/channel_probe.json)), since 1k already covered the task. The input-dependent
models miss 7 of 2,048 needles at 4k, all more than 2.7k tokens from the query. At 16k they find 99.7% or more of the needles
within 4k of it, 89% of those 4k to 8k away and 75% beyond.

**The gate lives in a handful of channels.** In every input-dependent model, the channels
whose filler memory outlasts a 16k sequence all sit in one layer: layer 0 for five seeds and
layer 1 for the other three ([JSON](results/channel_probe.json), from
[`experiments/channel_probe.py`](experiments/channel_probe.py) at the training length). There
are 1 to 25 of them out of 128. They hold `Δ` at 4.5e-9 to 1e-4 on filler tokens, far below
the 1e-3 to 1e-1 it starts in, which gives the longest of them horizons of 34k to 299M
tokens, so their state is effectively frozen. The same channels spike 2.5× to 2×10⁷× at the
key (median 128×). The other layer's slowest channel lasts 0.8k to 1.1k tokens, about where
it started, and no fixed-`Δ` channel lasts past 1,229.

This is the selective-copy mechanism as designed. A large `Δ` shrinks `bar_A = exp(Δ·A)`
(flushing the state) and grows `bar_B = Δ·B` (writing this input). A near-zero `Δ` makes
`bar_A ≈ 1` and `bar_B ≈ 0`, which carries the state through untouched.

Averaged over channels, which is what `visualize.py`'s selectivity ratio does, the spike is
~1× (0.69× to 1.07× in layer 0) in 5 of 8 seeds. The channel mean hides the mechanism, so read the per-channel heatmap,
not the average. The plot above is the seed-0 input-dependent model, layer 0, at `L=128`
(`interpretability/visualize.py --seed 0`): its channel-mean `Δ` is 12.8× the median at the
key. That stripe across many channels at once does not hold across seeds.

For contrast, the same plot from an untrained model is flat at `Δ = 0.0202 ± 0.0002` with
no structure, which is exactly what the first version of this figure showed,
since `load_state_dict` was commented out.

This is a **regression-tested property**: `tests/test_e2e.py::test_e2e_delta_holds_memory_on_filler`.
It starts `Δ` in [0.1, 1], so at first every channel forgets within ~10 tokens of a 32-token
sequence. It trains until the task is solved, then asserts two things: some channel holds its
state on filler for over 1,000 tokens, and recall holds at 4× the training length.
[`diagnostics/delta_memory.py`](diagnostics/delta_memory.py) runs the same procedure for seeds
0 to 5 of both variants ([JSON](results/delta_memory.json)). Input-dependent `Δ` reaches 2.3k to
323k tokens of filler memory and 100% recall at 128 in every seed. Fixed `Δ` solves the same
task by stretching its memory to 15 to 29 tokens, and fails both checks (48 to 72% recall at
128).

A first draft of the test asserted that the channel-mean `Δ` at the key exceeds 3× the
median. That isn't what the model needs, and whether it passed depended on the seed.

### Honest complexity accounting

| | This repo | Reference Mamba |
| :--- | :--- | :--- |
| Scan sequential depth | `32 + log₂(L/32)` (chunked), `L` (Triton) | `O(L)`, but fused |
| Scan total work | `O(L)` (chunked) | `O(L)` |
| Training activation memory | `O(L)` | `O(L)` |
| Scan-width tensors kept for backward | none (fused), 3 per layer (chunked) | none |
| Autoregressive inference | `O(1)` per token | `O(1)` per token |

**Recurrent inference is implemented.** `SelectiveSSM.step(u_t, h, conv_state)` and
`SSMNet.step(token, caches)` advance one timestep at constant cost, carrying the SSM state
`h` and a `d_conv-1` convolution buffer instead of recomputing from the prefix. The cache
is ~19 KB/layer at `d_inner=256, d_state=16` regardless of position.

This also serves as an **independent correctness oracle**: `forward()` and `step()` share
the projections but not the temporal machinery, so their agreement checks the
discretization, the causal conv indexing, and the scan against each other.
[`tests/test_step.py`](tests/test_step.py) asserts equivalence to `<1e-9` in float64.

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
[`tests/test_engine.py`](tests/test_engine.py) runs `torch.autograd.gradcheck` against a numerical
Jacobian in float64, asserts the recompute and naive paths give identical gradients
(agreement to 4e-15), and measures the saved-tensor counts above directly.

**The chunked scan closes the total-work gap.** Doubling re-reads the whole
`(B, L, d_inner·d_state)` tensor `log₂L` times, and the scan is bandwidth-bound, so that
factor was the cost. `_SelectiveScan` now runs `_chunked_scan`. Inside chunks of 32 steps it
runs the plain recurrence, with all chunks advancing together. It doubles only over the
`L/32` chunk end states, then makes one pass to carry each chunk's incoming state through
it. On a laptop CPU (an i7-12700H) at the enwik8 config, batch 8 at `L=1024`, the scan alone
is 10× faster with the default 32-step chunks and a full forward + backward 3.2× faster
([JSON](results/scan_speed_cpu.json), from [`experiments/scan_speed.py`](experiments/scan_speed.py)).
Gradients match the doubling scan to 1e-6 relative, and the saved-tensor count is still 2.
On one L4, a full training step at that config (batch 8) drops from 1,482 ms to 344 ms (4.3×)
and peak memory from 6.25 to 5.50 GB, and at `L=8192`, batch 1, the step is 5.2× faster
([JSON](results/scan_speed.json)). Test BPC is unchanged (1.605954 against 1.605958). The
21.5k tok/s above predates this. Training at that config on 4× L4 now runs at 93.9k tok/s
([JSON](results/throughput.json)), 9× short of the Transformer.

**The fused scan keeps nothing scan-sized between the passes.** `_SelectiveScan` still
needed `bar_A` and `scan_x` materialized, so autograd kept three `(B, L, d_inner·d_state)`
tensors per layer (`bar_A`, `scan_x` and `h`) from forward to backward.
`selective_scan` ([`models/ssm_scan.py`](models/ssm_scan.py)) takes `x`, `Δ`, `A`, `B` and `C`
instead. Forward builds `bar_A`, `u = Δ·B·x` and `h` only to produce `y`, autograd keeps the
five inputs, and backward rebuilds `bar_A` and `h` and runs

```
g_t = C_t · dL/dy_t + bar_A_{t+1} · g_{t+1}
dL/d(Δ_t·A) = g_t · bar_A_t · h_{t-1} = g_t · (h_t - u_t)
```

The second line is why backward needs no shifted copy of `h`. It matches the materialized
path to 1e-12 in float64, forward and all five gradients, and passes `gradcheck`
([`tests/test_engine.py`](tests/test_engine.py)). A training step keeps 2,922 floats per token
per layer instead of 15,210 (above). Despite the extra forward scan in backward, a full
forward + backward on the same laptop CPU takes 6,573 ms against 8,007 ms for the chunked
scan with everything materialized ([JSON](results/scan_speed_cpu.json)). It is the layer's
default; `layer.scan` selects the older paths.

Each pass still builds those tensors at full size, one layer at a time, which a fused
kernel never does. [`models/ssm_triton.py`](models/ssm_triton.py) is the same op as two Triton
kernels. One program per batch row and block of 16 channels walks the sequence with that
block's state in registers, writing only `y` and the state every 32 steps, and backward
replays each 32-step chunk from its saved state. It matches the PyTorch op to within 1e-5
relative, forward and all five gradients ([`tests/test_triton.py`](tests/test_triton.py), which
runs on the L4s and, through Triton's interpreter, on CPU). Training the enwik8 SSM on 4× L4
at batch 8 per GPU, over steps 100 to 200 ([JSON](results/throughput.json)):

| Scan | tok/s | Peak memory per GPU |
| :--- | ---: | ---: |
| chunked | 93.9k | 5.5 GB |
| fused | 107k | 2.6 GB |
| fused, `torch.compile` | 110k | 2.5 GB |
| Triton | **744k** | **0.9 GB** |

That's 7.9× the chunked scan, and 0.86× the parameter-matched Transformer, which trains at
865k tok/s between steps 500 and 1,000 of its own [log](results/logs/transformer.log), before
its first evaluation. The kernel walks the sequence one step at a time, so all of its
parallelism comes from batch rows and channel blocks. On one L4 a full training step takes
40 ms at batch 8 and `L=1024`, against 304 ms for the PyTorch op, but 88 ms against 311 at
batch 1 and `L=8192` ([JSON](results/scan_speed.json)).

## Usage

Everything runs through [uv](https://docs.astral.sh/uv/). The tests need no GPU.

```bash
uv sync
uv run pytest                    # all 52 tests, a few minutes on CPU (the 4 Triton ones skip off Linux)
uv run pytest -m "not slow"      # skip the three convergence tests
uv run ruff check .

# 1. Needle in a haystack, with the length curriculum (saves best_haystack_model.pth)
uv run python train.py
uv run python train.py --fixed_dt          # Delta frozen to its bias, for the ablation
uv run python -m diagnostics.delta_memory  # the Delta-memory test over seeds 0 to 5, both variants

# 2. Byte-level LM on enwik8 (saves best_enwik8_model.pth and train_state.pth)
uv run python train_enwiki.py                                         # 1 GPU
uv run torchrun --nproc_per_node=4 train_enwiki.py                    # 4 GPUs (DDP)
uv run torchrun --nproc_per_node=4 train_enwiki.py --resume train_state.pth
uv run torchrun --nproc_per_node=4 train_enwiki.py --arch transformer --d_model 192
uv run torchrun --nproc_per_node=4 train_enwiki.py --scan triton      # the Triton kernels

# 3. Evaluate: BPC by context length, Delta by byte, decode cost (-> enwik8_eval.json)
uv run python -m experiments.eval_enwik8 --checkpoint train_state.pth
uv run python -m experiments.eval_enwik8 --checkpoint tf_train_state.pth --sliding 1024

# 4. Memory and step-time scaling -> benchmark_results.png + .csv
uv run python -m experiments.benchmark
uv run python -m experiments.scan_speed    # doubling, chunked, fused (and Triton on CUDA), enwik8 config
uv run python -m experiments.memory_per_token  # activation bytes per token, no GPU needed

# 5. The Delta plot, and the recall probe behind the ablation (both need trained checkpoints)
uv run python -m interpretability.visualize --checkpoint best_haystack_model.pth
uv run python -m experiments.haystack_probe haystack_*.pth --out haystack_probe
uv run python -m experiments.channel_probe haystack_*.pth    # which channels hold the memory

# 6. Sample from the enwik8 model (recurrent O(1) decoding by default)
uv run python generate.py --checkpoint best_enwik8_model.pth
uv run python generate.py --mode refeed --tokens 500    # re-feed the prefix, for comparison
```

[RUNBOOK.md](RUNBOOK.md) covers multi-GPU runs: the exact flags behind the reported numbers,
resuming, and troubleshooting.

## Layout

| Path | What it is |
| :--- | :--- |
| `models/` | The scans (`ssm_scan.py`, and `ssm_triton.py` as Triton kernels), the S6 layer, the network, the Transformer baseline, checkpoint loading |
| `tasks/` | The haystack task and enwik8 |
| `train.py`, `train_enwiki.py`, `generate.py` | Training and sampling |
| `experiments/` | The enwik8 evaluation, the recall and channel probes, and the memory, scaling and scan-speed benchmarks |
| `interpretability/` | The `Δ` plot |
| `diagnostics/` | The retrieval-cliff diagnosis, and the Delta-memory sweep over seeds |
| `tests/` | Scan, layer, recurrence, regression and end-to-end tests |
| `results/` | Logs and JSON from the L4 runs |
| `notebooks/` | The runner for the 4× L4 sessions |

> **Note on checkpoints:** none are included. Scripts recover their config from the
> checkpoint's own tensor shapes ([`models/checkpoint.py`](models/checkpoint.py)) and fail
> loudly on a mismatch, rather than silently falling back to random weights.
