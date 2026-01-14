# Interpretable State Space Models for Long-Horizon Sequence Modeling

**Status:** Work in progress
**Tech Stack:** PyTorch

## 🚀 Project Overview
A **Selective State Space Model (Mamba / S6-style)** written from scratch: input-dependent
`Δ`, `B`, `C`; S4D-real initialization of `A`; a causal depthwise convolution for local
context; and a **parallel associative scan** so the linear recurrence
`h_t = Ā h_{t-1} + B̄ x_t` trains without a Python loop over the sequence.

## 🛠️ Technical Implementation
1. **Parallel Scan Engine** ([`models/ssm_scan.py`](models/ssm_scan.py)): a Hillis-Steele
   doubling scan, so the recurrence takes `O(log L)` sequential steps instead of `L`.
   Checked against a sequential reference in [`test_engine.py`](test_engine.py).
2. **Selective Mechanism** ([`models/selective_ssm.py`](models/selective_ssm.py)):
   `Δ_t` is projected from the input and acts as an input-dependent forget gate.
3. **Mechanistic Interpretability** ([`interpretability/visualize.py`](interpretability/visualize.py)):
   plots per-token and per-channel `Δ` against the needle position.

## 📊 Results
[`experiments/benchmark.py`](experiments/benchmark.py) measures peak memory and step time
of a training step for the SSM and a Transformer baseline, from 1k to 32k tokens. At 16k
tokens the Transformer runs out of memory.

![Interpretability Heatmap](interpretability_plot.png)

## 💻 Usage
```bash
python test_engine.py     # scan vs the sequential reference

# 1. Train on Needle in a Haystack (saves best_haystack_model.pth)
python train.py

# 2. Train a byte-level LM on enwik8 (saves best_enwik8_model.pth)
python train_enwiki.py

# 3. Benchmarks -> benchmark_results.png
python -m experiments.benchmark

# 4. Interpretability plot
python -m interpretability.visualize

# 5. Sample from the enwik8 model
python generate.py
```
