---
name: benchmark-and-report
description: >-
  Run held-out test benchmarks and ablations, generate JSON/CSV outputs under results/
  and plots under docs/figures/, verify one-command reproducibility and the demo, and
  programmatically verify every number in docs/REPORT.md matches results/.
---

# Benchmark and Report

Run final held-out evaluations after training and tuning are frozen, generate plots and `docs/REPORT.md`, and audit every reported number against `results/`.

## Steps

1. **Verify Evaluation Pre-conditions**:
   - Confirm all model training and hyperparameter selection are frozen.
   - Run `sha256sum -c data/SPLITS.sha256` to verify test split integrity (`G4`).
   - Confirm `gate-audit` checks pass before benchmarking held-out files.

2. **Run Held-Out Test Benchmarks & Ablations**:
   - Run classical baselines (`gzip -9`, `bzip2 -9`, `xz -9e`, `zstd -22`), adaptive n-gram (`k = 1..6`, plus optional primed variant reported separately), and transformer (`ctx = 64` and `ctx = 256`, plus optional mixture reported separately) on `data/processed/test` and `data/edge_cases/`.
   - Measure and record for every method:
     - Original bytes, compressed bytes, compression ratio, bits per character (`bpc = 8 * compressed_bytes / num_chars`)
     - Compression speed (`KB/s`), decompression speed (`KB/s`), peak RAM
     - Model weight sizes (`fp32` and `fp16`/`int8` if reported), fair-comparison total size (compressed payload + model size), and breakeven input size
     - SHA-256 match status for every decompressed output
   - Save all structured outputs to `results/*.json` and `results/*.csv` (e.g., `results/baselines.json`, `results/benchmark_test.json`, `results/benchmark_test.csv`, `results/ablations.json`).

3. **Generate Figures**:
   - Run the plotting script to generate figures under `docs/figures/*.png`:
     - Compression ratio / bpc comparison bar chart
     - n-gram order (`1..6`) and transformer context (`64` vs `256`) ablation plots
     - Transformer train/val loss (bpc) curves
     - Speed vs bpc (and fair-comparison breakeven if plotted)

4. **Verify Reproducibility & Demo**:
   - Run `make reproduce` (or the repository's single reproduction command) from saved models and verify it regenerates identical tables/metrics under `results/`.
   - Run `scripts/demo.py` end-to-end on sample Urdu text and verify side-by-side sizes, bpc, and `SHA-256 match` output.

5. **Author and Audit `docs/REPORT.md` and `README.md`**:
   - Ensure `docs/REPORT.md` covers: problem statement, AI techniques (from-scratch transformer, adaptive Witten-Bell n-gram, information theory / 32-bit arithmetic coding, NN training), data & ethics (explicitly noting compression is NOT encryption), method, results tables & plots, ablations, cost/model-size fairness, determinism verification, limitations, and future work.
   - Run a verification script/check against `docs/REPORT.md` and `README.md` confirming that **every number** in tables, figure captions, and prose matches the saved JSON/CSV files under `results/` with zero fabricated or stale values.

## Validation

- `results/*.json`, `results/*.csv`, and `docs/figures/*.png` exist and match `make reproduce` output.
- Every numeric value in `docs/REPORT.md` and `README.md` is traceable to `results/` with zero mismatches.
