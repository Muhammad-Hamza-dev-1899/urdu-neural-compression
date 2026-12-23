# UrduComp: Lossless Neural Compression for Urdu Text

**CS-272 Artificial Intelligence (Fall 2026) · Author: Muhammad Hamza**

UrduComp compresses Urdu text losslessly with a character-level Transformer trained from scratch
(no pretrained weights). The model's next-character probabilities drive a custom 32-bit integer
arithmetic coder written in Python/NumPy, so compressed size closely tracks model cross-entropy.

## Results (4.5 MB held-out test set)

| Method | Bits/char | vs. xz -9e |
|---|---|---|
| **Transformer + arithmetic coder (this repo)** | **1.46** | **~38% smaller** |
| xz -9e | 2.36 | — |
| bzip2 -9 | 2.38 | — |
| zstd -22 | 2.40 | — |
| gzip -9 | 3.42 | — |

- Model: 1.84M parameters, 4 layers, 256-char context, trained on 102M characters (Urdu news + Wikipedia)
- Every test file decompresses bit-exactly (SHA-256 verified), including mixed Urdu–English and ZWNJ/ZWJ edge cases
- Attention analysis of all 16 heads: five track word boundaries beyond what distance explains ([details](docs/REPORT.md#84-what-the-attention-heads-do))
- Full table with n-gram models, speed and memory: [Detailed results](#detailed-results)
- INT8 quantization: 4× smaller model at +0.001 bits/char

## Limitations
- Bits/char excludes model size. With the INT8 model counted, it beats bzip2 only on corpora above ~29 MB.
- Neural coding runs at KB/s, so it's for evaluation and offline use, not real-time compression.

## Quickstart & CLI Usage

The benchmarks and demo also need the `gzip`, `bzip2`, `xz` and `zstd` command-line tools. The compressor itself does not.

### 1. Environment Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install --no-deps -e .
python scripts/check_env.py
```

### 2. Compress and Decompress Files (`urducomp`)

```bash
# Adaptive PPM-D n-gram (order 5, zero external weights required)
urducomp compress --model ngram --order 5 input.txt out.uc
urducomp decompress out.uc recovered.txt

# Character Transformer (context 256, deterministic CPU float32 inference)
urducomp compress --model transformer --checkpoint models/transformer_ctx256.pt --vocab models/vocab.json input.txt out.uc
urducomp decompress out.uc recovered.txt

# Optional Log-Linear Mixture (Transformer + Adaptive N-gram)
urducomp compress --model mixture --order 5 --checkpoint models/transformer_ctx256.pt --vocab models/vocab.json input.txt out.uc
urducomp decompress out.uc recovered.txt

# Order-0 baseline
urducomp compress --model order0 --vocab models/vocab.json input.txt out.uc
urducomp decompress out.uc recovered.txt

# Verify exact identity
sha256sum input.txt recovered.txt
```

### 3. Live Side-by-Side Demo

```bash
python scripts/demo.py
# Or pass custom Urdu text / file:
python scripts/demo.py --text "پاکستان میں اردو کمپریشن کا تجربہ کامیاب رہا۔"
python scripts/demo.py --file data/edge_cases/04_mixed_urdu_english.txt
```

## Core Design & Hard Guarantees

- **Strictly From Scratch (`G2`)**: Zero pretrained models, zero transfer learning, and zero pretrained tokenizers. Both the `352`-symbol vocabulary and all learned n-gram/transformer parameters are built from `data/processed/train/train_combined.txt`. No compression or entropy-coding libraries (`zlib`, `gzip`, `bz2`, `lzma`, `constriction`, etc.) are imported inside `urducomp/`.
- **Byte-Exact Losslessness (`G1`)**: Unseen UTF-8 characters and arbitrary malformed binary sequences round-trip identically via `ESCAPE` + length + raw bytes (`surrogateescape`). Verified across all held-out `test` files (`56/56`), all `11` edge-case files (`55/55`), and `15,000` Hypothesis fuzz cases.
- **Deterministic CPU Decoding (`G3`)**: Inference runs on CPU in `float32` (`eval()` mode, `torch.set_num_threads(1)`, `torch.use_deterministic_algorithms(True)`) with one shared deterministic probability quantization helper (`freq >= 1`, cumulative total `<= 65536`). Container headers embed a 32-byte `SHA-256` model hash and refuse mismatched models on decode.
- **No Test Leakage (`G4`)**: Vocabulary construction, adaptive n-gram priming, and transformer training/validation never touch `data/processed/test` (`data/SPLITS.sha256` frozen and verified).

## Reproducing Data, Training & Benchmarks

### Download & Prepare Public Corpora (Only if Regenerating From Raw)

Sources documented in [data/SOURCES.md](data/SOURCES.md): Urdu News Dataset 1M (`10.17632/834vsxnb99.4`) and Urdu Wikipedia (`urwiki-20261201-pages-articles.xml.bz2`).

```bash
make data         # Downloads raw data, builds train/val/test splits + edge cases, checks SPLITS.sha256
make baselines    # Runs gzip -9, bzip2 -9, xz -9e, zstd -22 on val and test splits
```

### Train Models From Scratch (Optional — Pre-Trained From-Scratch Checkpoints Included in `models/`)

```bash
python scripts/build_vocab.py --train-file data/processed/train/train_combined.txt --out models/vocab.json
python scripts/prime_ngram.py --train-file data/processed/train/train_combined.txt --vocab models/vocab.json --out models/ngram_primed_k5.ucng

# GPU training (~49 min for ctx=256 and ~12 min for ctx=64 on RTX 4050)
# These flags are the settings of the released models; the script's defaults are different.
python -u scripts/train_transformer.py --ctx 256 --d-model 192 --d-ff 768 --dropout 0.05 --batch-size 128 --lr 1.5e-3 \
  --out-ckpt models/transformer_ctx256.pt --history-prefix results/train_ctx256
python -u scripts/train_transformer.py --ctx 64 --d-model 192 --d-ff 768 --dropout 0.05 --batch-size 128 --lr 1.5e-3 \
  --out-ckpt models/transformer_ctx64.pt --history-prefix results/train_ctx64
```

### Verify Tests, Lint, Determinism & Full Evaluation Tables

```bash
make test         # pytest --cov=urducomp --cov-report=term-missing (97% coverage, 15,000 Hypothesis fuzz cases)
make lint         # ruff check . && ruff format --check .
make reproduce    # Re-runs SPLITS verification, baselines, full held-out benchmark, determinism check, plots, and verify_report.py
```

## Repository Structure

```text
urducomp/
  coder.py         # 32-bit integer arithmetic coder + shared deterministic quantize_probs
  vocab.py         # Training-only vocabulary + lossless UTF-8 / invalid-byte ESCAPE coding
  container.py     # Binary .uc header (magic, version, model_id, model_hash, len, SHA-256)
  ngram.py         # Adaptive & optional primed order-k PPM-D predictor
  transformer.py   # From-scratch RoPE decoder-only transformer + deterministic CPU KV cache
  mixture.py       # Scalar (original) and gated product-of-experts mixtures
  adaptive.py      # Online-learning (dynamic evaluation) transformer predictor
  quantize.py      # Per-row int8 weight quantisation
  parallel.py      # Parallel independent-chunk coding
  factory.py       # Picklable predictor specs shared by CLI, benchmarks and workers
  cli.py           # End-to-end urducomp CLI (compress / decompress)
scripts/           # Data prep, vocab, priming, training, determinism check, benchmark, plot, demo, report audit
tests/             # Pytest + Hypothesis fuzzing across coder, n-gram, transformer, mixture, scripts
data/              # Raw downloads (git-ignored), train/val/test splits, SPLITS.sha256, 11 edge_cases/
models/            # vocab.json, ngram_primed_k5.ucng, transformer_ctx64.pt, transformer_ctx256.pt
results/           # Benchmark JSON/CSV outputs, training curves, determinism & edge-case reports
docs/              # Proposal PDF, REPORT.md, figures/*.png, process/ (development records)
```

## Detailed Results

Measured on the held-out `test_combined.txt` (`4,505,928` B / `2,552,241` chars). All compressed sizes below include full `.uc` container headers unless noted otherwise (`results/benchmark_test.json`, `results/fair_comparison.json`).

| Method | Compressed Bytes | Ratio | bpc | Compress KB/s | Decompress KB/s | Peak RAM (MB) | Model Weights fp32 (B) |
|--------|------------------|-------|-----|---------------|-----------------|---------------|------------------------|
| `gzip -9` | 1,090,978 | 4.13 | 3.4197 | 4144.07 | 193009.06 | 45.0 | 0 |
| `bzip2 -9` | 760,027 | 5.93 | 2.3823 | 8405.14 | 10200.23 | 45.08 | 0 |
| `xz -9e` | 752,040 | 5.99 | 2.3573 | 1182.66 | 93893.14 | 87.3 | 0 |
| `zstd -22` | 764,800 | 5.89 | 2.3973 | 1801.93 | 435371.6 | 137.84 | 0 |
| `ngram_k1` (adaptive) | 1,189,553 | 3.79 | 3.7287 | 23.48 | 23.47 | 53.93 | 0 |
| `ngram_k2` (adaptive) | 987,159 | 4.56 | 3.0943 | 21.43 | 22.28 | 61.9 | 0 |
| `ngram_k3` (adaptive) | 803,107 | 5.61 | 2.5173 | 21.15 | 22.38 | 87.71 | 0 |
| `ngram_k4` (adaptive) | 703,904 | 6.40 | 2.2064 | 12.42 | 18.44 | 182.94 | 0 |
| `ngram_k5` (adaptive) | 662,261 | 6.80 | 2.0759 | 20.48 | 21.53 | 406.81 | 0 |
| `ngram_k6` (adaptive) | 652,201 | 6.91 | 2.0443 | 17.57 | 20.63 | 790.3 | 0 |
| `ngram_primed_k5` (optional) | 604,113 | 7.46 | 1.8936 | 11.84 | 8.86 | 545.14 | 12,925,964 |
| `transformer_ctx64` | 509,772 | 8.84 | 1.5979 | 0.98 | 0.7 | 672.61 | 7,365,722 |
| `transformer_ctx256` | 466,543 | 9.66 | 1.4624 | 0.77 | 0.76 | 680.62 | 7,365,722 |
| `mixture_ctx256` (optional) | 466,701 | 9.65 | 1.4629 | 0.63 | 0.76 | 1031.65 | 7,365,722 |

Highlights:
- Pure adaptive `ngram_k5` (`2.0759 bpc`) and `ngram_k6` (`2.0443 bpc`) beat `bzip2 -9` (`2.3823 bpc`), `xz -9e` (`2.3573 bpc`) and `zstd -22` (`2.3973 bpc`) without external weights.
- `transformer_ctx256` (`1,840,512` parameters) achieves **`1.4624 bpc`** (**9.66x** ratio), reducing bit rate by **28.5%** relative to best adaptive `ngram_k6` (`2.0443 bpc`) and **38.0%** relative to `xz -9e` (**39.0%** relative to `zstd -22`).

## Extensions

| Extension | What it does | Where |
|-----------|--------------|-------|
| **Online learning** (dynamic evaluation) | The transformer keeps training on text it has already coded; the decoder replays every weight update bit-exactly | `urducomp/adaptive.py`, `--model adaptive` |
| **Gated product-of-experts mixture** | Fixes the original mixture's missing normaliser gradient; 36 confidence-gated weight pairs | `urducomp/mixture.py` (`mode="gated"`), `--model mixture_gated` |
| **Real int8 weights** | 4.03x smaller checkpoints (`7,644,421` B -> `1,896,807` B), loaded transparently | `urducomp/quantize.py`, `models/*_int8.pt` |
| **Parallel block coding** | Independent chunks coded on several CPU cores | `urducomp/parallel.py`, `--chunk-size N --jobs J` |
| **Escape-estimator ablation** | Witten-Bell vs PPM-D, chosen on validation | `scripts/ngram_smoothing_ablation.py` |
| **Interactive surprisal map** | Shows, character by character, where each model spends its bits | [`docs/surprisal.html`](docs/surprisal.html) |

Held-out test results (`results/extensions_summary.json`; 12/12 runs SHA-256 verified). The three test documents are coded as separate files here, so each pays its own header and cold start; that is why the static model reads 1.4647 rather than 1.4624:

| Method | Compressed (B) | Test bpc | `wiki_1` bpc |
|--------|----------------|----------|--------------|
| `transformer_ctx256` (static, M5) | 467,283 | 1.4647 | 1.4868 |
| `transformer_ctx256_int8` | 467,578 | 1.4656 | 1.4878 |
| `adaptive_ctx256` | 466,063 | 1.4609 | 1.4695 |
| `mixture_gated_ctx256` | 464,854 | 1.4571 | 1.4638 |
| `mixture_gated_adaptive_ctx256` | 465,572 | 1.4593 | 1.4583 |

The extensions help most on Wikipedia text and are roughly neutral on news. The int8 model costs 0.06% more bits and cuts the size at which the transformer beats `bzip2 -9` from 111.3 MB to 28.7 MB of text.

All extension hyperparameters were chosen on `data/processed/val` only (`results/tuning/`). Run everything with `make extensions`. See [docs/REPORT.md](docs/REPORT.md) (draft v2) and the code review notes in [docs/process/REVIEW.md](docs/process/REVIEW.md).

```bash
# Online learning + int8 weights
urducomp compress --model adaptive --lr 3e-5 --checkpoint models/transformer_ctx256_int8.pt input.txt out.uc
# Gated mixture: transformer + adaptive n-gram, no online learning
urducomp compress --model mixture_gated --checkpoint models/transformer_ctx256.pt input.txt out.uc
# Parallel: 256 KB chunks on 8 cores
urducomp compress --model transformer --checkpoint models/transformer_ctx256.pt --chunk-size 262144 --jobs 8 input.txt out.uc
urducomp decompress --jobs 8 out.uc recovered.txt
```

## Attention Analysis

`make attention` measures every head of `transformer_ctx256` on the validation split: attention entropy, mean attention distance, tracking of word boundaries and diacritics, and the effective rank of `W_Q·W_Kᵀ` from its SVD. Tracking is measured against a head with the same distance profile that ignores content.

![Per-head attention statistics](docs/figures/attention_heads.png)

- Most heads look 3.5 to 14 characters back. One (layer 2, head 0) averages 69.55.
- Five of 16 heads track word boundaries. Eight favour diacritics, on limited evidence (2,223 marks, all in Wikipedia text).
- Query-key effective rank is 24.04 to 26.85 (of 48) in layer 0 and 38.01 to 44.33 in layers 1 to 3; random matrices give 44.75.

Full table, method and limits: [docs/REPORT.md §8.4](docs/REPORT.md#84-what-the-attention-heads-do).

## Development process
I wrote the proposal, the constraints and the evaluation gates, and checked the results myself.
Planning notes and the progress log are in [docs/process/](docs/process/); `make test` and `make reproduce` re-run the checks.

See [docs/REPORT.md](docs/REPORT.md) for full methodology, ablations, fair cost/breakeven analysis, determinism audit, and limitations.
