# Learned Lossless Compression for Urdu Text

**Course:** CS-272 Artificial Intelligence (Fall 2026)  
**Author:** Muhammad Hamza (CS-15-B, CMS 546261)  
**Date:** December 6, 2026

---

## 1. Problem Statement & Objectives

General-purpose compressors such as `gzip`, `bzip2`, and `xz` rely on fixed structural heuristics (LZ77 sliding windows, Huffman/FSE coding, Burrows-Wheeler transforms, or LZMA Markov chains) that possess no prior statistical model of Urdu orthography, morphology, UTF-8 byte structure, or multi-byte word collocations. By Shannon's source coding theorem, optimal expected code length equals next-symbol cross-entropy: a compressor is only as good as its predictive probability model.

This project implements **UrduComp**, a complete lossless compression pipeline trained and coded **strictly from scratch**, meeting five objectives:
1. Implement a 32-bit integer arithmetic encoder/decoder from scratch and guarantee byte-exact reconstruction (`SHA-256(decompressed) == SHA-256(original)`).
2. Implement an adaptive Witten-Bell (PPM-style) order-$k$ character model as a classical statistical baseline requiring no offline weights.
3. Train small decoder-only character transformers (`ctx=64` and `ctx=256`, $1.84\text{M}$ parameters) strictly from scratch on public Urdu corpora and integrate them with deterministic CPU inference.
4. Benchmark all methods against `gzip -9`, `bzip2 -9`, and `xz -9e` on held-out Urdu test files in compressed size, ratio, bits per character (`bpc`), speed, peak RAM, and weight-amortized cost.
5. Study context-length scaling across n-gram orders $k \in \{1,\dots,6\}$ and transformer contexts $64$ vs $256$.

---

## 2. Hard Constraints & AI Techniques

All implementation choices adhere to four invariant project constraints:
- **Strictly From Scratch**: No pretrained weights, transfer learning, or pretrained tokenizers (`transformers`, `tokenizers`, `sentencepiece`, `tiktoken`, `huggingface_hub` are absent from dependencies and codebase). All entropy coding (`coder.py`) and n-gram statistics (`ngram.py`) are implemented in plain Python/NumPy without `zlib`, `gzip`, `bz2`, `lzma`, `constriction`, or external compression packages inside `urducomp/`.
- **Bit-Exact Lossless Coding**: Any Unicode sequence or arbitrary non-UTF-8 byte stream round-trips with zero information loss via `ESCAPE` symbol fallback (`surrogateescape` handling).
- **Deterministic Decoding**: Probability distributions are converted via one shared integer quantization rule (`quantize_probs`, positive frequencies $\ge 1$, cumulative sum $\le 65536$), and neural inference executes on CPU with `float32`, `eval()` mode, single thread (`torch.set_num_threads(1)`), and `torch.use_deterministic_algorithms(True)`.
- **Zero Test Leakage**: `data/processed/test` is frozen via `data/SPLITS.sha256` and never touched by vocabulary building, n-gram priming, training, or checkpoint selection.

| Technique | Role in UrduComp | Covered in CS-272 Lectures |
|-----------|------------------|----------------------------|
| Decoder-only Transformer with RoPE (from scratch) | Long-range ($64$–$256$ char) neural next-symbol predictor | No |
| Adaptive Witten-Bell / PPM-style n-gram | Zero-training statistical baseline & backoff predictor | No |
| Shannon entropy, cross-entropy & 32-bit arithmetic coding | Maps sequential probability predictions directly to minimal bitstreams | No |
| GPU Mixed-Precision Training (`bfloat16`, AdamW, cosine LR, grad clip) | Trains $1.84\text{M}$-param transformer within 6 GB RTX 4050 VRAM | No |
| Conditional probability & probabilistic mixtures | Next-character conditioning & log-linear model mixing | Yes |
| Validation-driven model selection & held-out ablations | Selects best checkpoints by `val_bpc` and isolates context effects | Yes |

---

## 3. Data Preparation, Corpus Splits & Ethics

### 3.1 Sources & Preprocessing

All corpora come exclusively from two public Urdu sources documented in [../data/SOURCES.md](../data/SOURCES.md):
- **Urdu Wikipedia (`urwiki-20261201-pages-articles.xml.bz2`)** (`490,445,125` bytes raw bz2 dump, license CC BY-SA 4.0 / GFDL, SHA-1 verified)
- **Urdu News Dataset 1M (`urdu-news-dataset-1M.csv`, Mendeley DOI `10.17632/834vsxnb99.4`)** (`2,093,917,208` bytes raw CSV, license CC BY 4.0, SHA-256 verified)

Documents are stripped of markup/HTML tags, deduplicated by SHA-256 document hash, checked for substantial Urdu-script content, and split **at the document level** (not line-by-line, preventing intra-article leakage) with fixed random seed `42` into disjoint `train`, `val`, and `test` partitions (`results/data_stats.json`). Training-copy cleanup never alters held-out evaluation or user compression inputs.

| Split File | Documents | Size (Bytes) | Characters | SHA-256 Integrity |
|------------|-----------|--------------|------------|-------------------|
| `train_news.txt` | 52,224 | 120,002,421 | 67,490,408 | Frozen (`SPLITS.sha256`) |
| `train_wiki.txt` | 39,306 | 60,000,255 | 34,530,010 | Frozen (`SPLITS.sha256`) |
| `train_combined.txt` | 91,530 | 180,002,677 | 102,020,419 | Frozen (`SPLITS.sha256`) |
| `val_news.txt` | 870 | 2,003,855 | 1,127,090 | Frozen (`SPLITS.sha256`) |
| `val_wiki.txt` | 809 | 1,251,829 | 720,581 | Frozen (`SPLITS.sha256`) |
| `val_combined.txt` | 1,679 | 3,255,685 | 1,847,672 | Frozen (`SPLITS.sha256`) |
| `test_news_1.txt` | 550 | 1,250,165 | 703,332 | Frozen (`SPLITS.sha256`) |
| `test_news_2.txt` | 868 | 2,000,863 | 1,126,010 | Frozen (`SPLITS.sha256`) |
| `test_wiki_1.txt` | 942 | 1,254,898 | 722,897 | Frozen (`SPLITS.sha256`) |
| `test_combined.txt` | 2,360 | 4,505,928 | 2,552,241 | Frozen (`SPLITS.sha256`) |

From `1,669` unique characters observed in `train_combined.txt`, symbols appearing with frequency $\ge 500$ form the closed-set character vocabulary of **`352` symbol IDs** (`ESCAPE=0`, `EOF=1`, plus `350` training characters; `models/vocab.json`), covering `99.9962%` of validation characters directly while routing rare characters cleanly through raw-byte escapes.

### 3.2 Ethics & Security Notice: Compression Is Not Encryption

Because all corpora consist solely of public encyclopedic and published news articles, no personal user data is collected or processed. Crucially, **compression is not encryption**: `.uc` containers provide no confidentiality, key derivation, or cryptographic authentication. Anyone holding the public `urducomp` decompressor and referenced model can recover the original plaintext; furthermore, `.uc` container headers store the plaintext length, model identifier/hash, and original SHA-256 digest in plaintext. Sensitive data should be encrypted after compression (never before, since ciphertext is incompressible).

---

## 4. System Architecture & Methodology

### 4.1 Byte-Exact Vocabulary & Container Format (`vocab.py`, `container.py`)

Input bytes are decoded using UTF-8 with Python's `surrogateescape` error handler (`count_chars_lossless` counts codepoints / escaped raw-byte units deterministically):
- Known characters emit their integer ID $s \in [2, 351]$.
- Out-of-vocabulary characters and invalid UTF-8 bytes emit `ESCAPE_ID (0)`, followed by a 2-bit UTF-8 byte-length code ($1..4$ bytes under `UNIFORM_LEN_FREQS`) and the raw unsigned bytes under `UNIFORM_BYTE_FREQS` ($0..255$). Because UTF-8 surrogate escapes map malformed bytes uniquely back to `0x80..0xFF`, the encode-decode transform is a mathematical bijection over $\Sigma^* = \{0,\dots,255\}^*$.
- End of stream emits `EOF_ID (1)`.

Every compressed `.uc` file carries a self-describing header (`magic = URDC`, format version, `model_id`, 32-byte `SHA-256` `model_hash`, `orig_len`, 32-byte `orig_sha256`, and JSON metadata). On decode, `unpack_container` verifies the model hash before decoding and `verify_decompressed` checks the reconstructed SHA-256 digest.

### 4.2 32-Bit Arithmetic Coder & Deterministic Quantization (`coder.py`)

Both encoder and decoder maintain `[low, high]` over unsigned 32-bit integers (`0x00000000..0xFFFFFFFF`, `HALF = 0x80000000`, `QUARTER = 0x40000000`) with E1/E2 half-interval emission and E3 underflow (`pending_bits`) tracking, terminating cleanly with a 32-bit flush. Given floating-point next-symbol probabilities $p \in \Delta^{V-1}$, `quantize_probs` uses largest-remainder allocation after guaranteeing `freq[i] >= 1` for every symbol within a strict budget $\sum_i \text{freq}[i] \le 2^{16}$, ensuring identical integer frequency tables and cumulative bounds `cum[i], cum[i+1]` on both sides.

### 4.3 Predictors (`ngram.py`, `transformer.py`, `mixture.py`)

1. **Order-0 Baseline (`Order0Model`)**: Adaptive unigram Laplace frequencies. Verified on `3,255,685` B `val_combined.txt` at `1,059,134` payload bytes vs `1,059,133.059` ideal bytes (`rel_error = 1e-06`, `4.5858` bpc, `results/m2_coder_check.json`).
2. **Adaptive Witten-Bell N-gram (`WittenBellNgramModel`, orders $k \in \{1..6\}$)**: Implements PPM-style hierarchical context trie with explicit character-exclusion (`P_eff` excludes already-scored higher-order symbols), update exclusion (counts increment only until a symbol matches), configurable Witten-Bell escape discount (`0.5`), and uniform backoff to order `-1`. An optional primed variant (`models/ngram_primed_k5.ucng`, `12,922,290` B) pre-accumulates counts from a `10` MB prefix of `train_combined.txt` and then adapts online (`eval()` mode flag disables mutation or continues online identically on encode/decode; here encode and decode adapt identically).
3. **From-Scratch Character Transformer (`CharTransformerLM` + `TransformerPredictor`)**:
   - Decoder-only transformer: `4` pre-LayerNorm blocks, `d_model = 192`, `4` heads (`head_dim = 48`), `d_ff = 768` (GELU MLP), Rotary Position Embeddings (`rope_theta = 10000.0`), tied token embeddings / LM head (`1,840,512` total parameters, `7,365,722` B in `fp32` including `vocab.json`).
   - Trained on an NVIDIA GeForce RTX 4050 Laptop GPU (`5772.8` MB VRAM, `torch 2.14.1+cu126`) with `AdamW` (`lr = 1.5e-3`, `weight_decay = 0.05`), cosine decay + warmup, dropout `0.05`, gradient clipping `1.0`, `bfloat16` AMP for training only, `12` epochs $\times$ `2,000` steps (`batch_size = 128`) on randomly sampled slices of `train_combined.txt`. Best checkpoints were selected strictly by `val_bpc` (`val_combined.txt`): **`1.78579` bpc** for `ctx=64` (`peak_vram_mb = 353.4`) and **`1.58708` bpc** for `ctx=256` (`peak_vram_mb = 1275.6`).
   - Compression/decompression uses a rolling CPU `float32` KV cache retaining `keep_fraction = 0.75` (`192` tokens) whenever `cache_len == max_seq_len` so encode and decode execute identical single-token arithmetic paths.
4. **Log-Linear Mixture (`MixturePredictor`, optional)**: Computes normalized geometric blend $\propto p_{\text{tf}}(x)^{w} p_{\text{ng}}(x)^{1-w}$ ($w = 0.85$) between `transformer_ctx256` and online adaptive `ngram_k5`.

---

## 5. Held-Out Test Evaluation

All benchmarks below were executed via `scripts/benchmark.py --include-mixture --workers 6` across the frozen `data/processed/test` files (`4` files $\times$ `13` methods = `52` runs, **100% SHA-256 verified**, maximum arithmetic coder overhead across all `52` runs = **`0.0006%`**). Note: transformer inference ran on single-threaded CPU per Gate `G3`, so neural throughput reflects CPU token-by-token evaluation (`0.46`–`0.98` KB/s).

### 5.1 Primary Comparison on `test_combined.txt` (`4,505,928` Bytes, `2,552,241` Characters)

| Method | Compressed (B) | Ratio | bpc | Ideal bpc | Overhead (%) | Comp (KB/s) | Dec (KB/s) | Peak RAM (MB) | SHA-256 |
|--------|----------------|-------|-----|-----------|--------------|-------------|------------|---------------|---------|
| `gzip -9` | 1,090,978 | 4.1302 | 3.4197 | - | - | 4144.07 | 193009.06 | 45.0 | PASS |
| `bzip2 -9` | 760,027 | 5.9286 | 2.3823 | - | - | 8405.14 | 10200.23 | 45.08 | PASS |
| `xz -9e` | 752,040 | 5.9916 | 2.3573 | - | - | 1182.66 | 93893.14 | 87.3 | PASS |
| `ngram_k1` | 1,189,553 | 3.7879 | 3.7287 | 3.7281 | 0.0001 | 23.48 | 23.47 | 53.93 | PASS |
| `ngram_k2` | 987,159 | 4.5645 | 3.0943 | 3.0937 | 0.0001 | 21.43 | 22.28 | 61.9 | PASS |
| `ngram_k3` | 803,107 | 5.6106 | 2.5173 | 2.5168 | 0.0001 | 21.15 | 22.38 | 87.71 | PASS |
| `ngram_k4` | 703,904 | 6.4013 | 2.2064 | 2.2058 | 0.0001 | 12.42 | 18.44 | 182.94 | PASS |
| `ngram_k5` | 662,261 | 6.8039 | 2.0759 | 2.0753 | 0.0 | 20.48 | 21.53 | 406.81 | PASS |
| `ngram_k6` | 652,201 | 6.9088 | 2.0443 | 2.0438 | 0.0001 | 17.57 | 20.63 | 790.3 | PASS |
| `ngram_primed_k5` | 604,113 | 7.4588 | 1.8936 | 1.893 | 0.0001 | 11.84 | 8.86 | 545.14 | PASS |
| `transformer_ctx64` | 509,772 | 8.8391 | 1.5979 | 1.5968 | 0.0001 | 0.98 | 0.7 | 672.61 | PASS |
| `transformer_ctx256` | 466,543 | 9.6581 | 1.4624 | 1.4613 | 0.0001 | 0.77 | 0.76 | 680.62 | PASS |
| `mixture_ctx256` | 466,701 | 9.6548 | 1.4629 | 1.4614 | 0.0001 | 0.63 | 0.76 | 1031.65 | PASS |

### 5.2 Per-Domain Test Breakdown (`test_news_1`, `test_news_2`, `test_wiki_1`)

| Method | `test_news_1.txt` bpc | `test_news_2.txt` bpc | `test_wiki_1.txt` bpc |
|--------|----------------------|----------------------|----------------------|
| `gzip -9` | 3.4135 | 3.4052 | 3.4669 |
| `bzip2 -9` | 2.4263 | 2.3974 | 2.3765 |
| `xz -9e` | 2.5323 | 2.4431 | 2.4995 |
| `ngram_k5` | 2.1696 | 2.09 | 2.1686 |
| `ngram_k6` | 2.169 | 2.0829 | 2.1476 |
| `ngram_primed_k5` | 1.8777 | 1.8669 | 1.9509 |
| `transformer_ctx64` | 1.5991 | 1.5926 | 1.6128 |
| `transformer_ctx256` | 1.4612 | 1.4527 | 1.4868 |
| `mixture_ctx256` | 1.4624 | 1.4543 | 1.4831 |

Key findings:
- **Adaptive n-gram clears all classical tools** across every domain (`2.0443 bpc` vs `2.3573 bpc` `xz -9e` on `test_combined.txt`, a `13.3%` reduction with zero external weights).
- **Transformer clears adaptive n-gram by `28.5%`** (`1.4624 bpc` vs `2.0443 bpc`, compressing `4.51` MB of Urdu text down to `466,543` bytes — a `9.66x` ratio, far exceeding the `>= 10%` stretch target).
- **Wikipedia domain (`test_wiki_1`) vs News**: Pure transformer generalizes well across encyclopedic Urdu (`1.4868 bpc`), and online n-gram mixing (`mixture_ctx256`) slightly lowers `test_wiki_1` further to `1.4831 bpc` because article titles and technical terms repeat locally within encyclopedic pages.

![Held-out bpc comparison](figures/bpc_comparison.png)

![Speed vs bpc trade-off](figures/speed_vs_bpc.png)

### 5.3 Edge-Case & Adversarial Losslessness Audit

All `11` adversarial inputs (`data/edge_cases/`: `0` bytes empty file, `1` byte, pure English ASCII, mixed Urdu/English, Urdu + Western digits, heavy Urdu diacritics/araab, ZWNJ/ZWJ zero-width joiners, multi-byte emoji, completely unseen non-Urdu scripts, invalid UTF-8 byte sequences, and repeated single character) passed `55/55` SHA-256 round-trips across `order0`, `ngram_k5`, `transformer_ctx64`, `transformer_ctx256`, and `mixture_ctx256` (`results/edge_case_roundtrips.json`). Note that tiny inputs (< 500 B) incur constant container header framing overhead (~175–460 B), which amortizes below 0.04% above 1 MB.

---

## 6. Ablation Studies

### 6.1 N-gram Context Order (`k = 1..6`) on `test_combined.txt`

| Order | Compressed (B) | bpc | Peak RAM (MB) | Comp (KB/s) |
|-------|----------------|-----|---------------|-------------|
| `ngram_k1` | 1,189,553 | 3.7287 | 53.93 | 23.48 |
| `ngram_k2` | 987,159 | 3.0943 | 61.9 | 21.43 |
| `ngram_k3` | 803,107 | 2.5173 | 87.71 | 21.15 |
| `ngram_k4` | 703,904 | 2.2064 | 182.94 | 12.42 |
| `ngram_k5` | 662,261 | 2.0759 | 406.81 | 20.48 |
| `ngram_k6` | 652,201 | 2.0443 | 790.3 | 17.57 |

Compression improves sharply from $k=1$ (`3.7287`) through $k=4$ (`2.2064`, already beating `bzip2 -9` and `xz -9e`), with diminishing marginal gains at $k=5$ (`2.0759`) and $k=6$ (`2.0443`) as trie memory rises steeply (`406.81 MB -> 790.3 MB`). Order `k=5` offers the strongest memory-vs-ratio knee for adaptive usage.

![N-gram order ablation](figures/ngram_order_ablation.png)

### 6.2 Transformer Context Length (`ctx=64` vs `ctx=256`, Matched `1,840,512` Params)

| Model | Val bpc (epoch 12) | Test (`test_combined.txt`) bpc | Compressed (B) | Ratio | Training Time (s) | Peak GPU VRAM (MB) |
|-------|--------------------|--------------------------------|----------------|-------|-------------------|--------------------|
| `transformer_ctx64` | 1.78579 | 1.5979 | 509,772 | 8.8391 | 696.92 | 353.4 |
| `transformer_ctx256` | 1.58708 | 1.4624 | 466,543 | 9.6581 | 2932.83 | 1275.6 |

Extending context from `64` to `256` characters reduces held-out `bpc` by `0.1355` bpc (~8.5% relative bit reduction) on identical model capacity because multi-clause Urdu sentences and news formulas span ~20–50 words (`120`–`250` characters).

![Training curves](figures/training_curves.png)

![Transformer context ablation](figures/transformer_ctx_ablation.png)

---

## 7. Fair Comparison: Model Weight Accounting & Breakeven Size

Unlike stateless compressors (`gzip`, `bzip2`, `xz`) and online adaptive `ngram_k*`, static pretrained models require the receiver to store or obtain the model weights. Treating total transmitted bits as `payload + weights` (`results/fair_comparison.json` on `test_combined.txt`):

| Method | Payload (B) | Payload bpc | Model fp32 (B) | Total fp32 (B) | Total bpc fp32 | Total bpc int8 | Breakeven vs `bzip2 -9` fp32 (B) | Breakeven vs `bzip2 -9` int8 (B) |
|--------|-------------|-------------|----------------|----------------|----------------|----------------|----------------------------------|----------------------------------|
| `bzip2 -9` | 760,027 | 2.3823 | 0 | 760,027 | 2.3823 | 2.3823 | - | - |
| `ngram_k5` | 662,261 | 2.0759 | 0 | 662,261 | 2.0759 | 2.0759 | - | - |
| `ngram_primed_k5` | 604,113 | 1.8936 | 12,925,964 | 13,530,077 | 42.41 | 42.41 | 373561470.5 | 373561470.5 |
| `transformer_ctx64` | 509,772 | 1.5979 | 7,365,722 | 7,875,494 | 24.6857 | 7.3785 | 132622377.2 | 33205208.0 |
| `transformer_ctx256` | 466,543 | 1.4624 | 7,365,722 | 7,832,265 | 24.5502 | 7.243 | 113087640.2 | 28314215.9 |
| `mixture_ctx256` | 466,701 | 1.4629 | 7,365,722 | 7,832,423 | 24.5507 | 7.2435 | 113148554.9 | 28329467.3 |

**Interpretation**: Once a receiver shares the `7.02 MB` `fp32` model (`1.76 MB` if quantized to `int8`) across archives or streams larger than **~107.8 MB** (`fp32`) / **~27.0 MB** (`int8`), `transformer_ctx256` achieves strictly smaller total bytes than `bzip2 -9` (and beats adaptive `ngram_k5` above **~161.7 MB** `fp32` / **~40.5 MB** `int8`). For single small files under ~27 MB where receiver and sender do not share prior weights, zero-weight `ngram_k5` (`2.0759 bpc`) dominates every baseline.

---

## 8. Determinism & Verification Gates

- **Gate `G1` (Losslessness)**: `52/52` held-out test benchmarks + `55/55` adversarial edge cases + `15,000` Hypothesis fuzz cases (`pytest`) all verify exact `SHA-256` identity.
- **Gate `G2` (From-Scratch)**: Automated recursive `grep` confirms zero banned compression or pretrained library imports inside `urducomp/`, `scripts/`, `pyproject.toml`, and `requirements.txt`.
- **Gate `G3` (Determinism)**: Both `models/transformer_ctx256.pt` (`results/determinism_check.json`) and `models/transformer_ctx64.pt` (`results/determinism_check_ctx64.json`) passed **100.0%** exact integer frequency array equality over the first `10,000` positions and **5/5** independent subprocess decodes matching original SHA-256 digests across `val_news.txt` (`8,192` B), `04_mixed_urdu_english.txt`, `07_zwnj_zwj.txt`, and `10_invalid_utf8.bin`.
- **Gate `G4` (No Test Leakage)**: `sha256sum -c data/SPLITS.sha256` verifies 10/10 immutable splits; runtime path guards inside `urducomp/vocab.py`, `urducomp/ngram.py`, and `scripts/train_transformer.py` actively reject any `processed/test` path.

---

## 9. Limitations & Future Work

1. **Single-Thread CPU Inference Latency**: Deterministic single-character evaluation runs at `0.77` KB/s encode / `0.76` KB/s decode for `transformer_ctx256`, which is 4 orders of magnitude slower than `gzip`/`bzip2`/`xz` and suited to archival / offline evaluation rather than real-time I/O. C++/ONNX deterministic kernels, batched sentence/block independent coding (coding multiple independent ~16 KB chunks in parallel across CPU cores), or GPU deterministic arithmetic kernels could yield >10x wall-clock speedups.
2. **Closed 352-Symbol Base Vocabulary**: Mixed code, dense English, or extended emoji fall back to 4–5 escaped symbols per unseen codepoint (`ESCAPE` + length + UTF-8 bytes), causing `test_combined.txt` gains primarily on Urdu/ASCII-punctuation text.
3. **Static Model Weights**: Weight-quantized neural compression (`int8` QAT or `int4` weight compression) directly reduces the amortized breakeven threshold by `4x` (`107.8` MB -> `27.0` MB) and is a direct extension of `TransformerPredictor`.
4. **Online Transformer Adaptation**: Updating only the shallow LM head or biasing probabilities online via a lightweight cache (extending `MixturePredictor`) could adapt more strongly to unseen domain jargon without increasing stored weights.
