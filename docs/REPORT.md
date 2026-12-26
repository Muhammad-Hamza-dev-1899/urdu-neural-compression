# UrduComp: Learned Lossless Compression for Urdu Text

**CS-272 Artificial Intelligence, Fall 2026**
**Author:** Muhammad Hamza (CS-15-B, CMS 546261)
**Status:** DRAFT v3, 2026-12-15. Adds the `zstd -22` baseline and the attention analysis (§8.4) to v2, which added the M8 extensions. Every extension was tuned on the validation split and then evaluated once on the held-out test split (`results/extensions_test.jsonl`).

---

## Abstract

A lossless compressor is only as good as its prediction of the next symbol. UrduComp tests
that idea on Urdu. We built, entirely from scratch, a 32-bit integer arithmetic coder, an
adaptive PPM-style character n-gram model, and a 1.84M-parameter character transformer
trained only on public Urdu text. We then combined them into a byte-exact compressor with a
command-line tool. On 4.5 MB of held-out Urdu news and Wikipedia text, the transformer codes
at **1.4624 bits per character** (9.66× smaller than the input). That is 38% fewer bits than
`xz -9e` and 28.5% fewer than the best adaptive n-gram, and every file decompresses to an
identical SHA-256.

Four extensions build on this: (1) **online learning**, where the transformer
keeps training on the text it has already coded and the decoder replays every weight update
exactly; (2) a **gated product-of-experts mixture** that fixes a gradient error in the
original mixing rule; (3) **real int8 weights**, making the model 4.03× smaller; and
(4) **parallel block coding** for multi-core speed. Chosen on validation data only, online
learning plus the gated mixture lowers validation bpc by **3.93%** relative to the static
transformer. On the held-out test set the gain is real but much smaller, **0.37%**, and it
depends on the domain. On Wikipedia text the extensions save **1.92%**, while on news text
they cost 0.21–0.35%. The gated mixture alone is the best held-out model (1.4571 bpc,
−0.52%), and int8 weights cost only 0.06% extra bits for a 4× smaller model. That cuts the
size at which the transformer beats `bzip2` from 111.3 MB to 28.7 MB of text.

An analysis of all 16 attention heads (§8.4) finds that most look only a few characters back,
five track word boundaries more than distance alone explains, and only the first layer's
query-key products have a clearly reduced effective rank.

---

## 1. Problem and motivation

General-purpose compressors (`gzip`, `bzip2`, `xz`, `zstd`) find repetition with fixed rules. They
know nothing about Urdu spelling, morphology, or the two-byte UTF-8 encoding of the Arabic
script. Shannon's source coding theorem says the best possible average code length equals
the cross-entropy of the model that predicts the next symbol. An arithmetic coder reaches
that bound to within a few bytes. So **compression is prediction**: a better model of Urdu
gives smaller files, and the training loss of a language model (bits per character) *is* its
compressed size.

Urdu is a useful test case. It is spoken by more than 200 million people but is poorly served
by tools tuned for English. Its script is right-to-left with optional diacritics (araab) and
zero-width joiners, and news text mixes in English words and Western digits.

## 2. Objectives and hard constraints

| # | Objective (from the proposal) | Status |
|---|---|---|
| 1 | From-scratch arithmetic coder, exactly lossless (SHA-256) | Done; overhead ≤ 0.0006% |
| 2 | Adaptive PPM-style n-gram model as a classical learned baseline | Done; beats `bzip2`/`xz` |
| 3 | Small character transformer trained from scratch | Done; 1,840,512 parameters |
| 4 | Comparison with `gzip`/`bzip2`/`xz`/`zstd` on held-out text (ratio, bpc, speed) | Done |
| 5 | Context-length study (n-gram order 1–6; transformer context 64 vs 256) | Done |
| — | **Attention analysis:** entropy, distance, word-boundary and diacritic tracking, query-key effective rank | Done; validation text only |
| — | **Extensions:** online learning, gated mixture, int8 weights, parallel coding, escape-estimator ablation, surprisal visualisation | Done; tuned on validation, evaluated on held-out test |

Four rules were enforced as **gates** throughout:

- **G1, Losslessness:** `SHA-256(decompress(compress(x))) == SHA-256(x)` for every input, including invalid UTF-8.
- **G2, From scratch:** no pretrained weights or tokenizers anywhere, and no compression or entropy-coding library inside `urducomp/`.
- **G3, Determinism:** encoder and decoder must produce identical integer frequency tables. Neural inference runs on the CPU in float32 with one thread and deterministic algorithms.
- **G4, No test leakage:** `data/processed/test` is frozen by hash and never read for training, vocabulary building, tuning, or checkpoint selection.

## 3. Background (AI techniques used)

| Technique | Role in UrduComp | Covered in lectures |
|---|---|---|
| Information theory: entropy, cross-entropy, arithmetic coding | Turns predicted probabilities into bits | No |
| Statistical language modelling (PPM, Witten-Bell / PPM-D escapes) | Adaptive classical predictor | No |
| Decoder-only transformer with rotary position embeddings | Neural next-character predictor | No |
| Neural network training (AdamW, cosine schedule, mixed precision) | Training on a 6 GB laptop GPU | No |
| **Online learning / dynamic evaluation** (extension) | The model keeps learning while it compresses | No |
| **Product-of-experts mixing with online gradient descent** (extension) | Combines the neural and statistical predictors | No |
| Post-training weight quantisation (extension) | 4× smaller model | No |
| Conditional probability; evaluation and model selection | Next-symbol prediction; validation-only tuning | Yes |

**Arithmetic coding.** The coder keeps an interval `[low, high]` of 32-bit integers. Each
symbol narrows it in proportion to its probability, and leading bits are emitted as soon as
they are settled. A symbol of probability *p* costs about −log₂ *p* bits. Probabilities must
be integers (here, frequencies that sum to at most 2¹⁶) and must be identical on both sides.

**PPM.** Prediction by Partial Matching uses the longest previously seen context of up to *k*
characters. When the next symbol has not been seen in that context, it codes an *escape* and
falls back to a shorter context. How much probability the escape gets is the "estimator":
Witten-Bell (PPM-C) gives it *t/(n+t)*, where *t* is the number of distinct symbols seen and
*n* the total count; PPM-D gives *d·t/n* with discount *d* = 0.5.

**Dynamic evaluation.** A model trained offline is frozen when used. Dynamic evaluation
(Krause et al., 2018) keeps taking gradient steps on the sequence as it is being read, so the
model adapts to the topic, names, and style of the document. In a compressor this is
allowed, because the decoder has already reconstructed exactly the same text and can take the
same steps.

## 4. Data

Two public sources (licences and checksums in `data/SOURCES.md`): **Urdu Wikipedia**
(`urwiki-20261201`, CC BY-SA 4.0) and the **Urdu News Dataset 1M** (CC BY 4.0). Documents
were stripped of markup, deduplicated by hash, and split **by document** (seed 42) so no
article is shared between splits.

| Split file | Documents | Bytes | Characters |
|---|---|---|---|
| `train_combined.txt` | 91,530 | 180,002,677 | 102,020,419 |
| `val_combined.txt` | 1,679 | 3,255,685 | 1,847,672 |
| `test_news_1.txt` | 550 | 1,250,165 | 703,332 |
| `test_news_2.txt` | 868 | 2,000,863 | 1,126,010 |
| `test_wiki_1.txt` | 942 | 1,254,898 | 722,897 |
| `test_combined.txt` (concatenation of the three) | 2,360 | 4,505,928 | 2,552,241 |

The vocabulary has **352 symbols**: `ESCAPE`, `EOF`, and the 350 most frequent characters of
the training split (the rarest of them occurs 30 times). Any other character, and any invalid
UTF-8 byte, is coded as `ESCAPE` + length + raw bytes, so every byte string is representable.

## 5. System design

```
input bytes ──► vocab (UTF-8 + surrogateescape) ──► symbol stream
                                                       │
            ┌──────────── predictor: get_freqs(context) → integer table ───────────┐
            │  order-0 │ adaptive n-gram │ transformer │ online-learning transformer │
            │          │                 │  (KV cache) │  (+ gated mixture)          │
            └──────────────────────────────────────────────────────────────────────┘
                                                       │
                      32-bit arithmetic coder ──► payload ──► .uc container
                      (header: magic, model id, model SHA-256, length, input SHA-256)
```

- **Coder (`urducomp/coder.py`).** 32-bit integer coder with E1/E2/E3 renormalisation and a
  2-bit terminator. One shared function, `quantize_probs`, turns any float distribution into
  integer frequencies (each ≥ 1, total 65,536) using largest-remainder rounding with a fixed
  tie-break. This is what makes encoder and decoder agree exactly.
- **Container (`urducomp/container.py`).** The header stores the SHA-256 of the model
  (weights + configuration), so a file can never be decoded with the wrong model, and the
  SHA-256 of the input, which is checked after decoding.
  All integers are big-endian. The fixed part is 83 bytes:

  | Offset | Size (bytes) | Field |
  |---|---|---|
  | 0 | 4 | Magic, `URDC` |
  | 4 | 1 | Format version, `1` |
  | 5 | 8 | Original length in bytes (uint64) |
  | 13 | 32 | SHA-256 of the original input |
  | 45 | 2 | Model ID length (uint16) |
  | 47 | 32 | Model SHA-256 |
  | 79 | 4 | Metadata length (uint32) |
  | 83 | variable | Model ID (UTF-8) |
  | after the model ID | variable | Metadata (compact JSON, UTF-8) |
  | after the metadata | rest of file | Compressed payload |

- **Adaptive n-gram (`urducomp/ngram.py`).** PPM with orders 0–6, full symbol exclusion, update
  exclusion, and the PPM-D escape (*d* = 0.5; see §8.3 for why). No training needed: it learns
  while it compresses.
- **Transformer (`urducomp/transformer.py`).** 4 pre-LayerNorm decoder blocks, `d_model` 192,
  4 heads, feed-forward 768, rotary position embeddings, tied input/output embeddings: 1,840,512
  parameters. Trained on the RTX 4050 for 12 × 2,000 steps (batch 128, AdamW, lr 1.5e-3,
  cosine schedule, bf16 mixed precision for training only). The checkpoint was chosen by
  validation bpc. Compression runs token by token with a KV cache. When the 256-token window
  fills, the cache is refilled with the last 192 tokens.

## 6. Extensions

### 6.1 Online learning (`urducomp/adaptive.py`)

`AdaptiveTransformerPredictor` takes one Adam step each time the context window slides
(every 65 symbols). The step uses the cross-entropy of the symbols coded since the previous
step, with their full preceding context. The step happens *just before* the cache is
refilled, so the refreshed cache is computed with the new weights and stale keys/values are
never mixed with new parameters. The decoder has already reconstructed those same symbols,
so it takes the identical step. Determinism holds because the forward/backward pass, gradient
clipping, and Adam update all run on the CPU in float32 with one thread, deterministic
algorithms, and the non-`foreach` optimizer code path. The learning rate, optimizer, scope,
and update frequency are bound into the container's model hash.

### 6.2 Gated product-of-experts mixture (`urducomp/mixture.py`, `mode="gated"`)

The original mixture blended the two experts as `p ∝ p_tf^α · p_ng^(1−α)` and updated α with
`α(1−α)(log p_tf(s) − log p_ng(s))`. That update **leaves out the normaliser's gradient**,
`−E_p[log p_tf − log p_ng]`, so it does not minimise code length (review finding R2). The new
rule:

- uses free weights `p ∝ p_tf^{w₁} · p_ng^{w₂}` with the **exact** gradient
  `∂ log p(s)/∂w₁ = log p_tf(s) − E_p[log p_tf]` (and likewise for `w₂`);
- keeps **36 separate weight pairs**, one per combination of the transformer's and the
  n-gram's confidence (each expert's top probability bucketed into 6 bins). The mixture can
  therefore learn rules like "when the n-gram is very sure and the transformer is not, trust
  the n-gram", which is typical of names repeated within an article.

The original rule is kept as `mode="scalar"` so that the published M5 results still
reproduce bit for bit.

### 6.3 Real int8 weights (`urducomp/quantize.py`)

Each weight matrix is stored as symmetric per-row int8 with one float32 scale per row.
LayerNorm parameters stay float32, and the tied embedding is stored once. On load the
weights are dequantised exactly to float32, so inference uses the same deterministic float32
path.

| Checkpoint | fp32 file (B) | int8 file (B) | Size reduction | Max weight error |
|---|---|---|---|---|
| `transformer_ctx256` | 7,644,421 | 1,896,807 | 4.03× | 0.0087 |
| `transformer_ctx64` | 7,644,379 | 1,896,749 | 4.03× | 0.0117 |

### 6.4 Parallel block coding (`urducomp/parallel.py`)

`urducomp compress --chunk-size N --jobs J` splits the input into independent chunks at
newline boundaries (never inside a UTF-8 character) and codes each in its own single-threaded
worker process. The chunk table goes in the container metadata. Each chunk uses a fresh
predictor, so determinism is unaffected. The cost is a cold start per chunk; the speed and
size trade-off is measured in §9.2.

### 6.5 Visual explanation: where the bits go (`docs/surprisal.html`)

An interactive page shades every character of an Urdu validation passage by the exact
number of bits each model spends on it. It also has views of where the transformer beats the
n-gram and where online learning saves bits (built by `scripts/surprisal_map.py` and
`scripts/build_surprisal_page.py`).

## 7. Experimental protocol

- **Tuning uses validation only.** Every extension hyperparameter was chosen on the first
  100 KB of `val_news.txt` and of `val_wiki.txt` (`scripts/tune_online.py`, which refuses to
  open the test split). It measures the exact ideal code length the arithmetic coder
  achieves to within 0.001%.
- **Held-out evaluation.** Each (file, method) pair runs in a separate process. The file is
  compressed, the container is decoded by a *fresh* predictor, and the model hash, length,
  and SHA-256 are verified. Reported sizes include the container header.
- **"Test-set total"** = 8 × (sum of compressed bytes) / (sum of characters) over the three
  disjoint test documents. This is the same text as `test_combined.txt`, coded as three files,
  so each file pays its own header and cold start (1.4647 vs 1.4624 bpc for the static
  transformer).
- **Why validation bpc is higher than test bpc.** Training-time validation scores
  non-overlapping 256-character windows, so the first characters of each window have little
  context. Streaming compression always has a full window (review finding R6). The
  measurement is consistent across epochs, so checkpoint selection is unaffected.

## 8. Results

### 8.1 Main comparison: held-out test set

`test_combined.txt` (4,505,928 bytes, 2,552,241 characters), from `results/benchmark_test.json`:

| Method | Compressed (B) | Ratio | bpc | SHA-256 |
|---|---|---|---|---|
| `gzip -9` | 1,090,978 | 4.1302 | 3.4197 | PASS |
| `bzip2 -9` | 760,027 | 5.9286 | 2.3823 | PASS |
| `xz -9e` | 752,040 | 5.9916 | 2.3573 | PASS |
| `zstd -22` | 764,800 | 5.8916 | 2.3973 | PASS |
| `ngram_k5` (adaptive, no weights) | 662,261 | 6.8039 | 2.0759 | PASS |
| `ngram_k6` (adaptive, no weights) | 652,201 | 6.9088 | 2.0443 | PASS |
| `ngram_primed_k5` | 604,113 | 7.4588 | 1.8936 | PASS |
| `transformer_ctx64` | 509,772 | 8.8391 | 1.5979 | PASS |
| **`transformer_ctx256`** | **466,543** | **9.6581** | **1.4624** | PASS |
| `mixture_ctx256` (original scalar rule) | 466,701 | 9.6548 | 1.4629 | PASS |

`zstd -22` is run as `zstd --ultra -22 -T1` (version 1.5.7), because levels above 19 need
`--ultra` and one thread keeps the output independent of the machine. Even at its highest level
it is slightly behind `xz -9e` and `bzip2 -9` on this text, and the transformer needs 39.0%
fewer bits.

![Held-out bpc comparison](figures/bpc_comparison.png)

### 8.2 Extensions on the held-out test set (test-set total)

Extension rows come from `results/extensions_test.jsonl` and are aggregated in
`results/extensions_summary.json`:

| Method | Compressed (B) | bpc | vs. static transformer | `news_1` bpc | `news_2` bpc | `wiki_1` bpc |
|---|---|---|---|---|---|---|
| `xz -9e` | 792,356 | 2.4836 | — | 2.5323 | 2.4431 | 2.4995 |
| `zstd -22` | 805,445 | 2.5247 | — | 2.5634 | 2.4652 | 2.5796 |
| `ngram_k6` | 677,916 | 2.1249 | — | 2.169 | 2.0829 | 2.1476 |
| `transformer_ctx256` (static) | 467,283 | 1.4647 | reference | 1.4612 | 1.4527 | 1.4868 |
| `mixture_ctx256` (original scalar rule) | 467,284 | 1.4647 | 0.0 | 1.4624 | 1.4543 | 1.4831 |
| `transformer_ctx256_int8` (4× smaller model) | 467,578 | 1.4656 | +0.06% | 1.4622 | 1.4535 | 1.4878 |
| `adaptive_ctx256` (online learning) | 466,063 | 1.4609 | −0.26% | 1.4631 | 1.4539 | 1.4695 |
| **`mixture_gated_ctx256`** (gated mixture) | **464,854** | **1.4571** | **−0.52%** | 1.46 | 1.4509 | 1.4638 |
| `mixture_gated_adaptive_ctx256` (selected on validation) | 465,572 | 1.4593 | −0.37% | 1.4663 | 1.4557 | 1.4583 |

All 12 extension runs (4 methods × 3 files) decoded with a fresh predictor and matched the
input SHA-256 and the container's model hash.

**What held up and what did not.**

- **Wikipedia (`test_wiki_1`): every extension helps,** and the gains add up. Online learning
  gives −1.16%, the gated mixture −1.55%, and both together −1.92% (1.4868 → 1.4583 bpc).
  Encyclopedia articles repeat rare names and technical terms. Online learning adapts to
  them, and the n-gram half of the mixture remembers them beyond the transformer's
  256-character window.
- **News (`test_news_1`, `test_news_2`): online learning slightly hurts** (+0.08% to +0.13%),
  and the combination is worse than the static model (+0.21% to +0.35%). The gated mixture
  alone is still marginally positive (−0.08% to −0.12%). News articles are short and
  stylistically close to the training corpus, so there is little to adapt to, and each Adam
  step adds noise.
- **Validation vs. test.** On the validation prefixes the combination was best (3.93%). On
  test the gated mixture alone wins. We keep the validation-selected configuration as the
  headline and do **not** re-select on test, because that would leak test information into
  model selection. The gap is a reminder that 100 KB per domain is a small tuning set.
- **int8 weights are almost free:** +0.06% bits (consistent across all three files) for a
  4.03× smaller model.

![Held-out test-set bpc for all methods](figures/ext_test_totals.png)

### 8.3 Ablations

**Online learning rate and mixing (validation; static transformer = 1.62558 bpc).**
Source: `results/tuning/` and `results/extensions_summary.json`.

| Configuration | Validation bpc | Gain vs. static |
|---|---|---|
| Static transformer | 1.62558 | 0.0 |
| Original scalar mixture | 1.61436 | 0.69 |
| Online learning, Adam lr 1e-5 | 1.59963 | 1.6 |
| Online learning, Adam lr 3e-5 (selected) | 1.58614 | 2.43 |
| Online learning, Adam lr 1e-4 | 1.59468 | 1.9 |
| Online learning, Adam lr 3e-4 | 1.71764 | -5.66 |
| Online learning, Adam lr 1e-3 | 2.30584 | -41.85 |
| Online learning, LayerNorms + embedding only, lr 3e-4 | 1.60371 | 1.35 |
| Gated mixture, mixing lr 0.005 (static transformer) | 1.57732 | 2.97 |
| **Online learning (lr 3e-5) + gated mixture (0.005), selected** | **1.56175** | **3.93** |

![Online learning rate](figures/ext_tuning_lr.png)

Findings: online learning helps only with a **small** learning rate. At 1e-3 it destroys the
pretrained model (catastrophic forgetting within a few hundred updates). Most of the gain
comes from Wikipedia text (1.82544 → 1.75424 bpc at lr 3e-5), where articles repeat
specialised vocabulary, while the gain on news text is small. The two extensions add up: the
gated mixture contributes repetition memory over the whole file, beyond the 256-character
window, and online learning adapts the neural model's style.

**N-gram escape estimator** (`results/ngram_smoothing_ablation.json`, order 5, real coding,
all SHA-256 verified):

| Estimator | `val_combined` bpc | `test_combined` bpc |
|---|---|---|
| Witten-Bell / PPM-C (discount 0, as in the proposal) | 2.2016 | 2.0991 |
| Absolute discount 0.25 | 2.2362 | 2.1198 |
| **PPM-D, discount 0.5 (selected on validation; shipped default)** | **2.1779** | **2.0753** |
| Absolute discount 0.75 | 2.2774 | 2.1652 |

The proposal named Witten-Bell smoothing, but the implementation always used the PPM-D
escape. Validation confirms PPM-D is the better choice, about 1.1% fewer bits, so it stays
the default and is now described correctly.

**Context length.** n-gram order 1 → 6: 3.7287 → 3.0943 → 2.5173 → 2.2064 → 2.0759 → 2.0443
bpc on `test_combined`, with diminishing returns and memory rising from 53.93 to 790.3 MB.
Transformer context 64 → 256 at the same parameter count: 1.5979 → 1.4624 bpc.

![N-gram order](figures/ngram_order_ablation.png)
![Transformer context](figures/transformer_ctx_ablation.png)
![Training curves](figures/training_curves.png)

### 8.4 What the attention heads do

`scripts/analyze_attention.py` measures all 16 heads of `transformer_ctx256` on the whole
validation split (1,847,232 query positions, test split never read). Each query sees 192 to 256
characters, as in streaming compression. Results are in `results/attention_analysis.json`.

**Definitions.**

- *Entropy* is the Shannon entropy of a query's attention weights, averaged over queries. Low
  means the head focuses on a few characters; attention spread evenly over 256 would give 8 bits.
- *Mean distance* is the attention-weighted distance back to the attended character.
- *Lift* tests tracking. A head that only looks at recent characters hits spaces often without
  knowing what a space is. So we divide the attention a head gives to a kind of character by
  what it would give if it kept its average distance profile and ignored content. A head that
  depends on distance alone scores 1. We say a head **tracks** something when its lift is at
  least 1.5 and the 95% block-bootstrap interval stays above 1; this rule was fixed before any
  result was seen. Word boundaries are whitespace and punctuation.
- *Effective rank* is exp(H(p)), where p is the normalised singular values of W_Q·W_Kᵀ. The
  maximum is 48, the head dimension. The *participation ratio* (Σσ²)²/Σσ⁴ is a stricter version
  that gives more weight to the large singular values.

| Head | Entropy (bits) | Mean distance (chars) | Any-boundary lift | Nearest-boundary lift | Diacritic lift | Effective rank | Participation ratio |
|---|---|---|---|---|---|---|---|
| L0H0 | 1.87 | 4.84 | 1.23 | 1.12 | **1.57** | 26.85 | 9.68 |
| L0H1 | 1.66 | 13.98 | **1.56** | 1.45 | **3.47** | 24.04 | 6.62 |
| L0H2 | 1.10 | 3.52 | 1.33 | 1.37 | **1.72** | 24.50 | 6.69 |
| L0H3 | 1.64 | 5.21 | 0.59 | 0.49 | **1.79** | 24.96 | 6.82 |
| L1H0 | 2.81 | 6.45 | 1.45 | **1.57** | 1.09 | 42.77 | 25.88 |
| L1H1 | 2.31 | 7.81 | 0.67 | 0.33 | 1.47 | 43.19 | 28.13 |
| L1H2 | 2.15 | 5.83 | 0.72 | 0.70 | 1.03 | 42.95 | 29.90 |
| L1H3 | 1.82 | 4.50 | 0.63 | 0.61 | 0.76 | 42.58 | 25.71 |
| L2H0 | 6.02 | 69.55 | 1.07 | 1.14 | **1.84** | 38.01 | 19.92 |
| L2H1 | 4.77 | 25.10 | 1.39 | 1.28 | 1.35 | 41.45 | 22.82 |
| L2H2 | 2.83 | 9.02 | 1.46 | **1.66** | 0.88 | 44.06 | 30.35 |
| L2H3 | 3.71 | 11.32 | 1.08 | 0.88 | **1.61** | 43.39 | 26.74 |
| L3H0 | 2.28 | 8.73 | 0.94 | 0.83 | 1.14 | 44.33 | 31.38 |
| L3H1 | 4.03 | 23.84 | **1.82** | 0.95 | **1.84** | 43.84 | 29.73 |
| L3H2 | 3.81 | 21.16 | 1.42 | 0.81 | **1.85** | 43.94 | 29.51 |
| L3H3 | 2.99 | 13.67 | **1.84** | 1.29 | 0.72 | 43.31 | 29.34 |
| Random matrices (reference) | — | — | — | — | — | 44.75 | 31.87 |

Bold marks heads that meet the tracking rule.

![Per-head attention statistics](figures/attention_heads.png)

**Findings.**

- **Most heads are local and focused.** Layers 0 and 1 have entropies of 1.10 to 2.81 bits and
  mostly look 3.5 to 8 characters back, about the length of a word or two. L2H0 is the exception:
  6.02 bits and a mean distance of 69.55 characters, a broad view of the window. Layers 2 and 3
  hold all the other long-range heads except L0H1 (13.98).
- **Five heads track word boundaries.** L0H1, L3H1 and L3H3 favour boundaries in general (lift
  1.56, 1.82 and 1.84). L1H0 and L2H2 favour the nearest one, the start of the current word (1.57
  and 1.66). Four heads (L0H3, L1H1, L1H2, L1H3) do the opposite and look at letters instead
  (0.59 to 0.72). No head tracks the current word as a unit: the largest lift is 1.14.
- **Eight heads meet the rule for diacritics,** including all of layer 0, with L0H1 strongest
  (3.47, interval 2.53 to 4.96). This evidence is weaker. The news text has no diacritics at all,
  so it rests on 2,223 marks in the Wikipedia text, and one text block holds 36% of them. The
  verdicts do not change when any single block is left out. Diacritics are also rare symbols, so
  these heads may respond to rare characters in general; we did not separate the two.
- **Only layer 0 has a reduced query-key rank.** Its heads have effective ranks of 24.04 to
  26.85 out of 48, and participation ratios of 6.62 to 9.68 against 31.87 for random matrices.
  Layer 0 sees only the character embedding, so a few directions are enough. In layers 1 to 3
  the effective rank is 38.01 to 44.33, close to the random reference of 44.75, so these
  products show little low-rank structure.

![Singular values of the query-key products](figures/attention_qk_spectrum.png)

**Limits.** Attention weights show where a head looks, not how much its output matters for the
prediction; that would need an ablation of each head. The rank is computed from the raw weights.
It leaves out LayerNorm scaling and the rotary rotation between query and key; including the
rotation at distances 1, 8 and 64 lowers no head by more than 4.5
(`effective_rank_with_rope`).

## 9. Cost: model size, speed, and a fair comparison

### 9.1 Counting the model

A learned compressor must ship its model. Counting payload plus model, the static
transformer beats `bzip2 -9` only on inputs above a *breakeven* size. With real int8 weights
(1,896,807 B instead of 7,365,722 B) the breakeven point drops by about 4×.
Breakeven against `bzip2 -9`, using test-set-total rates (`results/extensions_summary.json` → `fair_comparison_v2`):

| Method | Model (B) | Payload on test set (B) | Breakeven (characters) | Breakeven (MB of Urdu text) |
|---|---|---|---|---|
| `transformer_ctx256` (fp32) | 7,365,722 | 467,283 | 63,042,448 | 111.3 |
| `transformer_ctx256_int8` | 1,896,807 | 467,578 | 16,250,221 | 28.7 |
| `adaptive_ctx256` (fp32) | 7,365,722 | 466,063 | 62,787,188 | 110.8 |
| `mixture_gated_adaptive_ctx256` (fp32) | 7,365,722 | 465,572 | 62,680,328 | 110.7 |

Quantising to int8 is by far the most effective way to make the learned compressor pay off
for smaller collections. It moves the breakeven from 111.3 MB to 28.7 MB, and its measured
compression cost is negligible. The bpc gains from online learning barely move the
breakeven, because the model's size dominates.
The adaptive n-gram needs no weights and is the right choice for small single files.

### 9.2 Speed

Token-by-token CPU inference is slow: 0.77 KB/s for `transformer_ctx256`, compared with
1182.66 KB/s for `xz -9e`. Online learning adds roughly one forward and backward pass per 65
tokens, about halving speed. Parallel block coding trades a little compression for
a large speedup. We measured it on the concatenated test set (2,552,241 characters,
static `transformer_ctx256`, 10 worker processes on a 12-core laptop CPU;
`results/chunked_speed.json`). The single-stream reference rate comes from the same
`benchmark_extensions` test-set totals (`results/extensions_summary.json`):

| Configuration | Chunks | Compressed (B) | bpc | Compress (KB/s) | Decompress (KB/s) | Speed-up |
|---|---|---|---|---|---|---|
| Single stream (one core) | 1 per file | 467,283 | 1.4647 | 0.597 | 0.64 | 1× |
| 64 KB chunks, 10 workers | 71 | 467,997 | 1.4669 | 4.183 | 4.266 | 7.01× |
| 256 KB chunks, 10 workers | 18 | 467,036 | 1.4639 | 4.185 | 4.215 | 7.01× |

Both round trips matched SHA-256. With 256 KB chunks the compression cost disappears, and is
even slightly negative here: 1.4639 vs 1.4647 bpc, because resetting the context at a chunk
boundary occasionally helps more than it hurts. The ~7× speed-up on 10 workers (not 10×)
reflects shared memory bandwidth and the cores' different speeds. Chunking also works with
online learning, but each chunk then restarts adaptation from the base weights; we did not
measure that combination.

![Parallel block coding: speed vs. compression](figures/ext_chunked_speed.png)

## 10. Correctness and determinism

- **G1:** 56/56 held-out runs (52 from M5, 4 for `zstd -22`) and 55/55 edge-case runs, 12/12 held-out extension runs, cross-process CLI round trips for every extension, 15,000+ Hypothesis cases, and the property tests for chunk splitting all
  reproduce the input SHA-256.
- **G2:** zero banned imports inside `urducomp/`. (`scripts/prepare_data.py` uses Python's
  `bz2` to read the Wikipedia dump; that is data preparation, not the codec.)
- **G3:** 100.0% integer-table parity over 10,000 positions, and 5/5 fresh-process decodes
  for both static checkpoints. Online learning has its own fresh-process decode test
  (`tests/test_extensions.py::test_adaptive_separate_process_decode`).
- **G4:** `sha256sum -c data/SPLITS.sha256` 10/10 OK. All extension tuning reads only
  `data/processed/val`.
- **Tests:** 62 tests pass (30 original, 20 for the extensions, 12 for the attention analysis and `zstd` rows), 97% line coverage of `urducomp/`, `ruff` clean.

## 11. Discussion and limitations

1. **Portability of neural decoding.** Determinism is guaranteed on the same machine and
   software stack. A different CPU instruction set or PyTorch version may compute float32
   kernels slightly differently, and one differing frequency entry breaks decoding. A
   production system would need integer-only inference or fixed-point kernels. This is the
   main open problem of neural compression, and an honest caveat here.
2. **Speed.** Neural compression runs at KB/s. Parallel chunks help on multi-core machines
   but cost some bpc.
3. **Online learning is fragile.** The safe learning-rate range is narrow (§8.3). A
   too-large step does not just add noise; it erases what the model learned offline.
4. **Closed vocabulary.** Rare characters cost 10+ bits each through escapes. Text with lots
   of English or emoji compresses worse than Urdu.
5. **Path-bound containers.** Containers record the checkpoint and vocabulary as relative
   paths, so decompress from the repository root or pass `--checkpoint`/`--vocab`.

## 12. Ethics: compression is not encryption

All data is public encyclopedia and news text; no personal data was collected. A `.uc`
file can be read by anyone who has the decompressor and model, and its header reveals the
input length and SHA-256 in plain text. Sensitive data should be compressed **and then**
encrypted (encrypted data does not compress).

## 13. Future work

Integer-only transformer inference for cross-machine determinism; batched or speculative
decoding for speed; a larger model trained longer (the validation curve was still falling at
epoch 12); learned mixing over more experts (a primed n-gram, a match model); and a
sub-character (byte-pair) vocabulary trained from scratch.

## 14. Conclusion

A 1.84M-parameter transformer trained from scratch on Urdu, paired with a hand-written
arithmetic coder, compresses held-out Urdu text 9.66×. That is 38% fewer bits than `xz -9e`,
with every byte recovered exactly. The extensions show that a learned compressor can keep
learning *while it compresses* without breaking losslessness, and that a mathematically
correct mixing rule turns a useless ensemble (0.0% held-out gain) into a useful one (0.52%
overall, 1.55% on Wikipedia). The held-out test also tempered the validation result: online
learning pays off on encyclopedic text (−1.92% combined) but not on news. Reporting that
honestly, along with a 4× smaller int8 model that costs almost nothing in compression, makes
the evaluation more trustworthy than a single headline number.

---

### Appendix A: Reproduction

```bash
make test && make lint                   # unit, property and determinism tests; ruff
make reproduce                           # original M5 pipeline + verify_report.py
python scripts/quantize_model.py         # int8 checkpoints
python scripts/ngram_smoothing_ablation.py
python scripts/benchmark_extensions.py --adapt-lr 3e-5 --mix-lr 0.005 --workers 8
python scripts/chunked_speed.py
make attention                           # attention analysis and its figures
python scripts/summarize_extensions.py && python scripts/plot_extensions.py
python scripts/surprisal_map.py --adapt-lr 3e-5 && python scripts/build_surprisal_page.py
```

### Appendix B: Code review

A review of the M0–M7 implementation is in [process/REVIEW.md](process/REVIEW.md). It
recorded 12 findings: 3 medium (escape-estimator naming, the mixture gradient, cross-machine
determinism) and 9 low or informational. None affected losslessness. All are addressed in
this version or documented as limitations.
