# Project Plan — Learned Lossless Compression for Urdu Text

**Course:** CS-272 Artificial Intelligence, Fall 2026  
**Proposal:** [docs/Urdu_Compression_Project_Proposal.pdf](docs/Urdu_Compression_Project_Proposal.pdf)  
**Target DONE Rule:** Gates `G1`–`G4` all `PASS`, weighted score `>= 90/100`, no criterion `< 50%` of weight.

---

## Core Architecture & Shared Contracts

1. **Predictor Interface (`urducomp/coder.py` / `Predictor` protocol)**:
   - `get_freqs(context: Sequence[int]) -> np.ndarray` (1D integer array of length `vocab_size`, every entry `>= 1`, `sum(freqs) <= 65536` / `2**16`)
   - `update(symbol: int) -> None`
   - `coder.py` remains completely model-agnostic.
2. **Vocabulary & Byte-Exact Escaping (`urducomp/vocab.py`)**:
   - Built strictly from `data/processed/train` (never `data/processed/test`).
   - Explicit special IDs: `ESCAPE = 0`, `EOF = 1`, followed by learned character IDs `2 .. V-1`.
   - Any unseen Unicode scalar or invalid UTF-8 byte is coded as `ESCAPE` followed by its raw bytes (`0x00..0xFF`) under a fixed uniform 256-symbol byte frequency table (`freq = 1` each, total `256 <= 65536`).
3. **Container Format (`urducomp/container.py`)**:
   - Magic bytes (`b"URDC"`), format version (`1`), model ID (`ngram`, `transformer`, `order0`, `mixture`), model config/metadata, model hash (`SHA-256` of serialized model weights/config, or deterministic config hash for unprimed adaptive models), original byte length (`uint64`), and original `SHA-256` digest (`32` bytes).
   - Decoder verifies the model hash before decoding (refusing mismatched models) and verifies output byte length + `SHA-256` after decoding.
4. **Determinism & Quantization**:
   - Single shared deterministic quantization helper (`quantize_probs(probs, total=65536)`) returning `int64` / `int32` freqs with `freq >= 1` and `sum(freqs) == total <= 65536`.
   - Transformer encode/decode inference strictly runs on **CPU** with `dtype=torch.float32`, `model.eval()`, `torch.set_num_threads(1)`, and `torch.use_deterministic_algorithms(True)`.

---

## Milestone Breakdown & Ownership

### M0: Setup (Owner: Lead / Architect)
- Initialize git configuration, `.gitignore`, `.venv` with CUDA-enabled PyTorch, `numpy`, `pytest`, `pytest-cov`, `hypothesis`, `matplotlib`, `tqdm`, `ruff`.
- Verify `torch.cuda.is_available()` and log GPU name in `results/env_check.json` and `PROGRESS.md`.
- Create `pyproject.toml`, `requirements.txt`, directory layout (`urducomp/`, `scripts/`, `tests/`, `data/`, `models/`, `results/`, `docs/figures/`), `PLAN.md`, `PROGRESS.md`, `EVAL.md`.
- Add initial sanity test in `tests/test_env.py` and run M0 checkpoint.

### M1: Corpus and Baselines (Owners: Data Engineer, QA / Benchmark Engineer)
- Download public Urdu corpora: **Urdu News Dataset 1M** (GitHub) and an **Urdu Wikipedia** extract/dump; record URLs, licenses, and sizes in `data/SOURCES.md`.
- Clean raw text: strip HTML/wiki markup, normalize whitespace/empty lines, fix encoding issues, preserve Urdu script. Keep preprocessing strictly reversible or training-copy only; preserve authentic evaluation files.
- Split **by document** (never by line) into `data/processed/{train,val,test}`: test set consists of multiple `1–5 MB` files plus one combined test file. Freeze `data/processed/test` and write `data/SPLITS.sha256`.
- Construct `data/edge_cases/` covering: empty file, 1 byte, pure English, mixed Urdu/English, Urdu + Western digits, diacritics (araab), ZWNJ/ZWJ, emoji, unseen characters, invalid UTF-8 bytes, and single repeated character.
- Implement `scripts/baselines.py` running `gzip -9`, `bzip2 -9`, `xz -9e` on `val` and `test`; save size, ratio, `bpc = 8 * compressed_bytes / num_chars`, and timing to `results/baselines.json`.

### M2: 32-bit Integer Arithmetic Coder (Owners: Coding Engineer, QA Engineer)
- Implement `urducomp/coder.py`: 32-bit integer arithmetic encoder & decoder (range/carry/underflow handling) supporting cumulative frequencies `<= 2**16`, `freq >= 1`.
- Implement `urducomp/vocab.py`: from-scratch vocabulary builder (`train` only), `ESCAPE` + `EOF` symbols, UTF-8 / invalid-byte `surrogateescape`-safe tokenization and detokenization.
- Implement `urducomp/container.py`: binary container header serialization, model hash verification, and original SHA-256 verification.
- Implement an `Order0Model` test predictor (`urducomp/coder.py` or `tests/`) and validate:
  - Exact SHA-256 round-trip on random streams and edge cases (`>= 5,000` Hypothesis cases).
  - Code length within `0.1%` (+ constant header/flush bytes) of ideal `-sum(log2 p)`.

### M3: Adaptive N-Gram Model & CLI (Owners: Statistical-Model Engineer, Coding Engineer, QA Engineer)
- Implement `urducomp/ngram.py`: adaptive order-k character model (`k = 1..6`) with Witten-Bell smoothing / PPM-style backoff down to order `-1` uniform model, sharing exact deterministic probability quantization.
- Add optional `"primed"` variant trained on `data/processed/train` (reported separately with serialized model size counted).
- Implement `urducomp/cli.py`: `urducomp compress` and `urducomp decompress` end-to-end with SHA-256 check.
- Verify real compressed size within `0.5%` of ideal `-log2 p`, sanity-check order-5 on ~2 MB Urdu news (~1.9 bpc, beating `bzip2 -9`), and run `>= 5,000` Hypothesis fuzz cases + all edge cases.

### M4: Character-Level Transformer (Owners: ML Engineer, QA Engineer)
- Implement `urducomp/transformer.py`: decoder-only PyTorch transformer built strictly from scratch (~1–3M params, e.g., 4 layers, `d_model=192..256`, 4 heads, RoPE or learned/sinusoidal pos embeddings, vocab from M2).
- Implement `scripts/train_transformer.py`: GPU training with AdamW, cosine LR with warmup, dropout, gradient clipping, AMP mixed precision (training only), selecting best checkpoint strictly on `data/processed/val` bpc. Never read `data/processed/test`.
- Run mandatory 1-epoch smoke test before launching background full training logging to `results/train.log`.
- Train both `ctx=256` (primary) and `ctx=64` (ablation) with matched hyperparameters; log curves to `results/`. Follow 3-attempt fallback rule if needed.
- Implement deterministic CPU `float32` inference (`torch.set_num_threads(1)`, `torch.use_deterministic_algorithms(True)`, `model.eval()`, sliding window / KV cache) + shared quantization helper.
- Verify Gate `G3` (5/5 separate-process decode SHA-256 matches across multiple files, and 100% equality of quantized frequency tables for the first 10,000 positions) and Gate `G1` (`>= 5,000` Hypothesis fuzz cases + edge cases).
- Optional (only if all gates pass): logistic mixture of n-gram + transformer reported as an extra row.

### M5: Evaluation & Ablations (Owners: QA / Benchmark Engineer, Lead)
- Implement `scripts/benchmark.py` and `scripts/ablations.py`: evaluate `gzip -9`, `bzip2 -9`, `xz -9e`, adaptive n-gram (`k=1..6`, plus optional primed), transformer (`ctx=64`, `ctx=256`, plus optional mixture) on held-out `data/processed/test` and `data/edge_cases/`.
- Measure compressed size, ratio, `bpc`, compress/decompress speed (`KB/s`), peak RAM, and fair comparison (payload + fp32/fp16/int8 model size + breakeven input size).
- Save `results/benchmark_test.json`, `results/benchmark_test.csv`, `results/ablations.json`, `results/fair_comparison.json`.
- Implement `scripts/plot_results.py` generating `docs/figures/*.png` (bpc/ratio bars, n-gram order 1–6 curve, transformer ctx 64 vs 256 comparison, train/val bpc curves, speed vs bpc).

### M6: Demo, Docs, Reproducibility & Report (Owners: Docs Writer, Coding Engineer, Lead)
- Implement `scripts/demo.py` showing side-by-side compression sizes, bpc, decompression, and `SHA-256 match ✔` for each method.
- Add `Makefile` with `make reproduce` (and `make test`, `make lint`) re-running held-out evaluation from saved models and regenerating tables/figures.
- Write `README.md` (setup, data download, training, CLI usage, reproduction instructions).
- Author `docs/REPORT.md` covering all proposal sections + ethics note ("compression is not encryption") + programmatic verification script (`scripts/verify_report.py`) checking every number against `results/`.

### M7: Final Verification (Owners: Lead / Architect, QA Engineer)
- Perform clean clone verification inside a scratch workspace directory -> fresh venv -> install -> `pytest` -> `make reproduce` -> `scripts/verify_report.py` -> full `gate-audit`.
- Confirm all 4 gates `PASS`, weighted score `>= 90/100`, no criterion `< 50%` of weight, and clean up scratch verification directory.
