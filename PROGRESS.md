# Project Progress — UrduComp

## Active Milestone
**M2: Arithmetic Coder** (completed) → advancing to **M3: Adaptive N-Gram Model & CLI**.

---

## M0: Setup (2026-12-05)
- **Done:** Initialized `.venv` (Python 3.13.13, `torch==2.14.1+cu126`, CUDA verified on `NVIDIA GeForce RTX 4050 Laptop GPU`), `pyproject.toml`, `requirements.txt`, `PLAN.md`, `PROGRESS.md`, `EVAL.md`. Commit `20f47f7`.

## M1: Corpus and Baselines (2026-12-05)
- **Done:** Downloaded & verified `urwiki-20261201` + `urdu-news-dataset-1M.csv`, cleaned and document-split into `train` (180 MB), `val` (3.26 MB), `test` (4 files, 1.25–4.51 MB), froze `data/SPLITS.sha256`, generated 11 edge-case files, and recorded classical baselines in `results/baselines.json`. Commit `7f01360`.

## M2: Arithmetic Coder, Vocab & Container (2026-12-05)
- **Done:**
  - Implemented `urducomp/coder.py` (`ArithmeticEncoder`, `ArithmeticDecoder`, `quantize_probs`, `Predictor` protocol, `Order0Model`), `urducomp/vocab.py` (`Vocab` with `ESCAPE=0`, `EOF=1`, `surrogateescape` byte-exact escaping), and `urducomp/container.py` (`URDC` v1 header with model hash + original SHA-256 verification).
  - Built training-only vocabulary `models/vocab.json` (`352` symbols, `99.9962%` validation character coverage) via `scripts/build_vocab.py`.
  - Verified M2 coder efficiency on `val_combined.txt` (`results/m2_coder_check.json`): `order0_payload_bytes = 1,059,134` vs `ideal_bytes = 1,059,133.059` (overhead `< 1 byte`, relative error `1e-6`, `SHA-256` identical) and `< 0.1%` on 50k random skewed symbols, plus all 11 edge-case files and 5,000 Hypothesis binary fuzz cases.
- **Failed / Blockers:** None.
- **Next 3 Actions:**
  1. Complete M3 checkpoint: run adaptive Witten-Bell n-gram orders `1..6` on `val_news.txt` (~2 MB pilot check vs `bzip2 -9` / `xz -9e`), test CLI end-to-end, and build optional primed n-gram (`scripts/prime_ngram.py`).
  2. Begin M4: run mandatory 1-epoch GPU smoke test (`scripts/train_transformer.py --smoke-test`) on RTX 4050 and launch full `ctx=256` and `ctx=64` training runs.
  3. Verify Gate `G3` determinism (`scripts/verify_determinism.py`) across 10k frequency positions and 5 fresh subprocess decodes.
