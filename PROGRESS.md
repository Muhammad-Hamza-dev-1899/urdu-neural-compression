# Project Progress — UrduComp

## Active Milestone
**M4: Character Transformer** (completed) → advancing to **M5: Evaluation & Ablation**.

---

## M0: Setup (2026-12-05)
- **Done:** Initialized `.venv` (Python 3.13.13, `torch==2.14.1+cu126`, CUDA verified on `NVIDIA GeForce RTX 4050 Laptop GPU`), `pyproject.toml`, `requirements.txt`, `PLAN.md`, `PROGRESS.md`, `EVAL.md`. Commit `20f47f7`.

## M1: Corpus and Baselines (2026-12-05)
- **Done:** Downloaded & verified `urwiki-20261201` + `urdu-news-dataset-1M.csv`, cleaned and document-split into `train` (180 MB), `val` (3.26 MB), `test` (4 files, 1.25–4.51 MB), froze `data/SPLITS.sha256`, generated 11 edge-case files, and recorded classical baselines in `results/baselines.json`. Commit `7f01360`.

## M2: Arithmetic Coder, Vocab & Container (2026-12-05)
- **Done:** Implemented `urducomp/coder.py`, `urducomp/vocab.py`, `urducomp/container.py`; built `models/vocab.json` (`352` symbols); verified Order-0 coder overhead `1e-6` (`< 1 B` on 3.26 MB `val_combined.txt`), all 11 edge cases, and 5,000 Hypothesis fuzz cases. Commit `0c27a18`.

## M3: Adaptive N-Gram Model & CLI (2026-12-05)
- **Done:**
  - Implemented `urducomp/ngram.py` (`WittenBellNgramModel`, orders `0..6`, PPM-style exclusion + update exclusion + discount backoff to order `-1`, plus binary save/load for optional primed variant) and `urducomp/cli.py` (`urducomp compress` / `urducomp decompress`).
  - Validated on 2.00 MB `val_news.txt` (`results/m3_val_ngram.json`):
    - Adaptive `k=1..6`: `3.6556 -> 3.0332 -> 2.4866 -> 2.2164 -> 2.1186 (k=5) -> 2.1122 (k=6)` bpc, with arithmetic coder relative error `<= 0.000002` (`< 0.0002%`) and SHA-256 match across all orders, beating `bzip2 -9` (`2.4229 bpc`) and `xz -9e` (`2.4700 bpc`).
    - Primed `k=5` (`models/ngram_primed_k5.ucng`, 12.9 MB, trained on 10 MB `train_combined.txt`): `1.8951 bpc` (`266,998 B`) on `val_news.txt`, matching the proposal's ~1.9 bpc pilot.
  - Verified end-to-end CLI round-trip (`urducomp compress --model ngram --order 5` + `urducomp decompress`, plus `val_wiki.txt`: `2.2651 bpc` vs `bzip2 -9` `2.4932 bpc`), 5,000 Hypothesis binary fuzz cases, and all 11 edge-case files.
- **Failed / Blockers:** None.
- **Next 3 Actions:**
  1. Run `context-sync` and `ml-experiment-runner` pre-flight check (CUDA, RTX 4050 VRAM) + mandatory 1-epoch synchronous smoke test (`scripts/train_transformer.py --smoke-test`).
  2. Train primary character transformer (`ctx=256`, ~1.8–2.5M params) and ablation transformer (`ctx=64`, matched architecture/hyperparameters) on RTX 4050 GPU, selecting best checkpoints strictly by `val_bpc`.
  3. Verify Gate `G3` determinism (`scripts/verify_determinism.py`: 5/5 separate-process decodes + 10,000-position quantized frequency parity) and `>= 5,000` Hypothesis fuzz cases.

## M4: Character Transformer (2026-12-06)
- **Done:**
  - Implemented from-scratch RoPE decoder-only `CharTransformerLM`, deterministic CPU `float32` KV-cached `TransformerPredictor`, and optional log-linear `MixturePredictor` (`urducomp/transformer.py`, `urducomp/mixture.py`), integrated into `urducomp/cli.py`.
  - Trained matched `1,840,512`-parameter (`4` layers, `d_model=192`, `4` heads, `d_ff=768`, `dropout=0.05`) transformers strictly from scratch on RTX 4050 GPU (`12 epochs x 2,000 steps`, `batch=128`, `lr=1.5e-3`):
    - `ctx=256` (`models/transformer_ctx256.pt`, `7.3 MB`): `best_val_bpc = 1.58708` (`results/train_ctx256.json`), > 26% improvement over adaptive n-gram (`2.1562 bpc` on `val_combined.txt`, `2.1122 bpc` on `val_news.txt`) and ahead of primed `k5` (`1.8951 bpc`).
    - `ctx=64` ablation (`models/transformer_ctx64.pt`, `7.3 MB`): `best_val_bpc = 1.78579` (`results/train_ctx64.json`).
  - Verified Gate `G3` (`results/determinism_check.json`, `results/determinism_check_ctx64.json`): `100.0%` exact integer frequency table parity over `10,000` positions and `5/5` fresh subprocess decodes SHA-256 matching across 4 test/edge-case files.
  - Verified `44/44` edge-case round-trips (`results/m4_edge_cases.json`), fixed CLI metadata resolution for `mixture` (`urducomp/cli.py`), and confirmed `30 passed` (`96%` coverage) with clean `ruff check` & `ruff format --check`.
- **Failed / Blockers:** None (Gate `G1` awaits full held-out `test` split round-trip evaluation in M5).
- **Next 3 Actions:**
  1. Run `context-sync` + `benchmark-and-report`, ensure `Makefile` matches benchmark CLI flags (`--include-mixture`), and run `scripts/benchmark.py` on held-out `data/processed/test/` + `data/edge_cases/`.
  2. Generate publication plots under `docs/figures/` via `scripts/plot_results.py`.
  3. Complete M5 `gate-audit` (`G1`–`G4` all PASS) & `milestone-checkpoint` commit.
