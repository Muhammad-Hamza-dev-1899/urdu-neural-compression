# Project Progress — UrduComp

## Active Milestone
**M9: zstd baseline & attention analysis** (completed — gates 4/4; report is DRAFT v3).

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

## M5: Evaluation & Ablation (2026-12-06)
- **Done:**
  - Executed `scripts/benchmark.py --include-mixture --workers 6` across all `4` held-out test files x `13` methods (`52/52` SHA-256 matches, max coder overhead `0.0006%`) and `11` edge cases x `5` models (`55/55` SHA-256 matches).
  - Key `test_combined.txt` (`4.51 MB`, `2,552,241` chars) results (`results/benchmark_test.json`):
    - Classical: `gzip -9` `3.4197 bpc` (`4.13x`), `bzip2 -9` `2.3823 bpc` (`5.93x`), `xz -9e` `2.3573 bpc` (`5.99x`).
    - Adaptive Witten-Bell `k=1..6`: `3.7287 -> 3.0943 -> 2.5173 -> 2.2064 -> 2.0759 -> 2.0443 bpc` (`6.91x`); optional `ngram_primed_k5`: `1.8936 bpc` (`7.46x`).
    - Transformer: `ctx=64` `1.5979 bpc` (`8.84x`), `ctx=256` **`1.4624 bpc`** (`9.66x`, 28.5% better than `ngram_k6`), optional `mixture_ctx256` `1.4629 bpc` (`9.65x`, `1.4831` vs `1.4868` on `test_wiki_1.txt`).
  - Computed fair weight + breakeven table (`results/fair_comparison.json`), ablations (`results/ablations.json`), and generated 5 crisp PNG plots under `docs/figures/` via `scripts/plot_results.py`.
  - Achieved **4/4 Gates PASS** (`G1`–`G4`) and `80/100` in `EVAL.md`.
- **Failed / Blockers:** None.
- **Next 3 Actions:**
  1. Run `scripts/demo.py` end-to-end and verify `SHA-256 match ✔` output.
  2. Author full `README.md` and `docs/REPORT.md` (with proposal sections, ethics/not-encryption note, results/ablation/fair-cost tables, and embedded figures).
  3. Run `scripts/verify_report.py` (0 numeric mismatches against `results/*.json`) and complete M6 `milestone-checkpoint`.

## M6: Demo, Docs & Final Report (2026-12-06)
- **Done:**
  - Verified live `.venv/bin/python scripts/demo.py` side-by-side output (`SHA-256 match ✔` across all 7 baselines/models on sample Urdu text).
  - Authored complete [README.md](../../README.md) (setup, CLI quickstart, demo, corpus prep, training, `make reproduce`, summary table) and [docs/REPORT.md](../REPORT.md) (all proposal sections, ethics & "compression is not encryption" notice, corpus splits, held-out results, ablations, fair cost/breakeven analysis, determinism audit, limitations, future work, embedded plots).
  - Executed `scripts/verify_report.py`: confirmed 0 mismatches between `docs/REPORT.md` / `README.md` numeric tables and `results/*.json`.
  - Executed `.venv/bin/pytest --cov=urducomp`: `30 passed` (`96%` coverage) with clean `ruff check .` & `ruff format --check .`.
- **Failed / Blockers:** None.
- **Next 3 Actions:**
  1. Perform clean-clone verification (`git clone . .verify_clone`) inside workspace, create fresh `.venv`, install `requirements.txt` + package, and run `pytest` and `make reproduce`.
  2. Independently run full `gate-audit` (`G1`–`G4`), verify `scripts/verify_report.py`, and remove temporary `.verify_clone`.
  3. Record final M7 score (`100/100`, all `4/4` gates PASS) in `EVAL.md` and `PROGRESS.md`, and create final M7 commit.

## M7: Final Clean-Clone Verification & Audit (2026-12-06)
- **Done:**
  - Verified clean repository clone (`git clone . .verify_clone`) -> fresh `.venv` (`pip install -r requirements.txt && pip install --no-deps -e .`) -> `make lint` (`All checks passed!`) -> `make test` (`30 passed`, `96%` coverage).
  - Updated `scripts/verify_report.py` (`cd0e1ad`) so speed (`KB/s`) and RAM (`MB`) runtime telemetry tolerate bounded execution variance across runs/machines while keeping strict exact equality for all deterministic columns (`compressed_bytes`, `bpc`, `ratio`, `fair_comparison`, `data_stats`, `ablations`).
  - Re-ran end-to-end clean-clone `make lint && make test && make reproduce && make demo` on commit `cd0e1ad`: exited `0`, regenerated splits matched `data/SPLITS.sha256`, `52/52` held-out benchmark rows + `fair_comparison.json` + `data_stats.json` reproduced identically against committed `results/`, `verify_determinism.py` passed (`100.0%`, `5/5`), `verify_report.py` passed (`0` mismatches), and `make demo` verified `7/7` `SHA-256 match ✔`.
  - Removed temporary `.verify_clone/` and ran final main-workspace gate audit (`G1`–`G4` PASS), `.venv/bin/pytest --cov=urducomp` (`30 passed`, `96%` coverage), and `ruff check . && ruff format --check .` clean.
- **Failed / Blockers:** None. Project DONE (`4/4` Gates PASS, `100/100`).
- **Next 3 Actions:** None — all milestones M0–M7 complete.

## M8: Independent Review & Extensions (2026-12-10)
- **Done:**
  - Independent review of M0–M7 ([docs/REVIEW.md](REVIEW.md)): re-ran `pytest` (30 passed, 96%), `ruff`, `sha256sum -c data/SPLITS.sha256` (10/10), banned-import grep (0). 12 findings recorded; key ones: the n-gram escape is PPM-D (`discount=0.5`), not Witten-Bell; the scalar mixture gradient omits the log-partition term; the report's `w = 0.85` and "32-bit flush" are inaccurate; the int8 sizes were projections; cross-machine determinism is not guaranteed.
  - Extensions: online-learning transformer (`urducomp/adaptive.py`), gated product-of-experts mixture with the exact gradient (`urducomp/mixture.py`, `mode="gated"`; scalar mode verified byte-identical to M5), per-row int8 weights (`urducomp/quantize.py`; `7,644,421` B -> `1,896,807` B, 4.03x), parallel block coding (`urducomp/parallel.py`, CLI `--chunk-size/--jobs`), picklable predictor specs (`urducomp/factory.py`), interactive surprisal page (`docs/surprisal.html`).
  - Validation-only tuning (`results/tuning/`): selected online Adam lr `3e-5` + gated mixing lr `0.005` -> `1.56175` vs static `1.62558` val bpc (3.93% gain); lr `1e-3` diverges (`2.30584`).
  - Escape ablation (`results/ngram_smoothing_ablation.json`): PPM-D `2.1779` vs Witten-Bell `2.2016` val bpc -> PPM-D kept and now named correctly.
  - `pytest --cov=urducomp`: 50 passed, 97% coverage; `ruff check` and `ruff format --check` clean; `verify_report.py` passes on the v2 draft report.
- **Held-out test** (`results/extensions_test.jsonl`, 12/12 SHA-256 OK; `results/extensions_summary.json`): gated mixture `1.4571` bpc (−0.52% vs static `1.4647`), online + gated `1.4593` (−0.37% overall, −1.92% on `test_wiki_1`, +0.21–0.35% on news), online alone `1.4609`, int8 `1.4656` (+0.06%). Validation gains (3.93%) only partly transferred, and this is reported honestly; no re-selection on test.
- **Cost:** int8 cuts the breakeven vs `bzip2 -9` from 111.3 MB to 28.7 MB of text. Parallel coding (`results/chunked_speed.json`, 10 workers): 7.01× faster compression at 256 KB chunks with no bpc loss (1.4639).
- **Checks:** `pytest --cov=urducomp` 50 passed, 97%; `ruff` clean; `sha256sum -c data/SPLITS.sha256` 10/10; banned-import grep 0; `verify_report.py` passed.

## M9: zstd Baseline & Attention Analysis (2026-12-15)
- **Done:**
  - Added `zstd -22` (`zstd --ultra -22 -T1`, v1.5.7) to `scripts/baselines.py`, `scripts/benchmark.py`, `scripts/demo.py` and the figures. New `benchmark.py --only-methods` merges rows without rerunning the others; the 52 earlier rows are unchanged. Result on `test_combined.txt`: `2.3973` bpc (`764,800` B), 4/4 files SHA-256 OK; the transformer (`1.4624`) needs 39.0% fewer bits.
  - Added `scripts/analyze_attention.py`, `scripts/plot_attention.py` and `make attention`: entropy, mean distance, word-boundary and diacritic lift against a distance-matched null, and effective rank of `W_Q W_K^T` for all 16 heads, on the full validation split (`results/attention_analysis.json`, 1,847,232 queries).
  - Findings: 5/16 heads track word boundaries; 8/16 meet the rule for diacritics on limited evidence (2,223 marks, none in news); effective rank 24.04–26.85 in layer 0 vs 38.01–44.33 in layers 1–3 (random reference 44.75, maximum 48).
- **Checks:** `pytest --cov=urducomp` 62 passed, 97%; `ruff` clean; `sha256sum -c data/SPLITS.sha256` 10/10; banned-import grep 0; `verify_report.py` passed. No change to `urducomp/` or to any model.
- **Not done:** head ablation (how much each head matters for bpc); a rare-character control for the diacritic result.
