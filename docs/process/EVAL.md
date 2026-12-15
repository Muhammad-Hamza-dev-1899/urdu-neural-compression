# Evaluation Matrix — Learned Lossless Compression for Urdu Text

**DONE Rule:** All four Gates (`G1`–`G4`) must be `PASS`, total weighted score `>= 90/100`, and no criterion below half of its weight.

---

## M0 Checkpoint (2026-12-05)

| #  | Criterion | Status | Score | Weight | Evidence |
|----|-----------|--------|-------|--------|----------|
| G1 | Losslessness | FAIL | 0 | GATE | Pending M2/M3/M4 (`urducomp` codec not yet implemented) |
| G2 | From-scratch rule | PASS | 0 | GATE | `grep -rnE ... urducomp/` returned 0 matches; no banned packages in `pyproject.toml` or `requirements.txt` |
| G3 | Determinism | FAIL | 0 | GATE | Pending M4 (`urducomp/transformer.py` not yet implemented) |
| G4 | No test leakage | FAIL | 0 | GATE | Pending M1 (`data/SPLITS.sha256` and splits not yet created) |
| 1 | Coder efficiency | FAIL | 0 | 10 | Pending M2 |
| 2 | n-gram beats classical | FAIL | 0 | 15 | Pending M3 |
| 3 | Transformer quality | FAIL | 0 | 20 | Pending M4 |
| 4 | Full evaluation table | FAIL | 0 | 10 | Pending M5 |
| 5 | Ablations | FAIL | 0 | 10 | Pending M5 |
| 6 | Tests and code quality | FAIL | 0 | 10 | M0 skeleton passes `.venv/bin/pytest --cov=urducomp` (4 passed, 100% cov) and `ruff check .` (0 errors); full codec modules pending M2–M4 |
| 7 | CLI and demo | FAIL | 0 | 10 | Pending M3/M6 |
| 8 | Reproducibility | FAIL | 0 | 5 | Environment verified in `results/env_check.json`; full pipeline pending M6/M7 |
| 9 | Report and docs | FAIL | 0 | 10 | `PLAN.md`, `PROGRESS.md`, `EVAL.md`, `README.md` stub created; full docs pending M6 |

Total Score: 0/100

---

## M1 Checkpoint (2026-12-05)

| #  | Criterion | Status | Score | Weight | Evidence |
|----|-----------|--------|-------|--------|----------|
| G1 | Losslessness | FAIL | 0 | GATE | Baselines (`gzip`, `bzip2`, `xz`) verified SHA-256 on all val/test (`results/baselines.json`); `urducomp` codec checkpoint pending M2–M4 |
| G2 | From-scratch rule | PASS | 0 | GATE | `grep -rnE ... urducomp/` returned 0 matches; no banned packages in `pyproject.toml` / `requirements.txt` |
| G3 | Determinism | FAIL | 0 | GATE | Pending M4 (`urducomp/transformer.py` training & verification) |
| G4 | No test leakage | PASS | 0 | GATE | `sha256sum -c data/SPLITS.sha256` = 10/10 OK; `grep -rn "processed/test" urducomp/ scripts/` shows zero training/vocab/tuning reads |
| 1 | Coder efficiency | FAIL | 0 | 10 | Pending M2 checkpoint |
| 2 | n-gram beats classical | FAIL | 0 | 15 | Classical baselines recorded in `results/baselines.json` (`test_combined`: `bzip2 -9` 2.3823 bpc, `xz -9e` 2.3573 bpc); n-gram pending M3 |
| 3 | Transformer quality | FAIL | 0 | 20 | Pending M4 |
| 4 | Full evaluation table | FAIL | 0 | 10 | Pending M5 |
| 5 | Ablations | FAIL | 0 | 10 | Pending M5 |
| 6 | Tests and code quality | FAIL | 0 | 10 | `.venv/bin/pytest --cov=urducomp` green & `ruff check .` clean; full codec/script verification ongoing M2–M5 |
| 7 | CLI and demo | FAIL | 0 | 10 | Pending M3/M6 |
| 8 | Reproducibility | FAIL | 0 | 5 | `data/SOURCES.md` + `data/SPLITS.sha256` + deterministic `scripts/prepare_data.py`; full `make reproduce` pending M6/M7 |
| 9 | Report and docs | FAIL | 0 | 10 | `data/SOURCES.md` complete; full `README.md` + `docs/REPORT.md` pending M6 |

Total Score: 0/100

---

## M2 Checkpoint (2026-12-05)

| #  | Criterion | Status | Score | Weight | Evidence |
|----|-----------|--------|-------|--------|----------|
| G1 | Losslessness | FAIL | 0 | GATE | Order-0 SHA-256 matches on `val_combined.txt`, all 11 `data/edge_cases/`, and 5,000 Hypothesis fuzz cases (`tests/test_coder.py`, `results/m2_coder_check.json`); full M3/M4 test-split verification pending |
| G2 | From-scratch rule | PASS | 0 | GATE | `grep -rnE ... urducomp/` returned 0 matches; no pretrained/compression libs |
| G3 | Determinism | FAIL | 0 | GATE | `quantize_probs` deterministic; full M4 transformer 5x separate-process verification pending |
| G4 | No test leakage | PASS | 0 | GATE | `sha256sum -c data/SPLITS.sha256` = 10/10 OK; `models/vocab.json` built strictly from `train_combined.txt` |
| 1 | Coder efficiency | PASS | 10 | 10 | `results/m2_coder_check.json` (`1,059,134 B` vs `1,059,133.059 B` ideal, rel err `1e-6`) & `tests/test_coder.py` (`< 0.1%` on 50k symbols) |
| 2 | n-gram beats classical | FAIL | 0 | 15 | Pending M3 checkpoint |
| 3 | Transformer quality | FAIL | 0 | 20 | Pending M4 |
| 4 | Full evaluation table | FAIL | 0 | 10 | Pending M5 |
| 5 | Ablations | FAIL | 0 | 10 | Pending M5 |
| 6 | Tests and code quality | FAIL | 0 | 10 | `pytest` green & `ruff check .` clean; full M2–M4 checkpoint scoring ongoing |
| 7 | CLI and demo | FAIL | 0 | 10 | Pending M3/M6 |
| 8 | Reproducibility | FAIL | 0 | 5 | Pending M6/M7 |
| 9 | Report and docs | FAIL | 0 | 10 | Pending M6 |

Total Score: 10/100

---

## M3 Checkpoint (2026-12-05)

| #  | Criterion | Status | Score | Weight | Evidence |
|----|-----------|--------|-------|--------|----------|
| G1 | Losslessness | FAIL | 0 | GATE | `order0` + `ngram` SHA-256 verified on `val_news`, `val_wiki`, all 11 edge cases, and 10,000 Hypothesis fuzz cases (`tests/test_coder.py`, `tests/test_ngram_cli.py`); `transformer` + held-out `test` pending M4/M5 |
| G2 | From-scratch rule | PASS | 0 | GATE | `grep -rnE ... urducomp/` returned 0 matches; no banned packages |
| G3 | Determinism | FAIL | 0 | GATE | Pending M4 (`transformer` training & 5x subprocess check) |
| G4 | No test leakage | PASS | 0 | GATE | `sha256sum -c data/SPLITS.sha256` = 10/10 OK; zero `test` reads in training/vocab/priming |
| 1 | Coder efficiency | PASS | 10 | 10 | `results/m3_val_ngram.json` (`rel_err <= 2e-6`, `< 0.5%` on every order `1..6` and `primed_k5`) |
| 2 | n-gram beats classical | FAIL | 0 | 15 | Beats `bzip2 -9` and `xz -9e` on `val_news` (`2.1122` vs `2.4229`/`2.4700` bpc) & `val_wiki` (`2.2651` vs `2.4932`/`2.5988`); held-out `test` verification pending M5 |
| 3 | Transformer quality | FAIL | 0 | 20 | Pending M4/M5 |
| 4 | Full evaluation table | FAIL | 0 | 10 | Pending M5 |
| 5 | Ablations | FAIL | 0 | 10 | Pending M5 |
| 6 | Tests and code quality | FAIL | 0 | 10 | M0–M3 suite passes (21 passed, M0–M3 modules 80%–97% coverage, `ruff check .` clean); full suite check after M4 |
| 7 | CLI and demo | PASS (PARTIAL) | 5 | 10 | `urducomp compress/decompress` verified end-to-end for `order0` and `ngram` (`task-509`, `tests/test_ngram_cli.py`); `transformer` CLI + `demo.py` pending M4/M6 |
| 8 | Reproducibility | FAIL | 0 | 5 | Pending M6/M7 |
| 9 | Report and docs | FAIL | 0 | 10 | Pending M6 |

Total Score: 15/100

---

## M4 Checkpoint (2026-12-06)

| #  | Criterion | Status | Score | Weight | Evidence |
|----|-----------|--------|-------|--------|----------|
| G1 | Losslessness | FAIL | 0 | GATE | `order0`, `ngram_k5`, `transformer_ctx64`, `transformer_ctx256` pass 44/44 edge cases (`results/m4_edge_cases.json`), `val_news`/`val_combined`, and 15,000 Hypothesis fuzz cases (`tests/test_coder.py`, `tests/test_ngram_cli.py`, `tests/test_transformer.py`); held-out `test` split round-trip sweep pending M5 |
| G2 | From-scratch rule | PASS | 0 | GATE | `grep -rnE ... urducomp/` returned 0 matches; 0 pretrained references in `scripts/`, `pyproject.toml`, `requirements.txt` |
| G3 | Determinism | PASS | 0 | GATE | `enforce_cpu_determinism()` (`torch.set_num_threads(1)`, `torch.use_deterministic_algorithms(True)`, CPU `float32`, `eval()`): `results/determinism_check.json` & `results/determinism_check_ctx64.json` show `100.0%` exact parity across `10,000` positions and `5/5` fresh subprocess decodes matching SHA-256 on 4 files |
| G4 | No test leakage | PASS | 0 | GATE | `sha256sum -c data/SPLITS.sha256` = 10/10 `OK`; zero `processed/test` reads during vocab building, training, or checkpoint selection |
| 1 | Coder efficiency | PASS | 10 | 10 | Order-0 `1e-6` rel err (`results/m2_coder_check.json`); n-gram `<= 2e-6` (`results/m3_val_ngram.json`); shared `quantize_probs` (`sum <= 65536`) |
| 2 | n-gram beats classical | FAIL | 0 | 15 | Beats classical on `val_news` (`2.1122` vs `2.4229`/`2.4700` bpc) & `val_wiki`; held-out `test` verification pending M5 |
| 3 | Transformer quality | PASS | 20 | 20 | `models/transformer_ctx256.pt` (`1,840,512` params, from-scratch RoPE transformer, 12 epochs GPU) achieved `best_val_bpc = 1.58708` (`results/train_ctx256.json`), beating adaptive n-gram (`val_combined` `2.1562`, `val_news` `2.1122`) and primed `k5` (`1.8951`); `ctx=64` ablation achieved `1.78579` (`results/train_ctx64.json`) |
| 4 | Full evaluation table | FAIL | 0 | 10 | Pending M5 |
| 5 | Ablations | FAIL | 0 | 10 | `ctx=64` (`1.78579` val bpc) & `ctx=256` (`1.58708` val bpc) trained identically (`1,840,512` params); held-out `test` n-gram `k=1..6` and `ctx=64 vs 256` evaluation pending M5 |
| 6 | Tests and code quality | PASS | 10 | 10 | `.venv/bin/pytest --cov=urducomp`: `30 passed`, `96%` coverage; `ruff check .` & `ruff format --check .` clean (0 issues) |
| 7 | CLI and demo | PASS (PARTIAL) | 5 | 10 | `urducomp compress/decompress` supports `order0`, `ngram`, `transformer`, `mixture` (with model-hash check); `scripts/demo.py` verification pending M6 |
| 8 | Reproducibility | FAIL | 0 | 5 | Pending M6/M7 |
| 9 | Report and docs | FAIL | 0 | 10 | Pending M6 |

Total Score: 45/100

---

## M5 Checkpoint (2026-12-06)

| #  | Criterion | Status | Score | Weight | Evidence |
|----|-----------|--------|-------|--------|----------|
| G1 | Losslessness | PASS | 0 | GATE | `52/52` held-out test runs (`4` files x `13` methods in `results/benchmark_test.json`) + `55/55` edge cases (`11` files x `5` models in `results/edge_case_roundtrips.json`) + `15,000` Hypothesis fuzz cases (`pytest`) all match SHA-256 |
| G2 | From-scratch rule | PASS | 0 | GATE | `grep -rnE ... urducomp/` = 0 matches (`G2_0_MATCHES_OK`); 0 pretrained weights/tokenizers anywhere |
| G3 | Determinism | PASS | 0 | GATE | `results/determinism_check.json` & `results/determinism_check_ctx64.json` (`100.0%` over `10,000` positions; `5/5` fresh subprocess SHA-256 matches on 4 files) |
| G4 | No test leakage | PASS | 0 | GATE | `sha256sum -c data/SPLITS.sha256` = 10/10 `OK`; `grep -rn "processed/test" urducomp/ scripts/` shows zero training/vocab/priming reads |
| 1 | Coder efficiency | PASS | 10 | 10 | `max coder_overhead_pct = 0.0006%` (`<< 0.5%`) across all held-out `test` runs (`results/benchmark_test.json`) |
| 2 | n-gram beats classical | PASS | 15 | 15 | On `test_combined.txt`: `ngram_k5` = `2.0759 bpc`, `ngram_k6` = `2.0443 bpc` vs `bzip2 -9` = `2.3823 bpc`, `xz -9e` = `2.3573 bpc` (`results/benchmark_test.json`) |
| 3 | Transformer quality | PASS | 20 | 20 | On `test_combined.txt`: `transformer_ctx256` = `1.4624 bpc` (`9.66x`), 28.5% lower than best adaptive `ngram_k6` (`2.0443 bpc`) and ahead of `ngram_primed_k5` (`1.8936 bpc`), exceeding `>= 10%` stretch target |
| 4 | Full evaluation table | PASS | 10 | 10 | Full `52`-row table + fair weight/breakeven analysis saved to `results/benchmark_test.json`, `results/benchmark_test.csv`, `results/fair_comparison.json` |
| 5 | Ablations | PASS | 10 | 10 | Order `k=1..6` (`3.7287` to `2.0443 bpc`) and context `64 vs 256` (`1.5979 vs 1.4624 bpc`) saved in `results/ablations.json`; 5 PNG figures generated in `docs/figures/` |
| 6 | Tests and code quality | PASS | 10 | 10 | `.venv/bin/pytest --cov=urducomp`: `30 passed`, `96%` coverage; `ruff check .` & `ruff format --check .` clean |
| 7 | CLI and demo | PASS (PARTIAL) | 5 | 10 | CLI verified end-to-end; `scripts/demo.py` live execution pending M6 |
| 8 | Reproducibility | FAIL | 0 | 5 | Pending M6/M7 clean-clone `make reproduce` verification |
| 9 | Report and docs | FAIL | 0 | 10 | `README.md` & `docs/REPORT.md` pending M6 |

Total Score: 80/100

---

## M6 Checkpoint (2026-12-06)

| #  | Criterion | Status | Score | Weight | Evidence |
|----|-----------|--------|-------|--------|----------|
| G1 | Losslessness | PASS | 0 | GATE | `52/52` held-out test (`results/benchmark_test.json`) + `55/55` edge cases (`results/edge_case_roundtrips.json`) + `15,000` Hypothesis fuzz cases (`pytest`) + live `scripts/demo.py` (`7/7` match) |
| G2 | From-scratch rule | PASS | 0 | GATE | `grep -rnE ... urducomp/` = 0 matches; zero pretrained weights/tokenizers/compression libs |
| G3 | Determinism | PASS | 0 | GATE | `results/determinism_check.json` & `results/determinism_check_ctx64.json` (`100.0%` over `10,000` positions; `5/5` subprocess decodes) |
| G4 | No test leakage | PASS | 0 | GATE | `sha256sum -c data/SPLITS.sha256` = 10/10 `OK`; zero `processed/test` reads in training/vocab/priming |
| 1 | Coder efficiency | PASS | 10 | 10 | `max coder_overhead_pct = 0.0006%` (`results/benchmark_test.json`) |
| 2 | n-gram beats classical | PASS | 15 | 15 | `ngram_k6` = `2.0443 bpc`, `ngram_k5` = `2.0759 bpc` vs `bzip2 -9` = `2.3823 bpc`, `xz -9e` = `2.3573 bpc` (`test_combined.txt`) |
| 3 | Transformer quality | PASS | 20 | 20 | `transformer_ctx256` = `1.4624 bpc` (`9.66x`), 28.5% lower than `ngram_k6` (`2.0443 bpc`), beating `ngram_primed_k5` (`1.8936 bpc`) |
| 4 | Full evaluation table | PASS | 10 | 10 | `results/benchmark_test.json`, `results/benchmark_test.csv`, `results/fair_comparison.json` |
| 5 | Ablations | PASS | 10 | 10 | `results/ablations.json` (`ngram k=1..6`, `transformer ctx 64 vs 256`) + `docs/figures/*.png` |
| 6 | Tests and code quality | PASS | 10 | 10 | `.venv/bin/pytest --cov=urducomp`: `30 passed`, `96%` coverage; `ruff check .` & `ruff format --check .` clean |
| 7 | CLI and demo | PASS | 10 | 10 | End-to-end `urducomp` CLI verified (`tests/test_ngram_cli.py`, `tests/test_scripts_and_coverage.py`) + `.venv/bin/python scripts/demo.py` verified (`SHA-256 match ✔` for all 7 methods) |
| 8 | Reproducibility | FAIL | 0 | 5 | `Makefile` `reproduce` target ready; clean-clone + fresh venv + `pytest` + `make reproduce` audit pending M7 |
| 9 | Report and docs | PASS | 10 | 10 | Complete `README.md` & `docs/REPORT.md` (proposal sections, not-encryption notice, figures, ablations, cost analysis); `.venv/bin/python scripts/verify_report.py` passed (`0` mismatches vs `results/*.json`) |

Total Score: 95/100

---

## M7 Checkpoint (2026-12-06)

| #  | Criterion | Status | Score | Weight | Evidence |
|----|-----------|--------|-------|--------|----------|
| G1 | Losslessness | PASS | 0 | GATE | `52/52` held-out test (`results/benchmark_test.json`) + `55/55` edge cases (`results/edge_case_roundtrips.json`) + `15,000` Hypothesis fuzz cases (`30 passed`) + `7/7` live `scripts/demo.py` match SHA-256 |
| G2 | From-scratch rule | PASS | 0 | GATE | `grep -rnE ... urducomp/` returned 0 matches (`G2_0_MATCHES_OK`); 0 pretrained weights/tokenizers or compression libraries |
| G3 | Determinism | PASS | 0 | GATE | `results/determinism_check.json` & `results/determinism_check_ctx64.json` (`100.0%` over `10,000` positions; `5/5` fresh subprocess decodes SHA-256 match); reproduced identically in clean clone |
| G4 | No test leakage | PASS | 0 | GATE | `sha256sum -c data/SPLITS.sha256` = 10/10 `OK`; regenerated clean-clone splits match frozen hashes; zero `processed/test` reads in training/vocab/priming |
| 1 | Coder efficiency | PASS | 10 | 10 | `max coder_overhead_pct = 0.0006%` (`<= 0.5%`) across all held-out `test` runs (`results/benchmark_test.json`) |
| 2 | n-gram beats classical | PASS | 15 | 15 | `ngram_k6` = `2.0443 bpc`, `ngram_k5` = `2.0759 bpc` vs `bzip2 -9` = `2.3823 bpc`, `xz -9e` = `2.3573 bpc` (`test_combined.txt`) |
| 3 | Transformer quality | PASS | 20 | 20 | `transformer_ctx256` = `1.4624 bpc` (`9.66x`), 28.5% lower than `ngram_k6` (`2.0443 bpc`) and ahead of `ngram_primed_k5` (`1.8936 bpc`), clearing `>= 10%` stretch target |
| 4 | Full evaluation table | PASS | 10 | 10 | `results/benchmark_test.json`, `results/benchmark_test.csv`, `results/fair_comparison.json` |
| 5 | Ablations | PASS | 10 | 10 | `results/ablations.json` (`ngram k=1..6`, `transformer ctx 64 vs 256`) + 5 PNG plots in `docs/figures/` |
| 6 | Tests and code quality | PASS | 10 | 10 | `.venv/bin/pytest --cov=urducomp`: `30 passed`, `96%` coverage; `ruff check .` & `ruff format --check .` clean (`35 files`) |
| 7 | CLI and demo | PASS | 10 | 10 | `urducomp compress/decompress` CLI verified for `order0`, `ngram`, `transformer`, `mixture`; `scripts/demo.py` verified (`SHA-256 match ✔` across 7 methods) |
| 8 | Reproducibility | PASS | 5 | 5 | Clean clone `git clone . .verify_clone` -> fresh venv -> `make lint && make test` (`30 passed`, `96%`) -> `make reproduce` (`SPLITS.sha256` match, `52/52` held-out deterministic byte/bpc/ratio match, `verify_report.py` 0 mismatches) -> `make demo` exited `0` |
| 9 | Report and docs | PASS | 10 | 10 | `README.md` & `docs/REPORT.md` complete; `scripts/verify_report.py` passed (`0` mismatches vs `results/*.json`) |

Total Score: 100/100

## M8 Checkpoint (2026-12-11): Independent review & extensions

Self-assessed against the same rubric (see [docs/REVIEW.md](REVIEW.md) R12 on self-scoring). The M7 inaccuracies found in the review (R1–R5, R11) are corrected in `docs/REPORT.md` v2.

| #  | Criterion | Status | Score | Weight | Evidence |
|----|-----------|--------|-------|--------|----------|
| G1 | Losslessness | PASS | 0 | GATE | M7 evidence plus `12/12` held-out extension runs (`results/extensions_test.jsonl`, `sha256_match: true`), `2/2` parallel-chunk round trips on `test_combined.txt` (`results/chunked_speed.json`), cross-process CLI round trips for `adaptive`, `mixture_gated` (int8) and `--chunk-size` in `tests/test_extensions.py` |
| G2 | From-scratch rule | PASS | 0 | GATE | Banned-import grep over `urducomp/` (incl. `adaptive.py`, `quantize.py`, `parallel.py`, `factory.py`) = `0` matches; int8 weights derived from the project's own checkpoint (`scripts/quantize_model.py`) |
| G3 | Determinism | PASS | 0 | GATE | Online-learning decoder replays every Adam step bit-exactly (fresh subprocess decodes in `tests/test_extensions.py`; `12/12` held-out runs); M7 determinism evidence unchanged |
| G4 | No test leakage | PASS | 0 | GATE | `sha256sum -c data/SPLITS.sha256` = 10/10 `OK`; all extension hyper-parameters selected on `data/processed/val` (`results/tuning/`); `scripts/tune_online.py` refuses `processed/test`; the held-out run was executed once after selection, and no re-selection on test |
| 1 | Coder efficiency | PASS | 10 | 10 | Unchanged coder; M7 evidence (`0.0006%` max overhead) |
| 2 | n-gram beats classical | PASS | 15 | 15 | `ngram_k6` `2.1249` test-set-total bpc vs `bzip2 -9` `2.3994`, `xz -9e` `2.4836` (`results/extensions_summary.json`); escape estimator now correctly named PPM-D and justified by `results/ngram_smoothing_ablation.json` (PPM-D `2.1779` vs Witten-Bell `2.2016` val bpc) |
| 3 | Transformer quality | PASS | 20 | 20 | Best held-out model `mixture_gated_ctx256` `1.4571` bpc (`−0.52%` vs static `1.4647`; `−1.55%` on `test_wiki_1`); selected `mixture_gated_adaptive_ctx256` `1.4593` (`−1.92%` on `test_wiki_1`) |
| 4 | Full evaluation table | PASS | 10 | 10 | `results/extensions_summary.json` (test totals, per-file gains, breakeven incl. int8 `28.7 MB` vs fp32 `111.3 MB`) |
| 5 | Ablations | PASS | 10 | 10 | Online-learning LR/scope grid and mixing-LR grid (`results/tuning/`), escape-estimator ablation, int8 vs fp32, chunk size 64 KB vs 256 KB; 3 new figures `docs/figures/ext_*.png` |
| 6 | Tests and code quality | PASS | 10 | 10 | `.venv/bin/pytest --cov=urducomp`: `50 passed`, `97%` coverage; `ruff check .` & `ruff format --check .` clean (`50 files`) |
| 7 | CLI and demo | PASS | 10 | 10 | New CLI models `adaptive`, `mixture_gated`, flags `--lr`, `--chunk-size`, `--jobs`; interactive `docs/surprisal.html` |
| 8 | Reproducibility | PASS | 5 | 5 | `make extensions` reruns quantisation, ablation, held-out benchmark (`--skip-done`), speed test, summary, figures, surprisal page and `verify_report.py` |
| 9 | Report and docs | PASS | 10 | 10 | `docs/REPORT.md` DRAFT v2, `docs/REVIEW.md`, README v2 section; `scripts/verify_report.py` passed (`0` mismatches vs `results/*.json`) |

Total Score: 100/100 (self-assessed)

## M9 Addendum (2026-12-15): zstd baseline & attention analysis

No codec or model change, so the M8 gates and scores stand. New evidence:

| Item | Evidence |
|------|----------|
| G1 Losslessness | `4/4` `zstd -22` held-out runs match SHA-256 (`results/benchmark_test.json`, now 56 rows) |
| G4 No test leakage | `sha256sum -c data/SPLITS.sha256` = 10/10 `OK`; `scripts/analyze_attention.py` reads validation text only and refuses `processed/test` |
| 4 Full evaluation table | `zstd -22` = `2.3973 bpc` on `test_combined.txt` vs transformer `1.4624 bpc` |
| 6 Tests and code quality | `62 passed`, `97%` coverage; `ruff check .` & `ruff format --check .` clean (`53 files`) |
| 9 Report and docs | `docs/REPORT.md` DRAFT v3 §8.4, `docs/figures/attention_heads.png`, `docs/figures/attention_qk_spectrum.png`; `scripts/verify_report.py` passed |
