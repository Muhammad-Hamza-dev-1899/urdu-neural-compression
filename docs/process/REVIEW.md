# Independent Review of the M0–M7 Implementation

**Reviewer:** Claude Code (independent pass over the work produced by the Antigravity agent)
**Date:** 2026-12-10
**Scope:** `urducomp/`, `scripts/`, `tests/`, `results/`, `docs/REPORT.md`, `README.md`, `EVAL.md`

Before reading any summary, the reviewer re-ran the objective checks:

| Check | Command | Result |
|---|---|---|
| Unit + property tests | `.venv/bin/pytest --cov=urducomp` | 30 passed, 96% coverage |
| Lint / format | `ruff check . && ruff format --check .` | clean |
| Frozen splits (G4) | `sha256sum -c data/SPLITS.sha256` | 10/10 OK |
| Banned imports in `urducomp/` (G2) | recursive `grep` | 0 matches |
| Determinism record (G3) | `results/determinism_check*.json` | 100% table parity, 5/5 subprocess decodes |

**Verdict:** the core claims hold up. The arithmetic coder, vocabulary and escape mechanism,
container, n-gram model, and transformer pipeline are correct, well tested, and
reproducible. Every number in the held-out table traces back to a saved JSON file. The
issues below are about accuracy of description, weak spots in method, and limits that the
report understates. None of them breaks losslessness.

---

## What is strong

1. **Coder correctness and efficiency.** The 32-bit integer coder with E1/E2/E3 scaling is
   textbook-correct. Measured overhead is ≤ 0.0006% above the ideal code length on every
   held-out run.
2. **Byte-exact handling of arbitrary input.** Using `surrogateescape` plus a raw-byte
   ESCAPE path means invalid UTF-8, emoji and unseen scripts all round-trip (55/55 edge cases).
3. **Leakage discipline.** Splits are made by document, frozen with hashes, and guarded by
   path checks in the vocab, n-gram priming and training code.
4. **Honest cost accounting.** The fair-comparison table (payload plus model weights,
   breakeven size) is something many student projects skip.
5. **Reproducibility.** `make reproduce` plus `scripts/verify_report.py` re-derives the
   report tables from saved results.

## Findings

| # | Severity | Finding | Evidence | Action taken |
|---|---|---|---|---|
| R1 | Medium (method / description) | The model called "Witten-Bell" ships with `discount = 0.5`, which is the **PPM-D / absolute-discount** escape estimator. Textbook Witten-Bell (PPM-C) corresponds to `discount = 0`. The proposal promised Witten-Bell smoothing. | `urducomp/ngram.py` (`discount=0.5` default; escape mass `d·t/n`) | Added `scripts/ngram_smoothing_ablation.py`, which compares both estimators with real coding and picks one on validation. The report now names the estimator correctly. |
| R2 | Medium (bug in learning rule) | The mixture's online weight update leaves out the log-partition term: it uses `α(1−α)(log p_tf(s) − log p_ng(s))` instead of subtracting `E_p[log p_tf − log p_ng]`. So the weight drifts toward whichever expert scored the observed symbol higher, which explains why the mixture gives **no gain** (1.4629 vs 1.4624 bpc). | `urducomp/mixture.py` (original `update`) | Kept the original rule as `mode="scalar"` so published numbers reproduce bit-for-bit. Added `mode="gated"`: exact gradient plus confidence-gated weight sets. |
| R3 | Low (report accuracy) | The report states the mixture weight is `w = 0.85`. The code starts at `sigmoid(1.0) = 0.731` and adapts online. | `docs/REPORT.md` §4.3 vs `MixturePredictor(init_logit=1.0)` | Corrected in the new report. |
| R4 | Low (report accuracy) | The int8 columns of the fair-comparison table are **projections** (fp32 size ÷ 4); no int8 model existed. | `scripts/benchmark.py::model_size_breakdown` | Implemented real per-row int8 weights (`urducomp/quantize.py`) and measured both their size (1,896,807 B) and their bpc. |
| R5 | Low (report accuracy) | The report says G2's grep found "zero banned imports inside `urducomp/`, `scripts/`". In fact `scripts/prepare_data.py` imports `bz2` to read the Wikipedia dump. That use is legitimate (data preparation, not the codec), but the sentence is wrong. | `scripts/prepare_data.py:6` | Report wording fixed to "inside `urducomp/`". |
| R6 | Low (method) | Validation bpc uses **non-overlapping** 256-character windows, so the early positions of each window have little context. That makes validation bpc pessimistic compared with real coding (1.587 val vs 1.462 test), and the report never explains the gap. Checkpoint selection is still valid because the measurement is consistent across epochs. | `scripts/train_transformer.py::evaluate_val_bpc` (stride = seq_len) | Explained in the new report. Tuning for the extensions uses the real streaming predictor on validation text. |
| R7 | Medium (limitation understated) | Determinism is guaranteed on the **same machine and software stack**. Float32 kernels can differ across CPU microarchitectures or PyTorch versions, so a `.uc` file may not decode on another computer. The report presents G3 without this caveat. | Inherent to float inference; the container binds weights but not the kernel implementation | Stated plainly in the new report's limitations section. |
| R8 | Low | The separate-process determinism check covered only 8 KB of text plus three tiny edge cases. The large benchmark decodes in the same process (with a fresh predictor). | `results/determinism_check.json` | The new online-learning predictor has its own separate-process decode test (`tests/test_extensions.py`). |
| R9 | Low (usability) | Containers store the checkpoint and vocabulary as **relative paths**, so decompression only works from the repository root (or with `--checkpoint/--vocab`). | `urducomp/cli.py::compress_file` | Documented. |
| R10 | Low (hygiene) | Stray demo outputs sit in the repository root (`bin_back.bin`, `tf_back.txt`, `val_ng_back.txt`, plus git-ignored `*.uc`). | `git status` | Left untouched for the owner to delete; listed here. |
| R11 | Info | The report's coder description says it terminates "with a 32-bit flush". The implementation emits the standard 2-bit terminator, and the decoder pads with zeros. | `ArithmeticEncoder.finish` | Corrected in the new report. |
| R12 | Info | `EVAL.md` is self-scored at 100/100. The evidence is objective and reproducible, but the rubric is the project's own. Throughput (≈0.77 KB/s for the transformer) is the main practical weakness. | `results/benchmark_test.json` | Added parallel block coding (`urducomp/parallel.py`) and measured the speed/ratio trade-off. |

## Extensions added on top of the reviewed work

1. **Dynamic evaluation (online learning)** — `urducomp/adaptive.py`. The transformer keeps
   training on the text it has already coded, and the decoder reproduces every update exactly.
2. **Gated product-of-experts mixture with the exact gradient** — `urducomp/mixture.py` (`mode="gated"`).
3. **Real int8 weights** — `urducomp/quantize.py`, `scripts/quantize_model.py`. The model is 4.03× smaller and is loaded directly by every transformer predictor.
4. **Parallel block coding** — `urducomp/parallel.py`, `urducomp compress --chunk-size N --jobs J`.
5. **N-gram escape-estimator ablation** — `scripts/ngram_smoothing_ablation.py` (fixes R1 in substance).
6. **Interactive surprisal map** — `scripts/surprisal_map.py`, `scripts/build_surprisal_page.py` → `docs/surprisal.html`.
7. **Shared picklable predictor specs** — `urducomp/factory.py`, used by the CLI, the benchmarks and the workers.

All hyperparameters for the extensions were selected on `data/processed/val` only
(`results/tuning/`). Held-out numbers are in `results/extensions_test.jsonl`.
