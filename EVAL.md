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
