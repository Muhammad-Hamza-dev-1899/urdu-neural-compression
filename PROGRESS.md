# Project Progress — UrduComp

## Active Milestone
**M0: Setup** (completed) → advancing to **M1: Corpus and Baselines**.

---

## M0: Setup (2026-12-05)
- **Done:**
  - Verified Git repo (`fe216a8`) and configured `.gitignore`, `pyproject.toml`, `requirements.txt`, `README.md` (placeholder), `PLAN.md`, `PROGRESS.md`, `EVAL.md`.
  - Created `.venv` (Python 3.13.13) with `torch==2.14.1+cu126`, `numpy==2.5.5`, `pytest==9.2.0`, `pytest-cov==7.1.0`, `hypothesis==6.170.28`, `matplotlib==3.11.2`, `tqdm==4.70.1`, `ruff==0.17.6`, and editable `urducomp==0.1.0`.
  - Verified CUDA GPU via `scripts/check_env.py` → `results/env_check.json`: `cuda_available=true`, `NVIDIA GeForce RTX 4050 Laptop GPU` (`5772.8 MB` VRAM, CUDA `12.6`).
  - Verified M0 tests (`4 passed`, `100%` coverage on `urducomp/__init__.py`) and `ruff check .` / `ruff format --check .`.
- **Failed / Blockers:** None.
- **Next 3 Actions:**
  1. Write `scripts/download_data.py` and `scripts/prepare_data.py` to fetch **Urdu News Dataset 1M** (`data.mendeley.com/datasets/834vsxnb99/4`) and **Urdu Wikipedia** (`dumps.wikimedia.org/urwiki/latest/urwiki-latest-pages-articles.xml.bz2`), document sources in `data/SOURCES.md`.
  2. Clean markup/encoding (training-only normalization or reversible; raw/val/test preserved losslessly), split by document into `train`/`val`/`test` (multiple 1–5 MB test files + combined test file), freeze `data/SPLITS.sha256`, and generate `data/edge_cases/`.
  3. Implement and run `scripts/baselines.py` (`gzip -9`, `bzip2 -9`, `xz -9e`) on `val` and `test`, saving metrics to `results/baselines.json`, then run M1 gate-audit and checkpoint.
