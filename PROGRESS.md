# Project Progress — UrduComp

## Active Milestone
**M1: Corpus and Baselines** (completed) → advancing to **M2 / M3 Verification & Checkpoints**.

---

## M0: Setup (2026-12-05)
- **Done:** Initialized `.venv` (Python 3.13.13, `torch==2.14.1+cu126`, CUDA verified on `NVIDIA GeForce RTX 4050 Laptop GPU`), `pyproject.toml`, `requirements.txt`, `PLAN.md`, `PROGRESS.md`, `EVAL.md`. Commit `20f47f7`.

## M1: Corpus and Baselines (2026-12-05)
- **Done:**
  - Downloaded & cryptographically verified **Urdu Wikipedia** (`urwiki-20261201-pages-articles.xml.bz2`, 490.4 MB, SHA-1 verified) and **Urdu News Dataset 1M** (`urdu-news-dataset-1M.csv`, 2.09 GB, SHA-256 verified) via `scripts/download_data.py`; recorded URLs/DOIs/licenses/checksums in `data/SOURCES.md`.
  - Extracted, markup-cleaned, and SHA-256-deduplicated 384,242 Urdu Wikipedia documents and 58,804 Urdu News documents via `scripts/prepare_data.py`, splitting strictly by document into `data/processed/{train,val,test}`:
    - `train`: 91,530 docs (`train_combined.txt` 180.00 MB / 102.02M chars; `train_news.txt` 120.00 MB; `train_wiki.txt` 60.00 MB).
    - `val`: 1,679 docs (`val_combined.txt` 3.26 MB; `val_news.txt` 2.00 MB; `val_wiki.txt` 1.25 MB).
    - `test`: 2,360 docs across 3 domain files (1.25–2.00 MB each) + `test_combined.txt` (4.51 MB / 2.55M chars).
  - Froze `data/SPLITS.sha256` (`sha256sum -c data/SPLITS.sha256` = 10/10 OK).
  - Generated all 11 edge-case files under `data/edge_cases/` via `scripts/make_edge_cases.py` and verified `09_unseen_chars.txt` has zero overlap with `train`.
  - Ran `scripts/baselines.py` on `val` and `test` (`results/baselines.json`): on `test_combined.txt`, `gzip -9` = `3.4197 bpc`, `bzip2 -9` = `2.3823 bpc`, `xz -9e` = `2.3573 bpc`.
- **Failed / Blockers:** None.
- **Next 3 Actions:**
  1. Complete M2 checkpoint: build training vocabulary `models/vocab.json`, verify Order-0 arithmetic coder efficiency (`< 0.1%`), edge cases, and 5,000+ Hypothesis fuzz cases.
  2. Complete M3 checkpoint: verify adaptive Witten-Bell n-gram orders `1..6` on `val_news.txt` (~2 MB pilot sanity check) and `test_news_2.txt`, verify CLI end-to-end, and optionally train primed n-gram.
  3. Begin M4: run mandatory 1-epoch GPU smoke test and train `ctx=256` and `ctx=64` character transformers from scratch on RTX 4050.
