---
name: milestone-checkpoint
description: >-
  Run the end-of-milestone verification and commit protocol: execute pytest with coverage,
  ruff lint checks, and SHA-256 round-trip tests, verify no bpc or gate regressions,
  update EVAL.md and PROGRESS.md, and create the formatted milestone git commit.
---

# Milestone Checkpoint

Execute the strict checkpoint protocol at the end of every milestone (`M0`–`M7`). Never skip steps or grade your own work without running objective checks.

## Steps

1. **Run unit tests and coverage**:
   - Execute `pytest --cov=urducomp --cov-report=term-missing` (or `pytest` in M0 before `urducomp/` exists, confirming test setup).
   - Verify all tests pass with zero failures/errors and `urducomp/` coverage is `>= 80%` (once `urducomp/` modules exist).
2. **Run lint and formatting checks**:
   - Execute `ruff check .` (and `ruff format --check .` if formatting is enforced). Fix any lint warnings/errors before proceeding.
3. **Run SHA-256 round-trip and gate checks**:
   - Run the SHA-256 lossless round-trip and edge-case test suite (and invoke the `gate-audit` skill procedures for all gates applicable to the current milestone).
   - Confirm no hardcoded/invented metrics: every metric comes from scripts whose outputs are saved under `results/`.
4. **Check for regressions**:
   - Compare current validation/test bpc, coder overhead, and gate statuses (`G1`–`G4`) against the previous milestone entry in `EVAL.md`.
   - **Regression rule**: If bpc or any gate got worse than at the last checkpoint, fix or revert before updating `EVAL.md` or committing.
5. **Confirm Hard Constraints**:
   - Verify no pretrained models/tokenizers, no compression libraries inside `urducomp/`, reversible/training-only Unicode normalization, deterministic CPU `float32` decoding, and zero reads of `data/processed/test` during training/tuning.
6. **Update `EVAL.md` and `PROGRESS.md`**:
   - In `EVAL.md`, append a new dated milestone section filling EVERY row (`G1`–`G4` and criteria `1`–`9`) with:
     - `PASS` / `FAIL` (or `PENDING` for unreached future-milestone criteria, explicitly marked `FAIL` / not yet `PASS` for gate enforcement)
     - Numeric score (`0` to weight)
     - Evidence: exact command run + path to its saved output under `results/`
     - Explicit summary line: `Total Score: <NN>/100`
   - In `PROGRESS.md`, document: what got done, what failed, current blocker (if any), and the next 3 actions.
7. **Stage and create the milestone commit**:
   - Check `git status` and verify no dataset, log, or checkpoint file larger than 50 MB is untracked/staged (add large artifacts to `.gitignore` instead).
   - Stage changes and commit with the exact format:
     `git commit -m "M<x>: <summary> | gates <n>/4 | score <NN>/100"`

## Validation

- `pytest` exits `0`, `ruff check .` exits `0`, and no file > 50 MB is committed.
- `EVAL.md` contains the new dated section with evidence links and `Total Score: <NN>/100`.
- `git log -1 --oneline` displays the formatted `M<x>: ... | gates <n>/4 | score <NN>/100` commit and `git status` is clean.
