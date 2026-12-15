---
name: context-sync
description: >-
  Synchronize project state before starting or resuming any work by reading PLAN.md,
  PROGRESS.md, EVAL.md, git status, and existing modules in urducomp/. Use at the start
  of every work session or before editing code so existing interfaces are preserved.
---

# Context Sync

Read all project state and existing interfaces before making any code edits.

## Steps

1. **Read project state files** (skip any not yet created during M0, and note their absence):
   - Read `PLAN.md` to confirm the active milestone, deliverables, and task ownership.
   - Read `PROGRESS.md` to review what was completed, any failures, current blockers, and the next 3 actions.
   - Read `EVAL.md` to inspect the latest gate statuses (`G1`–`G4`), criterion scores, and baseline/current bpc metrics (to guard against regressions).
2. **Inspect git and background job state**:
   - Run `git status` and `git log -n 5 --oneline` to inspect uncommitted changes, branch state, and the most recent milestone checkpoint.
   - Check `ls -la results/ 2>/dev/null` and `tail -n 30 results/train.log 2>/dev/null` if a training log exists.
3. **Survey existing code and interfaces**:
   - List files in `urducomp/`, `scripts/`, and `tests/`.
   - Read every relevant file in `urducomp/` (such as `vocab.py`, `coder.py`, `container.py`, `ngram.py`, `transformer.py`, `cli.py`) to confirm exact class/function signatures, `get_freqs(context)` / `update(symbol)` contracts, `ESCAPE` / `EOF` token IDs, and container header fields.
4. **Synthesize before editing**:
   - Explicitly identify the active milestone, any existing interfaces you must preserve, and whether any prerequisite milestone or blocker remains open.

## Validation

Confirm before writing any code that you can state:
- The active milestone and next planned action from `PLAN.md` / `PROGRESS.md`.
- The latest `EVAL.md` gate statuses and best recorded validation bpc.
- Exact function/method signatures in `urducomp/` that your planned edit interacts with.
