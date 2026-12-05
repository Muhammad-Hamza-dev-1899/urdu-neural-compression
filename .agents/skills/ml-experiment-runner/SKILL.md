---
name: ml-experiment-runner
description: >-
  Execute character transformer training runs safely on the RTX 4050 (6 GB VRAM) GPU:
  verify CUDA, run a mandatory 1-epoch smoke test, launch multi-hour runs in the
  background logging to results/train.log, track validation bpc, and enforce the
  3-attempt fallback rule.
---

# ML Experiment Runner

Manage from-scratch PyTorch character transformer training and ablations (`ctx 64` vs `256`) safely on a 6 GB GPU without test leakage.

## Steps

1. **Pre-flight GPU & Data Leakage Check**:
   - Verify CUDA availability and GPU name:
     `python -c "import torch; print('cuda:', torch.cuda.is_available(), 'device:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'NONE')"`
   - Check `nvidia-smi` for free VRAM (~6 GB on RTX 4050).
   - Confirm the training script loads ONLY `data/processed/train` and `data/processed/val`, builds/loads vocab strictly from `train`, fixes random seeds, keeps parameter count around `1–3M`, and uses AMP mixed precision for training only.

2. **Mandatory 1-Epoch Smoke Test (Synchronous)**:
   - Run a short 1-epoch (or capped-step + full val pass) smoke test before any multi-hour run.
   - Verify:
     - No OOM errors (VRAM stays comfortably under 6 GB).
     - Loss is finite (no NaNs/Infs) and `val_bpc = val_loss_nats / ln(2)` decreases/computes cleanly.
     - Best-by-val-bpc checkpoint saving and JSON/CSV curve logging to `results/` work end-to-end.

3. **Launch Full Training in Background**:
   - Launch full training (both `ctx=256` main model and `ctx=64` ablation with matched hyperparameters otherwise) in the background using `run_command` with `NotificationTimeoutSeconds` set appropriately — NEVER poll with shell `sleep`.
   - Redirect all stdout and stderr to `results/train.log`:
     `python -u scripts/train_transformer.py ... > results/train.log 2>&1`
   - Persist per-epoch `train_bpc`, `val_bpc`, LR, step time, and wall clock to `results/` (JSON/CSV) for plotting loss curves.

4. **Track Validation BPC & Enforce the 3-Attempt Fallback Rule**:
   - Select checkpoints strictly by **validation bpc** (`val_bpc`), never test bpc.
   - Log every training attempt (attempt #, context length, model width/depth, parameter count, LR/warmup/dropout/weight decay, best `val_bpc`, checkpoint path) in `PROGRESS.md` and `results/`.
   - Compare `val_bpc` against the best adaptive n-gram validation bpc.
   - **3-Attempt Fallback Rule**: If after `>= 3` documented training attempts with distinct hyperparameter configurations the transformer still cannot beat the best adaptive n-gram bpc, STOP further tuning, document all attempts honestly in `PROGRESS.md`, `EVAL.md`, and `docs/REPORT.md`, and treat the adaptive n-gram compressor as the primary working deliverable per the project proposal.

## Validation

Confirm before declaring training complete:
- `results/train.log` shows clean completion without OOM/NaN errors.
- Training history JSON/CSV in `results/` and best checkpoint in `models/` are saved.
- Validation bpc, parameter count, and attempt history are accurately logged.
