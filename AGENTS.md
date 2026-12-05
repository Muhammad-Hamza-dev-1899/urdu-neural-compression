# Workspace Rules — Learned Lossless Compression for Urdu Text

Project specification: [docs/Urdu_Compression_Project_Proposal.pdf](docs/Urdu_Compression_Project_Proposal.pdf) and [ANTIGRAVITY_PROMPT.md](ANTIGRAVITY_PROMPT.md).
Goal: build a byte-exact lossless Urdu text compressor (`urducomp/`) powered by models trained strictly from scratch (adaptive Witten-Bell n-gram and small character-level transformer) paired with a custom 32-bit integer arithmetic coder, achieving all 4 Gates (`G1`–`G4` = `PASS`) and score `>= 90/100` (with no criterion below half weight) in `EVAL.md`.

---

## Hard Rules (Never Break)

1. **Train from scratch only**
   - NO pretrained models, NO transfer learning, and NO pretrained tokenizers.
   - Never install or import `transformers`, `tokenizers`, `sentencepiece`, `tiktoken`, `huggingface_hub`, or pretrained weights anywhere in this workspace.
   - Every learned component (vocabularies, n-gram statistics, and transformer weights) must be built/trained strictly from scratch on public Urdu text (`data/processed/train`).

2. **No compression libraries inside `urducomp/`**
   - The 32-bit integer arithmetic coder and adaptive/primed n-gram models must be implemented from scratch in plain Python/NumPy.
   - Never import `constriction`, `arithmetic_compressor`, `dahuffman`, `zlib`, `gzip`, `bz2`, `lzma`, `zstandard`, `zstd`, `lz4`, `brotli`, `py7zr`, `zipfile`, or `tarfile` inside `urducomp/`.
   - Standard compressors (`gzip -9`, `bzip2 -9`, `xz -9e`) are used ONLY as external baseline executables in evaluation scripts under `scripts/`.

3. **Reversible or training-only Unicode normalization**
   - Lossless means byte-for-byte identical decompression (`SHA-256(decompressed) == SHA-256(original)`).
   - Unicode normalization may ONLY be applied if it is 100% reversible (storing all metadata required to invert it) OR applied exclusively to the training copy of the corpus.
   - Never permanently alter user input bytes. Invalid UTF-8 bytes and unseen characters must round-trip losslessly via `ESCAPE` + raw byte coding (or `surrogateescape` byte handling).

4. **Deterministic CPU `float32` decoding**
   - Encoder and decoder must reproduce identical symbol probability distributions.
   - Probabilities are quantized to positive integer frequencies (`freq >= 1`, `sum(freqs) <= 2**16`) using one deterministic quantization helper shared by encode and decode.
   - Transformer compression/decompression inference MUST run on **CPU** with:
     - `torch.set_num_threads(1)`
     - `torch.use_deterministic_algorithms(True)`
     - `dtype=torch.float32`
     - `model.eval()` (no dropout / stochastic ops)
   - GPU mixed precision (`AMP`) is allowed for **training only**.

5. **Never read `data/processed/test` during training or tuning**
   - The held-out test split (`data/processed/test`) is strictly off-limits for training, vocabulary building, hyperparameter tuning, and checkpoint selection.
   - Select checkpoints and hyperparameters solely using `data/processed/val` bits per character (bpc).
   - Once created in M1, `data/processed/test` and `data/SPLITS.sha256` are immutable.

6. **Never invent benchmark numbers**
   - Every metric, table entry, plot value, and claim in `EVAL.md`, `PROGRESS.md`, `README.md`, or `docs/REPORT.md` must come from an executed script whose output is saved under `results/` (JSON/CSV/logs).

---

## Context-First Rule

Before creating or editing any code:
1. Read `PLAN.md`, `PROGRESS.md`, and `EVAL.md`.
2. Check `git status` and recent commits.
3. Read existing modules in `urducomp/` (and relevant tests in `tests/`) so you never break, diverge from, or duplicate existing interfaces (`get_freqs(context)` / `update(symbol)`, vocabulary special IDs, or container header layout).

Activate the `context-sync` workspace skill at the start of any implementation or debugging session.

---

## Long-Job Rule

- Target hardware: single RTX 4050 laptop GPU (6 GB VRAM), ~1–3M parameter character transformer, context 128–256 (plus 64 for ablation).
- Always verify CUDA (`torch.cuda.is_available()`) and run a synchronous **1-epoch smoke test** before launching full training.
- Run multi-hour GPU training in the background via `run_command` (with `NotificationTimeoutSeconds` set so the system notifies you on completion — never poll with `sleep`), logging stdout and stderr to `results/train.log` (e.g., `python -u scripts/train_transformer.py ... > results/train.log 2>&1`).
- Track `val_bpc` across runs and follow the **3-attempt fallback rule**: if `>= 3` documented training attempts with distinct hyperparameters fail to beat the adaptive n-gram model, report results honestly and deliver the adaptive n-gram compressor as the primary deliverable per the proposal.

---

## Workspace Workflow & Hygiene

- **Skills**: Use `.agents/skills/context-sync`, `milestone-checkpoint`, `gate-audit`, `ml-experiment-runner`, and `benchmark-and-report` at their respective stages.
- **Rules**: `.agents/rules/codec-invariants.md` applies automatically to all Python files under `urducomp/`.
- **Git & Large Files**: Never commit datasets, logs, or model checkpoints over 50 MB; keep them in `.gitignore` and commit reproducible download/training scripts instead.
- **Checkpoint Discipline**: Nobody grades their own work silently; run objective `pytest`, `ruff`, coverage (`>= 80%` on `urducomp/`), SHA-256 suites, and `gate-audit` before updating `EVAL.md` / `PROGRESS.md` and committing `M<x>: <summary> | gates <n>/4 | score <NN>/100`.
