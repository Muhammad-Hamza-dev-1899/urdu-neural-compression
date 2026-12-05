---
name: gate-audit
description: >-
  Independently audit Gates G1-G4 in EVAL.md: verify lossless SHA-256 round-trips across
  test/edge-case files and >= 5,000 Hypothesis fuzz cases (G1), grep for banned imports
  (G2), verify 5/5 separate-process determinism and 10k freq tables (G3), and check test
  split SHA-256 hashes and leakage (G4).
---

# Gate Audit (G1–G4)

Independently verify all four release Gates (`G1`–`G4`) from raw command execution rather than relying on prior summaries.

## Steps

1. **G1 — Losslessness Audit**:
   - Run round-trip compression + decompression + SHA-256 verification across:
     - Every file in `data/processed/test/` (when available)
     - Every edge-case file in `data/edge_cases/` (empty, 1-byte, pure English, mixed Urdu/English, Urdu + Western digits, diacritics/araab, ZWNJ/ZWJ, emoji, unseen characters, invalid UTF-8 bytes, single repeated character)
     - `>= 5,000` Hypothesis fuzzing cases across every implemented predictor/model (`order-0`, `ngram`, `transformer`).
   - Example fuzz command (adjust profile/test name to repo):
     `pytest -q tests/ --hypothesis-seed=0` (verify test config enforces `max_examples >= 5000` for the fuzz suite, or pass the configured fuzz marker/env var).
   - Record pass counts and save/verify the output log under `results/`.

2. **G2 — From-Scratch Rule Audit (Import & Dependency Grep)**:
   - Run a recursive grep across `urducomp/` for banned compression/entropy-coding and pretrained NLP/ML imports:
     `grep -rnE "(^|\s)(import|from)\s+(transformers|tokenizers|sentencepiece|tiktoken|huggingface_hub|datasets|accelerate|peft|timm|constriction|arithmetic_compressor|dahuffman|zlib|gzip|bz2|lzma|zstandard|zstd|lz4|brotli|py7zr|snappy|zipfile|tarfile)\b" urducomp/`
   - Verify **0 matches** in `urducomp/`.
   - Also inspect `pyproject.toml`, `requirements.txt`, and `scripts/` to confirm no pretrained weights, HuggingFace checkpoints, or external tokenizers are loaded anywhere.

3. **G3 — Determinism Audit**:
   - Inspect `urducomp/transformer.py` (and inference path) to verify CPU execution, `dtype=torch.float32`, `model.eval()`, `torch.set_num_threads(1)`, `torch.use_deterministic_algorithms(True)`, and a shared deterministic integer quantization helper (`freq >= 1`, `sum <= 2**16`).
   - Run compression once and execute decompression in **5 separate fresh subprocesses** across multiple test/edge-case files; confirm `5/5` outputs produce the exact original SHA-256.
   - Run the encoder-vs-decoder quantized frequency table comparison over the first `10,000` positions and confirm `100%` exact integer array equality.

4. **G4 — No Test Leakage Audit**:
   - Verify split integrity: `sha256sum -c data/SPLITS.sha256` (must return `OK` for every line, exit code `0`).
   - Search all code for references to `processed/test`:
     `grep -rn "processed/test" urducomp/ scripts/`
   - Inspect every match and confirm NO training, vocabulary construction, preprocessing, or hyperparameter-tuning script reads `data/processed/test` (only held-out evaluation/benchmark scripts may read it).

## Validation

Produce a concise audit summary listing `PASS` or `FAIL` for each gate (`G1`, `G2`, `G3`, `G4`) backed by the exact commands run, exit codes, and saved evidence paths under `results/`.
