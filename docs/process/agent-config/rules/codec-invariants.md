---
trigger: glob
globs: "**/urducomp/**/*.py, **/urducomp/*.py, urducomp/**/*.py, urducomp/*.py"
description: "Codec invariants for urducomp Python modules: unified get_freqs(context)/update(symbol) predictor contract, banned imports, deterministic CPU float32 inference, and byte-exact ESCAPE handling."
---

# Codec Invariants (`urducomp/`)

All Python code under `urducomp/` MUST obey these invariants at all times.

## 1. Unified Predictor Interface (`get_freqs(context)` / `update(symbol)`)

- `coder.py` MUST stay completely model-agnostic. Every predictor (`order-0` test model, `ngram.py`, `transformer.py`, optional mixture) MUST implement the shared interface:
  - `get_freqs(context) -> Sequence[int] | np.ndarray`: returns a 1D integer frequency table indexed by symbol ID over `[0, vocab_size)` (including `ESCAPE` and `EOF`).
  - `update(symbol: int) -> None`: updates adaptive or rolling predictor state after encoding or decoding `symbol`.
- **Frequency table bounds (32-bit integer arithmetic coder safety)**:
  - Every symbol frequency MUST be an integer `>= 1` (zero frequencies are forbidden).
  - Total cumulative frequency MUST satisfy `sum(freqs) <= 65536` (`2**16`).
- **Deterministic quantization**:
  - Floating-point distributions (from smoothing, softmax, or mixing) MUST be quantized to integer frequencies via a single deterministic helper function used identically by both encoder and decoder.
- **Transformer inference constraints (`urducomp/transformer.py`)**:
  - Compression and decompression MUST run on **CPU** with `dtype=torch.float32`, `model.eval()`, `torch.set_num_threads(1)`, and `torch.use_deterministic_algorithms(True)`.
  - Never enable dropout, AMP/float16/bfloat16, or CUDA during compression or decompression.

## 2. Banned Imports Inside `urducomp/`

Do NOT import any external compression, entropy-coding, or pretrained NLP/ML packages anywhere inside `urducomp/`:

- **Banned compression / entropy-coding libs**: `constriction`, `arithmetic_compressor`, `dahuffman`, `zlib`, `gzip`, `bz2`, `lzma`, `zstandard`, `zstd`, `lz4`, `brotli`, `py7zr`, `snappy`, `zipfile`, `tarfile`.
- **Banned pretrained model / tokenizer libs**: `transformers`, `tokenizers`, `sentencepiece`, `tiktoken`, `huggingface_hub`, `datasets`, `accelerate`, `peft`, `timm`.
- Permitted inside `urducomp/`: Python standard library (non-compression utilities such as `hashlib`, `struct`, `pathlib`, `typing`, `dataclasses`, `collections`, `math`, `argparse`), `numpy`, and `torch` (models built and trained strictly from scratch).

## 3. Byte-Exact `ESCAPE`, `EOF`, and Container Handling

- **Vocabulary (`vocab.py`)**: built strictly from characters observed in `data/processed/train` plus explicit `ESCAPE` and `EOF` symbols. Never read `data/processed/test` when building a vocabulary.
- **Out-of-vocabulary & invalid UTF-8 bytes**:
  - Every character or invalid byte not directly in the learned character vocabulary MUST be coded as `ESCAPE` followed by its raw byte sequence (`0x00..0xFF`) under a fixed uniform byte model (`256` byte values, each `freq >= 1`, cumulative total `<= 65536`).
  - Handle arbitrary binary or malformed UTF-8 input without replacement characters (`\ufffd`) — e.g., iterate raw bytes / UTF-8 scalar validation or Python `errors="surrogateescape"` with byte fallback so every `0x00..0xFF` byte round-trips with identical SHA-256.
  - Never apply lossy Unicode normalization during encode/decode unless full reversal metadata is encoded in the stream and undone on decode.
- **EOF & Container validation (`container.py`)**:
  - Encode an explicit `EOF` symbol so the decoder stops at the exact stream boundary with zero trailing bytes.
  - Container header MUST include: magic bytes, format version, model ID + model hash, original byte length, and original SHA-256 digest.
  - On decompression, verify the model hash (refuse mismatched models) and verify the reconstructed bytes match both original byte length and SHA-256.

## 4. Typing, Docstrings, and Style

- Provide full type annotations on public classes, functions, and methods.
- Include concise docstrings explaining contracts and invariants.
- Keep all files under `urducomp/` `ruff`-clean and covered (`>= 80%`) by `tests/`.
