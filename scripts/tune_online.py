"""Measure exact ideal code length (bpc) of a predictor spec on VALIDATION text only.

Used to choose hyperparameters for the extensions (dynamic evaluation, gated mixture).
The ideal code length computed here is exactly the ``ideal_bits`` that
``urducomp.coder.compress_bytes`` reports (arithmetic-coder overhead is < 0.001%), so no
bitstream needs to be produced while tuning. Refuses to read ``data/processed/test``.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np

from urducomp.coder import UNIFORM_BYTE_FREQS, UNIFORM_LEN_FREQS
from urducomp.factory import build_from_spec, normalize_spec
from urducomp.vocab import ESCAPE_ID, Vocab, count_chars_lossless

_ESC_LEN_BITS = math.log2(len(UNIFORM_LEN_FREQS))
_ESC_BYTE_BITS = math.log2(len(UNIFORM_BYTE_FREQS))


def ideal_bits_for(raw: bytes, spec: dict, vocab: Vocab) -> tuple[float, int]:
    """Return (ideal_bits, n_model_updates) for coding ``raw`` with a fresh predictor."""
    pred, _h, _cfg, max_ctx = build_from_spec(spec, vocab)
    context: list[int] = []
    bits = 0.0
    for sym, raw_esc in vocab.iter_encode_events(raw):
        freqs = pred.get_freqs(context)
        bits -= math.log2(int(freqs[sym]) / int(np.sum(freqs)))
        pred.update(sym)
        if max_ctx > 0:
            context.append(sym)
            if len(context) > max_ctx:
                del context[0]
        if sym == ESCAPE_ID and raw_esc is not None:
            bits += _ESC_LEN_BITS + _ESC_BYTE_BITS * len(raw_esc)
    return bits, int(getattr(pred, "num_updates", 0))


def _utf8_safe_prefix(raw: bytes, max_bytes: int) -> bytes:
    if len(raw) <= max_bytes:
        return raw
    cut = max_bytes
    while cut > 0 and (raw[cut] & 0xC0) == 0x80:
        cut -= 1
    return raw[:cut]


def main() -> int:
    """Evaluate one spec on one or more validation files and write a JSON row."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spec", required=True, help="JSON predictor spec.")
    parser.add_argument("--name", required=True)
    parser.add_argument(
        "--files",
        type=Path,
        nargs="+",
        default=[Path("data/processed/val/val_news.txt"), Path("data/processed/val/val_wiki.txt")],
    )
    parser.add_argument("--max-bytes", type=int, default=200_000)
    parser.add_argument("--vocab", type=Path, default=Path("models/vocab.json"))
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    spec = normalize_spec(json.loads(args.spec))
    vocab = Vocab.load(args.vocab)
    per_file = []
    tot_bits = 0.0
    tot_chars = 0
    t0 = time.perf_counter()
    for path in args.files:
        if "processed/test" in path.as_posix():
            raise ValueError("Tuning must never read data/processed/test (Gate G4).")
        raw = _utf8_safe_prefix(path.read_bytes(), args.max_bytes)
        t_file = time.perf_counter()
        bits, n_upd = ideal_bits_for(raw, spec, vocab)
        chars = count_chars_lossless(raw)
        per_file.append(
            {
                "file": str(path),
                "bytes": len(raw),
                "chars": chars,
                "ideal_bpc": round(bits / chars, 5),
                "n_updates": n_upd,
                "seconds": round(time.perf_counter() - t_file, 1),
            }
        )
        tot_bits += bits
        tot_chars += chars
    row = {
        "name": args.name,
        "spec": spec,
        "max_bytes_per_file": args.max_bytes,
        "ideal_bpc": round(tot_bits / tot_chars, 5),
        "chars": tot_chars,
        "seconds": round(time.perf_counter() - t0, 1),
        "files": per_file,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(row, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(row))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
