"""Escape-estimator ablation for the adaptive order-5 n-gram (real coding + SHA-256).

``discount = 0`` is the textbook Witten-Bell / PPM-C escape estimate (escape mass
t/(n+t)), which is what the proposal named; ``discount = 0.5`` is the PPM-D style
absolute-discount estimate the project actually shipped as its default. Hyperparameters
are *chosen* on the validation file; the test row is reported for completeness.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from urducomp.coder import compress_bytes, decompress_bytes
from urducomp.ngram import WittenBellNgramModel
from urducomp.vocab import Vocab, count_chars_lossless


def _run(job: tuple[str, float, int, str]) -> dict:
    path_s, discount, order, vocab_path = job
    path = Path(path_s)
    vocab = Vocab.load(Path(vocab_path))
    raw = path.read_bytes()
    t0 = time.perf_counter()
    enc = WittenBellNgramModel(vocab.vocab_size, order=order, discount=discount)
    payload, ideal_bits = compress_bytes(raw, enc, vocab, max_context=order)
    t1 = time.perf_counter()
    dec = WittenBellNgramModel(vocab.vocab_size, order=order, discount=discount)
    out = decompress_bytes(payload, dec, vocab, max_context=order)
    t2 = time.perf_counter()
    chars = count_chars_lossless(raw)
    return {
        "file": path.name,
        "split": path.parent.name,
        "order": order,
        "discount": discount,
        "estimator": "Witten-Bell (PPM-C)" if discount == 0.0 else f"absolute discount {discount}",
        "payload_bytes": len(payload),
        "payload_bpc": round(8.0 * len(payload) / chars, 4),
        "ideal_bpc": round(ideal_bits / chars, 4),
        "sha256_match": hashlib.sha256(out).digest() == hashlib.sha256(raw).digest(),
        "compress_sec": round(t1 - t0, 1),
        "decompress_sec": round(t2 - t1, 1),
    }


def main() -> int:
    """Run the discount grid on validation and test files in parallel."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--files",
        nargs="+",
        default=["data/processed/val/val_combined.txt", "data/processed/test/test_combined.txt"],
    )
    parser.add_argument("--discounts", type=float, nargs="+", default=[0.0, 0.25, 0.5, 0.75])
    parser.add_argument("--order", type=int, default=5)
    parser.add_argument("--vocab", default="models/vocab.json")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--out", type=Path, default=Path("results/ngram_smoothing_ablation.json"))
    args = parser.parse_args()

    jobs = [(f, d, args.order, args.vocab) for f in args.files for d in args.discounts]
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        rows = list(ex.map(_run, jobs))
    for r in rows:
        print(json.dumps(r))
    val_rows = [r for r in rows if r["split"] == "val"]
    best = min(val_rows, key=lambda r: r["payload_bpc"]) if val_rows else None
    out = {
        "selected_on_val": {"discount": best["discount"], "val_bpc": best["payload_bpc"]}
        if best
        else None,
        "rows": rows,
    }
    args.out.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
