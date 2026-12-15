"""Per-character code-length ("surprisal") maps for an Urdu VALIDATION excerpt.

Every model codes the same prefix of ``val_news.txt`` (so adaptive models are warmed up
fairly); we record the exact ideal code length ``-log2(freq/total)`` of each character in
a short display window near the end and save it to ``results/surprisal_sample.json``.
``docs/surprisal.html`` renders this file as an interactive heat map.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np

from urducomp.factory import build_from_spec
from urducomp.vocab import ESCAPE_ID, Vocab

_ESC_EXTRA = 2.0


def per_char_bits(raw: bytes, spec: dict, vocab: Vocab) -> list[float]:
    """Return ideal bits for every coded event except the final EOF."""
    pred, _h, _cfg, max_ctx = build_from_spec(spec, vocab)
    ctx: list[int] = []
    out: list[float] = []
    for sym, raw_esc in vocab.iter_encode_events(raw):
        freqs = pred.get_freqs(ctx)
        bits = -math.log2(int(freqs[sym]) / int(np.sum(freqs)))
        if sym == ESCAPE_ID and raw_esc is not None:
            bits += _ESC_EXTRA + 8.0 * len(raw_esc)
        out.append(bits)
        pred.update(sym)
        if max_ctx > 0:
            ctx.append(sym)
            if len(ctx) > max_ctx:
                del ctx[0]
    return out[:-1]


def main() -> int:
    """Compute surprisal rows for several models and save JSON."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--file", type=Path, default=Path("data/processed/val/val_news.txt"))
    parser.add_argument("--prefix-bytes", type=int, default=60_000)
    parser.add_argument("--window-chars", type=int, default=700)
    parser.add_argument("--vocab", type=Path, default=Path("models/vocab.json"))
    parser.add_argument("--adapt-lr", type=float, default=3e-5)
    parser.add_argument("--mix-lr", type=float, default=0.005)
    parser.add_argument("--out", type=Path, default=Path("results/surprisal_sample.json"))
    args = parser.parse_args()
    if "processed/test" in args.file.as_posix():
        raise ValueError("Visualization uses validation text only.")

    raw = args.file.read_bytes()[: args.prefix_bytes]
    raw = raw.decode("utf-8", errors="ignore").encode("utf-8")
    text = raw.decode("utf-8")
    # End the window on a line break so the excerpt reads naturally.
    end = text.rfind("\n", 0, len(text) - 1)
    start = max(0, end - args.window_chars)
    start = text.find("\n", start) + 1
    vocab = Vocab.load(args.vocab)

    ckpt = "models/transformer_ctx256.pt"
    models = {
        "ngram_k5": {"model": "ngram", "order": 5},
        "transformer_ctx256": {"model": "transformer", "checkpoint": ckpt},
        "adaptive_ctx256": {"model": "adaptive", "checkpoint": ckpt, "lr": args.adapt_lr},
        "mixture_gated_adaptive_ctx256": {
            "model": "mixture_gated",
            "checkpoint": ckpt,
            "adaptive": True,
            "lr": args.adapt_lr,
            "mix_lr": args.mix_lr,
        },
    }
    rows = {}
    for name, spec in models.items():
        bits = per_char_bits(raw, spec, vocab)
        if len(bits) != len(text):
            raise RuntimeError(f"{name}: {len(bits)} events for {len(text)} chars")
        rows[name] = [round(b, 3) for b in bits[start:end]]
        print(name, f"window mean bpc = {sum(rows[name]) / len(rows[name]):.4f}")

    payload = {
        "source": str(args.file),
        "prefix_bytes": len(raw),
        "window_start_char": start,
        "window_end_char": end,
        "text": text[start:end],
        "bits": rows,
        "mean_bpc": {k: round(sum(v) / len(v), 4) for k, v in rows.items()},
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
