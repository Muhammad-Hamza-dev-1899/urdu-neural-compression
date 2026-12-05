"""Train and save a primed Witten-Bell n-gram model strictly from training text."""

from __future__ import annotations

import argparse
from pathlib import Path

from urducomp.ngram import WittenBellNgramModel
from urducomp.vocab import Vocab


def main() -> int:
    """Prime order-5 Witten-Bell n-gram model on train split and save binary artifact."""
    parser = argparse.ArgumentParser(description="Prime Witten-Bell n-gram model on train split.")
    parser.add_argument(
        "--train-file", type=Path, default=Path("data/processed/train/train_combined.txt")
    )
    parser.add_argument("--vocab", type=Path, default=Path("models/vocab.json"))
    parser.add_argument("--out", type=Path, default=Path("models/ngram_primed_k5.ucng"))
    parser.add_argument("--order", type=int, default=5)
    parser.add_argument("--max-mb", type=int, default=15)
    parser.add_argument("--min-ctx-total", type=int, default=3)
    args = parser.parse_args()

    vocab = Vocab.load(args.vocab)
    model = WittenBellNgramModel(vocab_size=vocab.vocab_size, order=args.order, exclusion=True)
    model.prime_from_train_file(
        args.train_file,
        vocab,
        max_bytes=args.max_mb * 1_000_000,
        min_ctx_total=args.min_ctx_total,
    )
    sha = model.save(args.out)
    size_mb = args.out.stat().st_size / (1024 * 1024)
    print(
        f"Saved primed n-gram (order={args.order}, min_ctx={args.min_ctx_total}) "
        f"to {args.out} ({size_mb:.2f} MB, sha256={sha.hex()[:12]}...)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
