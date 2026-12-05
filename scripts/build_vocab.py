"""Build training-only vocabulary models/vocab.json from data/processed/train."""

from __future__ import annotations

import argparse
from pathlib import Path

from urducomp.vocab import Vocab


def main() -> int:
    """Build and persist character vocabulary strictly from training split."""
    parser = argparse.ArgumentParser(description="Build UrduComp vocabulary from train split.")
    parser.add_argument(
        "--train-file", type=Path, default=Path("data/processed/train/train_combined.txt")
    )
    parser.add_argument("--out", type=Path, default=Path("models/vocab.json"))
    parser.add_argument("--min-freq", type=int, default=20)
    parser.add_argument("--max-chars", type=int, default=350)
    args = parser.parse_args()

    vocab = Vocab.from_train_file(args.train_file, min_freq=args.min_freq, max_chars=args.max_chars)
    vocab.save(args.out)
    print(
        f"Saved vocabulary ({vocab.vocab_size} symbols, sha256={vocab.sha256()[:12]}...) "
        f"to {args.out}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
