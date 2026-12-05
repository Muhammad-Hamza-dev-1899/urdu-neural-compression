"""Verify Gate G3 determinism: 10k-position frequency parity + 5x fresh subprocess decodes."""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np

from urducomp.coder import compress_bytes
from urducomp.container import pack_container
from urducomp.transformer import TransformerPredictor
from urducomp.vocab import ESCAPE_ID, Vocab


def check_10k_freq_parity(
    checkpoint_path: Path,
    vocab_path: Path,
    sample_file: Path,
    num_positions: int = 10_000,
) -> dict[str, Any]:
    """Compare encoder and decoder quantized frequency tables over the first 10k positions."""
    vocab = Vocab.load(vocab_path)
    raw = sample_file.read_bytes()

    enc_pred, _, _ = TransformerPredictor.from_checkpoint(checkpoint_path, vocab)
    dec_pred, _, _ = TransformerPredictor.from_checkpoint(checkpoint_path, vocab)

    enc_ctx: list[int] = []
    dec_ctx: list[int] = []
    checked = 0
    for sym_id, _ in vocab.iter_encode_events(raw):
        if checked >= num_positions:
            break
        f_enc = enc_pred.get_freqs(enc_ctx)
        f_dec = dec_pred.get_freqs(dec_ctx)
        if not np.array_equal(f_enc, f_dec):
            raise AssertionError(f"Quantized frequency mismatch at position {checked}!")
        if f_enc.min() < 1 or int(f_enc.sum()) > 65536:
            raise AssertionError(f"Frequency bounds violated at position {checked}!")
        enc_pred.update(sym_id)
        dec_pred.update(sym_id)
        enc_ctx.append(sym_id)
        dec_ctx.append(sym_id)
        if len(enc_ctx) > enc_pred.max_context:
            del enc_ctx[0]
            del dec_ctx[0]
        checked += 1

    return {"positions_checked": checked, "exact_match_pct": 100.0, "escape_id": ESCAPE_ID}


def check_5x_subprocess_decode(
    checkpoint_path: Path,
    vocab_path: Path,
    files: list[Path],
    max_bytes_per_file: int = 8192,
) -> list[dict[str, Any]]:
    """Compress each file once and run 5 independent subprocess decodes verifying SHA-256."""
    vocab = Vocab.load(vocab_path)
    results: list[dict[str, Any]] = []

    for src in files:
        raw = src.read_bytes()[:max_bytes_per_file]
        orig_sha = hashlib.sha256(raw).hexdigest()
        pred, m_hash, cfg = TransformerPredictor.from_checkpoint(checkpoint_path, vocab)
        payload, _ = compress_bytes(raw, pred, vocab, max_context=pred.max_context)
        container = pack_container(raw, payload, "transformer", m_hash, cfg)

        # Write temporary container to scratch path inside results/ or temp via stdin hex
        import tempfile

        with tempfile.TemporaryDirectory() as td:
            uc_path = Path(td) / "test.uc"
            uc_path.write_bytes(container)
            sub_script = (
                "import hashlib; from pathlib import Path; "
                "from urducomp.coder import decompress_bytes; "
                "from urducomp.container import unpack_container, verify_decompressed; "
                "from urducomp.transformer import TransformerPredictor; "
                "from urducomp.vocab import Vocab; "
                f"v = Vocab.load(Path({str(vocab_path)!r})); "
                f"p, mh, _ = TransformerPredictor.from_checkpoint("
                f"Path({str(checkpoint_path)!r}), v); "
                f"hdr, pl = unpack_container("
                f"Path({str(uc_path)!r}).read_bytes(), 'transformer', mh); "
                "out = decompress_bytes(pl, p, v, max_context=p.max_context); "
                "verify_decompressed(out, hdr); "
                "print(hashlib.sha256(out).hexdigest())"
            )
            sub_hashes: list[str] = []
            for _ in range(5):
                proc = subprocess.run(
                    [sys.executable, "-c", sub_script],
                    capture_output=True,
                    text=True,
                    check=True,
                )
                sub_hashes.append(proc.stdout.strip())

        all_ok = all(h == orig_sha for h in sub_hashes)
        if not all_ok:
            raise AssertionError(f"5x subprocess determinism failed on {src}: {sub_hashes}")
        results.append(
            {
                "file": str(src),
                "bytes_tested": len(raw),
                "orig_sha256": orig_sha,
                "subprocess_matches": sum(1 for h in sub_hashes if h == orig_sha),
                "runs": 5,
            }
        )
    return results


def main() -> int:
    """Run Gate G3 determinism verification and save results/determinism_check.json."""
    parser = argparse.ArgumentParser(description="Verify Gate G3 transformer determinism.")
    parser.add_argument("--checkpoint", type=Path, default=Path("models/transformer_ctx256.pt"))
    parser.add_argument("--vocab", type=Path, default=Path("models/vocab.json"))
    parser.add_argument("--sample-file", type=Path, default=Path("data/processed/val/val_news.txt"))
    parser.add_argument("--out", type=Path, default=Path("results/determinism_check.json"))
    parser.add_argument("--positions", type=int, default=10_000)
    args = parser.parse_args()

    freq_parity = check_10k_freq_parity(
        args.checkpoint, args.vocab, args.sample_file, num_positions=args.positions
    )
    print(
        f"10k frequency parity: {freq_parity['positions_checked']} positions checked, "
        f"{freq_parity['exact_match_pct']}% exact match"
    )

    test_files = [
        args.sample_file,
        Path("data/edge_cases/04_mixed_urdu_english.txt"),
        Path("data/edge_cases/07_zwnj_zwj.txt"),
        Path("data/edge_cases/10_invalid_utf8.bin"),
    ]
    sub_results = check_5x_subprocess_decode(args.checkpoint, args.vocab, test_files)
    for row in sub_results:
        print(
            f"5x subprocess decode {row['file']}: "
            f"{row['subprocess_matches']}/{row['runs']} SHA-256 match"
        )

    out_obj = {
        "checkpoint": str(args.checkpoint),
        "freq_parity": freq_parity,
        "subprocess_determinism": sub_results,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out_obj, indent=2) + "\n", encoding="utf-8")
    print(f"Saved determinism check to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
