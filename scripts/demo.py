"""Interactive/CLI side-by-side compression demo with SHA-256 verification."""

from __future__ import annotations

import argparse
import hashlib
import shutil
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any

from urducomp.coder import Order0Model, compress_bytes, decompress_bytes
from urducomp.container import (
    compute_model_hash,
    pack_container,
    unpack_container,
    verify_decompressed,
)
from urducomp.ngram import WittenBellNgramModel
from urducomp.transformer import TransformerPredictor
from urducomp.vocab import Vocab, count_chars_lossless

DEFAULT_URDU_SAMPLE = (
    "پاکستان میں اردو زبان ادب، صحافت اور جدید ٹیکنالوجی کے میدان میں مسلسل ترقی کر رہی ہے۔ "
    "معلوماتی نظریہ کے مطابق اگر کوئی ماڈل اگلے حرف کی درست پیش گوئی کرے تو کم سے کم بٹس میں "
    "مکمل طور پر بے عیب کمپریشن ممکن ہو جاتی ہے۔\n"
)


def run_demo(
    raw: bytes,
    vocab_path: Path,
    ckpt_64: Path,
    ckpt_256: Path,
) -> list[dict[str, Any]]:
    """Run all compressors on raw bytes, verify SHA-256, and return summary rows."""
    orig_sha = hashlib.sha256(raw).hexdigest()
    num_chars = count_chars_lossless(raw)
    vocab = Vocab.load(vocab_path)
    rows: list[dict[str, Any]] = []

    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        in_path = tmp / "input.txt"
        in_path.write_bytes(raw)

        for tool, flags, label in (
            ("gzip", ["-9"], "gzip -9"),
            ("bzip2", ["-9"], "bzip2 -9"),
            ("xz", ["-9e"], "xz -9e"),
            ("zstd", ["--ultra", "-22", "-T1", "-q"], "zstd -22"),
        ):
            exe = shutil.which(tool)
            if not exe:
                continue
            t0 = time.perf_counter()
            comp = subprocess.run(
                [exe, *flags, "-c", str(in_path)], capture_output=True, check=True
            )
            comp_file = tmp / f"out.{tool}"
            comp_file.write_bytes(comp.stdout)
            dec = subprocess.run([exe, "-dc", str(comp_file)], capture_output=True, check=True)
            dt_ms = (time.perf_counter() - t0) * 1000.0
            ok = hashlib.sha256(dec.stdout).hexdigest() == orig_sha
            c_bytes = len(comp.stdout)
            rows.append(
                {
                    "method": label,
                    "orig_bytes": len(raw),
                    "comp_bytes": c_bytes,
                    "ratio": len(raw) / max(c_bytes, 1),
                    "bpc": (8.0 * c_bytes / num_chars) if num_chars else 0.0,
                    "ms": dt_ms,
                    "match": ok,
                }
            )

        learned: list[tuple[str, Any, Any, bytes, dict[str, Any], int]] = []
        o0_cfg = {"vocab_sha256": vocab.sha256()}
        o0_h = compute_model_hash("order0", o0_cfg)
        learned.append(
            (
                "order0",
                Order0Model(vocab.vocab_size),
                Order0Model(vocab.vocab_size),
                o0_h,
                o0_cfg,
                0,
            )
        )

        ng_cfg = {"vocab_sha256": vocab.sha256(), "order": 5}
        ng_h = compute_model_hash("ngram", ng_cfg)
        learned.append(
            (
                "ngram (k=5)",
                WittenBellNgramModel(vocab.vocab_size, order=5),
                WittenBellNgramModel(vocab.vocab_size, order=5),
                ng_h,
                ng_cfg,
                5,
            )
        )

        for label, ckpt in (("transformer (ctx=64)", ckpt_64), ("transformer (ctx=256)", ckpt_256)):
            if ckpt.is_file():
                p_enc, m_h, cfg = TransformerPredictor.from_checkpoint(ckpt, vocab)
                p_dec, _, _ = TransformerPredictor.from_checkpoint(ckpt, vocab)
                learned.append((label, p_enc, p_dec, m_h, cfg, p_enc.max_context))

        for name, enc_m, dec_m, m_hash, cfg, max_ctx in learned:
            t0 = time.perf_counter()
            payload, _ = compress_bytes(raw, enc_m, vocab, max_context=max_ctx)
            container = pack_container(raw, payload, name, m_hash, cfg)
            hdr, unpacked = unpack_container(
                container, expected_model_id=name, expected_model_hash=m_hash
            )
            recovered = decompress_bytes(unpacked, dec_m, vocab, max_context=max_ctx)
            verify_decompressed(recovered, hdr)
            dt_ms = (time.perf_counter() - t0) * 1000.0
            ok = hashlib.sha256(recovered).hexdigest() == orig_sha
            c_bytes = len(container)
            rows.append(
                {
                    "method": name,
                    "orig_bytes": len(raw),
                    "comp_bytes": c_bytes,
                    "ratio": len(raw) / max(c_bytes, 1),
                    "bpc": (8.0 * c_bytes / num_chars) if num_chars else 0.0,
                    "ms": dt_ms,
                    "match": ok,
                }
            )
    return rows


def main() -> int:
    """Run demo on Urdu text or file and print side-by-side results."""
    parser = argparse.ArgumentParser(description="UrduComp side-by-side compression demo.")
    parser.add_argument("--text", type=str, default=None, help="Input Urdu text string.")
    parser.add_argument("--file", type=Path, default=None, help="Input file path.")
    parser.add_argument("--vocab", type=Path, default=Path("models/vocab.json"))
    parser.add_argument("--ckpt-64", type=Path, default=Path("models/transformer_ctx64.pt"))
    parser.add_argument("--ckpt-256", type=Path, default=Path("models/transformer_ctx256.pt"))
    args = parser.parse_args()

    if args.file is not None:
        raw = args.file.read_bytes()
    elif args.text is not None:
        raw = args.text.encode("utf-8")
    else:
        raw = DEFAULT_URDU_SAMPLE.encode("utf-8")

    print(
        f"Input: {len(raw)} bytes ({count_chars_lossless(raw)} chars), "
        f"SHA-256: {hashlib.sha256(raw).hexdigest()[:16]}..."
    )
    print(
        f"{'Method':24s} | {'Comp (B)':>9s} | {'Ratio':>6s} | "
        f"{'bpc':>7s} | {'Time (ms)':>9s} | Verification"
    )
    print("-" * 82)
    rows = run_demo(raw, args.vocab, args.ckpt_64, args.ckpt_256)
    for r in rows:
        badge = "SHA-256 match ✔" if r["match"] else "MISMATCH ✘"
        print(
            f"{r['method']:24s} | {r['comp_bytes']:>9,d} | {r['ratio']:>5.2f}x | "
            f"{r['bpc']:>7.4f} | {r['ms']:>9.1f} | {badge}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
