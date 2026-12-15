"""Command-line interface for UrduComp lossless compression and decompression."""

from __future__ import annotations

import argparse
import hashlib
import sys
from pathlib import Path
from typing import Any

from urducomp.coder import Order0Model, Predictor, compress_bytes, decompress_bytes
from urducomp.container import (
    ContainerError,
    compute_model_hash,
    pack_container,
    unpack_container,
    verify_decompressed,
)
from urducomp.factory import build_from_spec, normalize_spec
from urducomp.ngram import WittenBellNgramModel
from urducomp.vocab import Vocab, count_chars_lossless

SPEC_ONLY_MODELS = ("adaptive", "mixture_gated")
ALL_MODELS = ["order0", "ngram", "transformer", "mixture", *SPEC_ONLY_MODELS]

DEFAULT_VOCAB_PATH = Path("models/vocab.json")


def builtin_fallback_vocab() -> Vocab:
    """Return deterministic self-contained ASCII + Urdu/Arabic fallback vocabulary."""
    chars = ["\n", "\t"]
    chars.extend(chr(c) for c in range(0x20, 0x7F))
    # Core Arabic/Urdu block (0x0600..0x06FF) + Urdu presentation/punctuation chars
    chars.extend(chr(c) for c in range(0x0600, 0x0700))
    for extra in ("\u200c", "\u200d", "\u2018", "\u2019", "\u201c", "\u201d"):
        if extra not in chars:
            chars.append(extra)
    return Vocab(chars)


def resolve_vocab(vocab_path: Path | None) -> tuple[Vocab, str, str | None]:
    """Resolve vocabulary from explicit path, models/vocab.json, or deterministic fallback."""
    if vocab_path is not None:
        return Vocab.load(vocab_path), "file", str(vocab_path)
    if DEFAULT_VOCAB_PATH.is_file():
        return Vocab.load(DEFAULT_VOCAB_PATH), "file", str(DEFAULT_VOCAB_PATH)
    return builtin_fallback_vocab(), "builtin", None


def build_predictor(
    model_id: str,
    vocab: Vocab,
    order: int = 5,
    exclusion: bool = True,
    primed_path: Path | None = None,
    checkpoint_path: Path | None = None,
) -> tuple[Predictor, bytes, dict[str, Any], int]:
    """Instantiate predictor, deterministic model hash, container metadata, and max_context."""
    if model_id == "order0":
        model = Order0Model(vocab.vocab_size)
        cfg = {"vocab_sha256": vocab.sha256(), "vocab_size": vocab.vocab_size}
        m_hash = compute_model_hash("order0", cfg)
        return model, m_hash, cfg, 0

    if model_id == "ngram":
        if primed_path is not None:
            ngram, file_digest = WittenBellNgramModel.load(primed_path)
            if ngram.vocab_size != vocab.vocab_size:
                raise ValueError(
                    f"Primed n-gram vocab_size={ngram.vocab_size} != vocab={vocab.vocab_size}"
                )
            cfg = {
                **ngram.config_dict(),
                "vocab_sha256": vocab.sha256(),
                "primed": True,
                "primed_path": str(primed_path),
            }
            m_hash = compute_model_hash("ngram", cfg, extra_bytes=file_digest)
            return ngram, m_hash, cfg, ngram.order

        ngram = WittenBellNgramModel(
            vocab_size=vocab.vocab_size,
            order=order,
            exclusion=exclusion,
        )
        cfg = {
            **ngram.config_dict(),
            "vocab_sha256": vocab.sha256(),
            "primed": False,
        }
        m_hash = compute_model_hash("ngram", cfg)
        return ngram, m_hash, cfg, ngram.order

    if model_id == "transformer":
        if checkpoint_path is None:
            raise ValueError("--checkpoint is required when using --model transformer")
        from urducomp.transformer import TransformerPredictor

        predictor, m_hash, cfg = TransformerPredictor.from_checkpoint(checkpoint_path, vocab)
        return predictor, m_hash, cfg, predictor.max_context

    if model_id == "mixture":
        if checkpoint_path is None:
            raise ValueError("--checkpoint is required when using --model mixture")
        from urducomp.mixture import MixturePredictor
        from urducomp.transformer import TransformerPredictor

        tf_pred, tf_hash, tf_cfg = TransformerPredictor.from_checkpoint(checkpoint_path, vocab)
        ng_pred = WittenBellNgramModel(
            vocab_size=vocab.vocab_size, order=order, exclusion=exclusion
        )
        mix = MixturePredictor(tf_pred, ng_pred)
        cfg = {
            "transformer": tf_cfg,
            "ngram": ng_pred.config_dict(),
            "vocab_sha256": vocab.sha256(),
        }
        m_hash = compute_model_hash("mixture", cfg, extra_bytes=tf_hash)
        return mix, m_hash, cfg, mix.max_context

    raise ValueError(f"Unsupported model: {model_id}")


def compress_file(
    input_path: Path,
    output_path: Path,
    model_id: str = "ngram",
    order: int = 5,
    exclusion: bool = True,
    vocab_path: Path | None = None,
    primed_path: Path | None = None,
    checkpoint_path: Path | None = None,
    lr: float | None = None,
    chunk_size: int | None = None,
    jobs: int = 1,
) -> dict[str, Any]:
    """Compress input_path into output_path container and return summary stats.

    ``adaptive`` / ``mixture_gated`` models and ``chunk_size`` (parallel block coding) use
    the picklable spec path from :mod:`urducomp.factory`; the spec is stored in metadata.
    """
    raw = input_path.read_bytes()
    vocab, vocab_mode, resolved_vocab_path = resolve_vocab(vocab_path)
    if model_id in SPEC_ONLY_MODELS or chunk_size is not None:
        if primed_path is not None:
            raise ValueError("--primed is not supported with spec-based models or --chunk-size")
        if not exclusion:
            raise ValueError("--no-exclusion is not supported with spec-based models")
        raw_spec: dict[str, Any] = {"model": model_id, "order": order}
        if checkpoint_path is not None:
            raw_spec["checkpoint"] = str(checkpoint_path)
        if lr is not None:
            raw_spec["lr"] = lr
        spec = normalize_spec(raw_spec)
        predictor, m_hash, cfg, max_ctx = build_from_spec(spec, vocab)
        meta: dict[str, Any] = {
            **cfg,
            "spec": spec,
            "vocab_mode": vocab_mode,
            "vocab_path": resolved_vocab_path,
        }
        if chunk_size is not None:
            from urducomp.parallel import compress_chunked

            payload, table, ideal_bits = compress_chunked(raw, spec, vocab, chunk_size, jobs)
            meta["chunks"] = table
        else:
            payload, ideal_bits = compress_bytes(raw, predictor, vocab, max_context=max_ctx)
        container = pack_container(
            raw, payload, model_id=model_id, model_hash=m_hash, metadata=meta
        )
        return _finish_compress(raw, payload, container, ideal_bits, output_path)

    predictor, m_hash, cfg, max_ctx = build_predictor(
        model_id=model_id,
        vocab=vocab,
        order=order,
        exclusion=exclusion,
        primed_path=primed_path,
        checkpoint_path=checkpoint_path,
    )
    meta = {
        **cfg,
        "vocab_mode": vocab_mode,
        "vocab_path": resolved_vocab_path,
    }
    if checkpoint_path is not None:
        meta["checkpoint_path"] = str(checkpoint_path)

    payload, ideal_bits = compress_bytes(raw, predictor, vocab, max_context=max_ctx)
    container = pack_container(raw, payload, model_id=model_id, model_hash=m_hash, metadata=meta)
    return _finish_compress(raw, payload, container, ideal_bits, output_path)


def _finish_compress(
    raw: bytes, payload: bytes, container: bytes, ideal_bits: float, output_path: Path
) -> dict[str, Any]:
    """Write the container and return size/bpc statistics."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_bytes(container)

    n_chars = count_chars_lossless(raw)
    bpc = (8.0 * len(container) / n_chars) if n_chars > 0 else 0.0
    payload_bpc = (8.0 * len(payload) / n_chars) if n_chars > 0 else 0.0
    return {
        "orig_bytes": len(raw),
        "compressed_bytes": len(container),
        "payload_bytes": len(payload),
        "ideal_bits": ideal_bits,
        "num_chars": n_chars,
        "bpc": bpc,
        "payload_bpc": payload_bpc,
        "sha256": hashlib.sha256(raw).hexdigest(),
    }


def decompress_file(
    input_path: Path,
    output_path: Path,
    model_override: str | None = None,
    order_override: int | None = None,
    vocab_override: Path | None = None,
    primed_override: Path | None = None,
    checkpoint_override: Path | None = None,
    jobs: int = 1,
) -> dict[str, Any]:
    """Decompress container input_path to output_path and verify model hash + SHA-256."""
    blob = input_path.read_bytes()
    header, _ = unpack_container(blob)
    meta = header.metadata
    model_id = model_override or header.model_id

    if vocab_override is not None:
        vocab = Vocab.load(vocab_override)
    elif meta.get("vocab_mode") == "builtin":
        vocab = builtin_fallback_vocab()
    else:
        v_path = Path(meta["vocab_path"]) if meta.get("vocab_path") else DEFAULT_VOCAB_PATH
        vocab = Vocab.load(v_path)

    if isinstance(meta.get("spec"), dict):
        spec = dict(meta["spec"])
        if checkpoint_override is not None:
            spec["checkpoint"] = str(checkpoint_override)
        spec = normalize_spec(spec)
        predictor, expected_hash, _cfg, max_ctx = build_from_spec(spec, vocab)
        header, payload = unpack_container(
            blob, expected_model_id=model_id, expected_model_hash=expected_hash
        )
        if isinstance(meta.get("chunks"), list):
            from urducomp.parallel import decompress_chunked

            recovered = decompress_chunked(payload, meta["chunks"], spec, vocab, jobs)
        else:
            recovered = decompress_bytes(payload, predictor, vocab, max_context=max_ctx)
        verify_decompressed(recovered, header)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_bytes(recovered)
        return {
            "orig_bytes": len(recovered),
            "compressed_bytes": len(blob),
            "sha256": hashlib.sha256(recovered).hexdigest(),
        }

    ngram_meta = meta.get("ngram") if isinstance(meta.get("ngram"), dict) else {}
    order = (
        order_override
        if order_override is not None
        else int(meta.get("order", ngram_meta.get("order", 5)))
    )
    exclusion = bool(meta.get("exclusion", ngram_meta.get("exclusion", True)))
    primed_path = (
        primed_override
        if primed_override is not None
        else (Path(meta["primed_path"]) if meta.get("primed") and meta.get("primed_path") else None)
    )
    checkpoint_path = (
        checkpoint_override
        if checkpoint_override is not None
        else (Path(meta["checkpoint_path"]) if meta.get("checkpoint_path") else None)
    )

    predictor, expected_hash, _cfg, max_ctx = build_predictor(
        model_id=model_id,
        vocab=vocab,
        order=order,
        exclusion=exclusion,
        primed_path=primed_path,
        checkpoint_path=checkpoint_path,
    )
    header, payload = unpack_container(
        blob,
        expected_model_id=model_id,
        expected_model_hash=expected_hash,
    )
    recovered = decompress_bytes(payload, predictor, vocab, max_context=max_ctx)
    verify_decompressed(recovered, header)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_bytes(recovered)
    return {
        "orig_bytes": len(recovered),
        "compressed_bytes": len(blob),
        "sha256": hashlib.sha256(recovered).hexdigest(),
    }


def build_parser() -> argparse.ArgumentParser:
    """Create CLI argument parser."""
    parser = argparse.ArgumentParser(
        prog="urducomp",
        description="Learned lossless compressor for Urdu text.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_comp = sub.add_parser("compress", help="Compress a file to .uc container.")
    p_comp.add_argument(
        "--model",
        choices=ALL_MODELS,
        default="ngram",
        help="Predictor model type (default: ngram).",
    )
    p_comp.add_argument("--order", type=int, default=5, help="N-gram order 0..6 (default: 5).")
    p_comp.add_argument("--no-exclusion", action="store_true", help="Disable PPM exclusion.")
    p_comp.add_argument("--vocab", type=Path, default=None, help="Path to vocabulary JSON.")
    p_comp.add_argument("--primed", type=Path, default=None, help="Path to primed n-gram model.")
    p_comp.add_argument("--checkpoint", type=Path, default=None, help="Transformer checkpoint.")
    p_comp.add_argument(
        "--lr", type=float, default=None, help="Online learning rate for --model adaptive."
    )
    p_comp.add_argument(
        "--chunk-size",
        type=int,
        default=None,
        help="Parallel block coding: independent chunks of at most this many bytes.",
    )
    p_comp.add_argument("--jobs", type=int, default=1, help="Worker processes for chunks.")
    p_comp.add_argument("input_file", type=Path, help="Input file path.")
    p_comp.add_argument("output_file", type=Path, help="Output .uc container path.")

    p_dec = sub.add_parser("decompress", help="Decompress a .uc container and verify SHA-256.")
    p_dec.add_argument(
        "--model",
        choices=ALL_MODELS,
        default=None,
        help="Optional explicit model ID (verified against header).",
    )
    p_dec.add_argument("--order", type=int, default=None, help="Optional explicit n-gram order.")
    p_dec.add_argument("--vocab", type=Path, default=None, help="Optional explicit vocab JSON.")
    p_dec.add_argument("--primed", type=Path, default=None, help="Optional primed n-gram model.")
    p_dec.add_argument("--checkpoint", type=Path, default=None, help="Transformer checkpoint.")
    p_dec.add_argument("--jobs", type=int, default=1, help="Worker processes for chunks.")
    p_dec.add_argument("input_file", type=Path, help="Compressed .uc container path.")
    p_dec.add_argument("output_file", type=Path, help="Restored output file path.")

    return parser


def main(argv: list[str] | None = None) -> int:
    """CLI entry point returning 0 on success."""
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        if args.command == "compress":
            stats = compress_file(
                input_path=args.input_file,
                output_path=args.output_file,
                model_id=args.model,
                order=args.order,
                exclusion=not args.no_exclusion,
                vocab_path=args.vocab,
                primed_path=args.primed,
                checkpoint_path=args.checkpoint,
                lr=args.lr,
                chunk_size=args.chunk_size,
                jobs=args.jobs,
            )
            print(
                f"Compressed {args.input_file} -> {args.output_file} "
                f"({stats['orig_bytes']:,d} B -> {stats['compressed_bytes']:,d} B, "
                f"{stats['bpc']:.4f} bpc, SHA-256 {stats['sha256'][:12]}...)"
            )
            return 0

        if args.command == "decompress":
            stats = decompress_file(
                input_path=args.input_file,
                output_path=args.output_file,
                model_override=args.model,
                order_override=args.order,
                vocab_override=args.vocab,
                primed_override=args.primed,
                checkpoint_override=args.checkpoint,
                jobs=args.jobs,
            )
            print(
                f"Decompressed {args.input_file} -> {args.output_file} "
                f"({stats['orig_bytes']:,d} B, SHA-256 match {stats['sha256'][:12]}...)"
            )
            return 0
    except (ContainerError, FileNotFoundError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
