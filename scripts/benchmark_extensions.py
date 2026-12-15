"""Held-out test benchmark for the extension predictors (real coding + SHA-256 checks).

Each (file, method) pair runs in its own subprocess: compress with a fresh predictor,
then decompress with another fresh predictor built from the same spec, verify the
container's model hash, byte length, and SHA-256, and record size/bpc/speed/RAM.
Rows are appended to ``results/extensions_test.jsonl`` as they finish, so long runs can
be resumed (``--skip-done``). Hyperparameters come from ``results/tuning/`` (validation).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import resource
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from urducomp.coder import compress_bytes, decompress_bytes
from urducomp.container import pack_container, unpack_container, verify_decompressed
from urducomp.factory import build_from_spec, normalize_spec
from urducomp.vocab import Vocab, count_chars_lossless

CKPT = "models/transformer_ctx256.pt"
CKPT_INT8 = "models/transformer_ctx256_int8.pt"


def method_specs(adapt_lr: float, mix_lr: float) -> dict[str, dict[str, Any]]:
    """Return the extension methods keyed by benchmark name."""
    return {
        "transformer_ctx256_int8": {"model": "transformer", "checkpoint": CKPT_INT8},
        "adaptive_ctx256": {"model": "adaptive", "checkpoint": CKPT, "lr": adapt_lr},
        "adaptive_ctx256_int8": {"model": "adaptive", "checkpoint": CKPT_INT8, "lr": adapt_lr},
        "mixture_gated_ctx256": {"model": "mixture_gated", "checkpoint": CKPT, "mix_lr": mix_lr},
        "mixture_gated_adaptive_ctx256": {
            "model": "mixture_gated",
            "checkpoint": CKPT,
            "adaptive": True,
            "lr": adapt_lr,
            "mix_lr": mix_lr,
        },
    }


def worker(file_path: Path, name: str, spec: dict[str, Any], vocab_path: Path) -> dict[str, Any]:
    """Compress + decompress one file with one spec and return a result row."""
    vocab = Vocab.load(vocab_path)
    raw = file_path.read_bytes()
    spec = normalize_spec(spec)

    t0 = time.perf_counter()
    enc, m_hash, cfg, max_ctx = build_from_spec(spec, vocab)
    payload, ideal_bits = compress_bytes(raw, enc, vocab, max_context=max_ctx)
    container = pack_container(raw, payload, spec["model"], m_hash, {**cfg, "spec": spec})
    comp_sec = time.perf_counter() - t0

    t1 = time.perf_counter()
    dec, m_hash_dec, _c, max_ctx_dec = build_from_spec(spec, vocab)
    hdr, dec_payload = unpack_container(
        container, expected_model_id=spec["model"], expected_model_hash=m_hash_dec
    )
    recovered = decompress_bytes(dec_payload, dec, vocab, max_context=max_ctx_dec)
    verify_decompressed(recovered, hdr)
    dec_sec = time.perf_counter() - t1
    if hashlib.sha256(recovered).digest() != hashlib.sha256(raw).digest():
        raise AssertionError(f"SHA-256 mismatch: {name} on {file_path}")

    chars = count_chars_lossless(raw)
    kb = len(raw) / 1024.0
    return {
        "file": str(file_path),
        "filename": file_path.name,
        "method": name,
        "spec": spec,
        "orig_bytes": len(raw),
        "num_chars": chars,
        "compressed_bytes": len(container),
        "payload_bytes": len(payload),
        "ratio": round(len(raw) / len(container), 4),
        "bpc": round(8.0 * len(container) / chars, 4),
        "payload_bpc": round(8.0 * len(payload) / chars, 4),
        "ideal_bpc": round(ideal_bits / chars, 4),
        "coder_overhead_pct": round(100.0 * (len(payload) - ideal_bits / 8) / (ideal_bits / 8), 4),
        "compress_sec": round(comp_sec, 1),
        "decompress_sec": round(dec_sec, 1),
        "compress_kbps": round(kb / comp_sec, 3),
        "decompress_kbps": round(kb / dec_sec, 3),
        "peak_ram_mb": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0, 1),
        "n_online_updates": int(getattr(getattr(dec, "transformer", dec), "num_updates", 0)),
        "sha256_match": True,
    }


def main() -> int:
    """Dispatch (file, method) subprocess jobs and append JSONL rows."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--files",
        type=Path,
        nargs="+",
        default=[
            Path("data/processed/test/test_news_1.txt"),
            Path("data/processed/test/test_news_2.txt"),
            Path("data/processed/test/test_wiki_1.txt"),
        ],
    )
    parser.add_argument("--methods", nargs="+", default=None)
    parser.add_argument("--adapt-lr", type=float, default=1e-4)
    parser.add_argument("--mix-lr", type=float, default=0.02)
    parser.add_argument("--vocab", type=Path, default=Path("models/vocab.json"))
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--out", type=Path, default=Path("results/extensions_test.jsonl"))
    parser.add_argument("--skip-done", action="store_true")
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--worker-file", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--worker-name", help=argparse.SUPPRESS)
    parser.add_argument("--worker-spec", help=argparse.SUPPRESS)
    args = parser.parse_args()

    if args.worker:
        row = worker(args.worker_file, args.worker_name, json.loads(args.worker_spec), args.vocab)
        print(json.dumps(row))
        return 0

    specs = method_specs(args.adapt_lr, args.mix_lr)
    names = args.methods or list(specs)
    done: set[tuple[str, str]] = set()
    if args.skip_done and args.out.is_file():
        for line in args.out.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                done.add((r["filename"], r["method"]))
    # Longest files first so the pool drains evenly.
    files = sorted(args.files, key=lambda p: -p.stat().st_size)
    jobs = [(f, n) for f in files for n in names if (f.name, n) not in done]

    def run(job: tuple[Path, str]) -> None:
        f, n = job
        cmd = [
            sys.executable,
            "-u",
            __file__,
            "--worker",
            "--worker-file",
            str(f),
            "--worker-name",
            n,
            "--worker-spec",
            json.dumps(specs[n]),
            "--vocab",
            str(args.vocab),
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True)
        if proc.returncode != 0:
            print(f"FAILED {n} {f.name}\n{proc.stderr[-2000:]}", flush=True)
            return
        row = proc.stdout.strip().splitlines()[-1]
        with args.out.open("a", encoding="utf-8") as fh:
            fh.write(row + "\n")
        print(row, flush=True)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        list(ex.map(run, jobs))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
