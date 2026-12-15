"""Speed vs. ratio trade-off of parallel block coding on the held-out combined test file.

For each chunk size, compresses ``test_combined.txt`` with independent chunks coded by
``--jobs`` worker processes (each single-threaded, Gate G3 settings), decompresses the
container in parallel, verifies SHA-256, and records wall-clock throughput and bpc.
Results go to ``results/chunked_speed.json``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
from pathlib import Path

from urducomp.container import pack_container, unpack_container, verify_decompressed
from urducomp.factory import build_from_spec, normalize_spec
from urducomp.parallel import compress_chunked, decompress_chunked
from urducomp.vocab import Vocab, count_chars_lossless


def main() -> int:
    """Run the chunk-size grid and save a JSON report."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--file", type=Path, default=Path("data/processed/test/test_combined.txt"))
    parser.add_argument("--chunk-sizes", type=int, nargs="+", default=[65536, 262144, 1048576])
    parser.add_argument("--jobs", type=int, default=10)
    parser.add_argument("--checkpoint", default="models/transformer_ctx256.pt")
    parser.add_argument("--vocab", type=Path, default=Path("models/vocab.json"))
    parser.add_argument("--out", type=Path, default=Path("results/chunked_speed.json"))
    args = parser.parse_args()

    vocab = Vocab.load(args.vocab)
    raw = args.file.read_bytes()
    chars = count_chars_lossless(raw)
    spec = normalize_spec({"model": "transformer", "checkpoint": args.checkpoint})
    _p, m_hash, cfg, _ctx = build_from_spec(spec, vocab)
    kb = len(raw) / 1024.0
    rows = []
    for chunk in args.chunk_sizes:
        t0 = time.perf_counter()
        payload, table, _bits = compress_chunked(raw, spec, vocab, chunk, args.jobs)
        meta = {**cfg, "spec": spec, "chunks": table}
        container = pack_container(raw, payload, "transformer", m_hash, meta)
        t1 = time.perf_counter()
        hdr, pay = unpack_container(container, "transformer", m_hash)
        out = decompress_chunked(pay, table, spec, vocab, args.jobs)
        verify_decompressed(out, hdr)
        t2 = time.perf_counter()
        row = {
            "file": args.file.name,
            "chunk_bytes": chunk,
            "n_chunks": len(table),
            "jobs": args.jobs,
            "compressed_bytes": len(container),
            "bpc": round(8.0 * len(container) / chars, 4),
            "compress_sec": round(t1 - t0, 1),
            "decompress_sec": round(t2 - t1, 1),
            "compress_kbps": round(kb / (t1 - t0), 3),
            "decompress_kbps": round(kb / (t2 - t1), 3),
            "sha256_match": hashlib.sha256(out).digest() == hashlib.sha256(raw).digest(),
        }
        rows.append(row)
        print(json.dumps(row), flush=True)
    report = {"cpu_count": os.cpu_count(), "num_chars": chars, "rows": rows}
    args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
