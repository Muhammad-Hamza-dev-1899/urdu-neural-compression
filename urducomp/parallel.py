"""Parallel block coding: split input into independent chunks and code them concurrently.

Each chunk is compressed by a *fresh* predictor (built from the same picklable spec) in
its own single-threaded worker process, so Gate G3 determinism is unaffected: chunk ``i``
is decoded by exactly the same deterministic computation that encoded it. The cost is a
"cold start" per chunk (the predictor loses context/adaptation across boundaries); the
benefit is near-linear wall-clock speedup with the number of CPU cores.

Chunk boundaries prefer newline positions and never split a UTF-8 multi-byte character,
so no extra ESCAPE symbols are introduced. The chunk table ``[[raw_len, payload_len], ...]``
is stored in the container's JSON metadata; payloads are simply concatenated.
"""

from __future__ import annotations

import multiprocessing as mp
from collections.abc import Sequence
from typing import Any

from urducomp.coder import compress_bytes, decompress_bytes
from urducomp.factory import build_from_spec
from urducomp.vocab import Vocab

MIN_CHUNK_BYTES = 1024


def split_chunks(raw: bytes, chunk_bytes: int) -> list[bytes]:
    """Split ``raw`` into chunks of at most ``chunk_bytes`` at newline/UTF-8-safe cuts."""
    if chunk_bytes < MIN_CHUNK_BYTES:
        raise ValueError(f"chunk_bytes must be >= {MIN_CHUNK_BYTES}")
    chunks: list[bytes] = []
    start = 0
    n = len(raw)
    while n - start > chunk_bytes:
        hard = start + chunk_bytes
        nl = raw.rfind(b"\n", start + chunk_bytes // 2, hard)
        if nl != -1:
            cut = nl + 1
        else:
            cut = hard
            while cut > start + 1 and (raw[cut] & 0xC0) == 0x80:
                cut -= 1
        chunks.append(raw[start:cut])
        start = cut
    chunks.append(raw[start:])
    return chunks


def _encode_chunk(job: tuple[bytes, dict[str, Any], dict[str, Any]]) -> tuple[bytes, float]:
    data, spec, vocab_state = job
    vocab = Vocab(vocab_state["chars"])
    pred, _h, _cfg, max_ctx = build_from_spec(spec, vocab)
    return compress_bytes(data, pred, vocab, max_context=max_ctx)


def _decode_chunk(job: tuple[bytes, dict[str, Any], dict[str, Any]]) -> bytes:
    payload, spec, vocab_state = job
    vocab = Vocab(vocab_state["chars"])
    pred, _h, _cfg, max_ctx = build_from_spec(spec, vocab)
    return decompress_bytes(payload, pred, vocab, max_context=max_ctx)


def _map(func: Any, jobs: Sequence[Any], workers: int) -> list[Any]:
    if workers <= 1 or len(jobs) <= 1:
        return [func(j) for j in jobs]
    ctx = mp.get_context("spawn")
    with ctx.Pool(processes=min(workers, len(jobs))) as pool:
        return pool.map(func, jobs, chunksize=1)


def compress_chunked(
    raw: bytes,
    spec: dict[str, Any],
    vocab: Vocab,
    chunk_bytes: int,
    workers: int,
) -> tuple[bytes, list[list[int]], float]:
    """Compress ``raw`` as independent chunks; return (payload, chunk_table, ideal_bits)."""
    chunks = split_chunks(raw, chunk_bytes)
    vocab_state = {"chars": vocab.chars}
    results = _map(_encode_chunk, [(c, spec, vocab_state) for c in chunks], workers)
    table = [[len(c), len(p)] for c, (p, _bits) in zip(chunks, results, strict=True)]
    payload = b"".join(p for p, _bits in results)
    ideal_bits = float(sum(bits for _p, bits in results))
    return payload, table, ideal_bits


def decompress_chunked(
    payload: bytes,
    chunk_table: Sequence[Sequence[int]],
    spec: dict[str, Any],
    vocab: Vocab,
    workers: int,
) -> bytes:
    """Invert :func:`compress_chunked` and validate every chunk length."""
    if sum(int(p) for _r, p in chunk_table) != len(payload):
        raise ValueError("Chunk table payload lengths do not match the container payload")
    pieces: list[bytes] = []
    offset = 0
    for _raw_len, pay_len in chunk_table:
        pieces.append(payload[offset : offset + int(pay_len)])
        offset += int(pay_len)
    vocab_state = {"chars": vocab.chars}
    outs = _map(_decode_chunk, [(p, spec, vocab_state) for p in pieces], workers)
    for out, (raw_len, _p) in zip(outs, chunk_table, strict=True):
        if len(out) != int(raw_len):
            raise ValueError("Decoded chunk length does not match the chunk table")
    return b"".join(outs)
