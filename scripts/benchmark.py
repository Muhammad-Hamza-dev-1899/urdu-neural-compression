"""Held-out test benchmark, edge-case SHA-256 verification, ablations, and fair cost analysis."""

from __future__ import annotations

import argparse
import concurrent.futures
import csv
import hashlib
import json
import resource
import shutil
import subprocess
import sys
import tempfile
import time
from datetime import UTC, datetime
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
from urducomp.vocab import Vocab, count_chars_lossless

# Method label -> command. zstd levels above 19 need --ultra; -T1 pins it to one thread so the
# output does not depend on the machine's core count.
CLASSICAL: dict[str, tuple[str, ...]] = {
    "gzip -9": ("gzip", "-9"),
    "bzip2 -9": ("bzip2", "-9"),
    "xz -9e": ("xz", "-9e"),
    "zstd -22": ("zstd", "--ultra", "-22", "-T1", "-q"),
}


def sha256_hex(raw: bytes) -> str:
    """Return hex SHA-256 of bytes."""
    return hashlib.sha256(raw).hexdigest()


def _worker_measure(args: argparse.Namespace) -> int:
    """Run one compression+decompression measurement in an isolated subprocess for peak RSS."""
    src_path: Path = args.worker_file
    method: str = args.worker_method
    vocab_path: Path = args.vocab
    raw = src_path.read_bytes()
    orig_bytes = len(raw)
    num_chars = count_chars_lossless(raw)
    orig_sha = sha256_hex(raw)

    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        if method in CLASSICAL:
            tool, *flags = CLASSICAL[method]
            exe = shutil.which(tool)
            if exe is None:
                raise RuntimeError(f"Missing baseline executable: {tool}")
            comp_path = tmp / f"out.{tool}"
            t0 = time.perf_counter()
            comp_proc = subprocess.run(
                [exe, *flags, "-c", str(src_path)], capture_output=True, check=True
            )
            comp_sec = max(time.perf_counter() - t0, 1e-9)
            comp_path.write_bytes(comp_proc.stdout)

            t1 = time.perf_counter()
            dec_proc = subprocess.run([exe, "-dc", str(comp_path)], capture_output=True, check=True)
            dec_sec = max(time.perf_counter() - t1, 1e-9)
            recovered = dec_proc.stdout
            comp_bytes = len(comp_proc.stdout)
            payload_bytes = comp_bytes
            ideal_bits = None
            peak_rss_kb = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss
        else:
            vocab = Vocab.load(vocab_path)
            if method == "order0":

                def make_pred() -> tuple[Any, bytes, dict[str, Any], int]:
                    m = Order0Model(vocab.vocab_size)
                    return m, b"\x00" * 32, {"vocab_size": vocab.vocab_size}, 0
            elif method.startswith("ngram_k"):
                order = int(method.split("_k", 1)[1])

                def make_pred() -> tuple[Any, bytes, dict[str, Any], int]:
                    m = WittenBellNgramModel(vocab.vocab_size, order=order, exclusion=True)
                    m_hash = hashlib.sha256(f"ngram-{order}".encode()).digest()
                    return m, m_hash, m.config_dict(), order
            elif method == "ngram_primed_k5":
                primed_path = Path(args.primed_model)
                base_m, file_digest = WittenBellNgramModel.load(primed_path)

                def make_pred() -> tuple[Any, bytes, dict[str, Any], int]:
                    return base_m.clone(), file_digest, base_m.config_dict(), base_m.order
            elif method in ("transformer_ctx64", "transformer_ctx256"):
                from urducomp.transformer import TransformerPredictor

                ckpt_path = Path(args.ckpt_64 if method.endswith("64") else args.ckpt_256)

                def make_pred() -> tuple[Any, bytes, dict[str, Any], int]:
                    p, mh, cfg = TransformerPredictor.from_checkpoint(ckpt_path, vocab)
                    return p, mh, cfg, p.max_context
            elif method == "mixture_ctx256":
                from urducomp.mixture import MixturePredictor
                from urducomp.transformer import TransformerPredictor

                ckpt_path = Path(args.ckpt_256)

                def make_pred() -> tuple[Any, bytes, dict[str, Any], int]:
                    tf_p, tf_h, tf_cfg = TransformerPredictor.from_checkpoint(ckpt_path, vocab)
                    ng_p = WittenBellNgramModel(vocab.vocab_size, order=5, exclusion=True)
                    mix = MixturePredictor(tf_p, ng_p)
                    cfg = {"transformer": tf_cfg, "ngram": ng_p.config_dict()}
                    mh = compute_model_hash("mixture", cfg, extra_bytes=tf_h)
                    return mix, mh, cfg, mix.max_context
            else:
                raise ValueError(f"Unknown benchmark method: {method}")

            t0 = time.perf_counter()
            enc_pred, m_hash, cfg, max_ctx = make_pred()
            payload, ideal_bits = compress_bytes(raw, enc_pred, vocab, max_context=max_ctx)
            container = pack_container(raw, payload, method, m_hash, cfg)
            comp_sec = max(time.perf_counter() - t0, 1e-9)

            t1 = time.perf_counter()
            dec_pred, m_hash_dec, _cfg_dec, max_ctx_dec = make_pred()
            hdr, dec_payload = unpack_container(
                container, expected_model_id=method, expected_model_hash=m_hash_dec
            )
            recovered = decompress_bytes(dec_payload, dec_pred, vocab, max_context=max_ctx_dec)
            verify_decompressed(recovered, hdr)
            dec_sec = max(time.perf_counter() - t1, 1e-9)

            comp_bytes = len(container)
            payload_bytes = len(payload)
            peak_rss_kb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss

    if sha256_hex(recovered) != orig_sha:
        raise AssertionError(f"SHA-256 mismatch for {method} on {src_path}")

    ratio = (orig_bytes / comp_bytes) if comp_bytes > 0 else 0.0
    bpc = (8.0 * comp_bytes / num_chars) if num_chars > 0 else 0.0
    payload_bpc = (8.0 * payload_bytes / num_chars) if num_chars > 0 else 0.0
    ideal_bpc = (ideal_bits / num_chars) if (ideal_bits is not None and num_chars > 0) else None
    coder_overhead_pct = (
        (100.0 * (payload_bytes - ideal_bits / 8.0) / (ideal_bits / 8.0))
        if (ideal_bits is not None and ideal_bits > 0)
        else None
    )

    row = {
        "file": str(src_path),
        "filename": src_path.name,
        "method": method,
        "orig_bytes": orig_bytes,
        "num_chars": num_chars,
        "compressed_bytes": comp_bytes,
        "payload_bytes": payload_bytes,
        "ratio": round(ratio, 4),
        "bpc": round(bpc, 4),
        "payload_bpc": round(payload_bpc, 4),
        "ideal_bpc": round(ideal_bpc, 4) if ideal_bpc is not None else None,
        "coder_overhead_pct": (
            round(coder_overhead_pct, 4) if coder_overhead_pct is not None else None
        ),
        "compress_sec": round(comp_sec, 3),
        "decompress_sec": round(dec_sec, 3),
        "compress_kbps": round((orig_bytes / 1024.0) / comp_sec, 2),
        "decompress_kbps": round((orig_bytes / 1024.0) / dec_sec, 2),
        "peak_ram_mb": round(peak_rss_kb / 1024.0, 2),
        "sha256_match": True,
    }
    print(json.dumps(row))
    return 0


def run_worker(
    src_path: Path,
    method: str,
    vocab_path: Path,
    ckpt_64: Path,
    ckpt_256: Path,
    primed_model: Path,
) -> dict[str, Any]:
    """Invoke worker subprocess and parse JSON row."""
    cmd = [
        sys.executable,
        __file__,
        "--worker",
        "--worker-file",
        str(src_path),
        "--worker-method",
        method,
        "--vocab",
        str(vocab_path),
        "--ckpt-64",
        str(ckpt_64),
        "--ckpt-256",
        str(ckpt_256),
        "--primed-model",
        str(primed_model),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=True)
    return json.loads(proc.stdout.strip().splitlines()[-1])


def model_size_breakdown(
    method: str,
    vocab_path: Path,
    ckpt_64: Path,
    ckpt_256: Path,
    primed_model: Path,
) -> dict[str, int]:
    """Compute exact model storage sizes (fp32, fp16, int8) for fair comparison."""
    vocab_bytes = vocab_path.stat().st_size if vocab_path.is_file() else 0
    if method in CLASSICAL or method.startswith("ngram_k"):
        return {"fp32": 0, "fp16": 0, "int8": 0, "n_params": 0}
    if method == "ngram_primed_k5":
        sz = (primed_model.stat().st_size + vocab_bytes) if primed_model.is_file() else 0
        return {"fp32": sz, "fp16": sz, "int8": sz, "n_params": 0}
    if method in ("transformer_ctx64", "transformer_ctx256", "mixture_ctx256"):
        import torch

        ckpt_path = ckpt_64 if method.endswith("64") else ckpt_256
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        n_params = int(ckpt.get("n_params", 0))
        return {
            "fp32": n_params * 4 + vocab_bytes,
            "fp16": n_params * 2 + vocab_bytes,
            "int8": n_params * 1 + vocab_bytes,
            "n_params": n_params,
        }
    return {"fp32": 0, "fp16": 0, "int8": 0, "n_params": 0}


def compute_fair_comparison(
    rows: list[dict[str, Any]],
    vocab_path: Path,
    ckpt_64: Path,
    ckpt_256: Path,
    primed_model: Path,
    target_filename: str = "test_combined.txt",
) -> list[dict[str, Any]]:
    """Compute fair payload+model sizes and breakeven input sizes on target_filename."""
    sub = [r for r in rows if r["filename"] == target_filename]
    if not sub:
        return []
    bzip_row = next((r for r in sub if r["method"] == "bzip2 -9"), None)
    ng5_row = next((r for r in sub if r["method"] == "ngram_k5"), None)
    bzip_rate = (bzip_row["compressed_bytes"] / bzip_row["orig_bytes"]) if bzip_row else None
    ng5_rate = (ng5_row["compressed_bytes"] / ng5_row["orig_bytes"]) if ng5_row else None

    fair_rows: list[dict[str, Any]] = []
    for r in sub:
        sizes = model_size_breakdown(r["method"], vocab_path, ckpt_64, ckpt_256, primed_model)
        orig_b = r["orig_bytes"]
        n_chars = r["num_chars"]
        m_rate = r["compressed_bytes"] / orig_b

        def breakeven(
            base_rate: float | None, w_bytes: int, cur_rate: float = m_rate
        ) -> float | None:
            if base_rate is None or w_bytes == 0 or cur_rate >= base_rate:
                return None
            return round(w_bytes / (base_rate - cur_rate), 1)

        fair_rows.append(
            {
                "method": r["method"],
                "orig_bytes": orig_b,
                "num_chars": n_chars,
                "payload_only_bytes": r["compressed_bytes"],
                "payload_only_bpc": r["bpc"],
                "n_params": sizes["n_params"],
                "model_bytes_fp32": sizes["fp32"],
                "model_bytes_fp16": sizes["fp16"],
                "model_bytes_int8": sizes["int8"],
                "total_bytes_fp32": r["compressed_bytes"] + sizes["fp32"],
                "total_bpc_fp32": round(8.0 * (r["compressed_bytes"] + sizes["fp32"]) / n_chars, 4),
                "total_bpc_fp16": round(8.0 * (r["compressed_bytes"] + sizes["fp16"]) / n_chars, 4),
                "total_bpc_int8": round(8.0 * (r["compressed_bytes"] + sizes["int8"]) / n_chars, 4),
                "breakeven_vs_bzip2_bytes_fp32": breakeven(bzip_rate, sizes["fp32"]),
                "breakeven_vs_bzip2_bytes_int8": breakeven(bzip_rate, sizes["int8"]),
                "breakeven_vs_ngram5_bytes_fp32": breakeven(ng5_rate, sizes["fp32"]),
                "breakeven_vs_ngram5_bytes_int8": breakeven(ng5_rate, sizes["int8"]),
            }
        )
    return fair_rows


def merge_rows(
    existing: list[dict[str, Any]], new: list[dict[str, Any]], method_order: list[str]
) -> list[dict[str, Any]]:
    """Replace or insert rows by (filename, method), keeping every other saved row unchanged."""
    merged = {(r["filename"], r["method"]): r for r in existing}
    merged.update({(r["filename"], r["method"]): r for r in new})
    rank = {m: i for i, m in enumerate(method_order)}
    return sorted(merged.values(), key=lambda r: (r["filename"], rank.get(r["method"], len(rank))))


def run_edge_case_suite(
    edge_dir: Path,
    vocab_path: Path,
    ckpt_64: Path,
    ckpt_256: Path,
    include_mixture: bool = False,
) -> list[dict[str, Any]]:
    """Verify lossless SHA-256 round-trip across all edge cases for all model families."""
    vocab = Vocab.load(vocab_path)
    edge_files = sorted(p for p in edge_dir.iterdir() if p.is_file() and p.name != ".gitkeep")
    results: list[dict[str, Any]] = []

    models: list[tuple[str, Any]] = [("order0", None), ("ngram_k5", None)]
    if ckpt_64.is_file() or ckpt_256.is_file():
        from urducomp.transformer import TransformerPredictor
    if ckpt_64.is_file():
        models.append(("transformer_ctx64", ckpt_64))
    if ckpt_256.is_file():
        models.append(("transformer_ctx256", ckpt_256))
        if include_mixture:
            from urducomp.mixture import MixturePredictor

            models.append(("mixture_ctx256", ckpt_256))

    for path in edge_files:
        raw = path.read_bytes()
        orig_sha = sha256_hex(raw)
        for name, ckpt in models:
            if name == "order0":
                enc_m = Order0Model(vocab.vocab_size)
                dec_m = Order0Model(vocab.vocab_size)
                max_ctx = 0
            elif name == "ngram_k5":
                enc_m = WittenBellNgramModel(vocab.vocab_size, order=5)
                dec_m = WittenBellNgramModel(vocab.vocab_size, order=5)
                max_ctx = 5
            elif name == "mixture_ctx256":
                tf_enc, _, _ = TransformerPredictor.from_checkpoint(ckpt, vocab)
                tf_dec, _, _ = TransformerPredictor.from_checkpoint(ckpt, vocab)
                enc_m = MixturePredictor(tf_enc, WittenBellNgramModel(vocab.vocab_size, order=5))
                dec_m = MixturePredictor(tf_dec, WittenBellNgramModel(vocab.vocab_size, order=5))
                max_ctx = enc_m.max_context
            else:
                enc_m, _, _ = TransformerPredictor.from_checkpoint(ckpt, vocab)
                dec_m, _, _ = TransformerPredictor.from_checkpoint(ckpt, vocab)
                max_ctx = enc_m.max_context
            payload, _ = compress_bytes(raw, enc_m, vocab, max_context=max_ctx)
            recovered = decompress_bytes(payload, dec_m, vocab, max_context=max_ctx)
            ok = sha256_hex(recovered) == orig_sha
            if not ok:
                raise AssertionError(f"Edge case failure: {path.name} with {name}")
            results.append(
                {
                    "filename": path.name,
                    "method": name,
                    "orig_bytes": len(raw),
                    "payload_bytes": len(payload),
                    "sha256_match": ok,
                }
            )
    return results


def main() -> int:
    """Run held-out test evaluation, ablations, fair cost analysis, and edge-case audit."""
    parser = argparse.ArgumentParser(description="Benchmark UrduComp on held-out test split.")
    parser.add_argument("--test-dir", type=Path, default=Path("data/processed/test"))
    parser.add_argument("--edge-dir", type=Path, default=Path("data/edge_cases"))
    parser.add_argument("--vocab", type=Path, default=Path("models/vocab.json"))
    parser.add_argument("--ckpt-64", type=Path, default=Path("models/transformer_ctx64.pt"))
    parser.add_argument("--ckpt-256", type=Path, default=Path("models/transformer_ctx256.pt"))
    parser.add_argument("--primed-model", type=Path, default=Path("models/ngram_primed_k5.ucng"))
    parser.add_argument("--out-dir", type=Path, default=Path("results"))
    parser.add_argument("--skip-transformer", action="store_true")
    parser.add_argument("--include-mixture", action="store_true")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument(
        "--only-methods",
        nargs="+",
        default=None,
        help="Run only these methods and merge them into the saved rows (skips the edge cases).",
    )
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--worker-file", type=Path, default=None, help=argparse.SUPPRESS)
    parser.add_argument("--worker-method", type=str, default=None, help=argparse.SUPPRESS)
    args = parser.parse_args()

    if args.worker:
        return _worker_measure(args)

    test_files = sorted(p for p in args.test_dir.iterdir() if p.is_file() and p.suffix == ".txt")
    if not test_files:
        raise FileNotFoundError(f"No .txt files found in {args.test_dir}")

    methods = [
        *CLASSICAL,
        "ngram_k1",
        "ngram_k2",
        "ngram_k3",
        "ngram_k4",
        "ngram_k5",
        "ngram_k6",
    ]
    if args.primed_model.is_file():
        methods.append("ngram_primed_k5")
    if not args.skip_transformer:
        if args.ckpt_64.is_file():
            methods.append("transformer_ctx64")
        if args.ckpt_256.is_file():
            methods.append("transformer_ctx256")
            if args.include_mixture:
                methods.append("mixture_ctx256")

    method_order = [*methods]
    if args.only_methods:
        unknown = set(args.only_methods) - set(methods)
        if unknown:
            parser.error(f"unknown or unavailable methods: {sorted(unknown)}")
        methods = [m for m in methods if m in args.only_methods]

    jobs = [(path, method) for path in test_files for method in methods]
    rows: list[dict[str, Any]] = []
    if args.workers <= 1:
        for path, method in jobs:
            print(f"[bench] {path.name:20s} | {method:18s} ...", flush=True)
            row = run_worker(
                path, method, args.vocab, args.ckpt_64, args.ckpt_256, args.primed_model
            )
            rows.append(row)
            print(
                f"  -> {path.name:20s} | {method:18s} | {row['compressed_bytes']:>9,d} B | "
                f"bpc={row['bpc']:.4f} | comp={row['compress_kbps']:.1f} KB/s",
                flush=True,
            )
    else:
        # Dispatch largest / slowest neural jobs first to avoid straggler tails, while
        # preserving original job order when writing rows.
        def _job_priority(item: tuple[int, tuple[Path, str]]) -> tuple[int, int]:
            _idx, (path, method) = item
            is_neural = 1 if ("transformer" in method or "mixture" in method) else 0
            sz = path.stat().st_size
            return (is_neural, sz)

        scheduled = sorted(enumerate(jobs), key=_job_priority, reverse=True)
        with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
            future_map = {
                pool.submit(
                    run_worker,
                    path,
                    method,
                    args.vocab,
                    args.ckpt_64,
                    args.ckpt_256,
                    args.primed_model,
                ): (idx, path, method)
                for idx, (path, method) in scheduled
            }
            ordered: list[tuple[int, dict[str, Any]]] = []
            for fut in concurrent.futures.as_completed(future_map):
                idx, path, method = future_map[fut]
                row = fut.result()
                ordered.append((idx, row))
                print(
                    f"[done] {path.name:20s} | {method:18s} | {row['compressed_bytes']:>9,d} B | "
                    f"bpc={row['bpc']:.4f} | ratio={row['ratio']:.2f}x | "
                    f"comp={row['compress_kbps']:.1f} KB/s | "
                    f"dec={row['decompress_kbps']:.1f} KB/s | RAM={row['peak_ram_mb']:.1f} MB",
                    flush=True,
                )
            ordered.sort(key=lambda item: item[0])
            rows = [r for _idx, r in ordered]

    args.out_dir.mkdir(parents=True, exist_ok=True)
    bench_json = args.out_dir / "benchmark_test.json"
    bench_csv = args.out_dir / "benchmark_test.csv"
    if args.only_methods and bench_json.is_file():
        saved = json.loads(bench_json.read_text(encoding="utf-8"))["rows"]
        rows = merge_rows(saved, rows, method_order)
    bench_json.write_text(
        json.dumps({"timestamp": datetime.now(UTC).isoformat(), "rows": rows}, indent=2) + "\n",
        encoding="utf-8",
    )
    with bench_csv.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    fair_rows = compute_fair_comparison(
        rows, args.vocab, args.ckpt_64, args.ckpt_256, args.primed_model
    )
    (args.out_dir / "fair_comparison.json").write_text(
        json.dumps({"rows": fair_rows}, indent=2) + "\n", encoding="utf-8"
    )

    ablations = {
        "ngram_orders": [
            r
            for r in rows
            if r["filename"] == "test_combined.txt" and r["method"].startswith("ngram_k")
        ],
        "transformer_context": [
            r
            for r in rows
            if r["filename"] == "test_combined.txt" and r["method"].startswith("transformer_ctx")
        ],
    }
    (args.out_dir / "ablations.json").write_text(
        json.dumps(ablations, indent=2) + "\n", encoding="utf-8"
    )

    if args.only_methods:
        print(f"Merged {', '.join(methods)} into {bench_json}")
        return 0

    edge_rows = run_edge_case_suite(
        args.edge_dir, args.vocab, args.ckpt_64, args.ckpt_256, include_mixture=args.include_mixture
    )
    (args.out_dir / "edge_case_roundtrips.json").write_text(
        json.dumps({"rows": edge_rows}, indent=2) + "\n", encoding="utf-8"
    )
    print(f"Saved all benchmark outputs to {args.out_dir}/")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
