"""Run classical baselines (gzip -9, bzip2 -9, xz -9e, zstd -22) on val and test splits."""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
import tempfile
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any


def count_chars(raw: bytes) -> int:
    """Return character count using surrogateescape for lossless byte handling."""
    return len(raw.decode("utf-8", errors="surrogateescape"))


def sha256_bytes(raw: bytes) -> str:
    """Return hex SHA-256 digest of bytes."""
    return hashlib.sha256(raw).hexdigest()


def run_tool_benchmark(
    tool: str, compress_args: list[str], src_path: Path, label: str | None = None
) -> dict[str, Any]:
    """Compress and decompress src_path with a CLI compressor and measure metrics."""
    exe = shutil.which(tool)
    if exe is None:
        raise RuntimeError(f"Required baseline compressor '{tool}' not found on PATH.")

    raw = src_path.read_bytes()
    orig_bytes = len(raw)
    num_chars = count_chars(raw)
    orig_sha = sha256_bytes(raw)

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        comp_path = tmp / f"{src_path.name}.{tool}"
        dec_path = tmp / f"{src_path.name}.dec"

        t0 = time.perf_counter()
        comp_proc = subprocess.run(
            [exe, *compress_args, "-c", str(src_path)],
            capture_output=True,
            check=True,
        )
        comp_sec = max(time.perf_counter() - t0, 1e-9)
        comp_path.write_bytes(comp_proc.stdout)

        t1 = time.perf_counter()
        dec_proc = subprocess.run(
            [exe, "-dc", str(comp_path)],
            capture_output=True,
            check=True,
        )
        dec_sec = max(time.perf_counter() - t1, 1e-9)
        dec_path.write_bytes(dec_proc.stdout)

        dec_sha = sha256_bytes(dec_proc.stdout)
        if dec_sha != orig_sha:
            raise AssertionError(f"SHA-256 mismatch for {tool} on {src_path}")

    comp_bytes = len(comp_proc.stdout)
    ratio = (orig_bytes / comp_bytes) if comp_bytes > 0 else 0.0
    bpc = (8.0 * comp_bytes / num_chars) if num_chars > 0 else 0.0

    return {
        "file": str(src_path),
        "filename": src_path.name,
        "method": label or f"{tool} {' '.join(compress_args)}".strip(),
        "orig_bytes": orig_bytes,
        "num_chars": num_chars,
        "compressed_bytes": comp_bytes,
        "ratio": round(ratio, 4),
        "bpc": round(bpc, 4),
        "compress_sec": round(comp_sec, 4),
        "decompress_sec": round(dec_sec, 4),
        "compress_kbps": round((orig_bytes / 1024.0) / comp_sec, 2),
        "decompress_kbps": round((orig_bytes / 1024.0) / dec_sec, 2),
        "sha256_match": True,
    }


def collect_split_files(split_dir: Path) -> list[Path]:
    """Return sorted regular text files in a split directory."""
    if not split_dir.is_dir():
        return []
    return sorted(p for p in split_dir.iterdir() if p.is_file() and p.suffix == ".txt")


def main() -> int:
    """Run gzip -9, bzip2 -9, xz -9e, zstd -22 on val and test splits and save JSON."""
    parser = argparse.ArgumentParser(description="Run classical baseline compressors.")
    parser.add_argument("--val-dir", type=Path, default=Path("data/processed/val"))
    parser.add_argument("--test-dir", type=Path, default=Path("data/processed/test"))
    parser.add_argument("--out", type=Path, default=Path("results/baselines.json"))
    args = parser.parse_args()

    # zstd levels above 19 need --ultra; -T1 keeps the output independent of the core count.
    tools: list[tuple[str, list[str], str]] = [
        ("gzip", ["-9"], "gzip -9"),
        ("bzip2", ["-9"], "bzip2 -9"),
        ("xz", ["-9e"], "xz -9e"),
        ("zstd", ["--ultra", "-22", "-T1", "-q"], "zstd -22"),
    ]

    results: dict[str, Any] = {
        "timestamp": datetime.now(UTC).isoformat(),
        "splits": {"val": [], "test": []},
    }

    for split_name, split_dir in (("val", args.val_dir), ("test", args.test_dir)):
        files = collect_split_files(split_dir)
        if not files:
            raise FileNotFoundError(f"No .txt files found in {split_dir}")
        for path in files:
            for tool, flags, label in tools:
                row = run_tool_benchmark(tool, flags, path, label)
                results["splits"][split_name].append(row)
                print(
                    f"[{split_name}] {row['filename']:22s} | {row['method']:10s} | "
                    f"{row['compressed_bytes']:>9,d} B | {row['bpc']:.4f} bpc | "
                    f"ratio {row['ratio']:.2f}x | {row['compress_kbps']:.1f} KB/s"
                )

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(f"Saved baselines to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
