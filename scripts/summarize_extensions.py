"""Aggregate extension results into results/extensions_summary.json (every report number).

Combines the original held-out benchmark (results/benchmark_test.json) with the extension
runs (results/extensions_test.jsonl), the validation tuning grid (results/tuning/*.json),
the int8 sizes, the n-gram escape ablation, and the chunked-speed experiment.

"Test-set total" = the three disjoint held-out documents (test_news_1, test_news_2,
test_wiki_1): bpc = 8 * sum(compressed bytes) / sum(characters). test_combined.txt is the
concatenation of these three files, so the totals cover exactly the same text.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

TEST_FILES = ("test_news_1.txt", "test_news_2.txt", "test_wiki_1.txt")
FP32_MODEL_BYTES = 7365722  # fp32 weights + vocab, as counted in results/fair_comparison.json


def _load_rows(bench: Path, ext: Path) -> list[dict[str, Any]]:
    rows = [r for r in json.loads(bench.read_text())["rows"] if r["filename"] in TEST_FILES]
    if ext.is_file():
        seen: dict[tuple[str, str], dict[str, Any]] = {}
        for line in ext.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                seen[(r["filename"], r["method"])] = r  # last run wins
        rows.extend(seen.values())
    return rows


def _totals(rows: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    by_method: dict[str, list[dict[str, Any]]] = {}
    for r in rows:
        by_method.setdefault(r["method"], []).append(r)
    out: dict[str, dict[str, Any]] = {}
    for m, rs in by_method.items():
        if sorted(r["filename"] for r in rs) != sorted(TEST_FILES):
            continue
        comp = sum(r["compressed_bytes"] for r in rs)
        chars = sum(r["num_chars"] for r in rs)
        orig = sum(r["orig_bytes"] for r in rs)
        c_sec = sum(r["compress_sec"] for r in rs)
        d_sec = sum(r["decompress_sec"] for r in rs)
        out[m] = {
            "compressed_bytes": comp,
            "num_chars": chars,
            "orig_bytes": orig,
            "bpc": round(8.0 * comp / chars, 4),
            "ratio": round(orig / comp, 4),
            "compress_kbps": round(orig / 1024.0 / c_sec, 3),
            "decompress_kbps": round(orig / 1024.0 / d_sec, 3),
            "per_file_bpc": {r["filename"]: r["bpc"] for r in rs},
            "all_sha256_match": all(r["sha256_match"] for r in rs),
        }
    return out


def _rel(a: float, b: float) -> float:
    """Relative reduction of a vs b in percent."""
    return round(100.0 * (b - a) / b, 2)


def main() -> int:
    """Build the summary JSON."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=Path("results"))
    parser.add_argument("--out", type=Path, default=Path("results/extensions_summary.json"))
    args = parser.parse_args()
    res = args.results

    rows = _load_rows(res / "benchmark_test.json", res / "extensions_test.jsonl")
    totals = _totals(rows)
    ref = totals.get("transformer_ctx256")
    gains = {}
    for m, t in totals.items():
        gains[m] = {
            f"reduction_vs_{b}_pct": _rel(t["bpc"], totals[b]["bpc"])
            for b in ("transformer_ctx256", "ngram_k6", "xz -9e", "zstd -22", "bzip2 -9")
            if b in totals and b != m
        }
        if ref and m != "transformer_ctx256":
            gains[m]["per_file_reduction_vs_transformer_ctx256_pct"] = {
                f: _rel(v, ref["per_file_bpc"][f]) for f, v in t["per_file_bpc"].items()
            }

    tuning = []
    static_bpc = None
    for p in sorted((res / "tuning").glob("*.json")):
        d = json.loads(p.read_text())
        if d["max_bytes_per_file"] != 100_000:
            continue
        tuning.append({"name": d["name"], "spec": d["spec"], "val_bpc": d["ideal_bpc"]})
        if d["name"] == "static_ctx256":
            static_bpc = d["ideal_bpc"]
    if static_bpc:
        for t in tuning:
            t["val_gain_vs_static_pct"] = _rel(t["val_bpc"], static_bpc)
    tuning.sort(key=lambda t: t["val_bpc"])

    int8 = json.loads((res / "int8_quantization.json").read_text())
    int8_bytes = next(r["int8_bytes"] for r in int8 if "ctx256" in r["source"])

    fair = []
    bz = totals.get("bzip2 -9")
    for m, model_bytes in (
        ("transformer_ctx256", FP32_MODEL_BYTES),
        ("transformer_ctx256_int8", int8_bytes),
        ("adaptive_ctx256", FP32_MODEL_BYTES),
        ("adaptive_ctx256_int8", int8_bytes),
        ("mixture_gated_adaptive_ctx256", FP32_MODEL_BYTES),
    ):
        if m not in totals or bz is None:
            continue
        t = totals[m]
        saved_per_char = (bz["bpc"] - t["bpc"]) / 8.0  # bytes saved per character
        breakeven_chars = model_bytes / saved_per_char
        fair.append(
            {
                "method": m,
                "model_bytes": model_bytes,
                "payload_bytes": t["compressed_bytes"],
                "total_bytes": t["compressed_bytes"] + model_bytes,
                "breakeven_chars_vs_bzip2": round(breakeven_chars),
                "breakeven_mb_vs_bzip2": round(
                    breakeven_chars * t["orig_bytes"] / t["num_chars"] / 1e6, 1
                ),
            }
        )

    summary: dict[str, Any] = {
        "test_total": totals,
        "gains": gains,
        "tuning_val": tuning,
        "fair_comparison_v2": fair,
    }
    for name in ("ngram_smoothing_ablation.json", "chunked_speed.json", "surprisal_sample.json"):
        p = res / name
        if p.is_file():
            d = json.loads(p.read_text())
            if name == "surprisal_sample.json":
                d = {"mean_bpc": d["mean_bpc"]}
            summary[name.removesuffix(".json")] = d
    if ref and "chunked_speed" in summary:
        for r in summary["chunked_speed"]["rows"]:
            r["speedup_vs_single_stream"] = round(r["compress_kbps"] / ref["compress_kbps"], 2)
            r["bpc_cost_vs_single_stream"] = round(r["bpc"] - ref["bpc"], 4)

    args.out.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({m: t["bpc"] for m, t in sorted(totals.items(), key=lambda x: x[1]["bpc"])}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
