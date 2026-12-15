"""Generate evaluation and ablation plots under docs/figures/ from results/ JSON files."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def plot_bpc_comparison(bench_path: Path, out_dir: Path) -> None:
    """Plot held-out test bpc comparison across all methods on test_combined.txt."""
    data = json.loads(bench_path.read_text(encoding="utf-8"))
    rows = [r for r in data["rows"] if r["filename"] == "test_combined.txt"]
    if not rows:
        return
    rows.sort(key=lambda r: r["bpc"], reverse=True)
    methods = [r["method"] for r in rows]
    bpcs = [r["bpc"] for r in rows]
    colors = [
        "#6c757d"
        if m in ("gzip -9", "bzip2 -9", "xz -9e", "zstd -22")
        else ("#2a9d8f" if m.startswith("ngram") else "#e76f51")
        for m in methods
    ]

    fig, ax = plt.subplots(figsize=(9, 5))
    bars = ax.barh(methods, bpcs, color=colors)
    ax.set_xlabel("Bits per Character (bpc, lower is better)")
    ax.set_title("Urdu Compression on Held-Out Test Split (test_combined.txt)")
    ax.set_xlim(0, max(bpcs) * 1.14)
    ax.grid(axis="x", linestyle="--", alpha=0.4)
    for bar, val in zip(bars, bpcs, strict=True):
        ax.text(val + 0.03, bar.get_y() + bar.get_height() / 2, f"{val:.3f}", va="center")
    fig.tight_layout()
    fig.savefig(out_dir / "bpc_comparison.png", dpi=160)
    plt.close(fig)


def plot_ngram_ablation(ablation_path: Path, bench_path: Path, out_dir: Path) -> None:
    """Plot n-gram order 1-6 bpc curve with classical baselines for reference."""
    abl = json.loads(ablation_path.read_text(encoding="utf-8"))
    bench = json.loads(bench_path.read_text(encoding="utf-8"))
    ng_rows = sorted(abl["ngram_orders"], key=lambda r: int(r["method"].split("_k")[1]))
    if not ng_rows:
        return
    orders = [int(r["method"].split("_k")[1]) for r in ng_rows]
    bpcs = [r["bpc"] for r in ng_rows]

    comb = {r["method"]: r["bpc"] for r in bench["rows"] if r["filename"] == "test_combined.txt"}

    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    ax.plot(orders, bpcs, marker="o", linewidth=2, color="#2a9d8f", label="Adaptive n-gram (PPM-D)")
    if "bzip2 -9" in comb:
        ax.axhline(comb["bzip2 -9"], linestyle="--", color="#264653", label="bzip2 -9")
    if "xz -9e" in comb:
        ax.axhline(comb["xz -9e"], linestyle=":", color="#e9c46a", label="xz -9e")
    for k, val in zip(orders, bpcs, strict=True):
        ax.annotate(f"{val:.3f}", (k, val), textcoords="offset points", xytext=(0, 8), ha="center")
    ax.set_xticks(orders)
    ax.set_xlabel("N-gram Context Order (k)")
    ax.set_ylabel("Bits per Character (bpc)")
    ax.set_title("Ablation: Adaptive N-gram Compression vs Context Order")
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_dir / "ngram_order_ablation.png", dpi=160)
    plt.close(fig)


def plot_training_curves(results_dir: Path, out_dir: Path) -> None:
    """Plot train/val bpc curves for ctx=64 and ctx=256 transformer runs."""
    files = sorted(results_dir.glob("train_ctx*.json"))
    if not files:
        return
    fig, ax = plt.subplots(figsize=(8, 4.8))
    palette = ["#e76f51", "#264653", "#2a9d8f", "#f4a261"]
    for idx, fpath in enumerate(files):
        data = json.loads(fpath.read_text(encoding="utf-8"))
        hist = data.get("history", [])
        if not hist:
            continue
        epochs = [h["epoch"] for h in hist]
        tr = [h["train_bpc"] for h in hist]
        va = [h["val_bpc"] for h in hist]
        ctx = data["config"]["max_seq_len"]
        c = palette[idx % len(palette)]
        ax.plot(epochs, tr, linestyle="--", color=c, alpha=0.75, label=f"ctx={ctx} train")
        ax.plot(epochs, va, marker="o", linewidth=2, color=c, label=f"ctx={ctx} val")

    ax.set_xlabel("Epoch")
    ax.set_ylabel("Bits per Character (bpc)")
    ax.set_title("Character Transformer Training and Validation Loss (bpc)")
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_dir / "training_curves.png", dpi=160)
    plt.close(fig)


def plot_speed_vs_bpc(bench_path: Path, out_dir: Path) -> None:
    """Plot compression speed (log KB/s) vs bpc on test_combined.txt."""
    data = json.loads(bench_path.read_text(encoding="utf-8"))
    rows = [r for r in data["rows"] if r["filename"] == "test_combined.txt"]
    if not rows:
        return
    fig, ax = plt.subplots(figsize=(8, 4.8))
    offsets = {
        "mixture_ctx256": (-4, -14),
        "transformer_ctx256": (8, 5),
        "transformer_ctx64": (8, 5),
        "ngram_k5": (7, 5),
        "ngram_k6": (-52, 0),
        "ngram_primed_k5": (8, -6),
        "bzip2 -9": (-40, 8),
        "gzip -9": (-36, 8),
        "zstd -22": (-18, 9),
        "xz -9e": (-16, -15),
    }
    for r in rows:
        ax.scatter(r["compress_kbps"], r["bpc"], s=70)
        dx, dy = offsets.get(r["method"], (6, 4))
        ax.annotate(
            r["method"],
            (r["compress_kbps"], r["bpc"]),
            textcoords="offset points",
            xytext=(dx, dy),
            fontsize=8,
        )
    ax.set_xscale("log")
    ax.set_xlim(0.35, max(r["compress_kbps"] for r in rows) * 2.5)
    ax.set_ylim(1.25, max(r["bpc"] for r in rows) + 0.25)
    ax.set_xlabel("Compression Speed (KB/s, log scale)")
    ax.set_ylabel("Bits per Character (bpc, lower is better)")
    ax.set_title("Speed vs Compression Quality Trade-off (Held-Out Test)")
    ax.grid(True, which="both", linestyle="--", alpha=0.35)
    fig.tight_layout()
    fig.savefig(out_dir / "speed_vs_bpc.png", dpi=160)
    plt.close(fig)


def plot_transformer_ctx_ablation(ablation_path: Path, out_dir: Path) -> None:
    """Plot ctx=64 vs ctx=256 bpc comparison if transformer results exist."""
    abl = json.loads(ablation_path.read_text(encoding="utf-8"))
    tf_rows = abl.get("transformer_context", [])
    if not tf_rows:
        return
    tf_rows.sort(key=lambda r: int(r["method"].split("ctx")[1]))
    labels = [r["method"] for r in tf_rows]
    bpcs = [r["bpc"] for r in tf_rows]

    fig, ax = plt.subplots(figsize=(6, 4))
    bars = ax.bar(labels, bpcs, color=["#f4a261", "#e76f51"][: len(labels)], width=0.5)
    for bar, val in zip(bars, bpcs, strict=True):
        ax.text(bar.get_x() + bar.get_width() / 2, val + 0.02, f"{val:.4f}", ha="center")
    ax.set_ylabel("Bits per Character (bpc)")
    ax.set_title("Ablation: Transformer Context Length (64 vs 256)")
    ax.set_ylim(0, max(bpcs) * 1.12)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    fig.tight_layout()
    fig.savefig(out_dir / "transformer_ctx_ablation.png", dpi=160)
    plt.close(fig)


def main() -> int:
    """Generate all figures under docs/figures/."""
    parser = argparse.ArgumentParser(description="Generate evaluation plots for UrduComp.")
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    parser.add_argument("--out-dir", type=Path, default=Path("docs/figures"))
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    bench_path = args.results_dir / "benchmark_test.json"
    abl_path = args.results_dir / "ablations.json"

    if bench_path.is_file():
        plot_bpc_comparison(bench_path, args.out_dir)
        plot_speed_vs_bpc(bench_path, args.out_dir)
    if abl_path.is_file() and bench_path.is_file():
        plot_ngram_ablation(abl_path, bench_path, args.out_dir)
        plot_transformer_ctx_ablation(abl_path, args.out_dir)
    plot_training_curves(args.results_dir, args.out_dir)
    print(f"Generated figures under {args.out_dir}/")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
