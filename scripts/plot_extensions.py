"""Figures for the extensions, drawn from results/extensions_summary.json and results/tuning/."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker

INK, INK2, GRID = "#191919", "#666666", "#e7e7e7"
GRAY, AQUA, BLUE, ORANGE = "#9c9c9c", "#00b894", "#257de0", "#f47230"
LABELS = {
    "gzip -9": "gzip -9",
    "bzip2 -9": "bzip2 -9",
    "xz -9e": "xz -9e",
    "zstd -22": "zstd -22",
    "ngram_k6": "Adaptive n-gram (k=6)",
    "ngram_primed_k5": "Primed n-gram (k=5)",
    "transformer_ctx64": "Transformer ctx 64",
    "transformer_ctx256": "Transformer ctx 256",
    "transformer_ctx256_int8": "Transformer ctx 256, int8 weights",
    "mixture_ctx256": "Original scalar mixture",
    "mixture_gated_ctx256": "Gated mixture (new)",
    "adaptive_ctx256": "Online learning (new)",
    "adaptive_ctx256_int8": "Online learning, int8 (new)",
    "mixture_gated_adaptive_ctx256": "Online learning + gated mixture (new)",
}


def _style(ax: plt.Axes) -> None:
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#c2c2c2")
    ax.tick_params(colors=INK2, labelsize=9)
    ax.grid(color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def _color(m: str) -> str:
    if m in ("gzip -9", "bzip2 -9", "xz -9e", "zstd -22"):
        return GRAY
    if m.startswith("ngram"):
        return AQUA
    if "(new)" in LABELS.get(m, ""):
        return ORANGE
    return BLUE


def plot_test_totals(summary: dict, out: Path) -> None:
    """Horizontal bars of test-set-total bpc for the headline methods."""
    tot = summary["test_total"]
    methods = [m for m in LABELS if m in tot]
    methods.sort(key=lambda m: tot[m]["bpc"], reverse=True)
    vals = [tot[m]["bpc"] for m in methods]
    fig, ax = plt.subplots(figsize=(8.6, 0.42 * len(methods) + 1.3))
    bars = ax.barh(
        [LABELS[m] for m in methods], vals, color=[_color(m) for m in methods], height=0.62
    )
    for b, v in zip(bars, vals, strict=True):
        ax.text(
            v + 0.03, b.get_y() + b.get_height() / 2, f"{v:.4f}", va="center", fontsize=9, color=INK
        )
    ax.set_xlim(0, max(vals) * 1.13)
    ax.set_xlabel("Bits per character on the held-out test set (lower is better)", color=INK2)
    ax.set_title(
        "Held-out test set (3 documents, 2.55M characters)", color=INK, fontsize=11, loc="left"
    )
    _style(ax)
    ax.grid(axis="y", visible=False)
    fig.tight_layout()
    fig.savefig(out / "ext_test_totals.png", dpi=170)
    plt.close(fig)


def plot_tuning(tuning_dir: Path, out: Path) -> None:
    """Validation bpc vs online learning rate, with static and mixture references."""
    rows = []
    for p in tuning_dir.glob("*.json"):
        d = json.loads(p.read_text())
        if d["max_bytes_per_file"] == 100_000:
            rows.append(d)
    by = {d["name"]: d for d in rows}
    adapt = sorted(
        (d["spec"]["lr"], d["ideal_bpc"])
        for d in rows
        if d["spec"]["model"] == "adaptive" and d["spec"].get("scope") == "all"
    )
    if not adapt or "static_ctx256" not in by:
        return
    fig, ax = plt.subplots(figsize=(7.4, 4.2))
    xs, ys = zip(*adapt, strict=True)
    ax.plot(
        xs,
        ys,
        marker="o",
        color=ORANGE,
        linewidth=2,
        markersize=7,
        label="Online learning (Adam, all weights)",
    )
    static = by["static_ctx256"]["ideal_bpc"]
    ax.axhline(
        static, color=BLUE, linewidth=2, linestyle="--", label=f"Static transformer ({static:.4f})"
    )
    if "mix_gated_lr0.005_adapt3e-5" in by:
        best = by["mix_gated_lr0.005_adapt3e-5"]["ideal_bpc"]
        ax.scatter(
            [3e-5],
            [best],
            color=INK,
            zorder=5,
            s=55,
            marker="D",
            label=f"+ gated mixture, selected ({best:.4f})",
        )
    ax.set_xscale("log")
    ax.set_ylim(min(min(ys), static) - 0.04, min(max(ys), static + 0.25))
    ax.set_xlabel("Online learning rate", color=INK2)
    ax.set_ylabel("Validation bpc", color=INK2)
    ax.set_title(
        "Choosing the online learning rate (validation only)", color=INK, fontsize=11, loc="left"
    )
    ax.text(
        0.99,
        0.03,
        "lr 1e-3 = {:.2f} bpc (off chart)".format(by["adapt_adam_1e-3"]["ideal_bpc"])
        if "adapt_adam_1e-3" in by
        else "",
        transform=ax.transAxes,
        ha="right",
        fontsize=8,
        color=INK2,
    )
    _style(ax)
    ax.legend(frameon=False, fontsize=9, loc="upper left")
    fig.tight_layout()
    fig.savefig(out / "ext_tuning_lr.png", dpi=170)
    plt.close(fig)


def plot_chunked(summary: dict, out: Path) -> None:
    """Compression throughput vs bpc for parallel block coding."""
    cs = summary.get("chunked_speed")
    ref = summary["test_total"].get("transformer_ctx256")
    if not cs or not ref:
        return
    rows = cs["rows"]
    fig, ax = plt.subplots(figsize=(7.4, 4.2))
    ax.scatter(
        [ref["compress_kbps"]],
        [ref["bpc"]],
        color=BLUE,
        s=70,
        zorder=5,
        label="Single stream (one core)",
    )
    ax.plot(
        [r["compress_kbps"] for r in rows],
        [r["bpc"] for r in rows],
        color=ORANGE,
        marker="o",
        markersize=8,
        linewidth=2,
        label=f"Parallel chunks ({rows[0]['jobs']} workers)",
    )
    for r in rows:
        ax.annotate(
            f"{r['chunk_bytes'] // 1024} KB chunks",
            (r["compress_kbps"], r["bpc"]),
            textcoords="offset points",
            xytext=(8, 6),
            fontsize=8,
            color=INK2,
        )
    ax.set_xscale("log")
    ax.set_xticks([0.5, 1, 2, 4])
    ax.xaxis.set_major_formatter(matplotlib.ticker.FormatStrFormatter("%g"))
    ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.set_xlabel("Compression speed, KB/s (log scale)", color=INK2)
    ax.set_ylabel("bpc (lower is better)", color=INK2)
    ax.set_title("Parallel block coding: speed vs. compression", color=INK, fontsize=11, loc="left")
    _style(ax)
    ax.legend(frameon=False, fontsize=9)
    fig.tight_layout()
    fig.savefig(out / "ext_chunked_speed.png", dpi=170)
    plt.close(fig)


def main() -> int:
    """Render all extension figures."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--summary", type=Path, default=Path("results/extensions_summary.json"))
    parser.add_argument("--tuning", type=Path, default=Path("results/tuning"))
    parser.add_argument("--out", type=Path, default=Path("docs/figures"))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    plot_tuning(args.tuning, args.out)
    if args.summary.is_file():
        summary = json.loads(args.summary.read_text())
        plot_test_totals(summary, args.out)
        plot_chunked(summary, args.out)
    print("figures written to", args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
