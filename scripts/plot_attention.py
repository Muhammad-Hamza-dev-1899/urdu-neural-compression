"""Figures for the attention analysis, drawn from results/attention_analysis.json."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm

INK, INK2, GRID = "#191919", "#666666", "#e7e7e7"
SEQUENTIAL = LinearSegmentedColormap.from_list("blue", ["#cce3fd", "#6aabf1", "#257de0", "#0e3d7e"])
DIVERGING = LinearSegmentedColormap.from_list("lift", ["#257de0", "#efefef", "#ec4647"])
LAYER_COLORS = ["#84b9f3", "#338ced", "#1b64be", "#0e3d7e"]


def _text_color(rgba: tuple[float, ...]) -> str:
    """Choose dark or white ink by the cell's luminance."""
    return INK if 0.299 * rgba[0] + 0.587 * rgba[1] + 0.114 * rgba[2] > 0.55 else "white"


def plot_head_grid(report: dict, out: Path) -> None:
    """Five layer-by-head heatmaps: entropy, distance, two tracking lifts, effective rank."""
    heads = report["heads"]
    n_layers = max(r["layer"] for r in heads) + 1
    n_heads = max(r["head"] for r in heads) + 1

    def lift(r: dict, cat: str) -> float:
        t = r["tracking"][cat]
        return t["lift"] if t else float("nan")

    panels = [
        ("Entropy (bits)", [r["entropy"] for r in heads], "{:.2f}", False),
        ("Mean distance (characters)", [r["distance"] for r in heads], "{:.1f}", False),
        ("Word-boundary lift", [lift(r, "boundary") for r in heads], "{:.2f}", True),
        ("Diacritic lift", [lift(r, "diacritic") for r in heads], "{:.2f}", True),
        (
            f"QK effective rank (max {report['effective_rank']['max_rank']})",
            [r["effective_rank"] for r in heads],
            "{:.1f}",
            False,
        ),
    ]
    fig, axes = plt.subplots(2, 3, figsize=(11, 7))
    for ax, (title, values, fmt, diverging) in zip(axes.flat, panels, strict=False):
        grid = np.array(values).reshape(n_layers, n_heads)
        kw = (
            {"cmap": DIVERGING, "norm": TwoSlopeNorm(vcenter=1.0, vmin=0.0, vmax=2.0)}
            if diverging
            else {"cmap": SEQUENTIAL}
        )
        im = ax.imshow(grid, aspect="auto", **kw)
        for (i, j), v in np.ndenumerate(grid):
            if not np.isnan(v):
                ax.text(
                    j,
                    i,
                    fmt.format(v),
                    ha="center",
                    va="center",
                    fontsize=10,
                    color=_text_color(im.cmap(im.norm(v))),
                )
        ax.set_title(title, fontsize=10.5, color=INK, loc="left")
        ax.set_xticks(range(n_heads), [f"Head {h}" for h in range(n_heads)])
        ax.set_yticks(range(n_layers), [f"Layer {i}" for i in range(n_layers)])
        ax.set_xticks(np.arange(-0.5, n_heads), minor=True)
        ax.set_yticks(np.arange(-0.5, n_layers), minor=True)
        ax.grid(which="minor", color="white", linewidth=2)
        ax.tick_params(which="both", length=0, colors=INK2, labelsize=9)
        ax.spines[:].set_visible(False)
    note = axes.flat[-1]
    note.axis("off")
    note.text(
        0,
        0.95,
        "Lift = attention on that kind of character\n"
        "divided by what the head would give it if\n"
        "it looked only at distance.\n\n"
        "Red: more than distance explains.\n"
        "Gray (1.0): distance alone explains it.\n"
        "Blue: the head avoids it.\n\n"
        "Lift colors saturate at 2.0.",
        va="top",
        fontsize=10,
        color=INK2,
        linespacing=1.5,
    )
    fig.tight_layout()
    fig.savefig(out / "attention_heads.png", dpi=160)
    plt.close(fig)


def plot_qk_spectrum(report: dict, out: Path) -> None:
    """Normalised singular values of each head's query-key product, one panel per layer."""
    heads = report["heads"]
    n_layers = max(r["layer"] for r in heads) + 1
    fig, axes = plt.subplots(1, n_layers, figsize=(11, 3.2), sharey=True, squeeze=False)
    for layer, ax in enumerate(axes[0]):
        rows = [r for r in heads if r["layer"] == layer]
        for r in rows:
            sv = np.array(r["singular_values"])
            ax.plot(
                range(1, len(sv) + 1),
                sv / sv[0],
                color=LAYER_COLORS[r["head"] % len(LAYER_COLORS)],
                linewidth=2,
                label=f"Head {r['head']}",
            )
        ax.set_title(f"Layer {layer}", fontsize=10.5, color=INK, loc="left")
        ax.set_xlabel("Singular value index", color=INK2, fontsize=9)
        ax.set_ylim(0, 1.03)
        ax.grid(color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
        ax.tick_params(colors=INK2, labelsize=9)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color("#c2c2c2")
    axes[0][0].set_ylabel("Relative to largest", color=INK2, fontsize=9)
    axes[0][-1].legend(frameon=False, fontsize=8.5)
    fig.tight_layout()
    fig.savefig(out / "attention_qk_spectrum.png", dpi=160)
    plt.close(fig)


def main() -> int:
    """Render the attention figures."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, default=Path("results/attention_analysis.json"))
    parser.add_argument("--out", type=Path, default=Path("docs/figures"))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    report = json.loads(args.report.read_text(encoding="utf-8"))
    plot_head_grid(report, args.out)
    plot_qk_spectrum(report, args.out)
    print("figures written to", args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
