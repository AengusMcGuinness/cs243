#!/usr/bin/env python3
"""Single-column architecture figure for the report: engines, controller, GPU pool, CPU store."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

ROOT = Path(__file__).resolve().parents[1]
LLAMA, QWEN, OURS, EDGE = "#f3dcc3", "#cfe0ef", "#d9ead3", "#333333"


def box(ax, x, y, w, h, text, color, bold=False, size=7):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.15",
                                facecolor=color, edgecolor=EDGE, linewidth=.8))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=size,
            fontweight="bold" if bold else "normal", linespacing=1.25)


def arrow(ax, start, end, label=None, offset=(0, 0), both=False, style="-|>", color=EDGE):
    ax.add_patch(FancyArrowPatch(start, end, arrowstyle="<|-|>" if both else style,
                                 mutation_scale=7, linewidth=.8, color=color))
    if label:
        mx, my = (start[0] + end[0]) / 2 + offset[0], (start[1] + end[1]) / 2 + offset[1]
        ax.text(mx, my, label, ha="center", va="center", fontsize=6.2, color="#222222")


def main():
    plt.rcParams.update({"pdf.use14corefonts": True, "font.family": "sans-serif",
                         "font.sans-serif": ["Helvetica", "DejaVu Sans"]})
    fig, ax = plt.subplots(figsize=(3.3, 2.35))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 7.2)
    ax.axis("off")

    box(ax, 0.2, 5.9, 4.0, 1.1, "Llama engine (vLLM)\nbusy model", LLAMA)
    box(ax, 5.8, 5.9, 4.0, 1.1, "Qwen engine (vLLM)\nidle model", QWEN)
    box(ax, 2.0, 3.55, 6.0, 1.35, "Controller (ours)\nlend or decline?  save or drop?", OURS, bold=False)

    # GPU pool with each model's pages.
    ax.add_patch(FancyBboxPatch((0.2, 0.3), 4.6, 2.35, boxstyle="round,pad=0.02,rounding_size=0.15",
                                facecolor="white", edgecolor=EDGE, linewidth=.8))
    ax.text(2.5, 2.3, "GPU pool (kvcached)", ha="center", va="center", fontsize=7)
    box(ax, 0.45, 0.55, 1.95, 1.2, "Llama\npages", LLAMA, size=6.5)
    box(ax, 2.6, 0.55, 1.95, 1.2, "Qwen\npages", QWEN, size=6.5)

    # CPU store.
    ax.add_patch(FancyBboxPatch((5.6, 0.3), 4.2, 2.35, boxstyle="round,pad=0.02,rounding_size=0.15",
                                facecolor="white", edgecolor=EDGE, linewidth=.8))
    ax.text(7.7, 2.3, "CPU store (Mooncake)", ha="center", va="center", fontsize=7)
    box(ax, 6.2, 0.55, 3.0, 1.2, "saved Qwen\ncache", QWEN, size=6.5)

    # Requests for memory go to the controller.
    arrow(ax, (2.2, 5.9), (3.6, 4.9), "needs memory", offset=(-1.25, 0.05))
    arrow(ax, (7.8, 5.9), (6.4, 4.9), "users return", offset=(1.35, 0.05))
    # Controller moves pages between models.
    arrow(ax, (4.0, 3.55), (3.0, 2.65), "lend pages", offset=(-0.95, 0.1))
    # Save on lend, reload on return.
    arrow(ax, (4.55, 1.45), (6.2, 1.45), "save", offset=(0, 0.28))
    arrow(ax, (6.2, 0.85), (4.55, 0.85), "reload", offset=(0, -0.28))

    out = ROOT / "report/figures/architecture_simple.pdf"
    fig.savefig(out, bbox_inches="tight", pad_inches=0.02)
    fig.savefig(out.with_suffix(".png"), dpi=220, bbox_inches="tight", pad_inches=0.02)
    print(f"Wrote {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
