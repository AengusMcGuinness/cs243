#!/usr/bin/env python3
"""Single-column architecture figure: a controller plugin inside each vLLM engine,
coordinating through a shared catalog, over the kvcached GPU pool and Mooncake CPU store."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

ROOT = Path(__file__).resolve().parents[1]
LLAMA, QWEN, OURS, EDGE = "#f3dcc3", "#cfe0ef", "#d9ead3", "#333333"


def box(ax, x, y, w, h, text="", color="white", size=6.5, va="center", dy=0.0, dashed=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.15",
                                facecolor=color, edgecolor=EDGE, linewidth=.8,
                                linestyle="--" if dashed else "-"))
    if text:
        ty = y + h / 2 if va == "center" else y + h - 0.32
        ax.text(x + w / 2, ty + dy, text, ha="center", va="center", fontsize=size, linespacing=1.2)


def arrow(ax, start, end, step=None, at=0.5, offset=(0, 0), dashed=False, both=False):
    ax.add_patch(FancyArrowPatch(start, end, arrowstyle="<|-|>" if both else "-|>", mutation_scale=7, linewidth=.8,
                                 color=EDGE, linestyle="--" if dashed else "-",
                                 shrinkA=0, shrinkB=0))
    if step:
        x = start[0] + (end[0] - start[0]) * at + offset[0]
        y = start[1] + (end[1] - start[1]) * at + offset[1]
        ax.text(x, y, step, ha="center", va="center", fontsize=5.6, fontweight="bold",
                bbox=dict(boxstyle="circle,pad=0.18", facecolor="white", edgecolor=EDGE, linewidth=.6))


def main():
    plt.rcParams.update({"pdf.use14corefonts": True, "font.family": "sans-serif",
                         "font.sans-serif": ["Helvetica", "DejaVu Sans"]})
    fig, ax = plt.subplots(figsize=(3.3, 2.55))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 7.9)
    ax.axis("off")

    # Engines, each with our controller plugin inside.
    box(ax, 0.1, 4.6, 3.8, 3.2, "Llama engine (vLLM)\nbusy", LLAMA, va="top", dy=-0.15)
    box(ax, 6.1, 4.6, 3.8, 3.2, "Qwen engine (vLLM)\nidle", QWEN, va="top", dy=-0.15)
    box(ax, 0.45, 4.85, 3.1, 1.25, "controller\nplugin (ours)", OURS)
    box(ax, 6.45, 4.85, 3.1, 1.25, "controller\nplugin (ours)", OURS)

    # Shared catalog between the two plugins.
    box(ax, 4.3, 4.85, 1.4, 1.25, "shared\ncatalog", OURS, size=6)

    # GPU pool with each model's pages, and the CPU store.
    box(ax, 0.1, 0.2, 6.2, 2.9)
    ax.text(3.55, 2.55, "GPU KV pool\n(kvcached)", ha="center", va="center", fontsize=6.5, linespacing=1.2)
    box(ax, 0.45, 0.45, 2.5, 1.55, "Llama\npages", LLAMA)
    box(ax, 3.45, 0.45, 2.5, 1.55, "Qwen\npages", QWEN)
    box(ax, 6.9, 0.2, 3.0, 2.9, "CPU store\n(Mooncake)", va="top", dy=-0.15)
    box(ax, 7.25, 0.45, 2.3, 1.4, "saved\nQwen cache", QWEN, size=6)

    # 1: Llama requests memory; 2: Qwen reads the reclaim command.
    arrow(ax, (3.55, 5.475), (4.3, 5.475), "1", offset=(0, 0.42), both=True)
    arrow(ax, (5.7, 5.475), (6.45, 5.475), "2", offset=(0, 0.42), both=True)
    # 3: Qwen saves the blocks to the CPU store (or drops them), then frees its pages.
    arrow(ax, (7.2, 4.85), (5.4, 2.0), "3", at=0.45, offset=(0.3, 0.05))
    arrow(ax, (5.95, 1.6), (7.25, 1.6))
    # 4: Llama allocates the freed pages.
    arrow(ax, (1.5, 4.85), (1.5, 2.0), "4", at=0.5, offset=(0.32, 0))
    arrow(ax, (3.45, 1.0), (2.95, 1.0), dashed=True)
    # 5: when Qwen's users return, its cache is reloaded from the CPU store.
    arrow(ax, (7.25, 0.8), (5.95, 0.8))
    ax.text(6.6, 1.18, "5", ha="center", va="center", fontsize=5.6, fontweight="bold",
            bbox=dict(boxstyle="circle,pad=0.18", facecolor="white", edgecolor=EDGE, linewidth=.6))

    out = ROOT / "report/figures/architecture_plugin.pdf"
    fig.savefig(out, bbox_inches="tight", pad_inches=0.02)
    fig.savefig(out.with_suffix(".png"), dpi=220, bbox_inches="tight", pad_inches=0.02)
    print(f"Wrote {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
