"""Editable vector redraws of the two conceptual Prism figures."""

from pathlib import Path


def draw_schematics(output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import FancyBboxPatch, Rectangle, FancyArrowPatch

    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    blue, yellow, green, ink = "#bad0ed", "#ffe49d", "#c0dfad", "#14294e"

    def box(ax, xy, width, height, label, color="white", fontsize=11):
        patch = FancyBboxPatch(xy, width, height, boxstyle="round,pad=0.015,rounding_size=0.06",
                              facecolor=color, edgecolor=ink, linewidth=1.1)
        ax.add_patch(patch)
        ax.text(xy[0] + width/2, xy[1] + height/2, label, ha="center", va="center", fontsize=fontsize)

    def arrow(ax, a, b, **kwargs):
        ax.add_patch(FancyArrowPatch(a, b, arrowstyle="->", mutation_scale=12, linewidth=1, color=ink, **kwargs))

    def save(fig, n):
        fig.text(.5, .015, f"Conceptual redraw of Prism Figure {n} • arXiv:2505.04021v3 • not a measured result",
                 ha="center", fontsize=8, color="#4b586f")
        for ext in ("svg", "pdf", "png"):
            fig.savefig(output / f"figure{n:02d}.{ext}", dpi=180, bbox_inches="tight")
        plt.close(fig)

    fig, ax = plt.subplots(figsize=(10, 5.4))
    ax.set(xlim=(0, 10), ylim=(0, 5.3)); ax.axis("off")
    ax.text(.9, 4.4, "LLM\napplications", ha="center", fontsize=12)
    box(ax, (.2, 3.35), 1.4, .5, "Chat / agents", fontsize=9)
    box(ax, (.35, 1.8), 1.15, .55, "Frontend")
    arrow(ax, (.9, 3.35), (.9, 2.35))
    ax.text(.97, 2.9, "Requests", fontsize=10)
    for y, group in ((2.9, "0"), (.45, "n")):
        ax.add_patch(Rectangle((2.65, y), 4.2, 1.85, fill=False, edgecolor=ink, linewidth=1.2))
        ax.text(2.8, y+.12, f"GPU group {group}", fontsize=11)
        ax.text(4.4, y+1.45, "§6.2 Slack-aware request arbitration", color="#3973c5", ha="center", fontsize=10)
        for i, c in enumerate((yellow, green, blue, "#dfc9dd")):
            ax.add_patch(Rectangle((3.05+i*.32, y+1.05), .2, .3, facecolor=c, edgecolor=ink, linewidth=.7))
        if group == "0":
            box(ax, (3.25, y+.48), 1.3, .43, "Model 1", blue)
            box(ax, (5.05, y+.48), 1.3, .43, "Model 2", yellow)
            arrow(ax, (4.55, y+.7), (5.05, y+.7)); arrow(ax, (5.05, y+.63), (4.55, y+.63))
        else:
            box(ax, (2.82, y+.58), 1.0, .43, "Model 3", "#dfc9dd", fontsize=10)
            box(ax, (4.12, y+.58), 1.0, .43, "Model 1", blue, fontsize=10)
            box(ax, (5.42, y+.58), 1.0, .43, "Model 2", yellow, fontsize=10)
            arrow(ax, (3.82, y+.8), (4.12, y+.8))
            arrow(ax, (5.12, y+.8), (5.42, y+.8))
            ax.text(3.97, y+.43, "Time sharing", ha="center", fontsize=8)
            ax.text(5.65, y+.43, "Space sharing", ha="center", fontsize=8)
        ax.text(4.75, y+.27, "§5 GPU memory ballooning", color="#3973c5", ha="center", fontsize=10)
        arrow(ax, (3.6, y+1.05), (3.9, y+.91))
    ax.text(4.7, 2.57, "⋮", fontsize=22, ha="center")
    arrow(ax, (1.5, 2.08), (2.65, 3.8), connectionstyle="angle,angleA=0,angleB=90,rad=0")
    arrow(ax, (1.5, 2.08), (2.65, 1.35), connectionstyle="angle,angleA=0,angleB=90,rad=0")
    box(ax, (8, .45), 1.6, 4.3, "§6.1\n\nLoad-aware\nmodel\nplacement", fontsize=12)
    arrow(ax, (8, 3.8), (6.85, 3.8)); arrow(ax, (8, 1.35), (6.85, 1.35))
    save(fig, 3)

    fig, ax = plt.subplots(figsize=(10, 6))
    ax.set(xlim=(-.25, 10), ylim=(-.2, 6)); ax.axis("off")
    ax.text(.35, 5.65, "LLM serving frameworks", fontweight="bold", fontsize=12)
    for i, color in enumerate((blue, yellow, green)):
        x = .55 + i*3.02
        box(ax, (x, 3.95), 2.6, 1.35, f"Model {i+1}\nPagedAttention\n\nParameters       KV tensors", color, fontsize=10)
        if i == 2:
            ax.text(x+1.3, 5.43, "(evicted)", ha="center", fontsize=11)
        box(ax, (x, 2.85), 2.6, .65, "kvcached: elastic tensors", color, fontsize=10)
        arrow(ax, (x+1.3, 3.95), (x+1.3, 3.5), linestyle="--")
        for j in range(7):
            ax.add_patch(Rectangle((x+j*.37, 2.0), .37, .65,
                                  facecolor=(color if j < (4 if i == 0 else 5 if i == 1 else 0) else "white"),
                                  edgecolor=ink, linewidth=.65))
    ax.text(.25, 2.36, "Virtual\nmemory", ha="right", va="center", fontsize=10)
    ax.add_patch(Rectangle((.55, 1.61), 8.65, .32, facecolor="#edf1d9", edgecolor=ink, linewidth=.6))
    ax.text(4.88, 1.77, "Per-model GPU virtual memory reservation", ha="center", va="center", fontsize=10)
    palette = [blue, blue, yellow, blue, yellow, yellow, blue, yellow, blue, yellow, "white", "white",
               yellow, blue, "white", "white", yellow, "white", "white", "white", "white", "white", "white"]
    for j, color in enumerate(palette):
        ax.add_patch(Rectangle((.55+j*.376, .55), .376, .58, facecolor=color, edgecolor=ink, linewidth=.65))
    ax.text(.25, .84, "Physical\nmemory", ha="right", va="center", fontsize=10)
    for a, b in ((.8, .8), (1.2, 1.95), (1.8, 3.2), (3.8, 2.35), (4.3, 4.45), (5.1, 6.65)):
        arrow(ax, (a, 2.0), (b, 1.13), linestyle="--")
    ax.text(8.3, 1.3, "2 MB physical pages", fontsize=10)
    save(fig, 4)
