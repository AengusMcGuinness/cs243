#!/usr/bin/env python3
"""Draw the implemented single-host architecture as editable vector artwork.

Original artwork; no figures or assets are copied from the reference papers.
Visual references: Mooncake Fig. 1 (arXiv:2407.00079v5) and Prism Fig. 3
(arXiv:2505.04021v3): nested components, memory tiers, and labeled arrows.

Component mapping:
  hybrid_cache/control.py: per-engine policy, commands, physical-growth leases
  hybrid_cache/core.py: shared catalog, read pins, acknowledged Store objects
  hybrid_cache/connector.py: engine hooks, snapshot ownership, packed restore
  kvcached: native physical map/unmap and final KV allocation cap
  Mooncake: model-scoped KV payloads in same-host DRAM
"""
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
from matplotlib.path import Path as MplPath


def main():
    plt.rcParams.update({
        'pdf.use14corefonts': True,
        'font.family': 'sans-serif',
        'font.sans-serif': ['Helvetica', 'DejaVu Sans'],
        'svg.fonttype': 'none',  # Keep SVG text editable.
        'svg.hashsalt': 'cs243-hybrid-architecture',
    })
    fig = plt.figure(figsize=(6.75, 2.9), facecolor='white')
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set(xlim=(0, 675), ylim=(0, 290))
    ax.axis('off')
    ink = '#263341'
    control = '#75648b'
    demote = '#236c9c'
    restore = '#9d5420'
    blue = '#e1edf7'
    orange = '#fae6d0'

    def label(x, y, text, size=8.2, *, weight='normal', color=ink,
              ha='center', rotation=0, background=False):
        return ax.text(x, y, text, fontsize=size, fontweight=weight, color=color,
                       ha=ha, va='center', rotation=rotation,
                       bbox={'facecolor': 'white', 'edgecolor': 'none', 'pad': .4}
                       if background else None, zorder=5)

    def box(x, y, w, h, *, fill='white', edge=ink, dashed=False, lw=.8):
        patch = FancyBboxPatch((x, y), w, h,
                               boxstyle='round,pad=0,rounding_size=3',
                               facecolor=fill, edgecolor=edge, linewidth=lw,
                               linestyle=(0, (3, 2)) if dashed else 'solid', zorder=1)
        ax.add_patch(patch)
        return patch

    def arrow(start, end, *, color=ink, dashed=False, both=False, lw=.9):
        patch = FancyArrowPatch(start, end, arrowstyle='<->' if both else '-|>',
                                mutation_scale=8, linewidth=lw, color=color,
                                linestyle=(0, (3, 2)) if dashed else 'solid',
                                shrinkA=1, shrinkB=1, zorder=3)
        ax.add_patch(patch)

    # A logical grouping, not a separate centralized controller daemon.
    box(4, 12, 150, 261, fill='#f6f3f8', edge=control, dashed=True)
    label(79, 261, 'Coordination (CPU)', 8.5, weight='bold')
    box(14, 197, 130, 50, fill='#e7e1ef', edge=control, lw=1.1)
    label(79, 233, 'Joint policy', 9, weight='bold')
    label(79, 220, 'runs in each engine', 7.9)
    label(79, 207, 'donor + demote / drop', 7.7)
    box(14, 91, 130, 80)
    label(79, 155, 'SQLite catalog', 8.5, weight='bold')
    label(79, 138, 'Prefix directory', 8)
    label(79, 122, 'Pins / write ACKs', 8)
    label(79, 106, 'Capacity / growth leases', 7.2)
    arrow((79, 197), (79, 171), color=control, dashed=True, both=True)

    # Logical control exchange: reports, commands, and lease admission.
    vertices = [(144, 240), (167, 240), (167, 282), (549, 282)]
    ax.add_patch(FancyArrowPatch(path=MplPath(vertices), arrowstyle='-',
                                color=control, linewidth=.9,
                                linestyle=(0, (3, 2)), zorder=2))
    for x in (293, 549):
        arrow((x, 282), (x, 269), color=control, dashed=True, both=True)
    label(402, 282, 'Page reports / commands / leases', 8, background=True)

    for x, name, fill in [(185, 'A', blue), (441, 'B', orange)]:
        box(x, 214, 216, 55, fill=fill)
        label(x + 108, 256, f'Model {name}: vLLM engine', 9, weight='bold')
        label(x + 108, 241, 'Scheduler + worker', 8.2)
        label(x + 108, 226, 'Hybrid KV connector', 8.2)
        arrow((x + 108, 214), (x + 108, 194), both=True)
    label(421, 207, 'Allocate / reclaim', 7.8)

    # One physical GPU, with elastic KV ownership under an aggregate cap.
    box(185, 119, 472, 75, fill='#f2f4f6')
    label(421, 180, 'One GPU: kvcached native physical allocator', 8.7, weight='bold')
    box(200, 140, 134, 23, fill=blue)
    label(267, 151.5, 'Model A KV pages', 8.2)
    box(383, 140, 71, 23, fill='white', dashed=True)
    label(418.5, 151.5, 'Free pages', 7.7)
    box(523, 140, 119, 23, fill=orange)
    label(582.5, 151.5, 'Model B KV pages', 8.2)
    arrow((334, 151.5), (383, 151.5))
    arrow((454, 151.5), (523, 151.5))
    label(421, 129, 'Unmap donor pages; remap capacity to recipient', 8)

    # CPU-attached RAM is a distinct physical tier from GPU VRAM.
    box(185, 12, 472, 84, fill='#fff6df')
    label(421, 94, 'Host RAM (DRAM)', 8.4, weight='bold', background=True)
    box(196, 62, 450, 24, fill='#fffdf6')
    label(421, 74, 'Per-engine owned CPU staging / packed restore', 8.4)
    box(196, 20, 450, 26, fill='#fff0c6')
    label(210, 33, 'Mooncake DRAM Store', 8.5, weight='bold', ha='left')
    box(398, 24, 106, 18, fill=blue, lw=.6)
    label(451, 33, 'A prefixes', 8)
    box(529, 24, 106, 18, fill=orange, lw=.6)
    label(582, 33, 'B prefixes', 8)

    arrow((270, 119), (270, 86), color=demote, lw=1.1)
    label(278, 111, 'Snapshot + fence', 7.8, color=demote, ha='left', background=True)
    arrow((575, 86), (575, 119), color=restore, lw=1.1)
    label(567, 111, 'Restore + fence', 7.8, color=restore, ha='right', background=True)
    arrow((270, 62), (270, 46), color=demote, lw=1.1)
    label(278, 54, 'Async PUT', 7.8, color=demote, ha='left')
    arrow((575, 46), (575, 62), color=restore, lw=1.1)
    label(567, 54, 'GET + validate', 7.8, color=restore, ha='right')

    # Metadata/catalog link is intentionally separate from the payload paths.
    vertices = [(144, 108), (169, 108), (169, 33), (196, 33)]
    ax.add_patch(FancyArrowPatch(path=MplPath(vertices), arrowstyle='<->',
                                mutation_scale=8, color=control, linewidth=.9,
                                linestyle=(0, (3, 2)), zorder=3))
    arrow((16, 68), (41, 68), color=control, dashed=True)
    label(49, 68, 'Control / metadata', 7.7, ha='left')
    arrow((16, 48), (41, 48), color=demote)
    label(49, 48, 'KV data', 7.7, ha='left')
    arrow((16, 28), (41, 28), both=True)
    label(49, 28, 'GPU allocation', 7.7, ha='left')

    output = Path(__file__).resolve().parent / 'figures/midterm_architecture'
    fig.savefig(output.with_suffix('.pdf'))
    fig.savefig(output.with_suffix('.svg'))
    fig.savefig(output.with_suffix('.png'), dpi=240)
    plt.close(fig)
    print('Generated midterm_architecture.pdf, .svg, and .png.')


if __name__ == '__main__':
    main()
