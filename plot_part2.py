"""Figure for the Part 2 write-up: each frozen detector's AUC on the three test sets.

    python plot_part2.py      # after `python part2_final.py score`

Reads results/part2/test_report.json and saves figures/part2_detectors.png.
Aggregate numbers only: no frame or clip from any dataset is drawn.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import PathPatch
from matplotlib.path import Path as MplPath

REPORT = Path("results/part2/test_report.json")
OUT = Path("figures/part2_detectors.png")
DETECTORS = ("face", "background", "format", "clip", "rhythm", "face + rhythm")
LABELS = ("face", "background", "format only", "CLIP", "rhythm", "face + rhythm")
SETS = (("development generators", "generators it trained on", "#257de0"),
        ("held-out generators", "2 new generators", "#f47230"),
        ("DFD", "new real videos (DFD)", "#00b894"))
INK, SOFT, GRID = "#191919", "#666666", "#e6e6e6"


def bar(ax, x: float, width: float, height: float, color: str, radius: float) -> None:
    """A bar standing on zero with rounded top corners; `radius` is in data units of y."""
    r = min(radius, height / 2)
    rx = r * width / 0.035  # keep the corners round on a 0-1 y axis
    rx = min(rx, width / 2)
    x0, x1 = x - width / 2, x + width / 2
    verts = [(x0, 0), (x0, height - r), (x0, height), (x0 + rx, height),
             (x1 - rx, height), (x1, height), (x1, height - r), (x1, 0), (x0, 0)]
    codes = [MplPath.MOVETO, MplPath.LINETO, MplPath.CURVE3, MplPath.CURVE3,
             MplPath.LINETO, MplPath.CURVE3, MplPath.CURVE3, MplPath.LINETO, MplPath.CLOSEPOLY]
    ax.add_patch(PathPatch(MplPath(verts, codes), facecolor=color, edgecolor="white", linewidth=1.2))


def main() -> None:
    report = json.loads(REPORT.read_text())["detectors"]
    fig, ax = plt.subplots(figsize=(8, 4.2), dpi=200)
    width, gap = 0.24, 0.02
    for i, name in enumerate(DETECTORS):
        for j, (key, _, color) in enumerate(SETS):
            bar(ax, i + (j - 1) * (width + gap), width, report[name][key]["mean_auc"], color, radius=0.012)
    chance = ax.axhline(0.5, color=SOFT, linewidth=1, linestyle=(0, (4, 3)), zorder=0)

    ax.set_xlim(-0.6, len(DETECTORS) - 0.4)
    ax.set_ylim(0, 1.0)
    ax.set_xticks(range(len(DETECTORS)))
    ax.set_xticklabels(LABELS, fontsize=9, color=INK)
    ax.get_xticklabels()[DETECTORS.index("rhythm")].set_fontweight("bold")
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
    ax.tick_params(axis="y", labelsize=8, colors=SOFT, length=0)
    ax.tick_params(axis="x", length=0, pad=6)
    ax.set_ylabel("AUC", fontsize=9, color=SOFT)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color("#cccccc")

    handles = [plt.Rectangle((0, 0), 1, 1, color=color) for _, _, color in SETS] + [chance]
    labels = [label for _, label, _ in SETS] + ["chance"]
    ax.legend(handles, labels, loc="upper left", bbox_to_anchor=(0, 1.13), ncol=4,
              frameon=False, fontsize=8.5, handlelength=1.0, handleheight=1.0, columnspacing=1.4,
              labelcolor=INK)
    fig.tight_layout()
    OUT.parent.mkdir(exist_ok=True)
    fig.savefig(OUT, facecolor="white")
    print(f"Saved {OUT}")


if __name__ == "__main__":
    main()
