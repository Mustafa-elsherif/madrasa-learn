"""Two charts for the README: ranking quality by day, and who one call in ten reaches."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
INK, SOFT, GRID = "#1f1f1f", "#6b6b6b", "#e6e6e6"
STYLE = {
    "Average of the two": ("#257de0", "-"),
    "Linear": ("#f47230", "-"),
    "Days since last active": ("#8a8a8a", "--"),
}
LABEL = {
    "Average of the two": "trees and network",
    "Linear": "linear",
    "Days since last active": "days since active",
}


def main() -> None:
    r = json.loads((ROOT / "docs" / "results.json").read_text(encoding="utf-8"))
    days = [int(d) for d in r["by_day"]]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), dpi=150)
    panels = [
        (
            "How well it ranks students (AUC)",
            lambda n: [r["by_day"][str(d)][n]["auc"] for d in days],
            (0.6, 1.0),
        ),
        (
            "Share of students who failed or withdrew who were called",
            lambda n: [r["capacity"][n][str(d)]["reached"] for d in days],
            (0, 0.4),
        ),
    ]
    for ax, (title, get, ylim) in zip(axes, panels, strict=True):
        ax.spines[["top", "right"]].set_visible(False)
        ax.spines[["left", "bottom"]].set_color(GRID)
        ax.tick_params(colors=SOFT, labelsize=9)
        ends = []
        for name, (color, dash) in STYLE.items():
            if name == "Linear" and "AUC" not in title:
                continue
            values = get(name)
            ax.plot(days, values, color=color, ls=dash, lw=2)
            ends.append([values[-1], name])
        gap = 0.045 * (ylim[1] - ylim[0])  # keep end labels apart
        ends.sort()
        for k in range(1, len(ends)):
            ends[k][0] = max(ends[k][0], ends[k - 1][0] + gap)
        for y, name in ends:
            ax.text(days[-1] + 4, y, LABEL[name], color=INK, fontsize=8, va="center")
        ax.set_xlim(days[0], days[-1] + 60)
        ax.set_ylim(*ylim)
        ax.set_xticks(days[::2] + [days[-1]])
        ax.set_xlabel("day of the course", color=SOFT, fontsize=9)
        ax.set_title(title, loc="left", color=INK, fontsize=10)
        ax.yaxis.grid(True, color=GRID)
        ax.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig(ROOT / "docs" / "results.png")


if __name__ == "__main__":
    main()
