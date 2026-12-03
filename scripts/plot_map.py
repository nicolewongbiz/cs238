"""Figure of the RockSample(7,8) world with one sampled terrain layout.

    python scripts/plot_map.py            # writes report/figures/map.pdf and .png

Shows the grid, the 8 rocks (known positions, hidden value), the start, the
exit to base on the east edge, and the rough / trap cells of one mission drawn
from the hazard prior 0.15 (seed 3), which the rover cannot see.
"""

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import FancyArrow, Patch, Rectangle  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from rover import RockSampleEnv, RoverConfig  # noqa: E402
from rover.env import ROUGH, TRAP  # noqa: E402

TEXT, TEXT_2, GRID, SURFACE = "#191919", "#666666", "#d9d9d9", "#ffffff"
ROCK, ROUGH_FILL, TRAP_FILL = "#257de0", "#e8e8e8", "#4d4d4d"


def main(seed: int = 3, out: str = "report/figures/map"):
    env = RockSampleEnv(RoverConfig(hazard_prob=0.15))
    world = env.sample_initial_state(np.random.default_rng([seed, 0, 0]))
    n = env.cfg.grid_size

    plt.rcParams.update({"font.size": 7.5, "text.color": TEXT})
    fig, ax = plt.subplots(figsize=(3.4, 3.0), facecolor=SURFACE)
    ax.set_aspect("equal")
    for y in range(n):
        for x in range(n):
            terrain = world.hazards[env.cell((x, y))]
            if terrain == ROUGH:
                ax.add_patch(Rectangle((x, y), 1, 1, facecolor=ROUGH_FILL, edgecolor=GRID, hatch="////",
                                       linewidth=0.6))
            elif terrain == TRAP:
                ax.add_patch(Rectangle((x, y), 1, 1, facecolor=TRAP_FILL, edgecolor=GRID, linewidth=0.6))
            else:
                ax.add_patch(Rectangle((x, y), 1, 1, facecolor=SURFACE, edgecolor=GRID, linewidth=0.6))
    for i, (x, y) in enumerate(env.cfg.rocks):
        ax.plot(x + 0.5, y + 0.5, "o", markersize=13, color=ROCK, markeredgecolor=SURFACE, markeredgewidth=1.5)
        ax.text(x + 0.5, y + 0.5, str(i), ha="center", va="center", color=SURFACE, fontsize=7, fontweight="bold")
    sx, sy = env.cfg.start
    ax.text(sx + 0.5, sy + 0.5, "S", ha="center", va="center", fontsize=10, fontweight="bold", color=TEXT)
    ax.add_patch(FancyArrow(n + 0.05, n / 2, 0.55, 0, width=0.18, head_width=0.5, head_length=0.25,
                            color=TEXT_2, length_includes_head=True, clip_on=False))
    ax.text(n + 0.33, n / 2 + 0.45, "base", ha="center", va="bottom", fontsize=7, color=TEXT_2)

    ax.set_xlim(0, n + 0.75)
    ax.set_ylim(0, n)
    ax.set_xticks([])
    ax.set_yticks([])
    for side in ax.spines.values():
        side.set_visible(False)
    handles = [
        Line2D([], [], marker="o", linestyle="none", markersize=8, color=ROCK, label="rock (value hidden)"),
        Patch(facecolor=ROUGH_FILL, edgecolor=GRID, hatch="////", label="rough (hidden)"),
        Patch(facecolor=TRAP_FILL, edgecolor=GRID, label="trap (hidden)"),
    ]
    ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.46, -0.01), ncol=3, frameon=False,
              fontsize=6.5, handlelength=1.2, columnspacing=0.8)
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(f"{out}.{ext}", dpi=200, facecolor=SURFACE, bbox_inches="tight")
    counts = {name: sum(h == k for h in world.hazards) for name, k in (("rough", ROUGH), ("trap", TRAP))}
    print(f"wrote {out}.pdf and .png ({counts})")


if __name__ == "__main__":
    main()
