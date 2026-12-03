"""Plot the science vs. failure-rate tradeoff from scripts/pareto.py output.

    python scripts/plot_pareto.py results/pareto_hazard0.15.csv

Writes <csv stem>.pdf (for the report) and .png next to the CSV.
"""

import csv
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

# Roles (validated light-mode palette: CVaR and chance-constrained families).
TEXT, TEXT_2, GRID, SURFACE = "#191919", "#666666", "#e6e6e6", "#ffffff"
FRONTIER, NEUTRAL = "#c4c4c4", "#4d4d4d"
CVAR, CHANCE = "#257de0", "#f47230"


def load(path):
    with open(path) as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        for k in ("failure_rate", "failure_stderr", "science", "science_stderr"):
            r[k] = float(r[k])
        r["x"], r["xe"] = 100 * r["failure_rate"], 100 * r["failure_stderr"]
    return rows


def pareto_front(rows):
    """Points no other point beats on both science (higher) and failure (lower)."""
    front = [
        r for r in rows
        if not any(o["science"] >= r["science"] and o["x"] <= r["x"] and o is not r
                   and (o["science"] > r["science"] or o["x"] < r["x"]) for o in rows)
    ]
    return sorted(front, key=lambda r: r["x"])


def main():
    path = Path(sys.argv[1] if len(sys.argv) > 1 else "results/pareto_hazard0.15.csv")
    rows = load(path)
    by = lambda fam: [r for r in rows if r["family"] == fam]  # noqa: E731
    mean = by("rollout")[0]
    cvar = [mean] + sorted(by("cvar"), key=lambda r: -float(r["param"]))
    chance = [mean] + sorted(by("chance"), key=lambda r: -float(r["param"]))

    plt.rcParams.update({"font.size": 9, "text.color": TEXT, "axes.labelcolor": TEXT,
                         "xtick.color": TEXT_2, "ytick.color": TEXT_2, "font.family": "sans-serif"})
    fig, ax = plt.subplots(figsize=(6.0, 3.9), facecolor=SURFACE)
    ax.set_facecolor(SURFACE)
    ax.grid(True, color=GRID, linewidth=0.75)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)

    front = pareto_front(rows)
    ax.step([r["x"] for r in front], [r["science"] for r in front], where="post",
            color=FRONTIER, linewidth=2, zorder=1, label="Pareto frontier")

    def series(pts, color, marker, label):
        xs, ys = [r["x"] for r in pts], [r["science"] for r in pts]
        ax.plot(xs, ys, color=color, linewidth=1.0, alpha=0.55, zorder=2)
        ax.errorbar(xs[1:], ys[1:], xerr=[r["xe"] for r in pts[1:]], yerr=[r["science_stderr"] for r in pts[1:]],
                    fmt="none", ecolor=color, elinewidth=0.8, alpha=0.45, zorder=2)
        ax.plot(xs[1:], ys[1:], linestyle="none", marker=marker, markersize=7, color=color,
                markeredgecolor=SURFACE, markeredgewidth=1.5, zorder=3, label=label)

    series(cvar, CVAR, "o", "Rollout, CVaR$_\\alpha$")
    series(chance, CHANCE, "s", "Rollout, chance constraint $\\delta$")

    def label(r, text, offset, ha="left", va="center", color=TEXT_2, size=7):
        ax.annotate(text, (r["x"], r["science"]), xytext=offset, textcoords="offset points",
                    ha=ha, va=va, color=color, fontsize=size, zorder=5)

    def point(r, marker, text, offset, ha="left"):
        ax.errorbar(r["x"], r["science"], xerr=r["xe"], yerr=r["science_stderr"], fmt="none",
                    ecolor=NEUTRAL, elinewidth=0.8, alpha=0.45, zorder=2)
        ax.plot(r["x"], r["science"], marker=marker, markersize=8, color=NEUTRAL, markeredgecolor=SURFACE,
                markeredgewidth=1.5, linestyle="none", zorder=4)
        label(r, text, offset, ha=ha, color=TEXT, size=8)

    point(mean, "D", "rollout (mean)", (6, -9))
    for r in by("baseline"):
        point(r, "^", r["param"], (0, 10) if r["param"] == "greedy-cautious" else (7, 0),
              ha="center" if r["param"] == "greedy-cautious" else "left")

    # Parameter labels: chance-constraint points above, CVaR points to the right
    # (points near the right edge to the left), so neighbours don't collide.
    x_max = max(r["x"] for r in rows)
    for r in chance[1:]:
        crowded = any(o is not r and 0 < o["x"] - r["x"] < 5 and abs(o["science"] - r["science"]) < 1.5
                      for o in chance[1:])  # a neighbour just to the right: label on the left instead
        label(r, f"$\\delta$={float(r['param']):g}", (-7, 0) if crowded else (0, 9),
              ha="right" if crowded else "center")
    for r in cvar[1:]:
        near_edge = r["x"] > 0.85 * x_max
        label(r, f"$\\alpha$={float(r['param']):g}", (-7, 0) if near_edge else (7, 0), ha="right" if near_edge else "left")

    ax.set_xlabel("Mission failure rate (%)  ← safer")
    ax.set_ylabel("Science per mission (sample reward)")
    ax.legend(loc="center right", frameon=False, fontsize=8)
    ax.set_xlim(left=0)
    haz, stuck, eps = rows[0]["hazard_prob"], rows[0]["stuck_prob"], rows[0]["episodes"]
    ax.set_title(f"Science vs. failure: hazard prior {float(haz):g}, P(stuck) {float(stuck):g}, "
                 f"{eps} paired missions", fontsize=9, color=TEXT, loc="left")
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(path.with_suffix(f".{ext}"), dpi=200, facecolor=SURFACE)
    print(f"wrote {path.with_suffix('.pdf')} and .png")


if __name__ == "__main__":
    main()
