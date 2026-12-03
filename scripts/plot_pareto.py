"""Plot the science vs. failure-rate tradeoff from scripts/pareto.py output.

    python scripts/plot_pareto.py results/pareto_hazard0.15.csv
    python scripts/plot_pareto.py report/figures/pareto_hazard0.15.csv --column   # one IEEE column

Writes <csv stem>.pdf and .png next to the CSV; --column writes <stem>_col.*
sized for a 3.5-inch two-column layout (with readable fonts) instead.
"""

import csv
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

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


# Label positions to try, in order: (dx, dy) in points, horizontal alignment.
CANDIDATES = [((7, 0), "left"), ((0, 9), "center"), ((-7, 0), "right"), ((0, -10), "center"),
              ((6, 8), "left"), ((-6, 8), "right"), ((6, -9), "left"), ((-6, -9), "right")]


def place_labels(fig, ax, legend, rows, mean, cvar, chance, baselines, front):
    """Put each label at the first candidate position whose text box hits no
    marker, series line, legend or earlier label (else the least-crowded one)."""
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    to_px = ax.transData.transform
    markers = [to_px((r["x"], r["science"])) for r in rows]
    lines = []
    for pts in (cvar, chance, front):  # sample the polylines every few pixels
        xy = [to_px((r["x"], r["science"])) for r in pts]
        for (x0, y0), (x1, y1) in zip(xy, xy[1:]):
            n = max(2, int(np.hypot(x1 - x0, y1 - y0) / 3))
            lines += [(x0 + (x1 - x0) * k / n, y0 + (y1 - y0) * k / n) for k in range(n + 1)]
    marker_r = 5 * fig.dpi / 72
    placed = [legend.get_window_extent(renderer)]
    axes_box = ax.get_window_extent(renderer)

    def clashes(box, own):
        hits = sum(box.x0 - marker_r < x < box.x1 + marker_r and box.y0 - marker_r < y < box.y1 + marker_r
                   for (x, y) in markers if np.hypot(x - own[0], y - own[1]) > 1)
        hits += sum(box.x0 < x < box.x1 and box.y0 < y < box.y1 for (x, y) in lines) > 0
        hits += sum(box.overlaps(b) for b in placed)
        hits += 5 * (box.x0 < axes_box.x0 or box.x1 > axes_box.x1 or box.y1 > axes_box.y1)
        return hits

    def put(r, text, color, size):
        own = to_px((r["x"], r["science"]))
        best = None
        for offset, ha in CANDIDATES:
            ann = ax.annotate(text, (r["x"], r["science"]), xytext=offset, textcoords="offset points",
                              ha=ha, va="center", color=color, fontsize=size, zorder=5)
            box = ann.get_window_extent(renderer)
            score = clashes(box, own)
            if best is None or score < best[0]:
                if best is not None:
                    best[1].remove()
                best = (score, ann, box)
            else:
                ann.remove()
            if score == 0:
                break
        placed.append(best[2])

    s = FONT_SCALE
    put(mean, "rollout (mean)", TEXT, 8 * s)
    for r in baselines:
        put(r, r["param"], TEXT, 8 * s)
    for pts, sym in ((chance, "\\delta"), (cvar, "\\alpha")):
        for r in pts[1:]:
            put(r, f"${sym}$={float(r['param']):g}", TEXT_2, 7 * s)


FONT_SCALE = 1.0


def main():
    global FONT_SCALE
    args = [a for a in sys.argv[1:] if a != "--column"]
    column = "--column" in sys.argv[1:]
    path = Path(args[0] if args else "results/pareto_hazard0.15.csv")
    size = (3.5, 3.0) if column else (6.0, 3.9)
    FONT_SCALE = 0.85 if column else 1.0
    # Build names from the CSV name: Path.with_suffix would treat ".15" in "0.15" as an extension.
    base = str(path)[: -len(path.suffix)] + ("_col" if column else "")
    rows = load(path)
    by = lambda fam: [r for r in rows if r["family"] == fam]  # noqa: E731
    mean = by("rollout")[0]
    cvar = [mean] + sorted(by("cvar"), key=lambda r: -float(r["param"]))
    chance = [mean] + sorted(by("chance"), key=lambda r: -float(r["param"]))

    plt.rcParams.update({"font.size": 9 * FONT_SCALE, "text.color": TEXT, "axes.labelcolor": TEXT,
                         "xtick.color": TEXT_2, "ytick.color": TEXT_2, "font.family": "sans-serif"})
    fig, ax = plt.subplots(figsize=size, facecolor=SURFACE)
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

    def point(r, marker):
        ax.errorbar(r["x"], r["science"], xerr=r["xe"], yerr=r["science_stderr"], fmt="none",
                    ecolor=NEUTRAL, elinewidth=0.8, alpha=0.45, zorder=2)
        ax.plot(r["x"], r["science"], marker=marker, markersize=8, color=NEUTRAL, markeredgecolor=SURFACE,
                markeredgewidth=1.5, linestyle="none", zorder=4)

    point(mean, "D")
    for r in by("baseline"):
        point(r, "^")

    ax.set_xlabel("Mission failure rate (%)  ← safer")
    ax.set_ylabel("Science per mission (sample reward)")
    # Put the legend in whichever right-hand corner has no data points.
    x_mid = (max(r["x"] for r in rows) + min(r["x"] for r in rows)) / 2
    y_mid = (max(r["science"] for r in rows) + min(r["science"] for r in rows)) / 2
    right = [r for r in rows if r["x"] > x_mid]
    loc = "lower right" if not any(r["science"] < y_mid for r in right) else "center right"
    legend = ax.legend(loc=loc, frameon=False, fontsize=8 * FONT_SCALE)
    ax.set_xlim(left=0)
    haz, stuck, eps = rows[0]["hazard_prob"], rows[0]["stuck_prob"], rows[0]["episodes"]
    if not column:  # in the report, the caption carries the setup
        ax.set_title(f"Science vs. failure: hazard prior {float(haz):g}, P(stuck) {float(stuck):g}, "
                     f"{eps} paired missions", fontsize=9, color=TEXT, loc="left")
    fig.tight_layout()
    place_labels(fig, ax, legend, rows, mean, cvar, chance, by("baseline"), front)
    for ext in ("pdf", "png"):
        fig.savefig(f"{base}.{ext}", dpi=200, facecolor=SURFACE)
    print(f"wrote {base}.pdf and .png")


if __name__ == "__main__":
    main()
