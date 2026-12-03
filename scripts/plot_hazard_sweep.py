"""Failure rate and science vs. hazard prior, from several scripts/pareto.py runs.

    python scripts/plot_hazard_sweep.py report/figures/pareto_hazard*.csv

Writes report/figures/hazard_sweep.{pdf,png} (or --out). Colors match
plot_pareto.py: CVaR blue, chance constraint orange, neutrals for the rest.
"""

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

TEXT, TEXT_2, GRID, SURFACE = "#191919", "#666666", "#e6e6e6", "#ffffff"
# (family, param) -> (label, color, marker)
SERIES = {
    ("baseline", "greedy-cautious"): ("greedy-cautious", "#9a9a9a", "^"),
    ("rollout", "mean"): ("rollout (mean)", "#4d4d4d", "D"),
    ("cvar", "0.5"): ("CVaR α=0.5", "#257de0", "o"),
    ("chance", "0.3"): ("chance δ=0.3", "#f47230", "s"),
}


def load(paths):
    rows = []
    for path in paths:
        with open(path) as f:
            rows += list(csv.DictReader(f))
    for r in rows:
        r["param"] = f"{float(r['param']):g}" if r["family"] in ("cvar", "chance") else r["param"]
        for k in ("hazard_prob", "failure_rate", "failure_stderr", "science", "science_stderr"):
            r[k] = float(r[k])
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("csvs", nargs="+")
    ap.add_argument("--out", default="report/figures/hazard_sweep")
    args = ap.parse_args()
    rows = load(args.csvs)
    probs = sorted({r["hazard_prob"] for r in rows})

    plt.rcParams.update({"font.size": 9, "text.color": TEXT, "axes.labelcolor": TEXT,
                         "xtick.color": TEXT_2, "ytick.color": TEXT_2})
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 3.0), facecolor=SURFACE)
    panels = (("failure_rate", "failure_stderr", 100, "Mission failure rate (%)"),
              ("science", "science_stderr", 1, "Science per mission"))
    for ax, (key, err, scale, ylabel) in zip(axes, panels):
        ax.set_facecolor(SURFACE)
        ax.grid(True, axis="y", color=GRID, linewidth=0.75)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color(GRID)
        for (family, param), (label, color, marker) in SERIES.items():
            pts = sorted((r for r in rows if r["family"] == family and r["param"] == param),
                         key=lambda r: r["hazard_prob"])
            if not pts:
                continue
            xs = [r["hazard_prob"] for r in pts]
            ys = [scale * r[key] for r in pts]
            ax.errorbar(xs, ys, yerr=[scale * r[err] for r in pts], color=color, linewidth=2, elinewidth=0.8,
                        capsize=0, marker=marker, markersize=7, markeredgecolor=SURFACE, markeredgewidth=1.5,
                        label=label)
        ax.set_xticks(probs)
        ax.set_xticklabels([f"{p:g}" for p in probs])
        ax.set_xlabel("Hazard prior per cell")
        ax.set_ylabel(ylabel)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=len(labels), frameon=False, fontsize=8)
    eps = sorted({r["episodes"] for r in rows})
    fig.text(0.01, 0.01, f"{'/'.join(eps)} paired missions per point; error bars ±1 s.e.", color=TEXT_2, fontsize=7)
    fig.tight_layout(rect=(0, 0.04, 1, 0.9))
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(out.with_suffix(f".{ext}"), dpi=200, facecolor=SURFACE)
    print(f"wrote {out}.pdf and .png")


if __name__ == "__main__":
    main()
