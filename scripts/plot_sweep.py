"""Plot a sweep CSV from scripts/sweep.py: one panel per metric, one line per policy.

    python scripts/plot_sweep.py results/sweeps/sensor_half_eff_dist.csv
    python scripts/plot_sweep.py results/sweeps/sensor_half_eff_dist.csv --metrics mean_return bad_samples steps --logx
    python scripts/plot_sweep.py results/sweeps/battery_capacity.csv --metrics mean_return failure_rate

mean_return gets ± 1 standard-error bars (the `stderr` column). Figures are saved
next to the CSV as .png and .pdf unless --out is given.
"""

from __future__ import annotations

import argparse
import csv
import math
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

# Fixed color + marker per policy, so a policy looks the same in every figure
# regardless of which other policies are plotted. Marker shape is a second cue
# for colorblind and grayscale readers.
STYLE = {
    "greedy": ("#2a78d6", "o"),
    "rollout": ("#eb6834", "s"),
    "sarsop": ("#1baf7a", "D"),
    "pomcp": ("#eda100", "^"),
    "nearest": ("#e87ba4", "v"),
    "greedy-battery": ("#008300", "P"),
    "random": ("#6250d6", "X"),
}
FALLBACK = ("#5f5e5a", "o")

LABELS = {
    "mean_return": "Discounted return",
    "return_rate": "Returned to base (fraction)",
    "good_samples": "Good samples per episode",
    "bad_samples": "Bad samples per episode",
    "steps": "Steps per episode",
    "failure_rate": "Mission failure rate",
    "energy_used": "Energy used per episode",
    "seconds": "Wall-clock seconds",
}
PARAM_LABELS = {
    "sensor_half_eff_dist": "Sensor half-efficiency distance $d_0$",
    "battery_capacity": "Battery capacity",
}

INK, MUTED, GRID = "#1f1e1d", "#6b6a65", "#e4e2dc"


def load(path: Path) -> tuple[str, dict[str, list[dict]]]:
    with path.open(newline="") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        raise SystemExit(f"{path} has no rows")
    params = {r["param"] for r in rows}
    if len(params) != 1:
        raise SystemExit(f"{path} mixes swept parameters {sorted(params)}")
    by_policy: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        by_policy[r["policy"]].append(r)
    for rs in by_policy.values():
        rs.sort(key=lambda r: float(r["value"]))
    return params.pop(), by_policy


def num(row: dict, key: str) -> float:
    v = row.get(key, "")
    return float(v) if v not in ("", None) else math.nan


def style_axis(ax) -> None:
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(MUTED)
        ax.spines[side].set_linewidth(0.8)
    ax.tick_params(colors=MUTED, labelcolor=INK, labelsize=9)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def plot(path: Path, metrics: list[str], logx: bool, out: Path | None, title: str | None) -> list[Path]:
    param, by_policy = load(path)
    available = set().union(*(r.keys() for rs in by_policy.values() for r in rs))
    metrics = [m for m in metrics if m in available]
    if not metrics:
        raise SystemExit(f"none of the requested metrics are columns of {path}")

    fig, axes = plt.subplots(1, len(metrics), figsize=(4.2 * len(metrics), 3.4), squeeze=False)
    xs_all = sorted({float(r["value"]) for rs in by_policy.values() for r in rs})
    for ax, metric in zip(axes[0], metrics):
        style_axis(ax)
        for policy, rs in by_policy.items():
            color, marker = STYLE.get(policy, FALLBACK)
            x = [float(r["value"]) for r in rs]
            y = [num(r, metric) for r in rs]
            yerr = [num(r, "stderr") for r in rs] if metric == "mean_return" else None
            ax.errorbar(x, y, yerr=yerr, color=color, marker=marker, markersize=6, linewidth=2,
                        capsize=3, elinewidth=1.2, markeredgecolor="white", markeredgewidth=1, label=policy)
        if logx:
            ax.set_xscale("log", base=2)
        ax.set_xticks(xs_all)
        ax.set_xticklabels([f"{v:g}" for v in xs_all])
        ax.minorticks_off()
        ax.set_xlabel(PARAM_LABELS.get(param, param), color=INK, fontsize=10)
        ax.set_ylabel(LABELS.get(metric, metric), color=INK, fontsize=10)
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=len(labels), frameon=False, fontsize=9,
               bbox_to_anchor=(0.5, 1.0), labelcolor=INK)
    if title:
        fig.suptitle(title, y=1.08, color=INK, fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.9))

    stem = out or path.with_suffix("")
    stem.parent.mkdir(parents=True, exist_ok=True)
    written = []
    for ext in (".png", ".pdf"):
        p = stem.with_suffix(ext)
        fig.savefig(p, dpi=200, bbox_inches="tight")
        written.append(p)
    plt.close(fig)
    return written


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("csv", type=Path)
    ap.add_argument("--metrics", nargs="+", default=["mean_return", "bad_samples", "steps"])
    ap.add_argument("--logx", action="store_true", help="log2 x axis (good for doubling values like 5, 10, 20, 40)")
    ap.add_argument("--out", type=Path, default=None, help="output path without extension")
    ap.add_argument("--title", default=None)
    args = ap.parse_args(argv)
    for p in plot(args.csv, args.metrics, args.logx, args.out, args.title):
        print(f"wrote {p}")


if __name__ == "__main__":
    main()
