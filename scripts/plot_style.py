"""Shared figure style: one color and marker per policy, the same in every figure.

Used by plot_sweep.py, plot_pareto.py and plot_hazard_sweep.py. Look a policy up
with `style(name)`; never pick a color in a plotting script.

How the colors were chosen (light mode, white background; checked with the
colorblind/normal-vision checks of a palette validator, OKLab Delta E x 100):

* Each figure may show at most 3 hues. With 4 or more, some pair is too close
  even for normal vision (Delta E < 15) whatever the assignment, and markers
  don't excuse that. So the planners get hues and the greedy baselines get grays.
* rollout / CVaR / chance constraint are slots 1-3 of the validated categorical
  palette (worst pair: colorblind 12.6, normal 23.0). SARSOP is violet: next to
  rollout it is 32.0 / 37.4.
* greedy-battery and greedy-cautious share the dark gray: greedy-cautious is
  greedy-battery plus hazard rules (identical without hazards) and the two never
  appear in the same figure; their markers differ. greedy is a lighter gray. Both
  grays are kept away from aqua's lightness, which colorblind readers would
  otherwise confuse with the chance-constraint series.
* Worst pair per figure (colorblind / normal; target >= 8 / >= 15):
  sensor sweep 13.9 / 21.6, battery sweep 13.9 / 21.7, Pareto 12.6 / 17.9,
  hazard-prior sweep 12.6 / 23.0.
* POMCP, nearest and random appear only in tables. No hue left can sit next to
  rollout (orange) and pass, so don't plot POMCP beside rollout and SARSOP in one
  panel; facet it or use a table.

Adding a policy to a figure: re-check that figure's colors, and keep it to 3 hues.
"""

from __future__ import annotations

import matplotlib.pyplot as plt

# Surface and text roles.
TEXT, TEXT_2, GRID, SURFACE = "#191919", "#666666", "#e6e6e6", "#ffffff"
REFERENCE = "#c4c4c4"  # recessive reference lines, e.g. the Pareto frontier

# policy -> (color, marker, legend label)
POLICY = {
    "greedy": ("#6e6e6e", "o", "greedy"),
    "greedy-battery": ("#333333", "P", "greedy-battery"),
    "greedy-cautious": ("#333333", "^", "greedy-cautious"),
    "rollout": ("#f47230", "s", "rollout"),
    "cvar": ("#257de0", "D", "rollout, CVaR"),
    "chance": ("#00b894", "v", "rollout, chance constraint"),
    "sarsop": ("#6a4ce2", "X", "SARSOP"),
    # Table-only policies (not validated next to the others; see above).
    "pomcp": ("#ee7fac", "h", "POMCP"),
    "nearest": ("#9a9a9a", "<", "nearest-target"),
    "random": ("#9a9a9a", ">", "random"),
}
FALLBACK = ("#9a9a9a", "o", None)


def style(policy: str) -> tuple[str, str, str]:
    """(color, marker, label) for a policy name; unknown names get a gray fallback."""
    color, marker, label = POLICY.get(policy, FALLBACK)
    return color, marker, label or policy


def color(policy: str) -> str:
    return style(policy)[0]


def marker(policy: str) -> str:
    return style(policy)[1]


def apply_rc(font_scale: float = 1.0) -> None:
    """Text and tick colors shared by every figure."""
    plt.rcParams.update({"font.size": 9 * font_scale, "text.color": TEXT, "axes.labelcolor": TEXT,
                         "xtick.color": TEXT_2, "ytick.color": TEXT_2, "font.family": "sans-serif"})


def style_axes(ax, grid_axis: str = "y") -> None:
    """Recessive frame: white surface, light grid behind the data, no top/right spines."""
    ax.set_facecolor(SURFACE)
    ax.grid(True, axis=grid_axis, color=GRID, linewidth=0.75)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
