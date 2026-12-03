"""Baseline policies. Every policy maps a belief to an action.

Proposal mapping:
  (1) fixed / nearest-target      -> NearestTargetPolicy
  (2) greedy expected-science/cost -> GreedyExpectedValuePolicy
      ... with a return-home rule      -> BatteryAwareGreedyPolicy
      ... that also avoids hazards     -> CautiousGreedyPolicy
  return home now (cautiously)         -> ReturnHomePolicy (used by rollout's home option)
  (3) risk-aware belief planner    -> rover/planners.py (RolloutPlanner)
"""

from __future__ import annotations

import numpy as np

from .belief import RockBelief
from .env import EAST, MOVES, NORTH, SAMPLE, SOUTH, WEST, RockSampleEnv, State


class Policy:
    name = "policy"

    def reset(self, env: RockSampleEnv, rng: np.random.Generator | None = None) -> None:
        """Called at the start of every episode. `rng` is a per-episode stream for
        any internal randomness, so results don't depend on episode order."""

    def act(self, belief: RockBelief) -> int:
        raise NotImplementedError


def manhattan(a: tuple[int, int], b: tuple[int, int]) -> int:
    return abs(a[0] - b[0]) + abs(a[1] - b[1])


def move_toward(pos: tuple[int, int], target: tuple[int, int]) -> int:
    if pos[0] != target[0]:
        return EAST if target[0] > pos[0] else WEST
    return NORTH if target[1] > pos[1] else SOUTH


class RandomPolicy(Policy):
    name = "random"

    def __init__(self, seed: int = 0):
        self.rng = np.random.default_rng(seed)

    def reset(self, env, rng=None):
        self.n = env.num_actions
        if rng is not None:
            self.rng = rng

    def act(self, belief):
        return int(self.rng.integers(self.n))


class NearestTargetPolicy(Policy):
    """Belief-agnostic: visit and sample every rock in nearest-first order, then exit."""

    name = "nearest"

    def reset(self, env, rng=None):
        self.env = env
        self.visited: set[int] = set()

    def act(self, belief):
        i = self.env.rock_at(belief.pos)
        if i is not None and i not in self.visited:
            self.visited.add(i)
            return SAMPLE
        remaining = [j for j in range(self.env.cfg.num_rocks) if j not in self.visited]
        if not remaining:
            return EAST
        target = min(remaining, key=lambda j: manhattan(belief.pos, self.env.cfg.rocks[j]))
        return move_toward(belief.pos, self.env.cfg.rocks[target])


class GreedyExpectedValuePolicy(Policy):
    """Check uncertain rocks, then chase the rock with the best discounted expected value.

    1. If standing on a rock with positive expected value, sample it.
    2. If some rock's belief is uncertain (and we haven't checked it too often), check it.
    3. Otherwise move toward argmax_i gamma^dist_i * E[reward of sampling i], if positive.
    4. Otherwise head east to exit.
    """

    name = "greedy"

    def __init__(self, uncertain: tuple[float, float] = (0.1, 0.9), max_checks: int = 3):
        self.lo, self.hi = uncertain
        self.max_checks = max_checks

    def reset(self, env, rng=None):
        self.env = env
        self.checks = [0] * env.cfg.num_rocks

    def _expected_sample_value(self, p: float) -> float:
        cfg = self.env.cfg
        return p * cfg.good_reward + (1 - p) * cfg.bad_penalty

    def act(self, belief):
        # Plain Python lists: this runs inside every planner rollout, where numpy
        # scalar overhead dominates for k = 8 rocks.
        cfg, pos = self.env.cfg, belief.pos
        p_good = belief.p_good.tolist()
        i = self.env.rock_at(pos)
        if i is not None and self._expected_sample_value(p_good[i]) > 0:
            return SAMPLE

        uncertain = [
            j for j, p in enumerate(p_good) if self.lo < p < self.hi and self.checks[j] < self.max_checks
        ]
        if uncertain:
            j = min(uncertain, key=lambda j: manhattan(pos, cfg.rocks[j]))
            self.checks[j] += 1
            return self.env.check_action(j)

        scores = [
            cfg.discount ** manhattan(pos, cfg.rocks[j]) * self._expected_sample_value(p)
            for j, p in enumerate(p_good)
        ]
        best = max(range(len(scores)), key=scores.__getitem__)  # first max, like np.argmax
        if scores[best] > 0:
            return self._move(belief, cfg.rocks[best])
        return self._move(belief, None)

    def _move(self, belief, target: tuple[int, int] | None) -> int:
        """Next action toward `target`, or toward base (east) if None."""
        return EAST if target is None else move_toward(belief.pos, target)


class BatteryAwareGreedyPolicy(GreedyExpectedValuePolicy):
    """Greedy, plus a return-home rule: only take the greedy action if the battery
    left afterwards still covers the drive east to base; otherwise head east.

    Energy use is deterministic and the battery is observed, so this never
    strands the rover (provided the start battery covers the drive home). With
    no battery it is identical to greedy.
    """

    name = "greedy-battery"

    def exit_energy(self, pos: tuple[int, int], belief=None) -> int:
        """Energy to drive from `pos` off the east edge, counting the extra
        hazard energy for every cell on the way that might be hazardous."""
        cfg = self.env.cfg
        energy = (cfg.grid_size - pos[0]) * cfg.move_energy
        if belief is not None and belief.p_hazard is not None:
            path = ((x, pos[1]) for x in range(pos[0] + 1, cfg.grid_size))
            energy += cfg.hazard_energy * sum(belief.p_hazard[self.env.cell(c)] > 0 for c in path)
        return energy

    def act(self, belief):
        a = super().act(belief)
        env = self.env
        if env.cfg.battery_capacity is None:
            return a
        s = State(belief.pos, (False,) * env.cfg.num_rocks, False, belief.battery)
        if env.is_stranded(s, a):
            return EAST
        sp, _ = env.transition(s, a)
        if sp.terminal:
            return a
        battery = sp.battery
        if a in MOVES and belief.p_hazard is not None and belief.p_hazard[env.cell(sp.pos)] > 0:
            battery -= env.cfg.hazard_energy  # worst case: the cell entered is hazardous
        if battery < self.exit_energy(sp.pos, belief):
            return EAST
        return a


class CautiousGreedyPolicy(BatteryAwareGreedyPolicy):
    """Hazard-aware greedy (with the return-home rule). Among the moves that bring
    it closer to its goal, it takes the one into the cell least likely to be
    hazardous, and it scans a cell once before entering it if that cell's hazard
    is uncertain. Without hazards it is identical to greedy-battery.
    """

    name = "greedy-cautious"

    def __init__(self, *args, scan_band: tuple[float, float] = (0.02, 0.98), **kwargs):
        super().__init__(*args, **kwargs)
        self.scan_lo, self.scan_hi = scan_band

    def reset(self, env, rng=None):
        super().reset(env, rng)
        self.scanned: set[int] = set()

    def _move(self, belief, target):
        if belief.p_hazard is None:
            return super()._move(belief, target)
        env, (x, y) = self.env, belief.pos
        if target is None:
            options = [EAST]
        else:  # moves that reduce the distance, x first (like move_toward)
            options = [EAST if target[0] > x else WEST] if target[0] != x else []
            options += [NORTH if target[1] > y else SOUTH] if target[1] != y else []

        def next_cell(d):
            dx, dy = MOVES[d]
            n = env.cfg.grid_size
            return (x + dx, y + dy) if 0 <= x + dx < n and 0 <= y + dy < n else None

        def risk(d):
            c = next_cell(d)
            return 0.0 if c is None else belief.p_trap[env.cell(c)]

        a = min(options, key=risk)  # first minimum keeps the x-first order on ties
        c = next_cell(a)
        if c is not None:
            i = env.cell(c)
            if self.scan_lo < belief.p_hazard[i] < self.scan_hi and i not in self.scanned:
                self.scanned.add(i)
                return env.scan_action(a)
        return a



class ReturnHomePolicy(CautiousGreedyPolicy):
    """Stop exploring: drive east to base, scanning an uncertain cell once before
    entering it (like greedy-cautious heading home)."""

    name = "return-home"

    def act(self, belief):
        a = self._move(belief, None)
        env = self.env
        if a != EAST and env.cfg.battery_capacity is not None:  # a scan: keep the reserve for the drive home
            s = State(belief.pos, (False,) * env.cfg.num_rocks, False, belief.battery)
            if env.is_stranded(s, a) or env.transition(s, a)[0].battery < self.exit_energy(belief.pos, belief):
                return EAST
        return a
