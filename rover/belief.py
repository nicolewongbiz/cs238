"""Exact belief for RockSample.

The rover's position is fully observed and rocks are independent a priori, and
each CHECK_i only informs rock i, so the belief factorizes into one Bernoulli
P(good) per rock. Updates are exact Bayes.

The battery level is fully observed, so it is tracked like the position.
Terrain hazards are independent per cell a priori, and each observation
(entering a cell, or a SCAN of one adjacent cell) informs a single cell, so
the hazard belief also factorizes per cell, updated exactly. Scans only tell
hazardous from safe, so P(trap) = hazard_stuck_prob * P(hazardous) until the
rover enters the cell, which reveals it (and a survived cell is not a trap).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .env import (
    MOVES,
    NUM_BASIC_ACTIONS,
    OBS_GOOD,
    OBS_HAZARD,
    OBS_NONE,
    OBS_SAFE,
    ROUGH,
    SAFE,
    SAMPLE,
    TRAP,
    RockSampleEnv,
    State,
)


@dataclass
class RockBelief:
    pos: tuple[int, int]
    p_good: np.ndarray  # shape (num_rocks,)
    terminal: bool = False
    battery: int = 0  # fully observed, like the position
    p_hazard: np.ndarray | None = None  # shape (n*n,), P(cell is hazardous); None without hazards
    p_trap: np.ndarray | None = None  # shape (n*n,), P(cell is a trap) <= p_hazard

    @classmethod
    def initial(cls, env: RockSampleEnv) -> "RockBelief":
        return cls(
            env.cfg.start,
            np.full(env.cfg.num_rocks, env.cfg.p_good),
            battery=env.initial_battery,
            p_hazard=env.hazard_prior if env.hazards_on else None,
            p_trap=env.hazard_prior * env.cfg.hazard_stuck_prob if env.hazards_on else None,
        )

    def copy(self) -> "RockBelief":
        if self.p_hazard is None:
            return RockBelief(self.pos, self.p_good.copy(), self.terminal, self.battery)
        return RockBelief(
            self.pos, self.p_good.copy(), self.terminal, self.battery, self.p_hazard.copy(), self.p_trap.copy()
        )

    def sample_state(self, rng: np.random.Generator) -> State:
        rocks = tuple(bool(g) for g in rng.random(len(self.p_good)) < self.p_good)
        hazards = ()
        if self.p_hazard is not None:
            u = rng.random(len(self.p_hazard))
            hazards = tuple(
                int(TRAP if x < t else ROUGH if x < h else SAFE) for x, t, h in zip(u, self.p_trap, self.p_hazard)
            )
        return State(self.pos, rocks, self.terminal, self.battery, hazards)

    def update(self, env: RockSampleEnv, a: int, o: int) -> "RockBelief":
        """Return the posterior belief after taking action `a` and observing `o`."""
        b = self.copy()
        if b.terminal:
            return b
        # Position and battery dynamics don't depend on rock values, so
        # propagate any rock configuration (hazard energy is added below from
        # the observation, which reveals the cell entered).
        sp, _ = env.transition(State(b.pos, (False,) * len(b.p_good), False, b.battery), a)
        b.pos, b.terminal, b.battery = sp.pos, sp.terminal, sp.battery
        if a in MOVES and o in (OBS_SAFE, OBS_HAZARD) and not b.terminal:
            # Got through, so the cell is safe or rough, never a trap.
            c = env.cell(b.pos)
            b.p_hazard[c], b.p_trap[c] = (1.0 if o == OBS_HAZARD else 0.0), 0.0
            if o == OBS_HAZARD and env.cfg.battery_capacity is not None:
                b.battery = max(0, b.battery - env.cfg.hazard_energy)
        elif a == SAMPLE:
            i = env.rock_at(b.pos)
            if i is not None:
                b.p_good[i] = 0.0  # sampled rocks become bad
        elif env.is_scan(a) and o != OBS_NONE:
            target = env.scan_target(b.pos, a)
            c, acc = env.cell(target), env.cfg.scan_accuracy
            like_h = acc if o == OBS_HAZARD else 1.0 - acc
            p = b.p_hazard[c]
            denom = like_h * p + (1.0 - like_h) * (1.0 - p)
            if denom > 0 and b.p_trap[c] > 0:  # cells already entered are known exactly
                b.p_hazard[c] = like_h * p / denom
                b.p_trap[c] = env.cfg.hazard_stuck_prob * b.p_hazard[c]
        elif env.is_check(a) and o != OBS_NONE:
            i = a - NUM_BASIC_ACTIONS
            acc = env.sensor_accuracy(b.pos, i)
            like_good = acc if o == OBS_GOOD else 1.0 - acc
            like_bad = 1.0 - like_good
            p = b.p_good[i]
            denom = like_good * p + like_bad * (1.0 - p)
            if denom > 0:
                b.p_good[i] = like_good * p / denom
        return b
