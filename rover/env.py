"""RockSample-style Mars rover POMDP (Smith & Simmons, 2004).

The core model is classic RockSample(n, k):
  * an n x n grid, k rocks at known positions, each rock hidden "good" or "bad";
  * actions: move N/S/E/W, SAMPLE the rock under the rover, CHECK_i any rock i;
  * CHECK_i returns a noisy good/bad reading whose accuracy decays with distance:
        eta = 2^(-d / d0),  P(correct reading) = (1 + eta) / 2;
  * sampling a good rock gives +10 (and the rock becomes bad), a bad rock -10;
  * moving east off the grid ends the episode with +10 ("return to base");
  * illegal actions (bumping a N/S/W wall, sampling an empty cell) give -100 and
    end the episode, as in the RockSample_7_8 model distributed with SARSOP.

The default config is the published RockSample(7,8) benchmark: 7x7 grid,
8 rocks, start (0, 3), d0 = 20, discount 0.95.

Project extensions are added via `RoverConfig` fields that are off by default,
so the plain RockSample configuration stays available as a benchmark that
SARSOP can solve:

  * Battery (`battery_capacity` not None): every action costs energy
    (`move_energy`, `check_energy`, `sample_energy`). An action the remaining
    battery can't pay for strands the rover: the episode ends with
    `depletion_penalty` and the action doesn't happen. The battery level is
    part of the state and fully observed.
  * Terrain hazards (`hazard_prob` not None): every cell except the start and
    rock cells is hazardous with prior probability `hazard_prob`,
    independently, and a hazardous cell is a TRAP with probability
    `hazard_stuck_prob`, otherwise ROUGH. The classes are hidden and fixed for
    the episode. Driving into a trap immobilizes the rover (episode ends with
    `hazard_penalty`); driving through rough terrain costs `hazard_energy` extra
    with a battery. Every move reveals whether the cell entered is hazardous
    (OBS_SAFE / OBS_HAZARD). Four SCAN actions give a noisy hazardous-or-not
    reading (accuracy `scan_accuracy`) of the adjacent cell in one direction;
    scans can't tell rough from trap.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import NamedTuple

import numpy as np

NORTH, SOUTH, EAST, WEST, SAMPLE = range(5)
NUM_BASIC_ACTIONS = 5
MOVES = {NORTH: (0, 1), SOUTH: (0, -1), EAST: (1, 0), WEST: (-1, 0)}

OBS_NONE, OBS_GOOD, OBS_BAD, OBS_SAFE, OBS_HAZARD = range(5)
NUM_OBS = 3  # plain RockSample; `RockSampleEnv.num_obs` is 5 with hazards
SCAN_DIRS = (NORTH, SOUTH, EAST, WEST)  # order of the SCAN actions
SAFE, ROUGH, TRAP = range(3)  # hidden terrain class of a cell

# Published RockSample(7,8) layout (Smith & Simmons, 2004), (x, y) with north = +y.
# Matches third_party/sarsop/examples/POMDP/RockSample_7_8.pomdp.
ROCKSAMPLE_7_8_ROCKS = ((2, 0), (0, 1), (3, 1), (6, 3), (2, 4), (3, 4), (5, 5), (1, 6))
ROCKSAMPLE_7_8_START = (0, 3)


@dataclass(frozen=True)
class RoverConfig:
    grid_size: int = 7
    rocks: tuple[tuple[int, int], ...] = ROCKSAMPLE_7_8_ROCKS
    start: tuple[int, int] = ROCKSAMPLE_7_8_START
    sensor_half_eff_dist: float = 20.0  # d0 in eta = 2^(-d/d0)
    p_good: float = 0.5  # prior probability each rock is good
    good_reward: float = 10.0
    bad_penalty: float = -10.0  # sampling a bad rock
    exit_reward: float = 10.0
    illegal_penalty: float = -100.0  # bumping a wall or sampling an empty cell
    illegal_terminates: bool = True
    step_cost: float = 0.0  # applied to every action
    check_cost: float = 0.0  # extra cost per CHECK action
    discount: float = 0.95
    max_steps: int = 200
    # Battery (None = no battery). Energy costs are also used for the
    # energy_used metric when the battery is off.
    battery_capacity: int | None = None
    move_energy: int = 1  # per N/S/E/W, including the exit move
    check_energy: int = 1
    sample_energy: int = 2
    depletion_penalty: float = -100.0  # stranded: can't pay for an action
    # Terrain hazards (None = no hazards).
    hazard_prob: float | None = None  # prior P(hazard) per cell (start and rock cells are safe)
    hazard_stuck_prob: float = 0.3  # P(a hazardous cell is a trap that immobilizes the rover)
    hazard_penalty: float = -100.0  # immobilized: mission fails
    hazard_energy: int = 1  # extra energy to get through a hazardous cell (battery only)
    scan_accuracy: float = 0.9  # P(SCAN reports an adjacent cell's hazard correctly)
    scan_energy: int = 1

    @property
    def num_rocks(self) -> int:
        return len(self.rocks)


def random_layout(grid_size: int, num_rocks: int, seed: int = 0) -> tuple[tuple[int, int], ...]:
    rng = np.random.default_rng(seed)
    cells = rng.choice(grid_size * grid_size, size=num_rocks, replace=False)
    return tuple((int(c % grid_size), int(c // grid_size)) for c in cells)


class State(NamedTuple):
    pos: tuple[int, int]
    rocks: tuple[bool, ...]  # True = good
    terminal: bool = False
    battery: int = 0  # remaining energy; unused when battery_capacity is None
    hazards: tuple[int, ...] = ()  # terrain class per cell (index y*n + x); empty when hazards are off


class RockSampleEnv:
    def __init__(self, config: RoverConfig | None = None):
        self.cfg = config or RoverConfig()
        n = self.cfg.grid_size
        for x, y in (*self.cfg.rocks, self.cfg.start):
            if not (0 <= x < n and 0 <= y < n):
                raise ValueError(f"position {(x, y)} outside {n}x{n} grid")
        self._rock_at = {pos: i for i, pos in enumerate(self.cfg.rocks)}
        self.hazards_on = self.cfg.hazard_prob is not None
        self._first_scan = NUM_BASIC_ACTIONS + self.cfg.num_rocks

    # ----- spaces -----------------------------------------------------------
    @property
    def num_actions(self) -> int:
        return self._first_scan + (len(SCAN_DIRS) if self.hazards_on else 0)

    @property
    def num_obs(self) -> int:
        return 5 if self.hazards_on else NUM_OBS

    @staticmethod
    def check_action(rock: int) -> int:
        return NUM_BASIC_ACTIONS + rock

    def scan_action(self, direction: int) -> int:
        return self._first_scan + SCAN_DIRS.index(direction)

    def is_check(self, a: int) -> bool:
        return NUM_BASIC_ACTIONS <= a < self._first_scan

    def is_scan(self, a: int) -> bool:
        return a >= self._first_scan

    def action_name(self, a: int) -> str:
        if a < NUM_BASIC_ACTIONS:
            return ["north", "south", "east", "west", "sample"][a]
        if self.is_check(a):
            return f"check{a - NUM_BASIC_ACTIONS}"
        return "scan_" + ["north", "south", "east", "west"][SCAN_DIRS[a - self._first_scan]]

    def cell(self, pos: tuple[int, int]) -> int:
        return pos[1] * self.cfg.grid_size + pos[0]

    def scan_target(self, pos: tuple[int, int], a: int) -> tuple[int, int] | None:
        """Cell a SCAN action looks at from `pos`, or None if it's off the grid."""
        dx, dy = MOVES[SCAN_DIRS[a - self._first_scan]]
        x, y = pos[0] + dx, pos[1] + dy
        n = self.cfg.grid_size
        return (x, y) if 0 <= x < n and 0 <= y < n else None

    @property
    def hazard_prior(self) -> np.ndarray:
        """Prior P(hazard) per cell; the start and rock cells are known safe."""
        n = self.cfg.grid_size
        p = np.full(n * n, self.cfg.hazard_prob or 0.0)
        for pos in (self.cfg.start, *self.cfg.rocks):
            p[self.cell(pos)] = 0.0
        return p

    def rock_at(self, pos: tuple[int, int]) -> int | None:
        return self._rock_at.get(pos)

    # ----- model ------------------------------------------------------------
    def sample_initial_state(self, rng: np.random.Generator) -> State:
        rocks = tuple(bool(g) for g in rng.random(self.cfg.num_rocks) < self.cfg.p_good)
        hazards = ()
        if self.hazards_on:
            prior = self.hazard_prior
            hazardous = rng.random(len(prior)) < prior
            trap = rng.random(len(prior)) < self.cfg.hazard_stuck_prob
            hazards = tuple(int(TRAP if t else ROUGH) if h else SAFE for h, t in zip(hazardous, trap))
        return State(self.cfg.start, rocks, battery=self.initial_battery, hazards=hazards)

    @property
    def initial_battery(self) -> int:
        return self.cfg.battery_capacity or 0

    def energy_cost(self, a: int) -> int:
        if a in MOVES:
            return self.cfg.move_energy
        if a == SAMPLE:
            return self.cfg.sample_energy
        return self.cfg.check_energy if self.is_check(a) else self.cfg.scan_energy

    def is_stranded(self, s: State, a: int) -> bool:
        """True if the battery can't pay for `a`, so taking it strands the rover."""
        return (
            not s.terminal
            and self.cfg.battery_capacity is not None
            and s.battery < self.energy_cost(a)
        )

    def sensor_accuracy(self, pos: tuple[int, int], rock: int) -> float:
        """P(CHECK_rock reports the true rock value) from position `pos`."""
        d = math.hypot(pos[0] - self.cfg.rocks[rock][0], pos[1] - self.cfg.rocks[rock][1])
        eta = 2.0 ** (-d / self.cfg.sensor_half_eff_dist)
        return 0.5 * (1.0 + eta)

    def transition(self, s: State, a: int) -> tuple[State, float]:
        """Deterministic next state and reward."""
        if s.terminal:
            return s, 0.0
        r = -self.cfg.step_cost
        if self.cfg.battery_capacity is not None:
            cost = self.energy_cost(a)
            if s.battery < cost:  # stranded: the action doesn't happen
                return s._replace(terminal=True), r + self.cfg.depletion_penalty
            s = s._replace(battery=s.battery - cost)
        if a in MOVES:
            dx, dy = MOVES[a]
            x, y = s.pos[0] + dx, s.pos[1] + dy
            n = self.cfg.grid_size
            if x >= n:  # exit to the east = return to base
                return s._replace(terminal=True), r + self.cfg.exit_reward
            if 0 <= x < n and 0 <= y < n:
                s = s._replace(pos=(x, y))
                terrain = s.hazards[y * n + x] if s.hazards else SAFE
                if terrain == TRAP:  # immobilized: mission fails
                    return s._replace(terminal=True), r + self.cfg.hazard_penalty
                if terrain == ROUGH and self.cfg.battery_capacity is not None:
                    s = s._replace(battery=max(0, s.battery - self.cfg.hazard_energy))
                return s, r
            return self._illegal(s, r)  # bumped into a wall
        if a == SAMPLE:
            i = self.rock_at(s.pos)
            if i is None:
                return self._illegal(s, r)
            reward = self.cfg.good_reward if s.rocks[i] else self.cfg.bad_penalty
            rocks = s.rocks[:i] + (False,) + s.rocks[i + 1 :]
            return s._replace(rocks=rocks), r + reward
        return s, r - self.cfg.check_cost  # CHECK_i or SCAN

    def _illegal(self, s: State, r: float) -> tuple[State, float]:
        return s._replace(terminal=self.cfg.illegal_terminates), r + self.cfg.illegal_penalty

    def is_exit(self, s: State, a: int) -> bool:
        """True if taking `a` in `s` leaves the grid to the east (returns to base)."""
        return (
            not s.terminal
            and a == EAST
            and s.pos[0] == self.cfg.grid_size - 1
            and not self.is_stranded(s, a)
        )

    def observation_probs(self, a: int, sp: State) -> np.ndarray:
        """Distribution over observations after taking `a` and landing in `sp`."""
        probs = np.zeros(self.num_obs)
        if sp.terminal or a == SAMPLE or (a in MOVES and not self.hazards_on):
            probs[OBS_NONE] = 1.0
        elif a in MOVES:  # entering a cell reveals whether it is hazardous
            probs[OBS_HAZARD if sp.hazards[self.cell(sp.pos)] != SAFE else OBS_SAFE] = 1.0
        elif self.is_check(a):
            i = a - NUM_BASIC_ACTIONS
            acc = self.sensor_accuracy(sp.pos, i)
            probs[OBS_GOOD if sp.rocks[i] else OBS_BAD] = acc
            probs[OBS_BAD if sp.rocks[i] else OBS_GOOD] = 1.0 - acc
        elif (target := self.scan_target(sp.pos, a)) is None:
            probs[OBS_NONE] = 1.0
        else:
            hazard, acc = sp.hazards[self.cell(target)] != SAFE, self.cfg.scan_accuracy
            probs[OBS_HAZARD if hazard else OBS_SAFE] = acc
            probs[OBS_SAFE if hazard else OBS_HAZARD] = 1.0 - acc
        return probs

    def step(self, s: State, a: int, rng: np.random.Generator) -> tuple[State, int, float]:
        """Generative model: returns (next_state, observation, reward).

        Uses exactly one uniform draw per step, for sensor noise: the same draw
        `rng.choice(NUM_OBS, p=...)` would make, but without numpy overhead
        (this is the inner loop of every planner). Transitions are
        deterministic given the state, including getting stuck in a trap.
        """
        sp, r = self.transition(s, a)
        u = rng.random()
        if sp.terminal or a == SAMPLE:
            return sp, OBS_NONE, r
        if a in MOVES:
            if not self.hazards_on:
                return sp, OBS_NONE, r
            return sp, (OBS_SAFE if sp.hazards[self.cell(sp.pos)] == SAFE else OBS_HAZARD), r
        if self.is_check(a):
            i = a - NUM_BASIC_ACTIONS
            acc = self.sensor_accuracy(sp.pos, i)
            p_report_good = acc if sp.rocks[i] else 1.0 - acc
            return sp, (OBS_GOOD if u < p_report_good else OBS_BAD), r
        target = self.scan_target(sp.pos, a)
        if target is None:
            return sp, OBS_NONE, r
        acc = self.cfg.scan_accuracy
        p_report_hazard = acc if sp.hazards[self.cell(target)] != SAFE else 1.0 - acc
        return sp, (OBS_HAZARD if u < p_report_hazard else OBS_SAFE), r
