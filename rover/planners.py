"""Risk-aware, belief-informed planners (proposal policy 3).

RolloutPlanner: one-step lookahead with Monte Carlo rollouts (Kochenderfer et
al. 2022, sec. 22.3; Bertsekas' rollout algorithm). For every candidate action
it samples states from the belief, applies the action, updates a copy of the
belief exactly, and then follows a base policy (by default the greedy
baseline) to the end of the episode. The action with the best *score* of the
sampled discounted returns is chosen. With `risk_alpha < 1`, actions are scored
by CVaR_alpha (the mean of the worst alpha-fraction of rollout returns) instead
of the mean, so the planner prefers actions whose bad outcomes are less bad.

POMCPPlanner: Partially Observable Monte Carlo Planning (Silver & Veness,
2010; Kochenderfer et al. 2022, sec. 22.6). Monte Carlo tree search over
action/observation histories with UCB1 action selection. Each simulation
samples a root state from the exact belief, descends the tree, and estimates
new leaves with one rollout of the base policy. Because the root belief is
exact here, a fresh tree is built every step and no particle filter is needed.

Noisy returns (e.g. a -100 for getting stuck) make the arg max over many
actions pick noise. With `switch_z > 0` the planner keeps the base policy's own
action unless the best action beats it by more than `switch_z` standard errors
of the paired difference (every action sees the same sampled missions).

Chance-constrained rollout (`risk_delta`): among actions whose estimated
probability of mission failure (the fraction of rollouts that end without
returning to base) is at most delta, take the one with the best mean return;
if none qualifies, take the one with the lowest failure probability.

On plain RockSample the only catastrophic outcome is an illegal action, so risk
scoring matters once battery depletion and terrain hazards are added.
"""

from __future__ import annotations

import math
from typing import Callable

import numpy as np

from .belief import RockBelief
from .env import EAST, MOVES, NORTH, ROUGH, SAFE, SAMPLE, SCAN_DIRS, SOUTH, TRAP, WEST, RockSampleEnv, State
from .policies import GreedyExpectedValuePolicy, Policy, ReturnHomePolicy


def cvar(returns: np.ndarray, alpha: float) -> float:
    """Mean of the worst ceil(alpha * n) returns; alpha = 1 gives the plain mean."""
    if alpha >= 1.0:
        return float(np.mean(returns))
    m = max(1, math.ceil(alpha * len(returns)))
    return float(np.mean(np.partition(returns, m - 1)[:m]))


def candidate_actions(env: RockSampleEnv, belief: RockBelief, certain: float = 0.01) -> list[int]:
    """Actions worth evaluating: drop moves into a wall, sampling off a rock or an
    already-sampled rock, checking rocks whose value is already (nearly)
    known, i.e. P(good) outside (certain, 1 - certain), and scanning cells off
    the grid or whose hazard is already (nearly) known.

    Pruning near-certain checks matters for tree search: re-checking a rock that
    is surely bad wastes one discount step, a loss smaller than the Monte Carlo
    noise in Q, so with few simulations POMCP can otherwise check forever."""
    x, y = belief.pos
    n = env.cfg.grid_size
    acts = [EAST]  # always legal (exits at the east edge)
    if y < n - 1:
        acts.append(NORTH)
    if y > 0:
        acts.append(SOUTH)
    if x > 0:
        acts.append(WEST)
    i = env.rock_at(belief.pos)
    if i is not None and belief.p_good[i] > 0:
        acts.append(SAMPLE)
    acts += [env.check_action(j) for j, p in enumerate(belief.p_good) if certain < p < 1.0 - certain]
    if belief.p_hazard is not None:
        for d in SCAN_DIRS:
            a = env.scan_action(d)
            target = env.scan_target(belief.pos, a)
            c = None if target is None else env.cell(target)
            if c is not None and certain < belief.p_hazard[c] < 1.0 - certain:
                acts.append(a)
    return acts


def base_rollout(
    env: RockSampleEnv,
    base: Policy,
    s: State,
    b: RockBelief,
    rng: np.random.Generator,
    horizon: int,
    first_action: int | None = None,
    timeout_penalty: float | None = None,
) -> tuple[float, bool, float]:
    """Follow `base` from (s, b) for up to `horizon` steps, optionally taking
    `first_action` first. Returns (discounted return, failed, undiscount), where
    failed means the episode ended without returning to base and adding
    `undiscount` to the return counts the final (failure) reward undiscounted.
    If `timeout_penalty` is given, `horizon` is the mission's remaining steps:
    still being out when they run out is a failure and costs that penalty.
    Otherwise `horizon` only truncates the lookahead (POMCP leaf estimates).
    The belief is updated exactly, so the base policy sees what the rover would know."""
    gamma = env.cfg.discount
    base.reset(env)
    a = first_action
    ret, disc = 0.0, 1.0
    for _ in range(horizon):
        if a is None:
            a = base.act(b)
        exiting = env.is_exit(s, a)
        s, o, r = env.step(s, a, rng)
        ret += disc * r
        if s.terminal:
            return ret, not exiting, (0.0 if exiting else r * (1.0 - disc))
        disc *= gamma
        b = b.update(env, a, o)
        a = None
    if timeout_penalty is not None:  # out of mission time without returning
        return ret + disc * timeout_penalty, True, timeout_penalty * (1.0 - disc)
    return ret, False, 0.0


def weighted_cvar(values: np.ndarray, weights: np.ndarray, alpha: float) -> float:
    """CVaR_alpha of a discrete distribution: mean of its worst alpha probability mass."""
    if alpha >= 1.0:
        return float(np.dot(values, weights) / weights.sum())
    order = np.argsort(values, kind="stable")
    mass = np.minimum(np.cumsum(weights[order]), alpha)
    take = np.diff(np.concatenate([[0.0], mass]))
    return float(np.dot(take, values[order]) / alpha)


class RolloutPlanner(Policy):
    name = "rollout"

    def __init__(
        self,
        num_rollouts: int = 20,
        horizon: int | None = None,
        risk_alpha: float = 1.0,
        base_policy: Callable[[], Policy] = GreedyExpectedValuePolicy,
        seed: int = 0,
        risk_delta: float | None = None,
        switch_z: float = 0.0,
        undiscounted_failure: bool = False,
        home_option: bool = False,
    ):
        if risk_alpha < 1.0 and risk_delta is not None:
            raise ValueError("use either CVaR (risk_alpha < 1) or a chance constraint (risk_delta), not both")
        self.num_rollouts = num_rollouts
        self.horizon = horizon
        self.risk_alpha = risk_alpha
        self.risk_delta = risk_delta
        self.switch_z = switch_z
        self.undiscounted_failure = undiscounted_failure
        self.home_option = home_option
        self.make_base = base_policy
        self.rng = np.random.default_rng(seed)
        if risk_alpha < 1.0:
            self.name = f"rollout-cvar{risk_alpha:g}"
        elif risk_delta is not None:
            self.name = f"rollout-cc{risk_delta:g}"

    def reset(self, env, rng=None):
        self.env = env
        self.base = self.make_base()
        self.home = ReturnHomePolicy()
        self.t = 0  # steps taken this episode (act is called once per step)
        if rng is not None:
            self.rng = rng

    def immediate_risk(self, belief: RockBelief, a: int) -> tuple[float, float, int | None]:
        """(P(the action itself ends the mission in failure), the reward if it
        does, the cell whose trap risk that is). Computed exactly from the
        belief: a move into a cell that may be a trap, or an action the battery
        can't pay for."""
        env = self.env
        s0 = State(belief.pos, (False,) * env.cfg.num_rocks, False, belief.battery)
        if env.is_stranded(s0, a):
            return 1.0, env.transition(s0, a)[1], None
        if a in MOVES and belief.p_trap is not None:
            sp, r = env.transition(s0, a)  # without hazards: where the move leads
            if not sp.terminal:
                c = env.cell(sp.pos)
                if belief.p_trap[c] > 0:
                    return float(belief.p_trap[c]), r + env.cfg.hazard_penalty, c
        return 0.0, 0.0, None

    def act(self, belief):
        if belief.terminal:
            return EAST
        env, n = self.env, self.num_rollouts
        # Rollouts run to the end of the mission: a rover still out after
        # max_steps fails, so stalling must look as bad here as it is.
        steps_left = env.cfg.max_steps - self.t
        self.t += 1
        horizon = steps_left if self.horizon is None else min(self.horizon, steps_left)
        timeout_penalty = env.cfg.depletion_penalty if horizon == steps_left else None
        actions = candidate_actions(env, belief)
        a_base = None
        if self.switch_z > 0:
            self.base.reset(env)
            a_base = self.base.act(belief)
            if a_base not in actions:
                actions.append(a_base)
        # Common random numbers: every action is scored on the same sampled
        # worlds and random streams, so differences between actions aren't noise.
        states = [belief.sample_state(self.rng) for _ in range(n)]
        seeds = self.rng.integers(2**63, size=n)
        fix_u = self.rng.random(n) if belief.p_trap is not None else None

        # Options: (first action, policy followed afterwards). The home option
        # scores ending the mission now, which one-step lookahead over the
        # exploring base policy can't represent.
        options = [(a, self.base) for a in actions]
        if self.home_option:
            self.home.reset(env)
            options.append((self.home.act(belief), self.home))
        evals = {}  # option index -> (per-world value, per-world P(fail), score, P(fail))
        for k, (a, follow) in enumerate(options):
            p_imm, r_fail, c = self.immediate_risk(belief, a)
            if p_imm >= 1.0:
                v, f = np.full(n, r_fail), np.ones(n)
                evals[k] = (v, f, r_fail, 1.0)
                continue
            worlds = states
            if c is not None:  # condition on surviving the step: re-draw traps at c as rough/safe
                p_rough = (belief.p_hazard[c] - belief.p_trap[c]) / (1.0 - belief.p_trap[c])
                worlds = [
                    s if s.hazards[c] != TRAP
                    else s._replace(hazards=s.hazards[:c] + ((ROUGH if u < p_rough else SAFE),) + s.hazards[c + 1:])
                    for s, u in zip(states, fix_u)
                ]
            outcomes = [
                base_rollout(env, follow, s, belief, np.random.default_rng(sd), horizon, a, timeout_penalty)
                for s, sd in zip(worlds, seeds)
            ]
            ret = np.array([o[0] + (o[2] if self.undiscounted_failure else 0.0) for o in outcomes])
            fail = np.array([o[1] for o in outcomes], dtype=float)
            v = p_imm * r_fail + (1.0 - p_imm) * ret
            f = p_imm + (1.0 - p_imm) * fail
            if p_imm == 0.0:
                score = cvar(ret, self.risk_alpha)
            else:
                score = weighted_cvar(
                    np.concatenate([[r_fail], ret]), np.concatenate([[p_imm], np.full(n, (1.0 - p_imm) / n)]),
                    self.risk_alpha,
                )
            evals[k] = (v, f, score, float(f.mean()))

        def significantly(better: np.ndarray, worse: np.ndarray, margin: float) -> bool:
            diff = better - worse
            return margin > self.switch_z * diff.std(ddof=1) / math.sqrt(n)

        k_base = actions.index(a_base) if a_base is not None else None
        candidates = list(range(len(options)))
        if self.risk_delta is not None:
            feasible = [k for k in candidates if evals[k][3] <= self.risk_delta]
            if not feasible:  # nothing meets the constraint: the safest option
                safest = min(candidates, key=lambda k: (evals[k][3], -evals[k][2]))
                if k_base is not None and k_base != safest and not significantly(
                    -evals[safest][1], -evals[k_base][1], evals[k_base][3] - evals[safest][3]
                ):
                    return a_base
                return options[safest][0]
            candidates = feasible
        best = max(candidates, key=lambda k: evals[k][2])  # first best
        if k_base is not None and best != k_base and k_base in candidates:
            if not significantly(evals[best][0], evals[k_base][0], evals[best][2] - evals[k_base][2]):
                return a_base
        return options[best][0]


class _Node:
    """History node: visit counts and running-mean Q for each candidate action."""

    __slots__ = ("actions", "N", "n", "q", "children")

    def __init__(self, actions: list[int]):
        self.actions = actions
        self.N = 0
        self.n = [0] * len(actions)
        self.q = [0.0] * len(actions)
        self.children: dict[tuple[int, int], _Node] = {}  # (action index, obs) -> node


class POMCPPlanner(Policy):
    name = "pomcp"

    def __init__(
        self,
        num_sims: int = 1000,
        exploration: float = 10.0,
        horizon: int = 60,
        base_policy: Callable[[], Policy] = GreedyExpectedValuePolicy,
        seed: int = 0,
    ):
        self.num_sims = num_sims
        self.c = exploration
        self.horizon = horizon
        self.make_base = base_policy
        self.rng = np.random.default_rng(seed)

    def reset(self, env, rng=None):
        self.env = env
        self.base = self.make_base()
        if rng is not None:
            self.rng = rng

    def act(self, belief):
        if belief.terminal:
            return EAST
        root = _Node(candidate_actions(self.env, belief))
        for _ in range(self.num_sims):
            self._simulate(belief.sample_state(self.rng), belief, root, 0)
        best = max((i for i in range(len(root.actions)) if root.n[i] > 0), key=root.q.__getitem__)
        self.last_root = root  # kept for inspection / debugging
        return root.actions[best]

    def _select(self, node: _Node) -> int:
        """UCB1, trying every action once first."""
        for i, k in enumerate(node.n):
            if k == 0:
                return i
        log_n = math.log(node.N)
        return max(
            range(len(node.actions)),
            key=lambda i: node.q[i] + self.c * math.sqrt(log_n / node.n[i]),
        )

    def _simulate(self, s: State, b: RockBelief, node: _Node, depth: int) -> float:
        env = self.env
        if depth >= self.horizon:
            return 0.0
        i = self._select(node)
        a = node.actions[i]
        sp, o, r = env.step(s, a, self.rng)
        if sp.terminal:
            q = r
        else:
            bp = b.update(env, a, o)
            child = node.children.get((i, o))
            if child is None:
                node.children[(i, o)] = _Node(candidate_actions(env, bp))
                future = base_rollout(env, self.base, sp, bp, self.rng, self.horizon - depth - 1)[0]
            else:
                future = self._simulate(sp, bp, child, depth + 1)
            q = r + env.cfg.discount * future
        node.N += 1
        node.n[i] += 1
        node.q[i] += (q - node.q[i]) / node.n[i]
        return q
