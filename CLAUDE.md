# CS238 final project: risk-aware Mars rover (Nicole Wong, Tamir Ovadia)

RockSample(7,8) POMDP with baselines, a SARSOP reference, and online planners (rollout + CVaR, POMCP). We are now adding battery and terrain hazards. Read `docs/walkthrough.md` for how everything works and `README.md` for current results.

## Setup and checks

```bash
source .venv/bin/activate && pip install -e '.[dev]'
pytest                                   # must pass before every PR
./scripts/install_sarsop.sh              # once per machine; SARSOP lives in third_party/ (gitignored)
python scripts/solve_sarsop.py --timeout 300
python scripts/evaluate.py --policies greedy rollout --episodes 200 --jobs 0
```

## Who owns what (one branch each, merge to `main` by PR, the other person reviews)

| Owner | Branch | Scope |
|---|---|---|
| Nicole | `battery` (then `hazards`) | `rover/env.py`, `rover/belief.py`: battery, then terrain hazards and hazard scans; their tests |
| Tamir | `sweeps` | `scripts/sweep.py` + plotting: parameter sweeps saved to CSV, figures for the report. First sweep: `sensor_half_eff_dist` in {5, 10, 20, 40} for greedy, rollout, SARSOP |

Don't edit the other person's files without asking; coordinate through PRs.

## Interface contract (agreed; change only by agreement)

New features are off by default (`None`), so plain RockSample and every published number stay unchanged.

```python
# RoverConfig additions
battery_capacity: int | None = None    # None = no battery
move_energy: int = 1                   # per N/S/E/W, including the exit move
check_energy: int = 1
sample_energy: int = 2
depletion_penalty: float = -100.0

# State gains:          battery: int  (last field, default 0)
# RockBelief gains:     battery: int  (fully observed, no Bayes needed)
# EpisodeResult gains:  failed: bool, energy_used: int
# evaluate() gains:     "failure_rate", "energy_used"
```

```python
# Terrain hazards (RoverConfig)
hazard_prob: float | None = None   # None = no hazards; prior P(hazard) per cell (start and rock cells safe)
hazard_stuck_prob: float = 0.3     # P(a hazardous cell is a TRAP); otherwise it is ROUGH
hazard_penalty: float = -100.0     # immobilized: mission fails
hazard_energy: int = 1             # extra energy to get through a hazardous cell (battery only)
scan_accuracy: float = 0.9         # SCAN reading of an adjacent cell is correct with this probability
scan_energy: int = 1

# State gains:          hazards: tuple[int, ...]  (SAFE / ROUGH / TRAP per cell, index y*n + x; () when off)
# RockBelief gains:     p_hazard, p_trap: np.ndarray | None  (exact per cell; p_trap = hazard_stuck_prob * p_hazard until entered)
# Actions:              4 SCAN actions after the checks (env.scan_action(direction)); only with hazards
# Observations:         OBS_SAFE / OBS_HAZARD after every move (reveals the cell entered) and after scans
# evaluate() gains:     "failure_stderr", "science" (sample reward per mission), "science_stderr"
```

Terrain classes are hidden and fixed per episode: entering a TRAP immobilizes the rover (`hazard_penalty`, mission fails); entering ROUGH terrain costs `hazard_energy` extra with a battery. Transitions are deterministic given the state; `env.step` draws exactly one uniform per step (sensor noise).

Failure: a mission fails when the rover does not return to base: stranded, immobilized, illegal action, or still out at `max_steps`. So `failure_rate = 1 - return_rate`.

Depletion rule: an action needs its energy cost. If the remaining battery is less than the cost, the rover is stranded: the episode ends with `depletion_penalty`, `failed = True`, and the action doesn't happen. Exiting with exactly enough energy succeeds.

Rules for code that consumes the model (sweeps, planners):

- Sweep scripts read metrics generically from `evaluate()` / `EpisodeResult` fields, so new metrics (failure rate, energy, later hazard metrics) appear without code changes.
- Planners use only `env.step`, `env.transition`, `RockBelief.update` and `candidate_actions`, so they work on extended models unchanged.
- `write_pomdp` exports the battery level as part of the state, which multiplies the state count by (capacity + 1), and refuses models above 50k states. So SARSOP with a battery runs only on small maps; `scripts/battery_sarsop.py` uses RockSample(5,4). On the 7x7 map SARSOP is the reference without a battery.
- With the battery on, the baseline is `greedy-battery` (greedy plus a return-home rule), not battery-blind `greedy`, and the planners should use it as their base (`--base greedy-battery`).
- With hazards on, the baseline is `greedy-cautious` (greedy-battery that steers toward lower-risk cells and scans an uncertain cell once before entering it). Rollout planners use it as their base with `switch_z=2` (keep the base action unless another is better by 2 paired standard errors) and `home_option=True` (also score "return home now" by simulating `ReturnHomePolicy`). Without these, noisy -100 outcomes make rollout dither and do worse than its base, and risk-averse variants can't choose to end the mission. Rollouts simulate to the real mission deadline (the planner counts its steps; being out of time counts as a failure, like being stranded), and the hazard experiments use `undiscounted_failure=True` so a lost mission costs its full -100 whenever it happens; otherwise stalling looks safe. The risk of the next step itself (moving into a possible trap, or an action the battery can't pay for) is computed exactly from the belief; rollouts only simulate the rest of the mission, in worlds where the rover survives that step. `write_pomdp` refuses hazard configs.
- Risk-aware rollout: `risk_alpha < 1` scores actions by CVaR; `risk_delta` is a chance constraint on the estimated P(mission failure). `scripts/pareto.py` + `scripts/plot_pareto.py` produce the science vs. failure-rate figure.

## Conventions

- `evaluate(env, policy, episodes, seed, jobs)` seeds each episode separately, so episode *i* has the same hidden rocks for every policy (paired comparisons), and results don't depend on `jobs`. Keep it that way.
- `env.step` draws exactly one uniform per step; don't change its random draws without re-running every number in the README.
- Scripts that use `jobs > 1` need an `if __name__ == "__main__":` guard (macOS spawns worker processes).
- Course policy: AI-written code is fine if we review, test and can explain it. Staff later allowed AI help with the status update and the final report too, as long as we understand everything it produces; staff will randomly call on students to explain their work. So every claim in the report must be something we can explain, and the AI disclosure must say AI helped write it.
