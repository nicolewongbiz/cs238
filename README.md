# Risk-Aware Scientific Exploration on Mars

CS238 / AA228 final project — Nicole Wong, Tamir Ovadia.

An autonomous rover must decide where to explore, when extra measurements are worth their cost, and when exploring further is too risky. We model this as a POMDP and compare baseline policies against a risk-aware, belief-informed planner. The full proposal is in [report/proposal.tex](report/proposal.tex).

## Starting point: RockSample

Following instructor feedback, the core model is **RockSample** (Smith & Simmons, 2004): a rover on an *n×n* grid with *k* rocks of hidden value (good/bad), a distance-dependent noisy sensor, and an exit on the east edge that stands for returning to base. The default `RoverConfig()` is the published **RockSample(7,8)** benchmark (7×7 grid, 8 rocks, start (0,3), 12,545 states), small enough for **SARSOP** to give a near-optimal reference policy. `tests/test_published_model.py` checks that our model matches the `RockSample_7_8.pomdp` file shipped with SARSOP on every transition, reward and observation probability. We then add the project's own elements (battery budget, terrain hazards, sensing costs) on top of it.

Rules: sampling a good rock gives +10 (it then turns bad), sampling a bad rock −10, exiting east +10. Illegal actions (bumping a north/south/west wall, sampling an empty cell) give −100 and end the episode.

## Setup

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -e '.[dev]'
pytest
python scripts/evaluate.py --episodes 1000
```

Optional SARSOP reference (builds [AdaCompNUS/sarsop](https://github.com/AdaCompNUS/sarsop) into `third_party/`; the script patches the build for Apple Silicon and recent clang):

```bash
./scripts/install_sarsop.sh
python scripts/solve_sarsop.py --timeout 300
python scripts/evaluate.py --policies nearest greedy sarsop
python scripts/evaluate.py --policies greedy rollout pomcp --episodes 200 --jobs 0
```

### Running on FarmShare

Long sweeps use every core for minutes to hours. On Stanford FarmShare ([docs](https://docs.farmshare.stanford.edu/docs/connecting/)), run them as Slurm batch jobs:

```bash
ssh <sunet>@login.farmshare.stanford.edu        # SUNet password + Duo; SSH keys aren't supported
git clone https://github.com/nicolewongbiz/cs238.git && cd cs238 && git checkout hazards
python3 -m venv .venv && source .venv/bin/activate && pip install -e '.[dev]'   # system python3 is 3.12
sbatch scripts/farmshare/pareto.sbatch 500      # normal partition, 2 h; log in slurm-pareto-<job>.out
sbatch scripts/farmshare/pareto.sbatch 500 0.25 # another hazard prior (own CSV/figure; jobs can run side by side)
squeue -u $USER                                 # check on it
```

Copy results back from your laptop through the transfer host, then plot the hazard-prior summary:
`scp '<sunet>@dtn.farmshare.stanford.edu:cs238/results/pareto_hazard*' report/figures/`
`python scripts/plot_hazard_sweep.py report/figures/pareto_hazard*.csv` (writes `report/figures/hazard_sweep.pdf`)

Results don't depend on the number of workers, so a FarmShare run reproduces local numbers exactly for the same seed and episode count. Inside Slurm, pass `--jobs $SLURM_CPUS_PER_TASK`, because `--jobs 0` counts every core on the node.

## Layout

| Path | Contents |
|---|---|
| `rover/env.py` | RockSample generative model and config (`RoverConfig`) |
| `rover/belief.py` | Exact factored belief (per-rock P(good)) with Bayes updates |
| `rover/policies.py` | Baselines: random, nearest-target, greedy expected value |
| `rover/planners.py` | Planners: Monte Carlo rollout with optional CVaR risk scoring, POMCP |
| `rover/simulate.py` | Episode runner and Monte Carlo evaluation metrics |
| `rover/sarsop.py` | `.pomdp` export, `pomdpsol` wrapper, alpha-vector policy |
| `scripts/` | Experiment entry points |
| `tests/` | pytest suite |
| `report/` | LaTeX proposal and final report |

## Results (RockSample(7,8), γ = 0.95)

Episode *i* uses the same hidden rock values for every policy (`evaluate(..., seed)` seeds each episode separately), so policies can be compared episode by episode.

| Policy | Episodes | Discounted return | Returned to base | Good / bad samples | Steps |
|---|---|---|---|---|---|
| random | 2000 | −74.28 ± 0.53 | 0% | 0.03 / 0.03 | 8.4 |
| nearest-target | 2000 | 2.10 ± 0.35 | 100% | 3.99 / 4.01 | 31.0 |
| greedy expected value | 2000 | 17.00 ± 0.12 | 100% | 3.76 / 0.24 | 29.2 |
| rollout (20 per action, greedy base) | 200 | 17.22 ± 0.36 | 100% | 3.85 / 0.05 | 33.0 |
| POMCP (1000 sims, c = 10, greedy rollouts) | 200 | 16.14 ± 0.36 | 100% | 3.85 / 0.12 | 33.6 |
| SARSOP (300 s) | 2000 | 21.26 ± 0.14 | 100% | 3.83 / 0.10 | 28.9 |

Paired against greedy on the same 200 episodes: rollout +0.44 ± 0.24, POMCP −0.64 ± 0.26.

- **SARSOP** bounds on V(b₀) after 300 s are [20.92, 24.76]; Kurniawati et al. (2008) report ≈ 21.27, so SARSOP is the near-optimal reference.
- **Rollout** is limited by its greedy base policy: 50 rollouts per action does no better than 20.
- **POMCP** is short of simulations, not wrong: on a 5×5, 4-rock model it improves from 15.30 (1k sims) to 16.41 (5k) toward SARSOP's 17.34. Pure Python manages about 1000 sims in 0.3 s per decision; published POMCP results on RockSample(7,8) use far more.
- Cost per episode (one core): rollout ≈ 0.9 s, POMCP ≈ 10 s. Use `--jobs 0` to spread episodes over all cores.

### Sensor-noise sweep (RockSample(7,8), 200 episodes per point)

The sensor reads a rock correctly with probability ½(1 + 2^(−d/d₀)), so a smaller half-efficiency distance d₀ means a noisier sensor at every distance (d₀ = 20 is the published default). SARSOP is re-solved for each d₀ (300 s). Every point uses the same 200 missions.

```bash
python scripts/sweep.py --param sensor_half_eff_dist --values 5 10 20 40 --policies greedy rollout sarsop --jobs 0
python scripts/plot_sweep.py results/sweeps/sensor_half_eff_dist.csv --metrics mean_return bad_samples steps
```

![Sensor-noise sweep](report/figures/sensor_half_eff_dist.png)

| d₀ | greedy | rollout | SARSOP | SARSOP lower bound | Bad samples (greedy / rollout / SARSOP) |
|---|---|---|---|---|---|
| 5 | 8.44 ± 0.23 | 14.29 ± 0.40 | **20.43 ± 0.48** | 20.43 | 0.40 / 0.09 / 0.10 |
| 10 | 12.45 ± 0.30 | 15.12 ± 0.37 | **20.83 ± 0.47** | 20.57 | 0.24 / 0.11 / 0.06 |
| 20 | 16.78 ± 0.39 | 17.22 ± 0.36 | **20.60 ± 0.48** | 20.84 | 0.23 / 0.05 / 0.08 |
| 40 | 17.68 ± 0.35 | 18.19 ± 0.37 | **21.63 ± 0.45** | 21.16 | 0.11 / 0.10 / 0.06 |

All policies return to base in every episode. The d₀ = 20 rollout point reproduces the main table exactly (same seeds).

- **Planning matters most when the sensor is poor.** The greedy–SARSOP gap grows from about 4 points at d₀ = 20–40 to 12 points at d₀ = 5. Rollout closes about half of it at d₀ = 5 (49%), a third at d₀ = 10 and about 12% at d₀ = 20–40.
- **SARSOP's value barely depends on d₀** (20.4–21.6), and it takes fewer steps than either online policy at every d₀ (25–32 vs. 30–44).
- **Greedy loses mostly by sampling on weak evidence.** It makes 0.40 bad samples per mission at d₀ = 5, versus 0.09–0.10 for rollout and SARSOP: after at most 3 checks it samples any rock with P(good) > 0.5, however noisy the readings were. Rollout avoids the bad samples but spends more steps (44 at d₀ = 5).

## Battery results (RockSample(7,8) + battery, 200 episodes)

Energy per action: move 1, check 1, sample 2. Running out before exiting strands the rover (−100, mission fails). Greedy uses about 33 energy per mission with no battery limit. `greedy-battery` is greedy plus a return-home rule: it only takes the greedy action if the battery left afterwards still covers the drive east. The planners below use it as their base policy (`--base greedy-battery`).

| Capacity | Policy | Discounted return | Failed | Good / bad samples |
|---|---|---|---|---|
| 25 | greedy (battery-blind) | −16.44 ± 0.81 | 87% | 2.46 / 0.14 |
| 25 | greedy-battery | 12.71 ± 0.30 | 0% | 1.96 / 0.13 |
| 25 | rollout | **14.81 ± 0.35** | 0% | 2.08 / 0.04 |
| 25 | rollout, CVaR 0.2 | 12.17 ± 0.27 | 0% | 1.52 / 0.03 |
| 35 | greedy (battery-blind) | 7.93 ± 0.77 | 37% | 3.47 / 0.21 |
| 35 | greedy-battery | 15.98 ± 0.36 | 0% | 3.25 / 0.19 |
| 35 | rollout | **16.43 ± 0.37** | 0% | 3.35 / 0.10 |
| 35 | rollout, CVaR 0.2 | 13.30 ± 0.26 | 0% | 2.65 / 0.02 |
| 50 | greedy-battery (= greedy) | 16.78 ± 0.39 | 0% | 3.73 / 0.23 |
| 50 | rollout | **17.22 ± 0.36** | 0% | 3.85 / 0.05 |
| 50 | rollout, CVaR 0.2 | 13.69 ± 0.27 | 0% | 3.55 / 0.01 |

- **A return-home rule removes all battery risk.** Energy use is deterministic and the battery is observed, so `greedy-battery` never strands. Battery-blind greedy is a strawman; compare against `greedy-battery`.
- **Rollout's advantage grows as the budget tightens:** +2.1 over greedy-battery at capacity 25, about +0.45 at 35 and 50. It spends a scarce budget better (fewer wasted checks, almost no bad samples).
- **CVaR only costs here.** With no failure mode left, it just acts pessimistically about rock values and samples less. Risk-aware scoring needs real randomness in outcomes, which terrain hazards (stochastic delays, energy cost, immobilization) will add.

### Battery-capacity sweep (RockSample(7,8) + battery, 200 episodes per point)

Rollout uses greedy-battery as its base. Driving home from the start costs 7 energy. SARSOP can't run here (the battery multiplies the state count past the export limit).

```bash
python scripts/sweep.py --param battery_capacity --values 15 20 25 30 35 40 50 \
    --policies greedy greedy-battery rollout --base greedy-battery --episodes 200 --jobs 0
python scripts/plot_sweep.py results/sweeps/battery_capacity.csv --metrics mean_return failure_rate good_samples
```

![Battery-capacity sweep](report/figures/battery_capacity.png)

| Capacity | greedy (battery-blind) | greedy-battery | rollout | rollout − greedy-battery | Good samples (gb / rollout) |
|---|---|---|---|---|---|
| 15 | −43.96 (100% fail) | 4.88 ± 0.00 | **12.87 ± 0.35** | +8.0 | 0.00 / 1.00 |
| 20 | −29.41 (96% fail) | 9.68 ± 0.21 | **14.44 ± 0.37** | +4.8 | 1.05 / 1.54 |
| 25 | −16.44 (87% fail) | 12.71 ± 0.30 | **14.81 ± 0.35** | +2.1 | 1.96 / 2.08 |
| 30 | −4.61 (72% fail) | 14.83 ± 0.34 | **15.56 ± 0.37** | +0.7 | 2.72 / 2.76 |
| 35 | 7.93 (37% fail) | 15.98 ± 0.36 | **16.43 ± 0.37** | +0.5 | 3.25 / 3.35 |
| 40 | 13.57 (17% fail) | 16.49 ± 0.37 | **16.85 ± 0.36** | +0.4 | 3.54 / 3.66 |
| 50 | 16.78 (0% fail) | 16.78 ± 0.39 | **17.22 ± 0.36** | +0.4 | 3.73 / 3.85 |

Greedy-battery and rollout never fail at any capacity (their lines overlap at 0 in the middle panel). Capacities 25, 35 and 50 reproduce the table above exactly (same seeds).

- **Rollout's advantage grows as the battery shrinks:** +8.0 at capacity 15, +4.8 at 20, +2.1 at 25, and under 1 point from 30 up, which is within about two standard errors of the difference (paired differences aren't in the CSV).
- **At capacity 15 greedy-battery never samples.** Its check-uncertain-rocks-first rule spends 8 energy checking all 8 rocks from the start, leaving exactly the 7 needed to drive home, so every mission is identical (10 · 0.95¹⁴ = 4.88, standard error 0). Rollout heads east, checks only rocks near the way home from close range, and samples one good rock on average using 13 of its 15 energy.
- **Battery-blind greedy is a strawman below capacity 50:** it fails 17–100% of missions by running out of energy before it gets home.

### Battery vs SARSOP on a small map (RockSample(5,4) + battery, 1000 episodes)

SARSOP can only handle the battery on a small map, because the battery level multiplies the state count (10,001 states at capacity 24). `scripts/battery_sarsop.py` re-solves SARSOP for each capacity (120 s) and runs all policies on the same missions. Driving home from the start costs 5 energy; greedy uses about 17 with no battery limit. SARSOP converged (bound gap < 0.001) at every capacity except 24 (gap 0.47), so it is effectively optimal here.

| Capacity | greedy | greedy-battery | rollout | rollout, CVaR 0.2 | SARSOP |
|---|---|---|---|---|---|
| 8 | −64.53 (100% fail) | 6.98 | **8.15** | **8.15** | **8.15** |
| 12 | −39.89 (83% fail) | 10.34 | 12.85 | 11.98 | **13.59** |
| 16 | −11.83 (50% fail) | 13.29 | 14.36 | 12.84 | **16.24** |
| 24 | 13.93 (5% fail) | 15.92 | 15.77 | 13.94 | **17.37** |
| none | 16.06 | 16.06 | 15.88 | 13.99 | **17.45** |

Standard errors are 0.1–0.3 (0.8 for failing greedy). All policies except battery-blind greedy have 0% failures.

- **A tight budget is where planning pays off.** At capacity 16, SARSOP keeps 93% of its unconstrained value (16.24 vs 17.45) while greedy-battery loses about 3 points. Rollout closes 77% of the greedy-battery → optimal gap at capacity 12, 36% at 16, and none when the budget is loose.
- **At capacity 8 no science is affordable.** The optimal plan is to drive straight home (8.15 = 10·0.95⁴); rollout finds it, while greedy-battery wastes steps checking first.
- **CVaR never helps, as on the big map,** because battery outcomes are deterministic. That is the motivation for stochastic terrain hazards.

## Terrain hazards and risk-aware planning (RockSample(7,8) + hazards)

Each cell except the start and rock cells is hidden **safe**, **rough** or a **trap**: hazardous with prior 0.15, and a hazardous cell is a trap with probability 0.3. Entering a trap immobilizes the rover (−100, mission fails). Every move reveals whether the cell entered is hazardous, and four scan actions give a 90%-accurate hazardous-or-not reading of a neighbouring cell. A mission **fails** if the rover does not return to base, including timing out.

Baselines: `greedy` ignores hazards; `greedy-cautious` prefers lower-risk moves and scans an uncertain cell once before entering it. All rollout planners use greedy-cautious as their base, with four additions that turned out to be necessary:

- **Exact immediate risk.** The chance that the next step itself fails (moving into a possible trap) is computed from the belief; rollouts only simulate the rest of the mission, in worlds where the rover survives that step. With 20 sampled worlds, a specific neighbouring trap often appears in none of them.
- **Switching rule** (`switch_z=2`): keep the base action unless another is better by 2 paired standard errors. Without it, −100 outcomes make value estimates noisy enough that rollout dithers and does worse than its base.
- **Return-home option**: also score "stop exploring and drive home now." One-step lookahead over an exploring base policy otherwise can't represent ending the mission early, the main way to trade science for safety.
- **Simulate to the real deadline, at full cost** (found in Tamir's review): rollouts run to the mission's remaining steps, being out of time counts as a failure, and a lost mission costs its full −100 whenever it happens (`undiscounted_failure=True`). Before this, simulated missions stopped at 60 steps and counted as safe, and a deadline ~190 steps away was discounted to almost nothing, so stalling looked safe: at CVaR 0.05, 19 of 32 sampled failures were timeouts.

![Science vs. failure rate](report/figures/pareto_hazard0.15.png)

`python scripts/pareto.py --episodes 500` then `python scripts/plot_pareto.py report/figures/pareto_hazard0.15.csv`: 500 paired missions per point, standard errors about ±1.5 points of failure rate and ±0.7 science.

| Policy | Science per mission | Failed | Steps |
|---|---|---|---|
| greedy | 28.70 | 37.8% | 25.1 |
| greedy-cautious | 31.24 | 26.6% | 35.8 |
| rollout (mean) | 31.48 | 14.4% | 41.0 |
| rollout, chance δ = 0.3 | 29.00 | 13.0% | 41.9 |
| rollout, chance δ = 0 | 25.50 | 11.8% | 74.1 |
| rollout, CVaR α = 0.5 | 20.24 | **11.6%** | 40.1 |
| rollout, chance δ = 0.2 / 0.1 / 0.05 | 22.56 / 20.24 / 23.64 | 12.0 / 12.2 / 13.2% | 40–43 |
| rollout, CVaR α = 0.2 / 0.1 / 0.05 | 16.04 / 24.18 / 28.42 | 11.6 / 14.8 / 19.8% | 41 / 46 / 52 |

- **Planning halves failures at no science cost:** rollout gets the same science as greedy-cautious (31.5 vs 31.2) with about half the failures (14.4% vs 26.6%). Hazard-blind greedy fails 37.8% of missions.
- **Risk aversion buys a little more safety at a real science cost.** The Pareto frontier runs rollout (mean) → chance δ = 0.3 → chance δ = 0 → CVaR α = 0.5: failures drop from 14.4% to 11.6% (each rate has a standard error of about 1.5 points, so the gain is real but modest) while science drops from 31.5 to 20.2. The chance constraint traces the frontier better than CVaR: it contributes two frontier points (δ = 0.3, δ = 0), CVaR only one (α = 0.5).
- **Extreme CVaR drifts back toward the base policy, rather than stalling.** With 20 sampled worlds, α = 0.05 judges each option by its single worst world, which is a failure for nearly every option; scores then tie, and the switching rule keeps greedy-cautious's action. So it lands between greedy-cautious and rollout (19.8% failures, 28.4 science). This is consistent with the numbers but not directly measured.
- **No more stalling.** Steps are 40–52 for every planner except δ = 0 (74, from extra scanning), versus 85–155 for extreme CVaR before the deadline fix. The earlier "extreme risk aversion backfires" finding was mostly that bug.
- **The chance constraint is not monotone in δ**: with 20 rollouts, failure estimates come in steps of 0.05, and when no action meets δ the planner falls back to the safest option. It is checked per decision, on the estimated failure probability of the rest of the mission, not as a guarantee over the whole mission.
### Across hazard priors (0.1 / 0.15 / 0.25; 500 paired missions each)

![Failure rate and science vs. hazard prior](report/figures/hazard_sweep.png)

Failure rate / science per mission. Full frontiers: `report/figures/pareto_hazard0.1.png`, `pareto_hazard0.15.png`, `pareto_hazard0.25.png`.

| Hazard prior | greedy | greedy-cautious | rollout (mean) | best chance constraint | CVaR α = 0.5 |
|---|---|---|---|---|---|
| 0.1 | 26.8% / 31.2 | 17.2% / 33.2 | **4.2% / 33.8** | 5.6% / 33.4 (δ = 0.3) | 8.4% / 26.0 |
| 0.15 | 37.8% / 28.7 | 26.6% / 31.2 | 14.4% / 31.5 | 11.8% / 25.5 (δ = 0) | 11.6% / 20.2 |
| 0.25 | 53.2% / 25.2 | 41.2% / 28.5 | 24.8% / 27.4 | **17.4% / 19.2** (δ = 0.2) | 22.0% / 18.9 |

- **Planning's advantage holds at every hazard level.** Rollout cuts failures by 12–16 points relative to greedy-cautious (17.2 → 4.2%, 26.6 → 14.4%, 41.2 → 24.8%) for about the same science.
- **Explicit risk aversion only pays when the terrain is dangerous.** At 0.1, rollout (mean) beats every CVaR and chance-constraint setting on both science and safety. At 0.15 the best chance-constraint setting removes about 3 points of failures (14.4 → 11.8%); at 0.25 about 7 (24.8 → 17.4%), each time for 6–8 points of science.
- **The chance constraint beats CVaR at every hazard level:** it reaches similar or lower failure rates with more science, and CVaR is on the frontier only once (α = 0.5 at 0.15).
- **Extreme CVaR (α ≤ 0.1) drifts back toward the base policy** at every hazard level, with more failures than α = 0.5. No planner stalls: 35–57 steps for every setting except δ = 0, which scans heavily (74–103 steps) but still gets home (5–20% failures).

## Roadmap

- [x] RockSample environment, exact belief, baseline policies, evaluation harness
- [x] SARSOP export / policy loader
- [x] Default to the published RockSample(7,8) layout, verified against SARSOP's model file
- [x] Build SARSOP and record its value on RockSample(7,8) as the near-optimal reference
- [x] Rollout-lookahead planner with CVaR risk scoring in `rover/planners.py`
- [x] POMCP planner (needs more simulations or speed to beat greedy)
- [x] Battery budget: per-action energy use, failure if depleted before returning
- [x] Terrain hazards: hidden safe/rough/trap cells, immobilization, noisy hazard scans
- [x] Chance-constrained rollout and science vs. failure Pareto frontier (status-update feedback)
- [x] Sweep pipeline (`scripts/sweep.py`, `scripts/plot_sweep.py`), sensor-noise and battery-capacity sweeps
- [x] Hazard-probability sweep (0.1 / 0.15 / 0.25) and science–safety tradeoff plots
- [ ] *Extension:* continuous dynamics with a CBF safety filter

## References

- T. Smith and R. Simmons. Heuristic Search Value Iteration for POMDPs. UAI, 2004.
- H. Kurniawati, D. Hsu, and W. S. Lee. SARSOP: Efficient Point-Based POMDP Planning by Approximating Optimally Reachable Belief Spaces. RSS, 2008.
- D. Silver and J. Veness. Monte-Carlo Planning in Large POMDPs. NeurIPS, 2010.
- M. J. Kochenderfer, T. A. Wheeler, and K. H. Wray. *Algorithms for Decision Making*. MIT Press, 2022.
