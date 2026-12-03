# Project Walkthrough: Risk-Aware Mars Rover Exploration

A study guide to everything we built: what each piece does, the ideas behind it, and what the results mean. It is for the two of us to understand and explain the code. Staff allow AI help with the report as long as we understand the work, and may call on either of us at random to explain it, so this is also the guide for that.

Contents

1. [The big picture](#1-the-big-picture)
2. [Background: POMDPs in one page](#2-background-pomdps-in-one-page)
3. [The model: `rover/env.py`](#3-the-model-roverenvpy)
4. [The belief: `rover/belief.py`](#4-the-belief-roverbeliefpy)
5. [Baseline policies: `rover/policies.py`](#5-baseline-policies-roverpoliciespy)
6. [Evaluation: `rover/simulate.py`](#6-evaluation-roversimulatepy)
7. [SARSOP, the near-optimal reference: `rover/sarsop.py`](#7-sarsop-the-near-optimal-reference-roversarsoppy)
8. [Our planners: `rover/planners.py`](#8-our-planners-roverplannerspy)
9. [Making risk-aware rollout actually work](#9-making-risk-aware-rollout-actually-work)
10. [Experiment scripts](#10-experiment-scripts)
11. [Tests](#11-tests)
12. [Results and what they mean](#12-results-and-what-they-mean)
13. [Limitations and caveats](#13-limitations-and-caveats)
14. [How to run everything](#14-how-to-run-everything)
15. [Glossary](#15-glossary)

---

## 1. The big picture

**Goal (from the proposal).** An autonomous Mars rover must decide where to explore, when an extra measurement is worth its cost, and when exploring further is too risky, while some of what it cares about is hidden. We model this as a **POMDP** and compare simple baselines against a **risk-aware, belief-based planner**.

**What we built.**

1. **Base model:** the published RockSample(7,8) benchmark (Smith & Simmons, 2004), on the instructor's suggestion, verified against SARSOP's own model file.
2. **Baselines:** nearest-target and greedy, later with battery- and hazard-aware variants.
3. **Near-optimal reference:** the SARSOP solver.
4. **Our planners:** Monte Carlo rollout (with CVaR or a chance constraint for risk) and POMCP.
5. **Extensions that create real risk:** a battery budget and hidden terrain hazards.
6. **Experiments:** a sensor-noise sweep, battery comparisons (including against SARSOP), and a science vs. failure-rate Pareto frontier.

**History (main milestones).**

| Commit | What it did |
|---|---|
| `c9a06d4`, `0b64fc8` | RockSample model, baselines, SARSOP bridge; published map verified against SARSOP |
| `8dac1df` | SARSOP built on Apple Silicon; near-optimal reference recorded |
| `0da62f5`, `79494a0` | Rollout planner (CVaR); POMCP; reproducible parallel evaluation |
| `05c7ccd` … `70844b9` | Battery, battery-aware greedy, SARSOP with the battery on a small map |
| `0285518`, `67ac0a1` | Terrain hazards, chance-constrained rollout, Pareto experiment |
| `729c692` (Tamir) | Sweep pipeline and sensor-noise sweep |
| `bdc5394` | 500-mission Pareto run on FarmShare |

**Code layout.**

```
rover/env.py          the world: states, actions, rewards, sensor, battery, hazards
rover/belief.py       exact belief: P(good) per rock, battery, P(hazard)/P(trap) per cell
rover/policies.py     baselines: random, nearest, greedy, greedy-battery, greedy-cautious, return-home
rover/simulate.py     run missions, compute metrics, paired seeding, parallel evaluation
rover/sarsop.py       export the model to SARSOP, load its solution as a policy
rover/planners.py     rollout (mean / CVaR / chance constraint) and POMCP
scripts/              evaluate.py, solve_sarsop.py, battery_sarsop.py, sweep.py, pareto.py, plotting, FarmShare job
report/figures/       figures and CSVs for the report
tests/                pytest suite (60 tests)
CLAUDE.md             shared interface contract and conventions
```

---

## 2. Background: POMDPs in one page

A **Markov decision process (MDP)** has states *S*, actions *A*, transitions *P(s' | s, a)*, rewards *R(s, a)* and a discount factor γ. The agent always knows the state.

A **partially observable MDP (POMDP)** adds **observations** *O* with a model *P(o | s', a)*. The agent never sees the state directly, only noisy observations, so it keeps a **belief** *b(s)*: a probability distribution over states, updated with Bayes' rule after every action and observation.

- **A policy maps beliefs to actions.** The right move depends on what you *know*.
- **Information has value.** Checking a rock or scanning terrain earns nothing directly, but improves later decisions. A good policy trades the cost of looking (time, energy) against the value of what it learns.
- **Exact solution is intractable** except for tiny problems, because belief space is continuous. Practical methods either approximate the value function over beliefs offline (SARSOP) or plan online from the current belief by simulation (rollout, POMCP).

**Discounting.** A reward *t* steps ahead is worth γᵗ as much. With γ = 0.95, +10 reached 10 steps from now is worth 10 × 0.95¹⁰ ≈ 6.0, so wasted steps cost value.

---

## 3. The model: `rover/env.py`

### 3.1 Base model: RockSample(7,8)

| Element | In our model |
|---|---|
| Map | 7 × 7 grid; rover starts at (0, 3) |
| Hidden state | 8 rocks at known positions, each secretly **good** or **bad** (50/50 prior) |
| Actions (13) | `north`, `south`, `east`, `west`, `sample`, `check0` … `check7` |
| Observations | `none` after moves/samples; `good`/`bad` after a check |
| Discount | γ = 0.95 |

| Event | Reward |
|---|---|
| Sample a good rock | +10 (it then becomes bad, so it can't be farmed) |
| Sample a bad rock | −10 |
| Drive off the **east** edge (return to base) | +10, mission ends |
| Bump a N/S/W wall, or sample empty ground | −100, mission ends |

**Noisy sensor.** `check i` reports rock *i* correctly with probability ½(1 + η), η = 2^(−d/d₀), where *d* is the distance and d₀ = 20 the *half-efficiency distance*. Next to the rock, the reading is perfect; far away, it's close to a coin flip. That creates the move-closer-or-check-now tradeoff.

### 3.2 Battery (`battery_capacity` not None)

- Every action costs energy: move 1, check 1, sample 2 (`move_energy`, `check_energy`, `sample_energy`).
- If the battery can't pay for an action, the rover is **stranded**: the action doesn't happen, the mission ends with −100 and counts as failed. Exiting with exactly enough energy succeeds.
- The battery level is part of the state and **fully observed**.

### 3.3 Terrain hazards (`hazard_prob` not None)

- Each cell except the start and the rock cells is hidden **safe**, **rough** or a **trap**. It is hazardous with prior `hazard_prob` (0.15 in our experiments), and a hazardous cell is a trap with probability `hazard_stuck_prob` (0.3). The classes are fixed for the whole mission.
- Driving into a **trap** immobilizes the rover: −100, mission fails. Driving through **rough** terrain is fine but costs `hazard_energy` extra when the battery is on.
- **Every move reveals** whether the cell entered is hazardous (`OBS_SAFE` / `OBS_HAZARD`). Surviving a hazardous cell means it's rough, not a trap.
- **Four scan actions** (`scan_north` … `scan_west`) give a hazardous-or-not reading of the neighbouring cell, correct with probability 0.9. Scans can't tell rough from trap.

*Why fixed classes rather than "each entry gets stuck with probability 0.3"?* With a fresh coin flip on every entry, two actions compared on the "same" simulated world got different luck, and the planner's comparisons drowned in noise. With fixed classes, outcomes depend only on the hidden map, so every action is compared on exactly the same simulated worlds. It also matches the proposal's "a few hazard categories."

### 3.4 Key code

- **`RoverConfig`** holds every setting. New features default to off (`None`), so the plain benchmark, and every published number, is unchanged.
- **`transition(s, a)`** is deterministic: next state and reward, including stranding and traps.
- **`step(s, a, rng)`** is the **generative model** used by every simulation: (next state, observation, reward). It draws exactly one random number per step, for sensor noise, which keeps runs reproducible and fast.
- **`observation_probs(a, s')`** is the observation distribution (used by SARSOP export and tests).
- **Failure:** a mission fails if the rover **does not return to base**: stranded, trapped, an illegal action, or still out at the 200-step limit.

---

## 4. The belief: `rover/belief.py`

Position and battery are observed. Everything hidden is independent across rocks and cells, and each observation informs a single rock or cell, so the belief **factors** exactly:

- **Rocks:** P(rock *i* is good). After `check i`, Bayes' rule:
  `P(good | reading) = P(reading | good) · P(good) / P(reading)`.
  *Example:* a rock 4 cells away gives P(correct) ≈ 0.935. From a 0.5 prior, one "good" reading → 0.935, a second → 0.995. Sampling sets the rock to 0.
- **Battery:** tracked exactly like the position.
- **Hazards:** per cell, `p_hazard` (P(hazardous)) and `p_trap` (P(trap)). Scans update `p_hazard` by Bayes; `p_trap = 0.3 · p_hazard` until the rover enters the cell. Entering reveals it: `p_hazard` becomes 1 or 0 and `p_trap` becomes 0 (it survived).

Because the belief is exact, planners sample possible worlds directly from it; no particle filter is needed.

---

## 5. Baseline policies: `rover/policies.py`

Each policy has `reset(env, rng)` (start of a mission) and `act(belief) → action`.

| Policy | Rule | Role |
|---|---|---|
| `RandomPolicy` | Random action | Sanity floor |
| `NearestTargetPolicy` | Ignore the sensor; sample every rock nearest-first, then exit | Proposal baseline (1) |
| `GreedyExpectedValuePolicy` | See below | Proposal baseline (2) |
| `BatteryAwareGreedyPolicy` (`greedy-battery`) | Greedy, but only takes an action if the battery left afterwards still covers the drive home (counting worst-case hazard energy); otherwise heads east | Fair baseline with a battery: never strands |
| `CautiousGreedyPolicy` (`greedy-cautious`) | greedy-battery that picks the lower-trap-risk move among moves toward its goal, and scans an uncertain cell once before entering it | Fair baseline with hazards |
| `ReturnHomePolicy` | Stop exploring; drive east, scanning uncertain cells first | Used by rollout's home option |

**Greedy, step by step:** sample if standing on a rock with P(good) > 0.5; else check the nearest uncertain rock (0.1–0.9, at most 3 checks each); else move toward the rock with the best γ^distance × expected value; else exit east.

**Why the extra baselines matter.** Battery-blind greedy is stranded 87% of the time at capacity 25, and hazard-blind greedy fails 38% of hazard missions. Beating those is too easy. A reviewer would ask about the obvious fixes, so we compare against `greedy-battery` and `greedy-cautious`.

---

## 6. Evaluation: `rover/simulate.py`

- **`run_episode`** plays one mission: a hidden world is drawn, the policy only ever sees the belief, and the belief is updated from the simulator's observations.
- **`evaluate`** runs many missions and reports: mean discounted return ± s.e., return rate, **failure rate** ± s.e., **science** per mission (10·good − 10·bad samples) ± s.e., good/bad samples, steps, energy used.

**Paired comparisons.** Episode *i* uses its own random seed for the world and another for the policy, so **every policy faces the same hidden world in episode *i***. Comparing policies mission by mission removes most of the luck (e.g. "rollout − greedy = +0.44 ± 0.24" on the base model).

**Parallel and reproducible.** `jobs` splits missions across processes with identical results (tested). `--jobs 0` uses every core; inside Slurm, pass the allocated count instead. Results also reproduce exactly across machines: FarmShare and the laptop give identical numbers.

---

## 7. SARSOP, the near-optimal reference: `rover/sarsop.py`

### What it is

SARSOP (Kurniawati, Hsu & Lee, 2008) is an **offline POMDP solver**: before the mission, it computes a policy for every belief the rover might reach. We use it as the "best achievable" line.

### How it works

1. **Alpha vectors.** The optimal value over beliefs is piecewise-linear and convex: V(b) = max over α of Σₛ α(s) b(s). Each α is the value of one conditional plan in every state; the policy takes the action of the best α for the current belief.
2. **Point-based backups.** Instead of all beliefs, it improves the value function at a set of sampled beliefs using Bellman backups, each adding or replacing alpha vectors.
3. **Focus on reachable beliefs.** It samples beliefs reachable from the start under near-optimal behavior, guided by a **lower bound** (the alpha vectors: a real policy's value) and an **upper bound** (optimistic). It explores where the gap is large.
4. **Stops** when the gap at the start belief is below the precision, or at the timeout.

**Reading the output.** After 300 s on RockSample(7,8): bounds [20.92, 24.76]; simulated value 21.26, matching the published ≈ 21.27.

### Our pipeline

1. **Export** (`write_pomdp`): the full model in `.pomdp` text format. States are numbered `(battery·49 + cell)·256 + rock_bits`, plus one terminal state, so 12,545 states without a battery.
2. **Solve**: run `pomdpsol` (`scripts/solve_sarsop.py`).
3. **Act** (`SarsopPolicy`): position and battery are known, so only the 256 entries for the current cell and battery matter; the per-rock beliefs become probabilities over the 256 combinations, and the best α wins.

**Building** (`scripts/install_sarsop.sh`) patches SARSOP for Apple Silicon and recent compilers.

### Limits

- **Battery** multiplies the state count by (capacity + 1), so SARSOP with a battery only fits a small map: `scripts/battery_sarsop.py` uses RockSample(5,4), up to 10,001 states. The exporter refuses models above 50k states.
- **Hazards** are not exported (a hidden class per cell is astronomically many states).

---

## 8. Our planners: `rover/planners.py`

Both plan **online** from the current belief by simulation, which scales to models far too large for SARSOP.

### Shared helpers

- **`candidate_actions`** drops pointless actions: moves into walls, sampling off a rock, checking rocks already >99% known, scanning cells off the grid or already known. This pruning also fixed a real bug where POMCP re-checked known-bad rocks forever.
- **`base_rollout`** simulates the rest of a mission by following a base policy, updating the belief exactly as the rover would. It returns the discounted return and whether the mission failed.

### Rollout planner (`RolloutPlanner`)

One-step lookahead with Monte Carlo evaluation (Bertsekas' rollout algorithm; *Algorithms for Decision Making* §22.3). At each step:

1. Sample 20 possible worlds from the belief.
2. For each candidate action and each world: take the action, then let the base policy finish the mission.
3. Score each action and take the best.

**Common random numbers:** every action is scored on the same 20 worlds and random streams, so differences reflect the actions, not luck. **Theory:** with exact values, rollout does at least as well as its base policy.

**Scoring options:**

| Option | Score | Idea |
|---|---|---|
| default (`risk_alpha=1`) | mean return | risk-neutral |
| `risk_alpha = α < 1` | **CVaR_α**: mean of the worst α-fraction of outcomes | judge an action by its bad cases |
| `risk_delta = δ` | **chance constraint**: best mean among actions with estimated P(mission failure) ≤ δ; if none qualify, the safest | "at most δ chance of losing the rover" |

The hazard experiments also use `switch_z=2` and `home_option=True` (see section 9).

### POMCP (`POMCPPlanner`)

Monte Carlo tree search over histories (Silver & Veness, 2010; *Algorithms for Decision Making* §22.6). Per step, 1000 simulations: sample a world, descend the tree choosing actions by **UCB1** (Q(a) + c·√(ln N / n(a))), add a new leaf and estimate it with one rollout, and back up the averages. It looks many steps ahead, but pure Python only affords about 1000 simulations per step, so on RockSample(7,8) it trails greedy (16.14 vs 17.00). On a 5×5 map it improves steadily with more simulations (15.30 at 1k → 16.41 at 5k, toward SARSOP's 17.34), so the limit is speed, not correctness. We did not use it for the risk experiments.

---

## 9. Making risk-aware rollout actually work

The first version of the risk-averse planners **failed more often than the risk-neutral one** (CVaR 0.2: 34.5%, δ = 0: 38.5%, mean: 17%). That is worth understanding, and it makes a good discussion point. Five causes, five fixes:

1. **Rare-event blindness → exact immediate risk.** The decision that matters is "do I step into this possibly-trapped cell?" (P(trap) ≈ 0.045). With 20 sampled worlds, that cell is a trap in none of them most of the time, so the planner literally didn't see the risk of its next step. Fix: the risk of the action itself is computed **exactly** from the belief (`immediate_risk`): P(trap) of the target cell, or 1 if the battery can't pay. Rollouts then simulate only the rest of the mission, in worlds where the rover survives that step (trap worlds are re-drawn as rough or safe in the right proportions). Value = p·(failure penalty) + (1 − p)·(simulated value); P(fail) = p + (1 − p)·(simulated failure rate). CVaR is taken over that mixture.
2. **Winner's curse → switching rule (`switch_z=2`).** A −100 outcome makes value estimates very noisy, and taking the best of about 12 noisy estimates mostly picks noise: the planner dithered (69 steps) and did worse than its base. Fix: keep the base policy's action unless another is better by more than 2 paired standard errors. Rollout then beats its base on both return and failure rate.
3. **No way to stop exploring → return-home option.** With one step of lookahead, every action's future is simulated with the *exploring* base policy, so "end the mission now" was never an option, and that is the main way to trade science for safety. Fix (multi-policy rollout): also score "drive home now," simulated with `ReturnHomePolicy`.
4. **Stalling looked "safe" → failure means not returning.** Extreme CVaR learned to stall (discounting makes a later failure look smaller), and timeouts weren't counted as failures. Fix: a mission fails whenever the rover doesn't come home, including timeouts.
5. **The planner couldn't see the deadline → simulate to it, at full cost** (found in Tamir's review). Simulated missions stopped at 60 steps and counted as safe, and the planner didn't know how many of the 200 steps were left, so stalling still looked safe *inside the planner*: at CVaR 0.05, 19 of 32 test missions timed out. Fix: the planner counts its steps, simulates each future out to the real deadline, and treats being out of time like being stranded (−100). That alone wasn't enough (15 of 32 still timed out), because −100 about 190 steps away is discounted to 100 × 0.95¹⁹⁰ ≈ 0.006. So a lost mission now costs its full −100 whenever it happens (`undiscounted_failure=True`). On 32 missions, timeouts drop to zero for every planner.

With hazards off, none of this changes the planner's choices (no extra random draws, same scores), so all earlier results reproduce exactly.

---

## 10. Experiment scripts

| Script | What it does |
|---|---|
| `scripts/evaluate.py` | Compare policies on one config; flags for battery, hazards, rollout options, `--jobs` |
| `scripts/solve_sarsop.py` | Export and solve RockSample(7,8) with SARSOP |
| `scripts/battery_sarsop.py` | RockSample(5,4) + battery at several capacities: re-solves SARSOP per capacity, compares all policies, writes a CSV |
| `scripts/sweep.py` + `plot_sweep.py` (Tamir) | Vary any `RoverConfig` field, evaluate policies on paired missions, re-solve and cache SARSOP per value, resume support; three-panel figure |
| `scripts/pareto.py` + `plot_pareto.py` | Science vs. failure rate for baselines, rollout, CVaR α ∈ {0.5, 0.2, 0.1, 0.05} and chance δ ∈ {0.3, 0.2, 0.1, 0.05, 0} on the hazard model; frontier plot with automatic label placement |
| `scripts/plot_hazard_sweep.py` | Failure rate and science vs. hazard prior from several Pareto runs |
| `scripts/farmshare/pareto.sbatch` | Slurm job for the Pareto sweep: `sbatch scripts/farmshare/pareto.sbatch 500 0.25` |

---

## 11. Tests

`pytest` runs 60 tests in about 9 s.

| File | What it checks |
|---|---|
| `test_env.py` | Moves, walls, exit, sampling, sensor, observation model, belief updates |
| `test_published_model.py` | Our model matches SARSOP's `RockSample_7_8.pomdp` on every transition, reward and observation |
| `test_sarsop.py` | State numbering, start distribution, export, end-to-end solve that matches SARSOP's value |
| `test_policies.py` | Baselines and planners run and return; CVaR math; pruning; POMCP tree consistency; parallel = serial |
| `test_battery.py` | Energy costs, stranding rule, belief tracks battery, ample battery = no battery, greedy-battery never strands, SARSOP with a battery (state numbering, export, end-to-end) |
| `test_hazards.py` | Terrain classes and prior, traps immobilize, scans match the observation model, exact belief updates, belief tracks the true state over random missions, cautious greedy fails less than greedy, chance constraint reduces failures, SARSOP refuses hazards |
| `test_sweep.py` (Tamir) | Sweep rows match `evaluate`, resume, overrides, plotting |

---

## 12. Results and what they mean

### 12.1 Base model (RockSample(7,8))

| Policy | Return | Good / bad samples |
|---|---|---|
| random | −74.28 | 0.03 / 0.03 |
| nearest-target | 2.10 | 3.99 / 4.01 |
| greedy | 17.00 | 3.76 / 0.24 |
| rollout | 17.22 | 3.85 / 0.05 |
| POMCP | 16.14 | 3.85 / 0.12 |
| **SARSOP** | **21.26** | 3.83 / 0.10 |

Using the sensor is what matters most (nearest-target eats about 4 bad samples). Rollout nearly eliminates bad samples, but one-step lookahead over greedy only gains +0.44 ± 0.24. SARSOP shows about 4 points of headroom.

### 12.2 Sensor noise (Tamir's sweep; 200 missions)

| d₀ (higher = sharper) | greedy | rollout | SARSOP lower bound |
|---|---|---|---|
| 5 | 8.44 | 14.29 | 20.43 |
| 10 | 12.45 | 15.12 | 20.57 |
| 20 | 16.78 | 17.22 | 20.84 |
| 40 | 17.68 | 18.19 | 21.16 |

As the sensor gets noisier, greedy collapses while rollout degrades gracefully: its lead grows from +0.5 to +5.9. **Planning under uncertainty pays most when information is expensive.** (SARSOP's simulated returns wiggle at 200 missions; its lower bounds rise steadily with sensor quality.)

### 12.3 Battery (RockSample(7,8); 200 missions)

| Capacity | greedy (blind) | greedy-battery | rollout | rollout, CVaR 0.2 |
|---|---|---|---|---|
| 25 | −16.44 (87% fail) | 12.71 | **14.81** | 12.17 |
| 35 | 7.93 (37% fail) | 15.98 | **16.43** | 13.30 |
| 50 | 16.78 | 16.78 | **17.22** | 13.69 |

A simple return-home rule removes all battery risk, because energy use is deterministic and observed. Rollout's real advantage is **spending a tight budget well** (+2.1 at capacity 25). CVaR only costs return here: there is no random failure to avoid.

### 12.4 Battery vs. SARSOP (RockSample(5,4) + battery; 1000 missions)

| Capacity | greedy-battery | rollout | SARSOP (≈ optimal) |
|---|---|---|---|
| 8 | 6.98 | **8.15** | 8.15 |
| 12 | 10.34 | 12.85 | 13.59 |
| 16 | 13.29 | 14.36 | 16.24 |
| 24 | 15.92 | 15.77 | 17.37 |
| none | 16.06 | 15.88 | 17.45 |

At capacity 16 the optimal policy keeps 93% of its unconstrained value, while the heuristic loses about 3 points: choosing *which* rocks to spend energy on matters. Rollout closes 77% of the gap at capacity 12 and 36% at 16. At capacity 8 no science is affordable, and rollout correctly drives straight home.

### 12.5 Terrain hazards: science vs. failure (hazard prior 0.15; 500 missions)

| Policy | Science | Failed |
|---|---|---|
| greedy | 28.70 | 37.8% |
| greedy-cautious | 31.24 | 26.6% |
| rollout (mean) | 31.48 | 14.4% |
| chance δ = 0.3 | 29.00 | 13.0% |
| chance δ = 0 | 25.50 | 11.8% |
| CVaR α = 0.5 | 20.24 | **11.6%** |
| CVaR α = 0.05 | 28.42 | 19.8% |

- **Planning halves failures at no science cost** (rollout vs. greedy-cautious).
- **The Pareto frontier** runs rollout (mean) → δ = 0.3 → δ = 0 → CVaR α = 0.5: 2.8 points fewer failures (each rate ±1.5, so a modest gain) for 3–11 points of science. The chance constraint contributes two frontier points, CVaR one.
- **Extreme CVaR drifts back toward the base policy.** With 20 worlds, α = 0.05 judges each option by its single worst world, nearly always a failure; the scores tie and the switching rule keeps greedy-cautious's action. (Before the deadline fix, extreme CVaR stalled and timed out instead: that was the bug, not CVaR.)
- Figure: `report/figures/pareto_hazard0.15.pdf` (column version `_col.pdf` for the report).

### 12.6 Across hazard priors (500 missions each; failure rate / science)

| Hazard prior | greedy | greedy-cautious | rollout (mean) | best chance constraint | CVaR α = 0.5 |
|---|---|---|---|---|---|
| 0.1 | 26.8% / 31.2 | 17.2% / 33.2 | **4.2% / 33.8** | 5.6% / 33.4 (δ = 0.3) | 8.4% / 26.0 |
| 0.15 | 37.8% / 28.7 | 26.6% / 31.2 | 14.4% / 31.5 | 11.8% / 25.5 (δ = 0) | 11.6% / 20.2 |
| 0.25 | 53.2% / 25.2 | 41.2% / 28.5 | 24.8% / 27.4 | **17.4% / 19.2** (δ = 0.2) | 22.0% / 18.9 |

- **Rollout's advantage holds at every hazard level:** 12–16 points fewer failures than greedy-cautious for about the same science.
- **Explicit risk aversion only pays when the terrain is dangerous:** useless at 0.1 (rollout (mean) dominates), with the chance constraint, about 3 points fewer failures at 0.15 and about 7 at 0.25, each for 6–8 points of science.
- **The chance constraint beats CVaR at every level.** Figure: `report/figures/hazard_sweep.pdf`.

---

## 13. Limitations and caveats

Good material for the report's discussion section:

- **One-step lookahead** with heuristic base policies; risk aversion mostly shapes the next action. POMCP would look deeper but needs far more simulations than pure Python affords.
- **The chance constraint is per decision**, on the estimated failure probability of the rest of the mission, not a guarantee over the whole mission. With 20 rollouts, estimates come in steps of 0.05, and the results are not monotone in δ.
- **The switching rule and return-home option are design choices** we added because the plain versions failed; they are principled (a paired significance test; multi-policy rollout) but they are part of the method.
- **SARSOP covers only the base model and small battery maps**, not hazards.
- **Simplified world:** grid moves, independent hazards, known rock positions, a single rover; no continuous dynamics (the CBF extension was not attempted).
- **Statistics:** 200–500 paired missions per point; neighbouring points on the frontier differ by 1–2 standard errors.

---

## 14. How to run everything

```bash
# setup
python3 -m venv .venv && source .venv/bin/activate && pip install -e '.[dev]'
pytest

# base model and SARSOP
./scripts/install_sarsop.sh
python scripts/solve_sarsop.py --timeout 300
python scripts/evaluate.py --policies nearest greedy sarsop --episodes 2000
python scripts/evaluate.py --policies greedy rollout pomcp --episodes 200 --jobs 0

# battery
python scripts/evaluate.py --policies greedy-battery rollout --battery 25 --base greedy-battery --jobs 0
python scripts/battery_sarsop.py

# sensor-noise sweep
python scripts/sweep.py --param sensor_half_eff_dist --values 5 10 20 40 --policies greedy rollout sarsop --jobs 0
python scripts/plot_sweep.py results/sweeps/sensor_half_eff_dist.csv

# hazards: Pareto frontier (heavy: use FarmShare for 500 missions)
python scripts/pareto.py --episodes 200 && python scripts/plot_pareto.py results/pareto_hazard0.15.csv
sbatch scripts/farmshare/pareto.sbatch 500 0.25        # on FarmShare
python scripts/plot_hazard_sweep.py report/figures/pareto_hazard*.csv
```

`results/` and `third_party/` are not in git; figures for the report live in `report/figures/`.

---

## 15. Glossary

| Term | Meaning |
|---|---|
| **POMDP** | MDP where the state is hidden and the agent gets noisy observations |
| **Belief** | Probability distribution over hidden states; here P(good) per rock and P(hazard), P(trap) per cell |
| **Discounted return** | Σ γᵗ rₜ |
| **Generative model** | Simulator: (state, action) → (next state, observation, reward) |
| **Alpha vector** | Linear value function of one conditional plan; the POMDP value is the max over them |
| **Point-based solver** | Approximates the value function by backing up at sampled beliefs |
| **SARSOP** | Point-based offline solver focused on beliefs reachable under near-optimal behavior, with upper and lower bounds |
| **Rollout** | Score an action by simulating the future under a base policy |
| **Multi-policy rollout** | Rollout that also scores following other policies (here: return home) |
| **Common random numbers / paired comparison** | Evaluating alternatives on the same random worlds so differences aren't luck |
| **Winner's curse** | Picking the max of noisy estimates systematically picks overestimated options |
| **MCTS / POMCP** | Tree search grown where simulations look promising; POMCP is the POMDP version |
| **UCB1** | Q(a) + c·√(ln N / n(a)): balances good-looking and rarely tried actions |
| **CVaR_α** | Mean of the worst α-fraction of outcomes; a risk-averse score |
| **Chance constraint** | Require P(failure) ≤ δ when choosing actions |
| **Pareto frontier** | Settings no other setting beats on both science and safety |

## References

- T. Smith and R. Simmons. Heuristic Search Value Iteration for POMDPs. UAI, 2004. (RockSample)
- H. Kurniawati, D. Hsu, and W. S. Lee. SARSOP: Efficient Point-Based POMDP Planning by Approximating Optimally Reachable Belief Spaces. RSS, 2008.
- D. Silver and J. Veness. Monte-Carlo Planning in Large POMDPs. NeurIPS, 2010. (POMCP)
- M. J. Kochenderfer, T. A. Wheeler, and K. H. Wray. *Algorithms for Decision Making*. MIT Press, 2022.
- To verify before citing: Rockafellar & Uryasev 2000 (CVaR); Bertsekas, Tsitsiklis & Wu 1997 (rollout); Chang, Givan & Chong 2004 (multi-policy rollout); Lee et al. NeurIPS 2018 (constrained POMDP MCTS).
