"""Science vs. failure-rate tradeoff for risk-aware rollout planners on terrain hazards.

    python scripts/pareto.py                       # ~30 min on 10 cores
    python scripts/plot_pareto.py                  # figure from the CSV

Every point is evaluated on the same missions (paired), on RockSample(7,8)
with terrain hazards. The CVaR family sweeps alpha and the chance-constrained
family sweeps delta; all rollout planners use greedy-cautious as the base
policy, the switch_z rule, the return-home option, and count a lost mission
(trap, stranded, or out of time) at its full -100 whenever it would happen. Results go to results/pareto_hazard{p}.csv.
"""

import argparse
import csv
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from rover import CautiousGreedyPolicy, GreedyExpectedValuePolicy, RockSampleEnv, RoverConfig, evaluate
from rover.planners import RolloutPlanner


def configs(args):
    """(family, parameter, policy) for every point on the plot."""
    kw = dict(num_rollouts=args.rollouts, base_policy=CautiousGreedyPolicy, switch_z=args.switch_z,
              home_option=True, undiscounted_failure=True, seed=args.seed)
    yield "baseline", "greedy", GreedyExpectedValuePolicy()
    yield "baseline", "greedy-cautious", CautiousGreedyPolicy()
    yield "rollout", "mean", RolloutPlanner(**kw)
    for alpha in args.alphas:
        yield "cvar", alpha, RolloutPlanner(**kw, risk_alpha=alpha)
    for delta in args.deltas:
        yield "chance", delta, RolloutPlanner(**kw, risk_delta=delta)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hazard-prob", type=float, default=0.15)
    ap.add_argument("--stuck-prob", type=float, default=0.3)
    ap.add_argument("--alphas", type=float, nargs="+", default=[0.5, 0.2, 0.1, 0.05])
    ap.add_argument("--deltas", type=float, nargs="+", default=[0.3, 0.2, 0.1, 0.05, 0.0])
    ap.add_argument("--rollouts", type=int, default=20)
    ap.add_argument("--switch-z", type=float, default=2.0)
    ap.add_argument("--episodes", type=int, default=200)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--jobs", type=int, default=0)
    ap.add_argument("--out", default="results")
    args = ap.parse_args()

    env = RockSampleEnv(RoverConfig(hazard_prob=args.hazard_prob, hazard_stuck_prob=args.stuck_prob))
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"pareto_hazard{args.hazard_prob:g}.csv"
    rows = []
    print(f"{'policy':<22} {'science':>14} {'failed':>14} {'return':>8} {'steps':>6} {'time':>6}")
    for family, param, policy in configs(args):
        t0 = time.time()
        r = evaluate(env, policy, episodes=args.episodes, seed=args.seed, jobs=args.jobs)
        print(
            f"{policy.name:<22} {r['science']:>6.2f} ± {r['science_stderr']:<5.2f} "
            f"{r['failure_rate']:>6.3f} ± {r['failure_stderr']:<5.3f} {r['mean_return']:>8.2f} "
            f"{r['steps']:>6.1f} {time.time() - t0:>5.0f}s",
            flush=True,
        )
        rows.append({"family": family, "param": param, "hazard_prob": args.hazard_prob,
                     "stuck_prob": args.stuck_prob, "episodes": args.episodes, **r})
        with path.open("w", newline="") as f:  # rewrite after every point, so partial runs are usable
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows({k: (float(v) if hasattr(v, "item") else v) for k, v in row.items()} for row in rows)
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
