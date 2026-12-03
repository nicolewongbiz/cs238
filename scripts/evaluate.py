"""Compare policies on the rover POMDP via Monte Carlo simulation.

    python scripts/evaluate.py --episodes 1000
    python scripts/evaluate.py --policies greedy sarsop --sarsop-policy results/rocksample.policy
    python scripts/evaluate.py --policies greedy rollout --episodes 200 --rollouts 20 --risk-alpha 0.2
    python scripts/evaluate.py --policies greedy pomcp --episodes 200 --sims 1000 --jobs 0
    python scripts/evaluate.py --policies greedy-battery rollout --battery 30 --base greedy-battery --jobs 0
    python scripts/evaluate.py --policies greedy-cautious rollout --hazard-prob 0.15 --base greedy-cautious \
        --risk-delta 0.1 --jobs 0
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from rover import (
    BatteryAwareGreedyPolicy,
    CautiousGreedyPolicy,
    GreedyExpectedValuePolicy,
    NearestTargetPolicy,
    RandomPolicy,
    RockSampleEnv,
    RoverConfig,
    evaluate,
)
from rover.planners import POMCPPlanner, RolloutPlanner

POLICIES = {
    "random": RandomPolicy,
    "nearest": NearestTargetPolicy,
    "greedy": GreedyExpectedValuePolicy,
    "greedy-battery": BatteryAwareGreedyPolicy,
    "greedy-cautious": CautiousGreedyPolicy,
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--policies", nargs="+", default=["random", "nearest", "greedy"])
    ap.add_argument("--episodes", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--sarsop-policy", default="results/rocksample.policy")
    ap.add_argument("--rollouts", type=int, default=20, help="rollouts per action (rollout planner)")
    ap.add_argument("--risk-alpha", type=float, default=1.0, help="CVaR level; 1.0 = risk-neutral mean")
    ap.add_argument("--switch-z", type=float, default=0.0,
                    help="rollout keeps the base action unless beaten by this many paired standard errors")
    ap.add_argument("--risk-delta", type=float, default=None,
                    help="chance constraint: max estimated P(mission failure) per decision (rollout)")
    ap.add_argument("--sims", type=int, default=1000, help="simulations per step (POMCP)")
    ap.add_argument("--exploration", type=float, default=10.0, help="UCB constant c (POMCP)")
    ap.add_argument("--jobs", type=int, default=1, help="worker processes; 0 = all cores")
    ap.add_argument("--battery", type=int, default=None, help="battery capacity (default: no battery)")
    ap.add_argument("--hazard-prob", type=float, default=None, help="prior P(hazard) per cell (default: no hazards)")
    ap.add_argument("--stuck-prob", type=float, default=0.3, help="P(immobilized) entering a hazardous cell")
    ap.add_argument("--base", choices=["greedy", "greedy-battery", "greedy-cautious"], default="greedy",
                    help="base policy simulated by the rollout / POMCP planners")
    args = ap.parse_args()

    env = RockSampleEnv(
        RoverConfig(battery_capacity=args.battery, hazard_prob=args.hazard_prob, hazard_stuck_prob=args.stuck_prob)
    )
    print(
        f"{'policy':<32} {'return':>16} {'returned':>9} {'failed':>7} {'good':>6} {'bad':>6} "
        f"{'steps':>7} {'energy':>7}"
    )
    for name in args.policies:
        if name == "sarsop":
            from rover.sarsop import SarsopPolicy

            policy = SarsopPolicy.load(args.sarsop_policy, env)
        elif name == "rollout":
            policy = RolloutPlanner(
                num_rollouts=args.rollouts,
                risk_alpha=args.risk_alpha,
                risk_delta=args.risk_delta,
                switch_z=args.switch_z,
                base_policy=POLICIES[args.base],
                seed=args.seed,
            )
        elif name == "pomcp":
            policy = POMCPPlanner(
                num_sims=args.sims, exploration=args.exploration, base_policy=POLICIES[args.base], seed=args.seed
            )
        else:
            policy = POLICIES[name]()
        if name in ("rollout", "pomcp") and args.base != "greedy":
            policy.name += f"[{args.base}]"
        r = evaluate(env, policy, episodes=args.episodes, seed=args.seed, jobs=args.jobs)
        print(
            f"{policy.name:<32} {r['mean_return']:>8.2f} ± {r['stderr']:<5.2f} {r['return_rate']:>9.2f} "
            f"{r['failure_rate']:>7.2f} {r['good_samples']:>6.2f} {r['bad_samples']:>6.2f} "
            f"{r['steps']:>7.1f} {r['energy_used']:>7.1f}"
        )


if __name__ == "__main__":
    main()
