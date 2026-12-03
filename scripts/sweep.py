"""Parameter sweeps: evaluate policies while varying one RoverConfig field.

For every value of the swept field, build the model, evaluate each policy on the
same seeded episodes (paired across policies), and append one CSV row per
(value, policy). Every metric `evaluate()` returns becomes a column, so new
metrics (battery failure rate, energy, hazard metrics) appear without changes here.

    python scripts/sweep.py --param sensor_half_eff_dist --values 5 10 20 40 \\
        --policies greedy rollout sarsop --episodes 200 --jobs 0
    python scripts/sweep.py --param battery_capacity --values 15 20 25 30 35 40 50 \\
        --policies greedy greedy-battery rollout --base greedy-battery --episodes 200 --jobs 0
    python scripts/plot_sweep.py results/sweeps/sensor_half_eff_dist.csv

SARSOP solves the model once per value (the model changes with the value) and
caches the policy under results/sweeps/sarsop/; it is skipped for configs it
can't export (e.g. with a battery). Use --resume to skip rows already in the CSV.
"""

from __future__ import annotations

import argparse
import csv
import dataclasses
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from rover import (
    BatteryAwareGreedyPolicy,
    GreedyExpectedValuePolicy,
    NearestTargetPolicy,
    RandomPolicy,
    RockSampleEnv,
    RoverConfig,
    evaluate,
)
from rover.planners import POMCPPlanner, RolloutPlanner

KEY_COLUMNS = ["param", "value", "policy", "episodes", "seed", "overrides"]
BASE_POLICIES = {"greedy": GreedyExpectedValuePolicy, "greedy-battery": BatteryAwareGreedyPolicy}


def parse_value(text: str):
    """'none' -> None, '5' -> 5, '2.5' -> 2.5, anything else stays a string."""
    if text.lower() == "none":
        return None
    for cast in (int, float):
        try:
            return cast(text)
        except ValueError:
            pass
    return text


def coerce(field: str, value):
    """Match the type of RoverConfig's default for `field` (so d0 = 5 stays a float)."""
    names = {f.name for f in dataclasses.fields(RoverConfig)}
    if field not in names:
        raise SystemExit(f"unknown RoverConfig field {field!r}; choose from {sorted(names)}")
    default = getattr(RoverConfig(), field)
    if isinstance(default, float) and isinstance(value, int) and not isinstance(value, bool):
        return float(value)
    return value


def parse_overrides(items: list[str]) -> dict:
    out = {}
    for item in items:
        if "=" not in item:
            raise SystemExit(f"--set expects field=value, got {item!r}")
        k, v = item.split("=", 1)
        out[k] = coerce(k, parse_value(v))
    return out


def tag(param: str, value, overrides: dict) -> str:
    parts = [f"{param}={value}"] + [f"{k}={v}" for k, v in sorted(overrides.items())]
    return "_".join(parts).replace("/", "-")


def make_policy(name: str, env: RockSampleEnv, args, cache_tag: str):
    """Returns (policy, extra columns) or (None, reason) if the policy can't run here."""
    if name == "random":
        return RandomPolicy(), {}
    if name == "nearest":
        return NearestTargetPolicy(), {}
    if name == "greedy":
        return GreedyExpectedValuePolicy(), {}
    if name == "greedy-battery":
        return BatteryAwareGreedyPolicy(), {}
    base = BASE_POLICIES[args.base]
    if name == "rollout":
        planner = RolloutPlanner(num_rollouts=args.rollouts, risk_alpha=args.risk_alpha, base_policy=base,
                                 seed=args.seed)
        return planner, {"rollouts": args.rollouts, "risk_alpha": args.risk_alpha, "base": args.base}
    if name == "pomcp":
        planner = POMCPPlanner(num_sims=args.sims, exploration=args.exploration, base_policy=base, seed=args.seed)
        return planner, {"sims": args.sims, "exploration": args.exploration, "base": args.base}
    if name == "sarsop":
        return sarsop_policy(env, args, cache_tag)
    raise SystemExit(f"unknown policy {name!r}")


def sarsop_policy(env: RockSampleEnv, args, cache_tag: str):
    from rover import RockBelief
    from rover.sarsop import SarsopPolicy, solve, write_pomdp

    cache = Path(args.out) / "sarsop"
    cache.mkdir(parents=True, exist_ok=True)
    pomdp, policy_path = cache / f"{cache_tag}.pomdp", cache / f"{cache_tag}.policy"
    if args.resolve or not policy_path.exists():
        try:
            write_pomdp(env, pomdp)
        except (ValueError, NotImplementedError) as e:  # e.g. battery configs are refused
            return None, f"cannot export model: {e}"
        print(f"  solving SARSOP for {cache_tag} ({args.sarsop_timeout:.0f} s) ...", flush=True)
        solve(pomdp, policy_path, timeout=args.sarsop_timeout, precision=args.sarsop_precision)
    policy = SarsopPolicy.load(policy_path, env)
    return policy, {"sarsop_lower_bound": policy.value(RockBelief.initial(env)), "sarsop_timeout": args.sarsop_timeout}


def read_rows(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def write_rows(path: Path, rows: list[dict]) -> None:
    columns = list(KEY_COLUMNS)
    for row in rows:
        columns += [k for k in row if k not in columns]
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=columns, restval="")
        w.writeheader()
        w.writerows(rows)
    tmp.replace(path)


def row_key(row: dict) -> tuple:
    return tuple(str(row[k]) for k in KEY_COLUMNS)


def run_sweep(args) -> Path:
    overrides = parse_overrides(args.set)
    values = [coerce(args.param, parse_value(v)) for v in args.values]
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    csv_path = Path(args.csv) if args.csv else out / f"{args.param}.csv"

    rows = read_rows(csv_path) if args.resume else []
    done = {row_key(r) for r in rows}
    overrides_text = ";".join(f"{k}={v}" for k, v in sorted(overrides.items()))

    for value in values:
        cfg = dataclasses.replace(RoverConfig(), **overrides, **{args.param: value})
        env = RockSampleEnv(cfg)
        print(f"{args.param} = {value}", flush=True)
        for name in args.policies:
            key = {"param": args.param, "value": value, "policy": name, "episodes": args.episodes,
                   "seed": args.seed, "overrides": overrides_text}
            if row_key(key) in done:
                print(f"  {name:<10} already in CSV, skipping")
                continue
            policy, extra = make_policy(name, env, args, tag(args.param, value, overrides))
            if policy is None:
                print(f"  {name:<10} skipped: {extra}")
                continue
            t0 = time.perf_counter()
            metrics = evaluate(env, policy, episodes=args.episodes, seed=args.seed, jobs=args.jobs)
            metrics.pop("policy", None)  # the registry name is in the key columns
            row = {**key, **{k: float(v) for k, v in metrics.items()}, **extra,
                   "seconds": round(time.perf_counter() - t0, 2)}
            rows.append(row)
            write_rows(csv_path, rows)  # save after every row so long sweeps can resume
            print(f"  {name:<10} return {row['mean_return']:7.2f} ± {row['stderr']:.2f}  ({row['seconds']:.1f} s)",
                  flush=True)
    print(f"wrote {csv_path}")
    return csv_path


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--param", default="sensor_half_eff_dist", help="RoverConfig field to sweep")
    ap.add_argument("--values", nargs="+", default=["5", "10", "20", "40"])
    ap.add_argument("--policies", nargs="+", default=["greedy", "rollout", "sarsop"])
    ap.add_argument("--set", nargs="*", default=[], metavar="FIELD=VALUE",
                    help="fixed RoverConfig overrides for every point, e.g. battery_capacity=40")
    ap.add_argument("--episodes", type=int, default=200)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--jobs", type=int, default=1, help="worker processes; 0 = all cores")
    ap.add_argument("--out", default="results/sweeps", help="directory for the CSV and SARSOP cache")
    ap.add_argument("--csv", default=None, help="CSV path (default: <out>/<param>.csv)")
    ap.add_argument("--resume", action="store_true", help="keep existing rows and skip points already done")
    ap.add_argument("--base", choices=sorted(BASE_POLICIES), default="greedy",
                    help="base policy simulated by rollout / POMCP (use greedy-battery with a battery)")
    ap.add_argument("--rollouts", type=int, default=20)
    ap.add_argument("--risk-alpha", type=float, default=1.0)
    ap.add_argument("--sims", type=int, default=1000)
    ap.add_argument("--exploration", type=float, default=10.0)
    ap.add_argument("--sarsop-timeout", type=float, default=300.0)
    ap.add_argument("--sarsop-precision", type=float, default=1e-3)
    ap.add_argument("--resolve", action="store_true", help="re-solve SARSOP even if a cached policy exists")
    return ap


def main(argv=None):
    run_sweep(build_parser().parse_args(argv))


if __name__ == "__main__":
    main()
