import csv
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

import plot_sweep  # noqa: E402
import sweep  # noqa: E402

from rover import GreedyExpectedValuePolicy, RockSampleEnv, RoverConfig, evaluate  # noqa: E402


def _read(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def test_parse_and_coerce():
    assert sweep.parse_value("none") is None
    assert sweep.parse_value("5") == 5 and isinstance(sweep.parse_value("5"), int)
    assert sweep.parse_value("2.5") == 2.5
    assert isinstance(sweep.coerce("sensor_half_eff_dist", 5), float)  # float field stays float
    assert isinstance(sweep.coerce("max_steps", 50), int)
    with pytest.raises(SystemExit):
        sweep.coerce("not_a_field", 1)
    assert sweep.parse_overrides(["max_steps=50"]) == {"max_steps": 50}


def test_sweep_writes_rows_matching_evaluate(tmp_path):
    args = sweep.build_parser().parse_args(
        ["--param", "sensor_half_eff_dist", "--values", "5", "40", "--policies", "greedy", "nearest",
         "--episodes", "10", "--out", str(tmp_path)]
    )
    rows = _read(sweep.run_sweep(args))
    assert [(r["value"], r["policy"]) for r in rows] == [
        ("5.0", "greedy"), ("5.0", "nearest"), ("40.0", "greedy"), ("40.0", "nearest")
    ]
    # Every evaluate() metric is a column, and the numbers match a direct call.
    direct = evaluate(RockSampleEnv(RoverConfig(sensor_half_eff_dist=40.0)), GreedyExpectedValuePolicy(),
                      episodes=10, seed=0)
    row = rows[2]
    for k, v in direct.items():
        if k != "policy":
            assert float(row[k]) == pytest.approx(float(v))


def test_resume_skips_done_points(tmp_path):
    base = ["--values", "20", "--policies", "greedy", "--episodes", "5", "--out", str(tmp_path)]
    sweep.run_sweep(sweep.build_parser().parse_args(base))
    path = sweep.run_sweep(sweep.build_parser().parse_args(base + ["--values", "20", "40", "--resume"]))
    rows = _read(path)
    assert [(r["value"], r["policy"]) for r in rows] == [("20.0", "greedy"), ("40.0", "greedy")]


def test_overrides_apply_and_unknown_policy_fails(tmp_path):
    args = sweep.build_parser().parse_args(
        ["--values", "20", "--policies", "greedy", "--episodes", "5", "--set", "max_steps=3", "--out", str(tmp_path)]
    )
    rows = _read(sweep.run_sweep(args))
    assert rows[0]["overrides"] == "max_steps=3"
    assert float(rows[0]["steps"]) <= 3
    bad = sweep.build_parser().parse_args(["--values", "20", "--policies", "nope", "--out", str(tmp_path)])
    with pytest.raises(SystemExit):
        sweep.run_sweep(bad)


def test_plot_writes_figures(tmp_path):
    args = sweep.build_parser().parse_args(
        ["--values", "10", "20", "--policies", "greedy", "nearest", "--episodes", "5", "--out", str(tmp_path)]
    )
    path = sweep.run_sweep(args)
    written = plot_sweep.plot(path, ["mean_return", "steps", "missing_metric"], logx=True, out=None, title="t")
    assert all(p.exists() and p.stat().st_size > 0 for p in written)


def test_rollout_base_policy_option(tmp_path):
    from rover import BatteryAwareGreedyPolicy

    args = sweep.build_parser().parse_args(
        ["--param", "battery_capacity", "--values", "20", "--policies", "rollout",
         "--base", "greedy-battery", "--rollouts", "2", "--episodes", "2", "--out", str(tmp_path)]
    )
    env = RockSampleEnv(RoverConfig(battery_capacity=20))
    policy, extra = sweep.make_policy("rollout", env, args, "t")
    assert policy.make_base is BatteryAwareGreedyPolicy and extra["base"] == "greedy-battery"
    rows = _read(sweep.run_sweep(args))
    assert rows[0]["base"] == "greedy-battery" and float(rows[0]["failure_rate"]) == 0.0
