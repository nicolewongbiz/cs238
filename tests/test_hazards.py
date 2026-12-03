import numpy as np
import pytest

from rover import (
    BatteryAwareGreedyPolicy,
    CautiousGreedyPolicy,
    RandomPolicy,
    RockBelief,
    RockSampleEnv,
    RoverConfig,
    State,
    evaluate,
)
from rover.env import EAST, NORTH, OBS_HAZARD, OBS_NONE, OBS_SAFE, ROUGH, SAFE, SOUTH, TRAP, WEST
from rover.planners import RolloutPlanner, candidate_actions
from rover.sarsop import write_pomdp

ROCKS = ((1, 1), (2, 0))


def make_env(**kw):
    kw.setdefault("hazard_prob", 0.3)
    return RockSampleEnv(RoverConfig(grid_size=3, rocks=ROCKS, start=(0, 1), **kw))


def hazards_at(env, *cells, kind=ROUGH):
    h = [SAFE] * env.cfg.grid_size**2
    for c in cells:
        h[env.cell(c)] = kind
    return tuple(h)


def test_hazards_off_by_default():
    env = RockSampleEnv()
    assert not env.hazards_on and env.num_actions == 13 and env.num_obs == 3
    assert RockBelief.initial(env).p_hazard is None
    assert env.sample_initial_state(np.random.default_rng(0)).hazards == ()


def test_actions_and_prior():
    env = make_env()
    assert env.num_actions == 5 + 2 + 4 and env.num_obs == 5
    assert env.action_name(env.scan_action(EAST)) == "scan_east"
    assert env.is_scan(env.scan_action(NORTH)) and not env.is_check(env.scan_action(NORTH))
    prior = env.hazard_prior
    for pos in ((0, 1), *ROCKS):  # start and rock cells are known safe
        assert prior[env.cell(pos)] == 0.0
    assert prior.sum() == pytest.approx(0.3 * (9 - 3))
    s = env.sample_initial_state(np.random.default_rng(1))
    assert len(s.hazards) == 9 and not any(s.hazards[env.cell(p)] for p in ((0, 1), *ROCKS))


def test_moving_reveals_terrain_and_traps_immobilize():
    env = make_env(hazard_penalty=-77.0, battery_capacity=10, hazard_energy=2)
    h = [SAFE] * 9
    h[env.cell((0, 2))], h[env.cell((0, 0))] = ROUGH, TRAP
    s = State((0, 1), (False, False), battery=10, hazards=tuple(h))
    sp, o, r = env.step(s, NORTH, np.random.default_rng(0))  # rough: get through, pay extra energy
    assert sp.pos == (0, 2) and not sp.terminal and o == OBS_HAZARD and r == 0.0 and sp.battery == 10 - 1 - 2
    sp, o, r = env.step(s, SOUTH, np.random.default_rng(0))  # trap: immobilized
    assert sp.terminal and r == -77.0
    sp, o, r = env.step(s._replace(pos=(1, 2)), SOUTH, np.random.default_rng(0))  # (1, 1) rock cell: safe
    assert o == OBS_SAFE and not sp.terminal


def test_trap_fraction_matches_prior():
    env = make_env(hazard_prob=0.5, hazard_stuck_prob=0.3)
    cells = [c for s in (env.sample_initial_state(np.random.default_rng(i)) for i in range(2000))
             for c in s.hazards]
    cells = np.array(cells)
    free = 6 / 9  # non-start, non-rock cells
    assert np.mean(cells != SAFE) == pytest.approx(0.5 * free, abs=0.02)
    assert np.mean(cells == TRAP) == pytest.approx(0.5 * 0.3 * free, abs=0.02)


def test_scan_matches_observation_model():
    env = make_env(scan_accuracy=0.8)
    s = State((0, 1), (False, False), hazards=hazards_at(env, (0, 2)))
    for d, hazard in ((NORTH, True), (SOUTH, False)):
        a = env.scan_action(d)
        obs = [env.step(s, a, np.random.default_rng(i))[1] for i in range(4000)]
        p = env.observation_probs(a, s)
        assert np.mean(np.array(obs) == OBS_HAZARD) == pytest.approx(p[OBS_HAZARD], abs=0.03)
        assert p[OBS_HAZARD] == pytest.approx(0.8 if hazard else 0.2)
    off_grid = env.scan_action(WEST)
    assert env.step(s, off_grid, np.random.default_rng(0))[1] == OBS_NONE


def test_belief_updates_exactly():
    env = make_env(scan_accuracy=0.9)
    b = RockBelief.initial(env)
    north = env.cell((0, 2))
    b1 = b.update(env, env.scan_action(NORTH), OBS_HAZARD)
    assert b1.p_hazard[north] == pytest.approx(0.9 * 0.3 / (0.9 * 0.3 + 0.1 * 0.7))
    assert b1.pos == (0, 1)
    b2 = b1.update(env, NORTH, OBS_SAFE)
    assert b2.pos == (0, 2) and b2.p_hazard[north] == 0.0 and b2.p_trap[north] == 0.0
    b3 = b1.update(env, NORTH, OBS_HAZARD)  # got through a hazard: rough, not a trap
    assert b3.p_hazard[north] == 1.0 and b3.p_trap[north] == 0.0
    assert b1.p_trap[north] == pytest.approx(env.cfg.hazard_stuck_prob * b1.p_hazard[north])


def test_belief_tracks_true_state_with_battery_and_hazards():
    env = make_env(battery_capacity=12, hazard_energy=2)
    policy = RandomPolicy()
    for ep in range(200):
        rng = np.random.default_rng(ep)
        s, b = env.sample_initial_state(rng), RockBelief.initial(env)
        policy.reset(env, rng)
        while not s.terminal:
            a = policy.act(b)
            s, o, _ = env.step(s, a, rng)
            b = b.update(env, a, o)
            if s.terminal:
                break
            assert b.pos == s.pos and b.battery == s.battery
            c = env.cell(s.pos)
            assert b.p_trap[c] == 0.0 and s.hazards[c] != TRAP
            assert b.p_hazard[c] == (1.0 if s.hazards[c] == ROUGH else 0.0) or s.pos == env.cfg.start


def test_failure_rate_counts_getting_stuck():
    env = make_env(hazard_prob=1.0, hazard_stuck_prob=1.0)  # every free cell is a trap
    r = evaluate(env, BatteryAwareGreedyPolicy(), episodes=20)
    assert r["failure_rate"] == 1.0 and r["return_rate"] == 0.0


def test_cautious_greedy_matches_greedy_battery_without_hazards():
    env = RockSampleEnv(RoverConfig(battery_capacity=30))
    a = evaluate(env, BatteryAwareGreedyPolicy(), episodes=40, seed=5)
    b = evaluate(env, CautiousGreedyPolicy(), episodes=40, seed=5)
    assert a == {**b, "policy": a["policy"]}


@pytest.mark.parametrize("policy", [BatteryAwareGreedyPolicy, CautiousGreedyPolicy])
def test_battery_reserve_still_prevents_stranding_with_hazards(policy):
    env = RockSampleEnv(RoverConfig(battery_capacity=25, hazard_prob=0.2, hazard_stuck_prob=0.0, hazard_energy=2))
    r = evaluate(env, policy(), episodes=100, seed=0)
    assert r["failure_rate"] == 0.0


def test_cautious_greedy_fails_less_than_greedy():
    env = RockSampleEnv(RoverConfig(hazard_prob=0.15))
    g = evaluate(env, BatteryAwareGreedyPolicy(), episodes=200, seed=0, jobs=0)
    c = evaluate(env, CautiousGreedyPolicy(), episodes=200, seed=0, jobs=0)
    assert c["failure_rate"] < g["failure_rate"]


def test_candidate_actions_include_useful_scans():
    env = make_env()
    acts = candidate_actions(env, RockBelief.initial(env))
    assert env.scan_action(NORTH) in acts  # (0, 2): uncertain
    assert env.scan_action(EAST) not in acts  # (1, 1) is a rock cell: known safe
    assert env.scan_action(WEST) not in acts  # off the grid


def test_chance_constraint_reduces_failures():
    """If getting stuck costs almost nothing, the mean planner ignores hazards;
    the chance constraint (delta = 0) must still avoid them."""
    cfg = dict(grid_size=5, rocks=((1, 1), (3, 3), (2, 4), (4, 0)), start=(0, 2))
    env = RockSampleEnv(RoverConfig(**cfg, hazard_prob=0.25, hazard_stuck_prob=0.5, hazard_penalty=-1.0))
    kw = dict(num_rollouts=12, base_policy=CautiousGreedyPolicy, home_option=True, switch_z=2.0)
    mean = evaluate(env, RolloutPlanner(**kw), episodes=40, jobs=0)
    cc = evaluate(env, RolloutPlanner(**kw, risk_delta=0.0), episodes=40, jobs=0)
    assert cc["failure_rate"] < mean["failure_rate"]
    with pytest.raises(ValueError):
        RolloutPlanner(risk_alpha=0.5, risk_delta=0.1)


def test_sarsop_export_refuses_hazards(tmp_path):
    with pytest.raises(NotImplementedError):
        write_pomdp(make_env(), tmp_path / "m.pomdp")


# ----- fixes from Tamir's review ----------------------------------------------
from rover import GreedyExpectedValuePolicy, Policy, ReturnHomePolicy  # noqa: E402
from rover.simulate import run_episode  # noqa: E402


def test_rollout_respects_the_mission_time_limit():
    """With 10 steps left and 7 needed to drive home, exploring times out;
    the planner must see that and go home."""
    env = RockSampleEnv(RoverConfig(max_steps=10))
    assert evaluate(env, GreedyExpectedValuePolicy(), episodes=20)["failure_rate"] > 0.5
    r = evaluate(env, RolloutPlanner(num_rollouts=4, home_option=True), episodes=20)
    assert r["failure_rate"] == 0.0


def test_energy_used_counts_rough_terrain():
    class East(Policy):
        def act(self, belief):
            return EAST

    env = make_env(hazard_prob=1.0, hazard_stuck_prob=0.0, hazard_energy=2)  # every free cell is rough
    # (0,1) -> (1,1) rock cell, safe -> (2,1) rough -> exit: 3 moves + 2 extra
    res = run_episode(env, East(), np.random.default_rng(0))
    assert res.returned and res.energy_used == 3 + 2


def test_return_home_never_strands_on_its_reserve():
    probe = ReturnHomePolicy()
    env0 = RockSampleEnv(RoverConfig(hazard_prob=0.3, hazard_stuck_prob=0.0, hazard_energy=1, battery_capacity=100))
    probe.reset(env0)
    reserve = probe.exit_energy(env0.cfg.start, RockBelief.initial(env0))
    env = RockSampleEnv(RoverConfig(hazard_prob=0.3, hazard_stuck_prob=0.0, hazard_energy=1, battery_capacity=reserve))
    r = evaluate(env, ReturnHomePolicy(), episodes=200)
    assert r["failure_rate"] == 0.0


def test_scans_work_without_traps():
    env = make_env(hazard_stuck_prob=0.0)
    b = RockBelief.initial(env)
    assert env.scan_action(NORTH) in candidate_actions(env, b)
    b1 = b.update(env, env.scan_action(NORTH), OBS_HAZARD)
    assert b1.p_hazard[env.cell((0, 2))] > b.p_hazard[env.cell((0, 2))]
    assert b1.p_trap[env.cell((0, 2))] == 0.0
