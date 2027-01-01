import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "benchmarks")]

import scenarios  # noqa: E402
from gbm_planner import Environment, Goal, Options, Planner, PrimitiveLibrary, Robot  # noqa: E402
from gbm_planner.model import (CRAB, GENERAL, SPIN, STEER, TANGENTIAL, Trajectory, body_velocity,  # noqa: E402
                               rollout, turn_rate)
from gbm_planner.primitives import transform  # noqa: E402
from gbm_planner.validate import footprint_hits, validate  # noqa: E402

R = Robot()


@pytest.fixture(scope="module")
def lib():
    return PrimitiveLibrary(R)


def random_general(rng, n=6):
    K = np.zeros((n + 1, 4))
    K[:, :2] = rng.uniform(-1.1, 1.1, (n + 1, 2))
    K[:, 2] = K[:, 3] = rng.uniform(0.05, 0.2, n + 1)
    return Trajectory(np.array([1.0, 2.0, 0.3]), K, rng.uniform(1, 3, n), np.full(n, GENERAL), R)


def test_rates_are_the_derivative_of_the_commands_and_continuous():
    t = random_general(np.random.default_rng(0))
    ts = np.linspace(0.01, t.duration - 0.01, 5001)
    w, r = t.commands(ts)
    h = 1e-5
    fd = (t.commands(ts + h)[0] - t.commands(ts - h)[0]) / (2 * h)
    assert np.abs(fd - r).max() < 1e-3
    for end in np.cumsum(t.T)[:-1]:
        (a, b), (ra, rb) = t.commands([end - 1e-7, end + 1e-7])
        assert np.allclose(a, b, atol=1e-5) and np.allclose(ra, rb, atol=1e-5)


def test_general_mode_has_no_slip_and_contains_crab_and_tangential():
    t = random_general(np.random.default_rng(1))
    w, _ = t.commands(np.linspace(0, t.duration, 999))
    assert np.abs(w[:, 2] * np.cos(w[:, 0]) - w[:, 3] * np.cos(w[:, 1])).max() < 1e-12
    for sign, mode in ((1, CRAB), (-1, TANGENTIAL)):
        K = np.array([[0.2, 0.2 * sign, 0.1, 0.1], [0.9, 0.9 * sign, 0.3, 0.3]])
        a, b = (rollout(K[None], [[2.0]], [m], (0, 0, 0), R) for m in (mode, GENERAL))
        assert np.allclose(a.wheels, b.wheels) and np.allclose(a.rates, b.rates)


def test_rollout_matches_the_independent_replay():
    t = random_general(np.random.default_rng(2))
    poses, _ = validate(t.pose0, lambda s: t.commands(s)[0], t.duration, np.zeros((900, 900), bool), 0.01, R, dt=0.002)
    assert np.allclose(poses[-1], t.end_pose(), atol=1e-4)


def test_curvature_formula_against_finite_differences():
    """Paper Eq. 14, derived from the body velocity, against the geometry of the path."""
    t = random_general(np.random.default_rng(3))
    ts = np.linspace(0, t.duration, 20001)
    w, r = t.commands(ts)
    turn, speed = turn_rate(w, r, R.wheelbase)
    vx, vy, om = body_velocity(w, R.wheelbase)
    yaw = np.concatenate([[0], np.cumsum((om[1:] + om[:-1]) / 2 * np.diff(ts))])
    fd = np.gradient(np.unwrap(np.arctan2(vy, vx)) + yaw, ts)
    assert np.abs(fd - turn)[2:-2].max() < 2e-2


def test_primitives_respect_limits_and_join(lib):
    d = np.abs(lib.wheel[lib.dst] - lib.wheel[lib.src])
    assert (2 * d[:, :2] / lib.T <= R.steer_rate + 1e-9).all()
    assert (2 * d[:, 2:] / lib.T <= R.accel + 1e-9).all()
    moving = ~np.isin(lib.mode, (SPIN, STEER))
    K = np.stack([lib.wheel[lib.src], lib.wheel[lib.dst]], 1)
    for m in np.unique(lib.mode[moving]):
        k = lib.mode == m
        r = rollout(K[k], np.full((k.sum(), 1), lib.T), [m], (0, 0, 0), R, 32)
        assert (np.abs(r.turn) <= R.kappa_max * r.speed * 1.02 + 1e-6).all()


def test_backward_primitives_invert_forward_ones(lib):
    fwd = {p: q for f in lib.out for p, q in zip(f.prim, f.poses)}
    for f in lib.into:
        for p, rel in zip(f.prim[:5], f.poses[:5]):
            end = np.array([2.0, 1.0, 0.7])
            start = transform(end, rel[-1])
            assert np.allclose(transform(start, fwd[p][-1]), end, atol=1e-9)


def test_collision_test_is_conservative_but_tight():
    env, *_ = scenarios.make("paper_cluttered")
    rng = np.random.default_rng(0)
    p = np.stack([rng.uniform(0, 15.18, 4000), rng.uniform(0, 8.18, 4000), rng.uniform(-4, 4, 4000)], 1)
    free = env.collision_free(*p.T)
    hits = footprint_hits(env.occupied, env.res, p, R)
    assert not (free & (hits > 0)).any()
    bigger = Robot(length=1.07, width=0.67)
    assert (free | (footprint_hits(env.occupied, env.res, p, bigger) > 0)).all()


def test_outside_the_map_is_a_collision():
    env = Environment(np.full((300, 300), 255, np.uint8), 0.01, R)
    assert not env.collision_free(np.array([0.2]), np.array([1.5]), np.array([0.0]))[0]
    assert env.collision_free(np.array([1.5]), np.array([1.5]), np.array([0.0]))[0]


@pytest.mark.parametrize("name", ["paper_cluttered", "paper_narrow", "cluttered_exact", "narrow_exact", "corridor_66",
                                  "bend_90"])
def test_plans_are_valid(name):
    env, start, goal = scenarios.make(name)
    plan = Planner(env).plan(start, goal)
    assert plan.success, plan.message
    assert plan.lower_bound < plan.trajectory.duration <= plan.raw.duration + 1e-6
    poses, rep, issues = Planner(env).check(plan.trajectory, goal)
    assert not issues


def test_general_mode_plan_is_valid_and_not_worse():
    env, start, goal = scenarios.make("cluttered_exact")
    a, b = (Planner(env).plan(start, goal, Options(generalize=g)) for g in (False, True))
    assert a.success and b.success
    assert b.trajectory.duration <= a.trajectory.duration + 0.05
    assert GENERAL in b.trajectory.modes


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_birrt_closes_the_gap(seed):
    env, start, goal = scenarios.make("cluttered_exact")
    plan = Planner(env).plan(start, goal, Options(front_end="birrt", seed=seed))
    assert plan.success, plan.message


def test_legacy_style_surplus_step_is_caught():
    """The original integrator took one step too many per half segment (30 steps of h/29)."""
    env, start, goal = scenarios.make("paper_narrow")
    planner = Planner(env)
    t = planner.plan(start, goal).trajectory
    slow = Trajectory(t.pose0, t.knots, t.T * 29 / 30, t.modes, R)
    assert planner.check(slow, goal)[2]


def test_reverse_motion():
    env = Environment.from_png(scenarios.MAPS / "empty_env.png", Robot(v_min=-0.3))
    plan = Planner(env).plan((5, 4, 0), Goal(3, 4, 0.0))
    assert plan.success and plan.report.v_peak <= 0.301
    assert plan.trajectory.duration < 12  # straight back, no turning around


def test_impossible_queries_fail_cleanly():
    env, start, goal = scenarios.make("paper_narrow")
    assert not Planner(env).plan((7.0, 1.0, 0.0), goal).success  # inside a wall
    closed = scenarios.corridor(0.5, R)
    assert "not connected" in Planner(closed).plan(start, Goal(14, 4, 0.0)).message
