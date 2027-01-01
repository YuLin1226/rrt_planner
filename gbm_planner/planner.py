"""Planning pipeline: search -> optimise -> independent validation."""
from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np

from .environment import Environment
from .model import CRAB, STATIONARY, STEER, TANGENTIAL, Robot, Trajectory
from .optimize import optimize
from .primitives import PrimitiveLibrary
from .search import Goal, birrt_search, lattice_search
from .validate import Report, validate


@dataclass
class Options:
    front_end: str = "lattice"  # "lattice" (best-first) or "birrt" (bi-directional RRT)
    weight: float = 1.5  # A* inflation
    seed: int = 0  # birrt only
    restarts: int = 3  # birrt only: attempts with new seeds when the optimiser cannot close the gap
    thorough: bool = False  # lattice only: optimise several different search results, keep the best
    search_time: float = 20.0
    optimize: bool = True
    generalize: bool = False  # then also free the general Ackermann mode (small gain, +50% time)
    clearance: float = 0.02  # extra distance kept by the optimiser [m]
    steer_weight: float = 0.1  # seconds the planner would give to save one radian of steering
    optimize_time: float = 10.0  # limit per optimiser run


@dataclass
class Plan:
    success: bool
    trajectory: Trajectory | None = None
    report: Report | None = None
    poses: np.ndarray | None = None
    raw: Trajectory | None = None  # search result before optimisation
    lower_bound: float = np.nan  # no trajectory can be faster than this [s]
    nodes: int = 0
    times: dict = field(default_factory=dict)
    message: str = ""


class Planner:
    def __init__(self, env: Environment, library: PrimitiveLibrary | None = None):
        self.env, self.robot = env, env.robot
        self.lib = library or PrimitiveLibrary(env.robot)
        self._sub = None

    def check(self, traj: Trajectory, goal: Goal | None = None):
        poses, rep = validate(traj.pose0, lambda t: traj.commands(t)[0], traj.duration, self.env.occupied,
                              self.env.res, self.robot)
        issues = rep.problems(self.robot)
        if goal is not None:
            if not goal.reached(poses[-1], 5e-3, 5e-3):
                issues.append("goal missed")
            if goal.stop and np.abs(traj.knots[-1, 2:]).max() > 1e-6:
                issues.append("does not stop")
        return poses, rep, issues

    def lower_bound(self, start, goal: Goal, ctg=None):
        """Shortest collision-free path of the inscribed disc at full speed, plus the time that
        limited acceleration must lose at each standstill."""
        ctg = ctg or self.env.cost_to_go((goal.x, goal.y), goal.tol)
        r = self.robot
        return float(ctg(start[0], start[1])) / r.v_max + r.v_max / (2 * r.accel) * (2 if goal.stop else 1)

    def plan(self, start, goal: Goal, options: Options | None = None, start_wheel=(0, 0, 0, 0)) -> Plan:
        """`start_wheel` is a grid state of the library: steering and speed in grid steps."""
        o = options or Options()
        t0 = time.perf_counter()
        start = np.asarray(start, float)
        if not self.env.collision_free(*(start[i:i + 1] for i in range(3)))[0]:
            return Plan(False, message="start pose is in collision")
        ctg = self.env.cost_to_go((goal.x, goal.y), goal.tol)
        bound = self.lower_bound(start, goal, ctg)
        if not np.isfinite(bound):
            return Plan(False, message="goal is not connected to the start, even for the inscribed disc")
        plan = Plan(False, lower_bound=bound, times={"search": 0.0, "optimize": 0.0})

        best = None
        for lib, search in self._searches(start, tuple(start_wheel), goal, o, ctg):
            t = time.perf_counter()
            r = search()
            plan.nodes += r.nodes
            plan.times["search"] += time.perf_counter() - t
            if not r.prims:
                plan.message = plan.message or (
                    "no path found" if r.prims is None else "start already satisfies the goal")
                continue
            t = time.perf_counter()
            # A goal says nothing about wheel angles, so turning the wheels after arrival is waste.
            while len(r.prims) > 1 and lib.mode[r.prims[-1]] == STEER:
                r.prims.pop()
                r.states.pop()
            raw = Trajectory(start, lib.wheel[r.states], np.full(len(r.prims), lib.T), lib.mode[r.prims], self.robot)
            found = self._refine(raw, goal, o)
            plan.times["optimize"] += time.perf_counter() - t
            if found[3]:
                if best is None:  # keep the failed attempt for inspection
                    plan.raw, (plan.trajectory, plan.poses, plan.report, issues) = raw, found
                    plan.message = ", ".join(issues)
                continue
            score = self._score(found[0], o)
            if best is None or score < best:
                best = score
                plan.raw, (plan.trajectory, plan.poses, plan.report, _) = raw, found
            if not o.thorough:
                break
        plan.success = best is not None
        if plan.success:
            plan.message = ""
        plan.times["total"] = time.perf_counter() - t0
        return plan

    def _searches(self, start, wheel, goal, o: Options, ctg):
        """Yield (library, search) pairs; later ones run only on failure or with `thorough`."""
        if o.front_end == "birrt":
            for k in range(max(1, o.restarts)):
                yield self.lib, lambda k=k: birrt_search(self.env, self.lib, start, self.lib.index[wheel], goal,
                                                         o.search_time, o.seed + 1000 * k, ctg=ctg)
        elif o.front_end == "lattice":
            yield self.lib, lambda: lattice_search(self.env, self.lib, start, self.lib.index[wheel], goal,
                                                   o.search_time, o.weight, ctg=ctg)
            if o.thorough:
                # Weighted A* settles on one route. Other weights and single-mode libraries give
                # different routes and headings cheaply; the optimiser then decides.
                if self._sub is None:
                    self._sub = [PrimitiveLibrary(self.robot, modes=(m,)) for m in (TANGENTIAL, CRAB)]
                limit = min(3.0, o.search_time)
                for lib, w in [(self.lib, 1.2), (self.lib, 3.0)] + [(s, w) for s in self._sub for w in (1.5, 1.2)]:
                    if wheel in lib.index:
                        yield lib, lambda lib=lib, w=w: lattice_search(self.env, lib, start, lib.index[wheel], goal,
                                                                       limit, w, ctg=ctg)
        else:
            raise ValueError(f"unknown front end {o.front_end!r}")

    @staticmethod
    def _score(traj, o: Options):
        return traj.duration + o.steer_weight * np.abs(np.diff(traj.knots[:, :2], axis=0)).sum()

    def _refine(self, raw, goal, o: Options):
        """Optimise and validate -> (trajectory, poses, report, issues). Falls back to `raw`."""
        if o.optimize:
            args = dict(steer_weight=o.steer_weight, time_limit=o.optimize_time)
            for margin in (o.clearance, o.clearance + 0.015, o.clearance / 2, o.clearance / 4):
                found = [optimize(raw, self.env, goal, margin, generalize=False, **args)[0]]
                if o.generalize:
                    found.append(optimize(found[0], self.env, goal, margin, generalize=True, **args)[0])
                for traj in sorted(found, key=lambda t: self._score(t, o)):
                    poses, rep, issues = self.check(traj, goal)
                    if not issues:
                        return traj, poses, rep, issues
        return (raw, *self.check(raw, goal))


def mode_shares(traj: Trajectory):
    """Fraction of the time spent per behaviour, naming general segments by what they do."""
    from .model import GENERAL, MODE_NAMES
    out = {}
    for k, (m, T) in enumerate(zip(traj.modes, traj.T)):
        name = MODE_NAMES[m]
        d = traj.knots[k:k + 2, :2]
        if m not in STATIONARY and np.abs(d).max() < 0.02:
            name = "straight"
        elif m == GENERAL and np.abs(d[:, 0] - d[:, 1]).max() < 0.02:
            name = "crab"
        elif m == GENERAL and np.abs(d[:, 0] + d[:, 1]).max() < 0.02:
            name = "tangential"
        out[name] = out.get(name, 0) + T / traj.duration
    return out
