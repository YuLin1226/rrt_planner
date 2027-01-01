"""Command line: python -m gbm_planner maps/cluttered_env.png --start 1 1 0 --goal 14.4 7.4 90"""
import argparse
import csv
import sys

import numpy as np

from . import Environment, Goal, Options, Planner, Robot
from .model import MODE_NAMES
from .planner import mode_shares


def main():
    ap = argparse.ArgumentParser(prog="gbm_planner", description=__doc__)
    ap.add_argument("map", help="PNG; row 0 is y = 0, anything but pure white is an obstacle")
    ap.add_argument("--resolution", type=float, default=0.01, help="metres per pixel")
    ap.add_argument("--start", type=float, nargs=3, default=[1, 1, 0], metavar=("X", "Y", "DEG"))
    ap.add_argument("--goal", type=float, nargs="+", default=[15.18, 8.18], metavar="V", help="X Y [DEG]")
    ap.add_argument("--tol", type=float, default=0.0, help="goal radius [m]; 0 = exact")
    ap.add_argument("--no-stop", action="store_true", help="the robot may pass the goal at speed")
    ap.add_argument("--front-end", choices=["lattice", "birrt"], default="lattice")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--thorough", action="store_true", help="try several routes and keep the best (slower)")
    ap.add_argument("--general", action="store_true", help="also use independent front/rear steering angles")
    ap.add_argument("--reverse", action="store_true", help="allow negative wheel speeds")
    ap.add_argument("--kappa-max", type=float, default=Robot.kappa_max)
    ap.add_argument("--clearance", type=float, default=Options.clearance)
    ap.add_argument("--plot", metavar="PNG")
    ap.add_argument("--csv", metavar="FILE", help="sampled pose and wheel commands, every 0.05 s")
    a = ap.parse_args()
    if len(a.goal) not in (2, 3):
        ap.error("--goal takes X Y or X Y DEG")
    robot = Robot(v_min=-Robot.v_max if a.reverse else 0.0, kappa_max=a.kappa_max)
    env = Environment.from_png(a.map, robot, a.resolution)
    goal = Goal(a.goal[0], a.goal[1], np.deg2rad(a.goal[2]) if len(a.goal) == 3 else None, a.tol, stop=not a.no_stop)
    start = [a.start[0], a.start[1], np.deg2rad(a.start[2])]
    plan = Planner(env).plan(start, goal, Options(front_end=a.front_end, seed=a.seed, clearance=a.clearance,
                                                  generalize=a.general, thorough=a.thorough))
    if not plan.success:
        print("FAILED:", plan.message)
        return 1
    t, r = plan.trajectory, plan.report
    print(f"duration {t.duration:.2f} s (lower bound {plan.lower_bound:.2f} s), length {r.length:.2f} m, "
          f"max curvature {r.kappa_max:.2f} 1/m, {len(t.T)} segments")
    print("modes   ", ", ".join(f"{k} {v:.0%}" for k, v in sorted(mode_shares(t).items(), key=lambda q: -q[1])))
    print("time    ", ", ".join(f"{k} {v:.2f} s" for k, v in plan.times.items()))
    if a.csv:
        ts = np.linspace(0, t.duration, int(t.duration / 0.05) + 1)
        w, _ = t.commands(ts)
        k = np.linspace(0, t.duration, len(plan.poses))
        pose = np.stack([np.interp(ts, k, plan.poses[:, i]) for i in range(3)], 1)
        seg = np.minimum(np.searchsorted(np.cumsum(t.T), ts, side="right"), len(t.T) - 1)
        with open(a.csv, "w", newline="") as f:
            out = csv.writer(f)
            out.writerow(["t", "x", "y", "yaw", "steer_front", "steer_rear", "v_front", "v_rear", "mode"])
            for i in range(len(ts)):
                out.writerow([f"{v:.6f}" for v in (ts[i], *pose[i], *w[i])] + [MODE_NAMES[t.modes[seg[i]]]])
    if a.plot:
        from .viz import plot_plan
        plot_plan(env, plan, goal, a.plot)
    return 0


if __name__ == "__main__":
    sys.exit(main())
