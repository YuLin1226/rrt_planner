"""Static figures of a plan (needs matplotlib)."""
from __future__ import annotations

import numpy as np

from .environment import Environment
from .model import GENERAL, MODE_NAMES, Trajectory

INK, MUTED, GRID = "#191919", "#666666", "#e4e4e4"
COLORS = {"crab": "#257de0", "tangential": "#f47230", "differential": "#00b894"}


def _names(traj):
    """Behaviour of each segment; general segments are named after the closest pure mode."""
    out = []
    for k, m in enumerate(traj.modes):
        d = traj.knots[k:k + 2, :2]
        if m == GENERAL:
            same, opposite = np.abs(d[:, 0] - d[:, 1]).sum(), np.abs(d[:, 0] + d[:, 1]).sum()
            out.append("straight" if np.abs(d).max() < 0.02 else "crab" if same < opposite else "tangential")
        else:
            out.append(MODE_NAMES[m])
    return out


def draw_map(ax, env: Environment):
    ax.imshow(np.where(env.occupied, 90, 255), cmap="gray", vmin=0, vmax=255, origin="lower",
              extent=(0, env.width, 0, env.height), interpolation="nearest")
    ax.set_aspect("equal")
    ax.set_xlabel("x [m]")
    ax.set_ylabel("y [m]")


def draw_footprints(ax, poses, robot, every, color=MUTED):
    from matplotlib.collections import PolyCollection
    L, W = robot.length / 2, robot.width / 2
    box = np.array([[L, W], [-L, W], [-L, -W], [L, -W]])
    c, s = np.cos(poses[::every, 2]), np.sin(poses[::every, 2])
    R = np.stack([np.stack([c, s], -1), np.stack([-s, c], -1)], -2)
    ax.add_collection(PolyCollection(box @ R + poses[::every, None, :2], facecolors="none", edgecolors=color,
                                     linewidths=0.6, alpha=0.6))


def draw_path(ax, traj: Trajectory):
    r = traj.rollout(16)
    seen = set()
    for k, name in enumerate(_names(traj)):
        label = name if name in COLORS else "straight / other"
        ax.plot(r.x[0, k], r.y[0, k], lw=2, color=COLORS.get(name, INK), label=None if label in seen else label,
                solid_capstyle="round")
        seen.add(label)


def plot_plan(env: Environment, plan, goal, path, title=""):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    traj = plan.trajectory
    fig = plt.figure(figsize=(11, 10.5), facecolor="white")
    grid = fig.add_gridspec(4, 1, height_ratios=[6, 1.3, 1.3, 1.3], hspace=0.45)
    ax = fig.add_subplot(grid[0])
    draw_map(ax, env)
    draw_footprints(ax, plan.poses, env.robot, max(1, int(round(1.0 / (traj.duration / (len(plan.poses) - 1))))))
    draw_path(ax, traj)
    ax.plot(*traj.pose0[:2], "o", ms=8, color=INK)
    ax.add_patch(plt.Circle((goal.x, goal.y), goal.tol or 0.08, fill=False, color=INK, lw=1.5, ls="--"))
    ax.set_title(f"{title}   {traj.duration:.1f} s, {plan.report.length:.1f} m "
                 f"(lower bound {plan.lower_bound:.1f} s)", loc="left", color=INK)
    ax.set_xlim(0, env.width)
    ax.set_ylim(0, env.height)
    ax.legend(loc="lower right", bbox_to_anchor=(1, 1), ncols=4, fontsize=9, frameon=False)

    t = np.linspace(0, traj.duration, 2000)
    w, rate = traj.commands(t)
    from .model import turn_rate
    turn, speed = turn_rate(w, rate, env.robot.wheelbase)
    kappa = np.where(speed > 0.01, turn / np.maximum(speed, 1e-9), np.nan)
    rows = [("steering [deg]", [("front", np.rad2deg(w[:, 0])), ("rear", np.rad2deg(w[:, 1]))]),
            ("wheel speed [m/s]", [("front", w[:, 2]), ("rear", w[:, 3])]),
            ("path curvature [1/m]", [(None, kappa)])]
    for i, (name, series) in enumerate(rows):
        a = fig.add_subplot(grid[i + 1])
        for j, (label, y) in enumerate(series):
            a.plot(t, y, lw=2 if j == 0 else 1.5, ls="-" if j == 0 else "--", color=("#257de0", "#f47230")[j], label=label)
        a.set_title(name, loc="left", fontsize=10, color=INK)
        a.set_xlim(0, traj.duration)
        a.grid(color=GRID, lw=0.8)
        a.set_axisbelow(True)
        for side in ("top", "right"):
            a.spines[side].set_visible(False)
        if len(series) > 1:
            a.legend(loc="lower right", bbox_to_anchor=(1, 1), ncols=2, fontsize=8, frameon=False)
    a.set_xlabel("time [s]")
    fig.savefig(path, dpi=110, bbox_inches="tight")
    plt.close(fig)
