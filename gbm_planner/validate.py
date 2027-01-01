"""Independent trajectory checker.

Takes nothing from a planner but the start pose and the wheel commands over time. It replays
them on a fine time grid and rasterises the footprint on the original map, so it shares neither
the integrator nor the collision test with the planner it judges.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

import cv2
import numpy as np

from .model import Robot


@dataclass
class Report:
    duration: float
    length: float
    end_x: float
    end_y: float
    end_yaw: float
    collision_time: float  # seconds spent in collision
    max_penetration_px: int  # obstacle pixels under the footprint, worst pose
    kappa_max: float  # max |curvature| while moving
    stops: int  # standstills of the body centre between start and end
    steer_jump: float  # largest discontinuity of a steering angle [rad]
    rate_jump: float  # largest discontinuity of a steering rate [rad/s]
    slip: float  # largest violation of V_f cos(df) = V_r cos(dr) [m/s]
    v_peak: float
    accel_peak: float
    steer_rate_peak: float
    steer_travel: float  # total |steering| of both wheels [rad]

    def as_dict(self):
        return asdict(self)

    def problems(self, robot: Robot, tol=1e-3):
        out = []
        if self.collision_time > 0:
            out.append(f"collision for {self.collision_time:.2f}s")
        if self.steer_jump > 0.02 or self.rate_jump > 0.05:
            out.append("discontinuous steering")
        if self.v_peak > max(robot.v_max, -robot.v_min) + tol:
            out.append("wheel speed limit")
        if self.accel_peak > robot.accel * 1.02 + tol:
            out.append("wheel acceleration limit")
        if self.steer_rate_peak > robot.steer_rate * 1.02 + tol:
            out.append("steering rate limit")
        if self.slip > tol:
            out.append("wheel slip")
        if self.kappa_max > robot.kappa_max * 1.05:
            out.append("curvature limit")
        return out


def replay(pose0, w, dt, wheelbase):
    """Explicit-midpoint replay of commands given at times 0, dt/2, dt, ..."""
    vf, vr = w[:, 2], w[:, 3]
    vx = (vf * np.cos(w[:, 0]) + vr * np.cos(w[:, 1])) / 2
    vy = (vf * np.sin(w[:, 0]) + vr * np.sin(w[:, 1])) / 2
    om = (vf * np.sin(w[:, 0]) - vr * np.sin(w[:, 1])) / wheelbase
    x, y, th = map(float, pose0)
    out = [(x, y, th)]
    for i in range(0, len(w) - 2, 2):
        mid = th + om[i] * dt / 2
        x += dt * (vx[i + 1] * np.cos(mid) - vy[i + 1] * np.sin(mid))
        y += dt * (vx[i + 1] * np.sin(mid) + vy[i + 1] * np.cos(mid))
        th += dt * om[i + 1]
        out.append((x, y, th))
    return np.array(out), vx[::2], vy[::2], om[::2]


def footprint_hits(occupied, res, poses, robot: Robot):
    """Solid pixels under the footprint for each pose; outside the map is solid."""
    pad = int(np.ceil(1.0 / res))
    occ = np.pad(occupied, pad, constant_values=True).astype(np.uint8)
    L, W = robot.length / 2, robot.width / 2
    corners = np.array([[L, W], [-L, W], [-L, -W], [L, -W]])
    hits = np.zeros(len(poses), int)
    for k, (x, y, th) in enumerate(poses):
        c, s = np.cos(th), np.sin(th)
        p = np.rint((corners @ np.array([[c, s], [-s, c]]) + [x, y]) / res).astype(np.int32) + pad
        lo, hi = p.min(0), p.max(0) + 1
        if (lo < 0).any() or hi[0] > occ.shape[1] or hi[1] > occ.shape[0]:
            hits[k] = 10**6
            continue
        local = occ[lo[1]:hi[1], lo[0]:hi[0]]
        if local.any():
            mask = np.zeros_like(local)
            cv2.fillConvexPoly(mask, p - lo, 1)
            hits[k] = int((local & mask).sum())
    return hits


def validate(pose0, commands, duration, occupied, res, robot: Robot, dt=0.02):
    """`commands(t)` -> array [len(t), 4] of delta_f, delta_r, V_f, V_r."""
    n = max(2, int(np.ceil(duration / dt)))
    dt = duration / n
    t = np.linspace(0, duration, 2 * n + 1)
    w = commands(t)
    poses, vx, vy, om = replay(pose0, w, dt, robot.wheelbase)
    speed = np.hypot(vx, vy)
    hits = footprint_hits(occupied, res, poses, robot)
    tt = t[::2]
    moving = speed > 0.01
    heading = np.unwrap(np.arctan2(vy, vx)) + poses[:, 2]
    turn = np.gradient(heading, tt)
    inner = moving.copy()
    inner[1:] &= moving[:-1]
    inner[:-1] &= moving[1:]
    still = np.flatnonzero(speed < 1e-3)
    runs = np.split(still, np.flatnonzero(np.diff(still) > 1) + 1) if len(still) else []
    stops = sum(1 for r in runs if r[0] > 0 and r[-1] < n)
    step = np.diff(w, axis=0)
    rate = step / (dt / 2)
    steer_rate = rate[:, :2]
    jump = float(np.abs(step[:, :2]).max())
    return poses, Report(
        duration=float(duration), length=float(np.sum(np.hypot(*np.diff(poses[:, :2], axis=0).T))),
        end_x=float(poses[-1, 0]), end_y=float(poses[-1, 1]), end_yaw=float(poses[-1, 2]),
        collision_time=float((hits > 0).sum() * dt), max_penetration_px=int(hits.max()),
        kappa_max=float(np.max(np.abs(turn[inner]) / speed[inner], initial=0)), stops=stops,
        steer_jump=jump, rate_jump=float(np.abs(np.diff(steer_rate, axis=0)).max()),
        slip=float(np.abs(w[:, 2] * np.cos(w[:, 0]) - w[:, 3] * np.cos(w[:, 1])).max()),
        v_peak=float(np.abs(w[:, 2:]).max()), accel_peak=float(np.abs(rate[:, 2:]).max()),
        steer_rate_peak=float(np.abs(steer_rate).max()), steer_travel=float(np.abs(step[:, :2]).sum()))
