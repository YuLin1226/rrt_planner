"""Generalized bicycle model (GBM), wheel-state knots and trajectory roll-out.

A trajectory is a chain of segments between *knots*. A knot is a wheel state

    K = (delta_f, delta_r, a, b)      a, b: speed of the front / rear wheel

and between two knots every component follows the paper's pair of second-order polynomials
(Eq. 23), i.e. K(t) = K0 + sigma(t/T) * (K1 - K0) with

    sigma(u) = 2u^2  (u < 1/2),   1 - 2(1-u)^2  (u >= 1/2).

sigma' vanishes at both ends, so any two segments that share a knot join with continuous wheel
states *and* rates. That is the paper's G2 condition, and it makes a knot a complete
description of the robot's wheel state: segments can be chained, reversed and re-timed freely.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

# Modes. STEER and SPIN keep the body centre still, so path curvature is not defined there.
CRAB, TANGENTIAL, STRAIGHT, DIFFERENTIAL, SPIN, STEER, GENERAL = range(7)
MODE_NAMES = ["crab", "tangential", "straight", "differential", "spin", "steer", "general"]
STATIONARY = (SPIN, STEER)


@dataclass(frozen=True)
class Robot:
    """Defaults are the robot of the paper's case studies."""

    length: float = 1.0
    width: float = 0.6
    wheelbase: float = 0.8
    v_max: float = 0.3
    v_min: float = 0.0  # set to -v_max to allow reversing
    accel: float = 0.15
    steer_max: float = np.pi / 2
    steer_rate: float = np.pi / 4
    kappa_max: float = 5.0  # bound on path curvature [1/m]; G2 alone does not bound it


def profile(u):
    """sigma(u) and its derivative."""
    first = u < 0.5
    return (np.where(first, 2 * u**2, 1 - 2 * (1 - u) ** 2),
            np.where(first, 4 * u, 4 * (1 - u)))


@dataclass
class Rollout:
    """Samples of a batch of trajectories; arrays are [batch, segment, sample]."""

    x: np.ndarray
    y: np.ndarray
    yaw: np.ndarray
    wheels: np.ndarray  # [..., 4] = delta_f, delta_r, V_f, V_r
    rates: np.ndarray  # [..., 4], time derivative of `wheels`
    speed: np.ndarray  # speed of the body centre
    turn: np.ndarray  # rotation rate of the velocity direction = curvature * speed


def wheel_states(K, T, modes, u):
    """Wheel states and rates on the normalised times `u`; K [B,n+1,4], T [B,n]."""
    s, ds = profile(u)
    K0, dK = K[:, :-1, None, :], np.diff(K, axis=1)[:, :, None, :]
    w = K0 + s[:, None] * dK
    r = ds[:, None] * dK / T[:, :, None, None]
    g = np.flatnonzero(np.asarray(modes) == GENERAL)
    if len(g):
        # General Ackermann steering (paper Eq. 4): V_f cos(delta_f) = V_r cos(delta_r).
        # Both speeds follow from one scalar V (their RMS), which equals V_f = V_r whenever
        # |delta_f| = |delta_r|; crab and tangential mode are therefore slices of this mode.
        df, dr, V = w[:, g, :, 0], w[:, g, :, 1], w[:, g, :, 2]
        rf, rr, rV = r[:, g, :, 0], r[:, g, :, 1], r[:, g, :, 2]
        cf, cr = np.cos(df), np.cos(dr)
        dcf, dcr = -np.sin(df) * rf, -np.sin(dr) * rr
        N = np.sqrt((cf**2 + cr**2) / 2)
        dN = (cf * dcf + cr * dcr) / (2 * N)
        w[:, g, :, 2], w[:, g, :, 3] = V * cr / N, V * cf / N
        r[:, g, :, 2] = rV * cr / N + V * (dcr * N - cr * dN) / N**2
        r[:, g, :, 3] = rV * cf / N + V * (dcf * N - cf * dN) / N**2
    return w, r


def body_velocity(w, wheelbase):
    """Inverse kinematics (paper Eq. 9)."""
    fx, fy = w[..., 2] * np.cos(w[..., 0]), w[..., 2] * np.sin(w[..., 0])
    rx, ry = w[..., 3] * np.cos(w[..., 1]), w[..., 3] * np.sin(w[..., 1])
    return (fx + rx) / 2, (fy + ry) / 2, (fy - ry) / wheelbase


def turn_rate(w, r, wheelbase):
    """Rotation rate of the velocity vector in the world frame, and the speed.

    Equals curvature * speed (paper Eq. 14), but stays finite as the speed tends to zero.
    """
    vx, vy, om = body_velocity(w, wheelbase)
    cf, sf, cr, sr = np.cos(w[..., 0]), np.sin(w[..., 0]), np.cos(w[..., 1]), np.sin(w[..., 1])
    Vf, Vr = w[..., 2], w[..., 3]
    ax = (r[..., 2] * cf - Vf * r[..., 0] * sf + r[..., 3] * cr - Vr * r[..., 1] * sr) / 2
    ay = (r[..., 2] * sf + Vf * r[..., 0] * cf + r[..., 3] * sr + Vr * r[..., 1] * cr) / 2
    v2 = vx**2 + vy**2
    ok = v2 > 1e-12
    return om + np.where(ok, (vx * ay - vy * ax) / np.where(ok, v2, 1), 0), np.sqrt(v2)


def rollout(K, T, modes, pose0, robot: Robot, m: int = 8) -> Rollout:
    """Integrate a batch of trajectories, m steps per segment, 4th-order accurate.

    The body velocity depends on time only, so the pose is a plain quadrature: no ODE solver
    is needed and the whole batch is integrated with cumulative sums.
    """
    K, T = np.asarray(K, float), np.asarray(T, float)
    B, n = T.shape
    w, r = wheel_states(K, T, modes, np.linspace(0, 1, 2 * m + 1))
    vx, vy, om = body_velocity(w, robot.wheelbase)
    h = (T / m)[:, :, None]
    o0, o1, o2 = om[..., :-1:2], om[..., 1::2], om[..., 2::2]
    yaw0, _ = _chain(pose0[2], h * (o0 + 4 * o1 + o2) / 6, B, n, m)
    th = np.empty_like(om)
    th[..., ::2] = yaw0
    th[..., 1::2] = yaw0[..., :-1] + h * (5 * o0 + 8 * o1 - o2) / 24
    c, s = np.cos(th), np.sin(th)
    out = []
    for p0, f in ((pose0[0], vx * c - vy * s), (pose0[1], vx * s + vy * c)):
        out.append(_chain(p0, h * (f[..., :-1:2] + 4 * f[..., 1::2] + f[..., 2::2]) / 6, B, n, m)[0])
    w, r = w[..., ::2, :], r[..., ::2, :]
    turn, speed = turn_rate(w, r, robot.wheelbase)
    return Rollout(out[0], out[1], yaw0, w, r, speed, turn)


def _chain(start, inc, B, n, m):
    flat = np.concatenate([np.zeros((B, 1)), np.cumsum(inc.reshape(B, n * m), axis=1)], axis=1) + start
    idx = np.arange(n)[:, None] * m + np.arange(m + 1)
    return flat[:, idx], flat[:, -1]


@dataclass
class Trajectory:
    pose0: np.ndarray
    knots: np.ndarray  # [n+1, 4]
    T: np.ndarray  # [n]
    modes: np.ndarray  # [n]
    robot: Robot = field(default_factory=Robot)

    @property
    def duration(self):
        return float(np.sum(self.T))

    def rollout(self, m=8) -> Rollout:
        return rollout(self.knots[None], self.T[None], self.modes, self.pose0, self.robot, m)

    def end_pose(self):
        r = self.rollout()
        return np.array([r.x[0, -1, -1], r.y[0, -1, -1], r.yaw[0, -1, -1]])

    def commands(self, t):
        """Wheel commands (delta_f, delta_r, V_f, V_r) and their rates at times t."""
        t = np.clip(np.atleast_1d(np.asarray(t, float)), 0, self.duration)
        ends = np.cumsum(self.T)
        seg = np.minimum(np.searchsorted(ends, t, side="right"), len(self.T) - 1)
        w, r = np.empty((len(t), 4)), np.empty((len(t), 4))
        for k in np.unique(seg):
            i = seg == k
            u = np.clip((t[i] - (ends[k] - self.T[k])) / self.T[k], 0, 1)
            wk, rk = wheel_states(self.knots[None, k:k + 2], self.T[None, k:k + 1], self.modes[k:k + 1], u)
            w[i], r[i] = wk[0, 0], rk[0, 0]
        return w, r

    def polynomials(self):
        """Paper-style (a, b, c) coefficients, [n, 2 halves, 4 signals, 3].

        In GENERAL segments the speed columns hold the common scalar V, not V_f and V_r.
        """
        K0, D, h = self.knots[:-1], np.diff(self.knots, axis=0), self.T[:, None] / 2
        a = D / (2 * h**2)
        first = np.stack([a, 0 * a, K0], -1)
        second = np.stack([-a, D / h, K0 + D / 2], -1)
        return np.stack([first, second], 1)
