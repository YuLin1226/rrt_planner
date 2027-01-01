"""Motion-primitive library: the paper's node expansion, computed once.

Because every segment starts and ends with zero steering/acceleration rate, the motion between
two wheel states depends only on those two states, never on the history. Relative to the
segment's start pose it is a fixed curve, so the whole expansion step becomes a table look-up
followed by a rigid transform. The same table read backwards gives exact *backward* expansion
(which wheel states lead into this one?), i.e. what a bi-directional search needs.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .model import CRAB, DIFFERENTIAL, SPIN, STEER, STRAIGHT, TANGENTIAL, Robot, rollout


@dataclass
class Fan:
    """All primitives leaving (or entering) one wheel state, stacked."""

    prim: np.ndarray  # primitive ids
    other: np.ndarray  # wheel-state id at the far end
    cost: np.ndarray
    poses: np.ndarray  # [n, samples, 3] relative to the near end, near end first


class PrimitiveLibrary:
    def __init__(self, robot: Robot, T=2.0, steer_step=np.deg2rad(11.25), speed_levels=2, samples=8,
                 steer_weight=0.3, switch_cost=0.3, modes=(CRAB, TANGENTIAL, DIFFERENTIAL)):
        """`speed_levels` forward levels above zero; `steer_weight` in s/rad of wheel steering."""
        self.robot, self.T = robot, T
        nd = int(round(robot.steer_max / steer_step))
        step = robot.steer_max / nd
        dv = robot.v_max / speed_levels
        lo = -int(round(-robot.v_min / dv))
        reach_d = int(robot.steer_rate * T / 2 / step + 1e-9)
        reach_v = int(robot.accel * T / 2 / dv + 1e-9)
        if reach_d < 1 or reach_v < 1:
            raise ValueError("T too short for the chosen steering / speed grid")

        states = set()
        for v in range(lo, speed_levels + 1):
            for d in range(-nd, nd + 1):
                if CRAB in modes:
                    states.add((d, d, v, v))
                if TANGENTIAL in modes:
                    states.add((d, -d, v, v))
            if DIFFERENTIAL in modes:
                for w in range(lo, speed_levels + 1):
                    states.update([(nd, nd, v, w), (-nd, -nd, v, w)])
        # A spin (tangential at 90 deg) needs both wheels to stop first, see `_classify`.
        self.states = sorted(states)
        self.index = {s: i for i, s in enumerate(self.states)}
        self.wheel = np.array(self.states, float) * [step, step, dv, dv]

        src, dst, mode = [], [], []
        for i, p in enumerate(self.states):
            for j, q in enumerate(self.states):
                if max(abs(p[0] - q[0]), abs(p[1] - q[1])) > reach_d or max(abs(p[2] - q[2]), abs(p[3] - q[3])) > reach_v:
                    continue
                m = self._classify(p, q, nd)
                if m is not None:
                    src.append(i); dst.append(j); mode.append(m)
        src, dst, mode = map(np.array, (src, dst, mode))

        poses = np.empty((len(src), samples + 1, 3))
        keep = np.ones(len(src), bool)
        for m in np.unique(mode):
            k = np.flatnonzero(mode == m)
            r = rollout(np.stack([self.wheel[src[k]], self.wheel[dst[k]]], 1), np.full((len(k), 1), T), [m],
                        (0, 0, 0), robot, samples)
            poses[k] = np.stack([r.x[:, 0], r.y[:, 0], r.yaw[:, 0]], -1)
            if m not in (SPIN, STEER):
                keep[k] = (np.abs(r.turn[:, 0]) <= robot.kappa_max * r.speed[:, 0] + 1e-6).all(1)
        self.src, self.dst, self.mode, poses = src[keep], dst[keep], mode[keep], poses[keep]
        travel = np.abs(self.wheel[self.dst, :2] - self.wheel[self.src, :2]).sum(1)
        stop = (self.wheel[self.dst, 2:] == 0).all(1) & ~(self.wheel[self.src, 2:] == 0).all(1)
        self.cost = T + steer_weight * travel + switch_cost * stop
        rev = self._relative_to_end(poses)
        self.out = [self._fan(np.flatnonzero(self.src == i), self.dst, poses) for i in range(len(self.states))]
        self.into = [self._fan(np.flatnonzero(self.dst == i), self.src, rev) for i in range(len(self.states))]

    @staticmethod
    def _classify(p, q, nd):
        """Mode of the segment p -> q, or None when no mode (or no bounded curvature) allows it."""
        rest_p, rest_q = p[2] == p[3] == 0, q[2] == q[3] == 0
        steers = p[:2] != q[:2]
        if rest_p and rest_q:
            # Standing still: the wheels may turn on the spot, independently.
            return STEER if steers else None
        if steers and (rest_p or rest_q):
            # Steering while the speed tends to zero sends the curvature to infinity. The
            # polynomials would still be C1, so this case needs an explicit rule.
            return None
        if p[2] * q[2] < 0 or p[3] * q[3] < 0:
            return None
        same_speed = p[2] == p[3] and q[2] == q[3]
        if not steers and p[0] == -p[1] and abs(p[0]) == nd:
            return SPIN if same_speed else None
        if same_speed and p[0] == p[1] == q[0] == q[1] == 0:
            return STRAIGHT
        if same_speed and p[0] == p[1] and q[0] == q[1]:
            return CRAB
        if same_speed and p[0] == -p[1] and q[0] == -q[1]:
            return None if abs(p[0]) == nd or abs(q[0]) == nd else TANGENTIAL
        if not steers and p[0] == p[1] and abs(p[0]) == nd:
            return DIFFERENTIAL
        return None

    @staticmethod
    def _relative_to_end(poses):
        end = poses[:, -1:, :]
        c, s = np.cos(end[..., 2]), np.sin(end[..., 2])
        dx, dy = poses[..., 0] - end[..., 0], poses[..., 1] - end[..., 1]
        out = np.stack([c * dx + s * dy, -s * dx + c * dy, poses[..., 2] - end[..., 2]], -1)
        return out[:, ::-1]

    def _fan(self, k, far, poses):
        return Fan(k, far[k], self.cost[k], poses[k])


def transform(pose, rel):
    """Place relative poses [..., 3] at `pose` [..., 3] (broadcasting)."""
    c, s = np.cos(pose[..., 2]), np.sin(pose[..., 2])
    return np.stack([pose[..., 0] + c * rel[..., 0] - s * rel[..., 1],
                     pose[..., 1] + s * rel[..., 0] + c * rel[..., 1],
                     pose[..., 2] + rel[..., 2]], -1)
