"""Trajectory optimiser: keeps the paper's polynomials, frees their end points and durations.

The unknowns are the knots (wheel states) and the segment durations. Continuity of wheel states
and rates is built into the parametrisation, so every iterate is a continuous trajectory and the
optimiser never has to "repair" smoothness. It closes the small pose gap left by a
bi-directional search, moves the trajectory off the primitive grid and shortens it.

Method: sequential linear programming with a trust region and an exact L1 penalty. Total time
is linear in the unknowns and so are the actuator limits (peak rate = 2 |change| / duration),
which leaves only clearance, curvature, goal and (in GENERAL mode) wheel speeds to linearise.
A second-order correction re-solves the same LP with the constraint values found at the trial
point; without it the curvature of the goal constraint forces tiny steps.
"""
from __future__ import annotations

import time

import numpy as np
from scipy.optimize import linprog
from scipy.sparse import coo_matrix, csr_matrix, hstack, identity, vstack

from .environment import Environment
from .model import (CRAB, DIFFERENTIAL, GENERAL, SPIN, STATIONARY, STEER, STRAIGHT, TANGENTIAL, Trajectory, rollout)
from .search import Goal, wrap

MIN_SPEED = 0.05  # knots that move in the search result keep moving
GENERAL_LIMIT = np.deg2rad(80)  # V_f / V_r is singular at 90 deg


class Problem:
    def __init__(self, traj: Trajectory, env: Environment, goal: Goal, clearance, steer_weight, generalize,
                 samples=8, t_min=0.4, t_max=4.0):
        self.env, self.goal, self.robot = env, goal, traj.robot
        self.pose0, self.clearance, self.m = np.asarray(traj.pose0, float), clearance, samples
        self.n = n = len(traj.T)
        self.modes = traj.modes.copy()
        if generalize:
            small = np.abs(traj.knots[:, :2]).max(1) < GENERAL_LIMIT - 1e-6
            soft = np.isin(self.modes, (CRAB, TANGENTIAL, STRAIGHT)) & small[:-1] & small[1:]
            self.modes[soft] = GENERAL
        self.steer_weight = steer_weight
        self.nz = 4 * (n + 1) + n
        self._bounds(traj, t_min, t_max)
        self._equalities(traj)
        self._actuators()
        self.moving = ~np.isin(self.modes, STATIONARY)

    def pack(self, traj):
        return np.concatenate([traj.knots.ravel(), traj.T])

    def unpack(self, z):
        k = 4 * (self.n + 1)
        return z[..., :k].reshape(*z.shape[:-1], self.n + 1, 4), z[..., k:]

    def trajectory(self, z):
        K, T = self.unpack(z)
        return Trajectory(self.pose0, K.copy(), T.copy(), self.modes.copy(), self.robot)

    def _bounds(self, traj, t_min, t_max):
        r, K = self.robot, traj.knots
        lo = np.tile([-r.steer_max, -r.steer_max, r.v_min, r.v_min], (self.n + 1, 1))
        hi = np.tile([r.steer_max, r.steer_max, r.v_max, r.v_max], (self.n + 1, 1))
        for k in np.flatnonzero(self.modes == GENERAL):
            lo[k:k + 2, :2], hi[k:k + 2, :2] = -GENERAL_LIMIT, GENERAL_LIMIT
        rest = (np.abs(K[:, 2:]) < 1e-9).all(1)
        for k in range(self.n + 1):
            for c in (2, 3):
                if rest[k]:
                    lo[k, c] = hi[k, c] = 0  # a stop stays a stop
                elif K[k, c] > 1e-9:
                    lo[k, c] = MIN_SPEED
                elif K[k, c] < -1e-9:
                    hi[k, c] = -MIN_SPEED
        lo[0] = hi[0] = K[0]
        self.rest = rest
        self.lo = np.concatenate([lo.ravel(), np.full(self.n, t_min)])
        self.hi = np.concatenate([hi.ravel(), np.maximum(np.full(self.n, t_max), traj.T)])

    def _equalities(self, traj):
        """Mode constraints on the knots at both ends of each segment."""
        rows, rhs = [], []

        def eq(terms, b=0.0):
            row = np.zeros(self.nz)
            for i, c in terms:
                row[i] = c
            rows.append(row)
            rhs.append(b)

        for k, mode in enumerate(self.modes):
            for q in (4 * k, 4 * k + 4):
                if mode not in (DIFFERENTIAL,):
                    eq([(q + 2, 1), (q + 3, -1)])
                if mode == CRAB:
                    eq([(q, 1), (q + 1, -1)])
                elif mode == TANGENTIAL:
                    eq([(q, 1), (q + 1, 1)])
                elif mode == STRAIGHT:
                    eq([(q, 1)]); eq([(q + 1, 1)])
                elif mode in (SPIN, DIFFERENTIAL):
                    for c in (0, 1):
                        eq([(q + c, 1)], traj.knots[q // 4, c])
            if mode != STEER and self.rest[k] != self.rest[k + 1]:
                # No steering while pulling away or stopping: the curvature would be unbounded.
                for c in (0, 1):
                    eq([(4 * k + c, 1), (4 * k + 4 + c, -1)])
        A, b = np.array(rows), np.array(rhs)
        _, first = np.unique(np.column_stack([A, b]), axis=0, return_index=True)
        self.A_eq, self.b_eq = csr_matrix(A[first]), b[first]

    def _actuators(self):
        """|change| <= rate * T / 2 per wheel signal, plus epigraph rows for the steering cost."""
        n, r = self.n, self.robot
        I, J, V = [], [], []
        row = 0
        for k in range(n):
            for c, lim in enumerate((r.steer_rate, r.steer_rate, r.accel, r.accel)):
                for s in (1, -1):
                    I += [row] * 3; J += [4 * k + 4 + c, 4 * k + c, 4 * (n + 1) + k]; V += [s, -s, -lim / 2]
                    row += 1
        self.A_act = coo_matrix((V, (I, J)), shape=(row, self.nz)).tocsr()
        I, J, V = [], [], []
        for k in range(n):
            for c in (0, 1):
                for h, s in enumerate((1, -1)):
                    q = 4 * k + 2 * c + h
                    I += [q] * 2; J += [4 * k + 4 + c, 4 * k + c]; V += [s, -s]
        self.A_abs = coo_matrix((V, (I, J)), shape=(4 * n, self.nz)).tocsr()
        self.abs_of = coo_matrix((-np.ones(4 * n), (np.arange(4 * n), np.repeat(np.arange(2 * n), 2)))).tocsr()

    def roll(self, Z):
        K, T = self.unpack(Z)
        return rollout(K, T, self.modes, self.pose0, self.robot, self.m)

    def objective(self, z):
        K, T = self.unpack(z)
        return T.sum() + self.steer_weight * np.abs(np.diff(K[:, :2], axis=0)).sum()

    # Every group below returns g(z) <= 0 in comparable units (metres, or scaled to them).
    def smooth_constraints(self, R):
        """Goal, curvature and wheel limits for a batch of roll-outs -> [B, rows]."""
        B, r, g = R.x.shape[0], self.robot, self.goal
        ex, ey, eyaw = R.x[:, -1, -1] - g.x, R.y[:, -1, -1] - g.y, R.yaw[:, -1, -1]
        out = []
        if g.tol > 0:
            out.append((np.hypot(ex, ey) - g.tol + 1e-3)[:, None])
        else:
            out.append(np.stack([ex, -ex, ey, -ey], 1))
        if g.yaw is not None:
            e = wrap(eyaw - g.yaw)
            out.append(np.stack([e - g.yaw_tol, -e - g.yaw_tol], 1))
        mv = self.moving
        bound = 0.98 * r.kappa_max * R.speed[:, mv]
        out.append(0.3 * (np.abs(R.turn[:, mv]) - bound).reshape(B, -1))
        gen = self.modes == GENERAL
        if gen.any():
            w, d = R.wheels[:, gen, :, 2:], R.rates[:, gen, :, 2:]
            out.append((w - r.v_max).reshape(B, -1))
            out.append((np.maximum(r.v_min, 0) - w).reshape(B, -1) if r.v_min >= 0 else (r.v_min - w).reshape(B, -1))
            out.append((np.abs(d) - r.accel).reshape(B, -1))
        return np.concatenate(out, 1)

    def clearances(self, x, y, yaw):
        """Clearance of every cover disc, [poses, discs]; +inf where a pose is clearly free."""
        out = np.full((len(x), len(self.env.cover)), np.inf)
        near = self.env.distance(x, y) < self.env.r_out + self.clearance + 0.15
        if near.any():
            X, Y = self.env.cover_points(x[near], y[near], yaw[near])
            out[near] = self.env.distance_grad(X, Y)[0] - self.env.cover_r
        return out

    def violation(self, z):
        R = self.roll(z[None])
        c = self.clearances(R.x[0, :, 1:].ravel(), R.y[0, :, 1:].ravel(), R.yaw[0, :, 1:].ravel())
        return np.concatenate([np.maximum(self.smooth_constraints(R)[0], 0), np.maximum(self.clearance - c.min(1), 0)])


def _linearise(p: Problem, z, eps=1e-5):
    """Near-active nonlinear constraints at z: values, Jacobian (batched forward differences) and
    a function that evaluates the same rows at another point."""
    R = p.roll(np.vstack([z, z + eps * np.eye(p.nz)]))
    g = p.smooth_constraints(R)
    g0, J = g[0], (g[1:] - g[0]).T / eps
    use = g0 > -0.12  # far from active: cannot become active within one trust region
    g0, J = g0[use], J[use]

    xs, ys, ths = (a[:, :, 1:].reshape(p.nz + 1, -1) for a in (R.x, R.y, R.yaw))
    x, y, th = xs[0], ys[0], ths[0]
    c = p.clearances(x, y, th)
    # The tightest disc of each quarter of the footprint, so both walls of a corridor are seen.
    px, py = p.env.cover[:, 0], p.env.cover[:, 1]
    quarter = (px > 0) * 2 + (py > 0)
    pose, disc = [], []
    for q in range(4):
        ids = np.flatnonzero(quarter == q)
        b = ids[c[:, ids].argmin(1)]
        act = np.flatnonzero(c[np.arange(len(x)), b] < p.clearance + 0.12)
        pose.append(act); disc.append(b[act])
    pose, disc = np.concatenate(pose), np.concatenate(disc)
    Jc = np.zeros((0, p.nz))
    if len(pose):
        cs, sn = np.cos(th[pose]), np.sin(th[pose])
        rx, ry = cs * px[disc] - sn * py[disc], sn * px[disc] + cs * py[disc]
        _, gx, gy = p.env.distance_grad(x[pose] + rx, y[pose] + ry)
        dx, dy, dth = ((a[1:][:, pose] - a[0, pose]) / eps for a in (xs, ys, ths))
        Jc = -(gx * (dx - ry * dth) + gy * (dy + rx * dth)).T

    def values(z):
        R = p.roll(z[None])
        x, y, th = (a[0, :, 1:].ravel()[pose] for a in (R.x, R.y, R.yaw))
        cs, sn = np.cos(th), np.sin(th)
        d = p.env.distance_grad(x + cs * px[disc] - sn * py[disc], y + sn * px[disc] + cs * py[disc])[0]
        return np.concatenate([p.smooth_constraints(R)[0, use], p.clearance - d + p.env.cover_r[disc]])

    return np.concatenate([g0, p.clearance - c[pose, disc]]), np.vstack([J, Jc]), values


def optimize(traj: Trajectory, env: Environment, goal: Goal, clearance=0.02, steer_weight=0.1, generalize=True,
             max_iter=40, time_limit=10.0, penalty=100.0, tol=0.01):
    """Returns (trajectory, info). info['violation'] is the largest remaining constraint violation."""
    t0 = time.perf_counter()
    p = Problem(traj, env, goal, clearance, steer_weight, generalize)
    z = p.pack(traj)
    n, nz = p.n, p.nz
    box = np.concatenate([np.tile([0.2, 0.2, 0.06, 0.06], n + 1), np.full(n, 0.5)])
    rho, history = 1.0, []
    viol = p.violation(z)
    merit = p.objective(z) + penalty * viol.sum()
    small = 0
    lin = None
    for it in range(max_iter):
        if time.perf_counter() - t0 > time_limit or rho < 1e-3:
            break
        if lin is None:
            lin = _linearise(p, z)
        g, J, values = lin
        ns = len(g)
        # Unknowns: z_new, |steering change| (2n), one slack per nonlinear row.
        cost = np.concatenate([np.zeros(4 * (n + 1)), np.ones(n), np.full(2 * n, steer_weight), np.full(ns, penalty)])
        A = vstack([
            hstack([p.A_act, csr_matrix((p.A_act.shape[0], 2 * n + ns))]),
            hstack([p.A_abs, p.abs_of, csr_matrix((4 * n, ns))]),
            hstack([csr_matrix(J), csr_matrix((ns, 2 * n)), -identity(ns)]),
        ], format="csr")
        lo = np.concatenate([np.maximum(p.lo, np.minimum(z - rho * box, p.hi)), np.zeros(2 * n + ns)])
        hi = np.concatenate([np.minimum(p.hi, np.maximum(z + rho * box, p.lo)), np.full(2 * n + ns, np.inf)])
        A_eq = hstack([p.A_eq, csr_matrix((p.A_eq.shape[0], 2 * n + ns))])
        bounds = np.column_stack([lo, hi])

        def attempt(rhs):
            res = linprog(cost, A_ub=A, b_ub=np.concatenate([np.zeros(p.A_act.shape[0] + 4 * n), rhs]), A_eq=A_eq,
                          b_eq=p.b_eq, bounds=bounds, method="highs")
            if res.status != 0:
                return None
            q = res.x[:nz]
            v = p.violation(q)
            return q, v, p.objective(q) + penalty * v.sum(), merit - res.fun

        trial = attempt(J @ z - g)
        if trial is None:
            rho *= 0.5
            continue
        predicted = trial[3]
        for _ in range(2):
            if merit - trial[2] > 0.5 * predicted:
                break
            better = attempt(J @ trial[0] - values(trial[0]))
            if better is None or better[2] >= trial[2]:
                break
            trial = better
        z_new, v_new, m_new, _ = trial
        actual = merit - m_new
        if actual > 0.1 * predicted and actual > 0:
            z, viol, merit, lin = z_new, v_new, m_new, None
            rho = min(rho * (1.6 if actual > 0.6 * predicted else 1.0), 3.0)
            small = small + 1 if actual < tol else 0
            history.append(merit)
        else:
            rho *= 0.35
        if small >= 2 or predicted < tol * 0.2:
            break
    return p.trajectory(z), dict(iterations=it + 1, violation=float(viol.max(initial=0)), merit=merit,
                                 time=time.perf_counter() - t0, history=history)
