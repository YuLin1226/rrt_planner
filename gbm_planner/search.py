"""Two front ends over the same primitives: bi-directional RRT and best-first lattice search."""
from __future__ import annotations

import heapq
import time
from dataclasses import dataclass

import numpy as np
from scipy.spatial import cKDTree

from .environment import Environment
from .primitives import PrimitiveLibrary, transform


def wrap(a):
    return (np.asarray(a) + np.pi) % (2 * np.pi) - np.pi


@dataclass
class Goal:
    x: float
    y: float
    yaw: float | None = None  # None: any heading
    tol: float = 0.0  # position tolerance [m]
    yaw_tol: float = 0.0
    stop: bool = True  # arrive at standstill

    def reached(self, poses, slack=0.0, yaw_slack=0.0):
        ok = np.hypot(poses[..., 0] - self.x, poses[..., 1] - self.y) <= self.tol + slack
        if self.yaw is not None:
            ok = ok & (np.abs(wrap(poses[..., 2] - self.yaw)) <= self.yaw_tol + yaw_slack)
        return ok


@dataclass
class SearchResult:
    states: list | None  # wheel-state ids along the path
    prims: list | None
    nodes: int
    time: float


class Tree:
    """Growable arrays of nodes. Costs accumulate from the root."""

    def __init__(self, cap=4096):
        self.pose, self.wheel = np.empty((cap, 3)), np.empty(cap, int)
        self.parent, self.prim, self.g = np.empty(cap, int), np.empty(cap, int), np.empty(cap)
        self.n = 0

    def add(self, pose, wheel, parent, prim, g):
        k = len(wheel)
        while self.n + k > len(self.wheel):
            for name in ("pose", "wheel", "parent", "prim", "g"):
                a = getattr(self, name)
                setattr(self, name, np.concatenate([a, np.empty_like(a)]))
        s = slice(self.n, self.n + k)
        self.pose[s], self.wheel[s], self.parent[s], self.prim[s], self.g[s] = pose, wheel, parent, prim, g
        self.n += k
        return np.arange(s.start, s.stop)

    def chain(self, i):
        out = []
        while i >= 0:
            out.append(i)
            i = self.parent[i]
        return out


class Cells:
    """Duplicate detection: poses stay continuous, cells decide which nodes count as the same."""

    def __init__(self, xy, yaw):
        self.xy, self.n_yaw = xy, max(1, int(round(2 * np.pi / yaw)))

    def keys(self, pose, wheel):
        q = np.rint(np.stack([pose[:, 0] / self.xy, pose[:, 1] / self.xy, pose[:, 2] * self.n_yaw / (2 * np.pi)], 1))
        q = q.astype(np.int64)
        return (((q[:, 0] + 50) * 20000 + q[:, 1] + 50) * 1000 + q[:, 2] % self.n_yaw) * 1000 + wheel


def goal_roots(env, lib, goal, rng=None, count=16):
    """Poses and wheel states in the goal region, used to start a search backwards in time."""
    yaws = [goal.yaw] if goal.yaw is not None else np.linspace(-np.pi, np.pi, 16, endpoint=False)
    spots = [(0.0, 0.0)]
    if goal.tol > 0:
        spots += [(r * goal.tol * np.cos(a), r * goal.tol * np.sin(a))
                  for r in (0.4, 0.7, 0.95) for a in np.linspace(0, 2 * np.pi, 12, endpoint=False)]
    poses = np.array([(goal.x + dx, goal.y + dy, yaw) for dx, dy in spots for yaw in yaws])
    poses = poses[env.collision_free(poses[:, 0], poses[:, 1], poses[:, 2])]
    if rng is not None:
        poses = poses[rng.permutation(len(poses))[:count]]
    rest = (lib.wheel[:, 2:] == 0).all(1)
    ahead = (lib.wheel[:, :2] == 0).all(1)
    wheels = np.flatnonzero(ahead & (rest if goal.stop else lib.wheel[:, 2] == lib.wheel[:, 2].max()))
    return poses, wheels


class Funnel:
    """Uniform-cost search backwards from the goal, queried by nearest neighbour.

    A goal with a heading or a standstill needs a closing manoeuvre that a distance heuristic
    cannot see. The funnel holds those manoeuvres. It serves two purposes: a forward node close
    to a funnel node with the *same wheel state* is a complete solution up to a small pose gap,
    and states far from every funnel node are at least about `radius` seconds from the goal,
    which keeps A* from flooding the goal's surroundings.
    """

    GAP = 0.3  # largest pose gap handed to the optimiser [m]
    YAW = 0.9  # metres per radian in the gap metric: 0.3 m ~ 19 deg

    def __init__(self, env, lib, goal, cells: Cells, max_nodes=12000, batch=32):
        tree, closed, self.radius = Tree(), set(), 0.0
        poses, wheels = goal_roots(env, lib, goal)
        heap = []
        for w in wheels if len(poses) else []:
            heap += [(0.0, int(i)) for i in tree.add(poses, np.full(len(poses), w), -1, -1, 0.0)]
        while heap and tree.n < max_nodes:
            pick = []
            while heap and len(pick) < batch:
                _, i = heapq.heappop(heap)
                k = int(cells.keys(tree.pose[i:i + 1], tree.wheel[i:i + 1])[0])
                if k not in closed:
                    closed.add(k)
                    pick.append(i)
                    self.radius = float(tree.g[i])
            if pick:
                for i in _expand(env, lib.into, tree, pick, cells, lambda k: k not in closed)[0].tolist():
                    heapq.heappush(heap, (tree.g[i], i))
        self.tree, self.v = tree, lib.robot.v_max
        self.kd = cKDTree(self._features(tree.pose[:tree.n], tree.wheel[:tree.n])) if tree.n else None

    def _features(self, pose, wheel):
        return np.stack([pose[:, 0], pose[:, 1], self.YAW * np.cos(pose[:, 2]), self.YAW * np.sin(pose[:, 2]),
                         10.0 * wheel], 1)

    def query(self, pose, wheel, k=6):
        """Cheapest funnel node within the gap (or -1) and the cost-to-go through it."""
        if self.kd is None:
            return np.full(len(pose), -1), np.full(len(pose), np.inf)
        d, j = self.kd.query(self._features(pose, wheel), k=k, distance_upper_bound=self.GAP)
        g = np.where(np.isfinite(d), np.append(self.tree.g[:self.tree.n], 0)[np.minimum(j, self.tree.n)] + d / self.v, np.inf)
        best = g.argmin(1)
        r = np.arange(len(pose))
        return np.where(np.isfinite(g[r, best]), j[r, best], -1), g[r, best]


def _expand(env, fans, tree, pick, cells, wanted, heuristic=None):
    """Apply every primitive to the picked nodes and keep the valid, non-duplicate results."""
    fs = [fans[tree.wheel[i]] for i in pick]
    rep = np.repeat(pick, [len(f.prim) for f in fs])
    P = transform(tree.pose[rep][:, None], np.concatenate([f.poses for f in fs]))
    prim, other = np.concatenate([f.prim for f in fs]), np.concatenate([f.other for f in fs])
    g = tree.g[rep] + np.concatenate([f.cost for f in fs])
    h = heuristic(P[:, -1, 0], P[:, -1, 1]) if heuristic else np.zeros(len(g))
    keys = cells.keys(P[:, -1], other)
    # Best candidate per cell first, then the cheap tests, then collision checking.
    order = np.lexsort((g, keys))
    order = order[np.concatenate([[True], np.diff(keys[order]) != 0])]
    new = np.array([j for j, k, c in zip(order.tolist(), keys[order].tolist(), h[order].tolist())
                    if c < np.inf and wanted(k)], int)
    if len(new):
        Q = P[new, 1:]
        new = new[env.collision_free(Q[..., 0], Q[..., 1], Q[..., 2]).all(1)]
    return tree.add(P[new, -1], other[new], rep[new], prim[new], g[new]), keys[new], h[new]


def _join(fwd, a, bwd, b, t0):
    ca, cb = fwd.chain(a)[::-1], bwd.chain(b)
    return SearchResult([int(fwd.wheel[q]) for q in ca] + [int(bwd.wheel[q]) for q in cb[1:]],
                        [int(fwd.prim[q]) for q in ca[1:]] + [int(bwd.prim[q]) for q in cb[:-1]],
                        fwd.n + bwd.n, time.perf_counter() - t0)


def lattice_search(env: Environment, lib: PrimitiveLibrary, start, start_wheel, goal: Goal, time_limit=20.0,
                   weight=1.1, cells=Cells(0.1, np.deg2rad(7.5)), batch=8, ctg=None, funnel=None):
    """Weighted A* on (x, y, yaw, wheel state), ordered by the obstacle-aware time-to-go.

    The best few nodes are expanded together so that numpy works on larger arrays. Goals that
    fix a heading or a standstill are reached through a `Funnel`.
    """
    t0 = time.perf_counter()
    ctg = ctg or env.cost_to_go((goal.x, goal.y), goal.tol)
    vmax = lib.robot.v_max
    h_of = lambda x, y: ctg(x, y) / vmax
    use_funnel = goal.stop or goal.yaw is not None or goal.tol == 0
    if use_funnel and funnel is None:
        funnel = Funnel(env, lib, goal, cells)
    tree = Tree()
    tree.add(np.array([start]), [start_wheel], -1, -1, 0.0)
    heap = [(0.0, 0, -1)]  # (priority, node, funnel node or -1)
    closed = set()
    while heap and time.perf_counter() - t0 < time_limit:
        pick = []
        while heap and len(pick) < batch:
            _, i, link = heapq.heappop(heap)
            if link >= 0:
                return _join(tree, i, funnel.tree, link, t0)
            k = int(cells.keys(tree.pose[i:i + 1], tree.wheel[i:i + 1])[0])
            if k in closed:
                continue
            closed.add(k)
            if not use_funnel and goal.reached(tree.pose[i]):
                ids = tree.chain(i)[::-1]
                return SearchResult([int(tree.wheel[j]) for j in ids], [int(tree.prim[j]) for j in ids[1:]],
                                    tree.n, time.perf_counter() - t0)
            pick.append(i)
        if not pick:
            break
        ids, _, h = _expand(env, lib.out, tree, pick, cells, lambda k: k not in closed, h_of)
        if use_funnel and len(ids):
            link, c = funnel.query(tree.pose[ids], tree.wheel[ids])
            h = np.where(link >= 0, c, np.maximum(h, funnel.radius))
            for i, j, c in zip(ids[link >= 0].tolist(), link[link >= 0].tolist(), c[link >= 0].tolist()):
                heapq.heappush(heap, (tree.g[i] + c, i, j))
        for i, hi in zip(ids.tolist(), h.tolist()):
            heapq.heappush(heap, (tree.g[i] + weight * hi, i, -1))
    return SearchResult(None, None, tree.n, time.perf_counter() - t0)


def birrt_search(env: Environment, lib: PrimitiveLibrary, start, start_wheel, goal: Goal, time_limit=20.0,
                 seed=0, k=8, goal_bias=0.2, gap=0.35, yaw_gap=np.deg2rad(20), yaw_weight=0.5,
                 restart=1200, stretch=1.25, ctg=None):
    """Bi-directional RRT with obstacle-aware informed sampling and restarts.

    The backward tree uses primitives that *end* in a node's wheel state, so both trees are made
    of valid forward motions. Two nodes can be joined when their wheel states are identical
    (continuity of the controls is then exact); the small remaining pose gap is closed by the
    trajectory optimiser, not by an extra connecting curve.
    """
    t0 = time.perf_counter()
    rng = np.random.default_rng(seed)
    # Informed set: places whose detour start -> place -> goal is at most `stretch` times optimal.
    ctg = ctg or env.cost_to_go((goal.x, goal.y), goal.tol)
    from_start = env.cost_to_go(start[:2])
    gx, gy = np.meshgrid(np.arange(0, env.width, 0.05), np.arange(0, env.height, 0.05))
    detour = ctg(gx, gy) + from_start(gx, gy)
    if not np.isfinite(detour).any():
        return SearchResult(None, None, 0, time.perf_counter() - t0)
    informed = np.stack([gx, gy], -1)[detour <= stretch * float(ctg(start[0], start[1])) + 0.5]

    total = 0
    while time.perf_counter() - t0 < time_limit:
        fwd, bwd = Tree(), Tree()
        fwd.add(np.array([start]), [start_wheel], -1, -1, 0.0)
        poses, wheels = goal_roots(env, lib, goal, rng)
        if not len(poses):
            break
        bwd.add(poses, rng.choice(wheels, len(poses)), -1, -1, 0.0)
        turn = 0
        while fwd.n + bwd.n < restart and turn < 3 * restart and time.perf_counter() - t0 < time_limit:
            tree, other, fans = (fwd, bwd, lib.out) if turn % 2 == 0 else (bwd, fwd, lib.into)
            turn += 1
            if rng.random() < goal_bias:
                target = other.pose[rng.integers(other.n)]
            else:
                target = np.array([*informed[rng.integers(len(informed))], rng.uniform(-np.pi, np.pi)])
            # Half of the samples ask for a place only, the other half also for a heading.
            wy = yaw_weight * (rng.random() < 0.5)
            i = _extend(env, tree, fans, target, wy, k)
            if i is None:
                continue
            m, e = other.n, tree.pose[i]
            hit = np.flatnonzero((other.wheel[:m] == tree.wheel[i])
                                 & (np.hypot(*(other.pose[:m, :2] - e[:2]).T) < gap)
                                 & (np.abs(wrap(other.pose[:m, 2] - e[2])) < yaw_gap))
            if len(hit):
                o = hit[np.argmin(other.g[hit])]
                r = _join(fwd, *((i, bwd, o) if tree is fwd else (o, bwd, i)), t0)
                r.nodes += total
                return r
        total += fwd.n + bwd.n
    return SearchResult(None, None, total, time.perf_counter() - t0)


def _extend(env, tree, fans, target, yaw_weight, k):
    """Grow the tree by the best collision-free primitive of *all* k nearest nodes."""

    def metric(pose):
        d = (pose[..., 0] - target[0]) ** 2 + (pose[..., 1] - target[1]) ** 2
        return d + (yaw_weight * wrap(pose[..., 2] - target[2])) ** 2

    d = metric(tree.pose[:tree.n])
    near = np.argpartition(d, k)[:k] if tree.n > k else np.arange(tree.n)
    fs = [fans[tree.wheel[i]] for i in near]
    rep = np.repeat(near, [len(f.prim) for f in fs])
    rel = np.concatenate([f.poses for f in fs])
    end = transform(tree.pose[rep], rel[:, -1])
    order = np.argsort(metric(end))[:24]
    P = transform(tree.pose[rep[order]][:, None], rel[order])
    ok = np.flatnonzero(env.collision_free(P[:, 1:, 0], P[:, 1:, 1], P[:, 1:, 2]).all(1))
    if not len(ok):
        return None
    j = order[ok[0]]
    prim, far, cost = (np.concatenate([getattr(f, a) for f in fs])[j] for a in ("prim", "other", "cost"))
    return tree.add(end[j][None], [far], rep[j], prim, tree.g[rep[j]] + cost)[0]
