"""Occupancy map, signed distance field and footprint clearance."""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
from scipy.ndimage import distance_transform_edt
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra

from .model import Robot

PAD = 1.0  # metres of solid obstacle added around the map, so leaving it is a collision


class Environment:
    """`image` is indexed [y, x] with y upwards; every pixel that is not pure white is solid."""

    def __init__(self, image: np.ndarray, resolution: float, robot: Robot):
        self.res, self.robot = resolution, robot
        self.occupied = np.asarray(image) < 255
        self.width, self.height = self.occupied.shape[1] * resolution, self.occupied.shape[0] * resolution
        self.pad = int(round(PAD / resolution))
        occ = np.pad(self.occupied, self.pad, constant_values=True)
        # Distance to the nearest solid pixel *centre*; subtract half a pixel diagonal so the
        # value never overestimates the distance to the pixel's edge.
        d = distance_transform_edt(~occ) - distance_transform_edt(occ)
        self.sdf = (d * resolution - resolution * np.sqrt(0.5)).astype(np.float32)
        self._make_cover()

    @classmethod
    def from_png(cls, path, robot: Robot, resolution=0.01):
        image = cv2.imread(str(Path(path)), cv2.IMREAD_GRAYSCALE)
        if image is None:
            raise FileNotFoundError(path)
        return cls(image, resolution, robot)

    def _make_cover(self, cell=0.05):
        """Discs that together contain the footprint and stick out by only ~1 cm."""
        L, W = self.robot.length, self.robot.width

        def cells(lx, ly, size):
            nx, ny = int(np.ceil(lx / size - 1e-9)), int(np.ceil(ly / size - 1e-9))
            gx, gy = np.meshgrid((np.arange(nx) + .5) * lx / nx - lx / 2, (np.arange(ny) + .5) * ly / ny - ly / 2)
            return np.stack([gx.ravel(), gy.ravel()], 1), np.hypot(lx / nx, ly / ny) / 2

        ring, r1 = cells(L, W, cell)
        ring = ring[(abs(ring[:, 0]) > L / 2 - cell) | (abs(ring[:, 1]) > W / 2 - cell)]
        core, r2 = cells(L - 2 * cell, W - 2 * cell, 0.15)
        self.cover = np.concatenate([ring, core])
        self.cover_r = np.concatenate([np.full(len(ring), r1), np.full(len(core), r2)])
        self.r_out = np.hypot(L, W) / 2
        self.r_in = min(L, W) / 2

    def distance(self, x, y):
        """Signed distance at the nearest pixel; off by at most half a pixel diagonal."""
        i = np.clip(np.rint(np.asarray(y) / self.res).astype(np.int64) + self.pad, 0, self.sdf.shape[0] - 1)
        j = np.clip(np.rint(np.asarray(x) / self.res).astype(np.int64) + self.pad, 0, self.sdf.shape[1] - 1)
        return self.sdf[i, j]

    def distance_grad(self, x, y):
        """Bilinear signed distance and its gradient."""
        fy = np.clip(y / self.res + self.pad, 0, self.sdf.shape[0] - 1.001)
        fx = np.clip(x / self.res + self.pad, 0, self.sdf.shape[1] - 1.001)
        i, j = fy.astype(np.int64), fx.astype(np.int64)
        v, u = fy - i, fx - j
        a, b, c, d = self.sdf[i, j], self.sdf[i, j + 1], self.sdf[i + 1, j], self.sdf[i + 1, j + 1]
        val = (a * (1 - u) + b * u) * (1 - v) + (c * (1 - u) + d * u) * v
        gx = ((b - a) * (1 - v) + (d - c) * v) / self.res
        gy = ((c - a) * (1 - u) + (d - b) * u) / self.res
        return val, gx, gy

    def cover_points(self, x, y, yaw):
        c, s = np.cos(yaw)[..., None], np.sin(yaw)[..., None]
        px, py = self.cover[:, 0], self.cover[:, 1]
        return x[..., None] + c * px - s * py, y[..., None] + s * px + c * py

    def collision_free(self, x, y, yaw, margin=0.0):
        """Boolean per pose, never optimistic. Most poses are settled by the two circle tests alone."""
        margin = margin + self.res * np.sqrt(0.5)  # look-up error of `distance`
        d = self.distance(x, y)
        free = d > self.r_out + margin
        todo = ~free & (d > self.r_in - 2 * self.res)
        if todo.any():
            X, Y = self.cover_points(x[todo], y[todo], yaw[todo])
            free[todo] = (self.distance(X, Y) - self.cover_r).min(-1) > margin
        return free

    def cost_to_go(self, goal_xy, tol=0.0, cell=0.05):
        """Obstacle-aware distance-to-goal field for the robot centre.

        The centre can never be closer to an obstacle than the inscribed radius, whatever the
        mode or heading, so this (divided by v_max) bounds the remaining time from below, up to
        the metric error of the 16-neighbour grid, which is divided out.
        """
        nx, ny = int(self.width / cell) + 1, int(self.height / cell) + 1
        gx, gy = np.meshgrid(np.arange(nx) * cell, np.arange(ny) * cell)
        # Half a cell diagonal of slack keeps passages open that the grid would otherwise miss.
        free = self.distance(gx, gy) > self.r_in - cell * np.sqrt(0.5) - 2 * self.res
        idx = np.arange(nx * ny).reshape(ny, nx)
        I, J, W = [], [], []
        for dx, dy in [(1, 0), (0, 1), (1, 1), (1, -1), (2, 1), (1, 2), (2, -1), (1, -2)]:
            ya, yb = (slice(0, ny - dy), slice(dy, ny)) if dy >= 0 else (slice(-dy, ny), slice(0, ny + dy))
            A, B = idx[ya, :nx - dx], idx[yb, dx:]
            ok = free.ravel()[A] & free.ravel()[B]
            I.append(A[ok]); J.append(B[ok]); W.append(np.full(ok.sum(), np.hypot(dx, dy) * cell))
        graph = coo_matrix((np.concatenate(W), (np.concatenate(I), np.concatenate(J))), shape=(nx * ny,) * 2).tocsr()
        src = int(round(np.clip(goal_xy[1] / cell, 0, ny - 1))) * nx + int(round(np.clip(goal_xy[0] / cell, 0, nx - 1)))
        near = np.flatnonzero(free.ravel() & (np.hypot(gx - goal_xy[0], gy - goal_xy[1]).ravel() <= max(tol, 2 * cell)))
        d = dijkstra(graph, directed=False, indices=near if len(near) else [src], min_only=True)
        metric = np.cos(np.arctan(0.5) / 2)  # worst-case stretch of the 16-neighbourhood
        field = np.where(np.isfinite(d), d * metric, np.inf).reshape(ny, nx)

        def lookup(x, y):
            i = np.clip(np.rint(np.asarray(y) / cell).astype(int), 0, ny - 1)
            j = np.clip(np.rint(np.asarray(x) / cell).astype(int), 0, nx - 1)
            return field[i, j]

        return lookup
