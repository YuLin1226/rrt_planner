"""Test scenarios. `paper_*` are the two case studies of the article."""
from pathlib import Path

import cv2
import numpy as np

from gbm_planner import Environment, Goal, Robot

MAPS = Path(__file__).resolve().parents[1] / "maps"
PAPER_GOAL = Goal(15.18, 8.18, None, tol=1.0, stop=False)


def _blank(w=15.18, h=8.18):
    img = np.full((int(h * 100), int(w * 100)), 255, np.uint8)
    img[[0, -1]] = 0
    img[:, [0, -1]] = 0
    return img


def corridor(width, robot):
    """One straight corridor of the given width through a 7 m thick wall."""
    img = _blank()
    c, h = 409, int(round(width * 50))
    img[:c - h, 400:1100] = 0
    img[c + h:, 400:1100] = 0
    return Environment(img, 0.01, robot)


def bend(width, robot):
    """Z-shaped corridor with two right-angle corners."""
    img = _blank()
    w = int(round(width * 100))
    img[:, 400:1100] = 0
    img[200:200 + w, 400:750 + w // 2] = 255
    img[200:600, 750 - w // 2:750 + w // 2] = 255
    img[600 - w:600, 750 - w // 2:1100] = 255
    return Environment(img, 0.01, robot)


def dock(robot):
    """Parallel parking: a bay 1.3 m long and 0.8 m deep beside a 1 m wide aisle."""
    img = _blank()
    img[:300, 400:1100] = 0
    img[400:, 400:1100] = 0
    img[400:480, 700:830] = 255
    return Environment(img, 0.01, robot)


def make(name, robot=None):
    """-> (environment, start pose, goal)"""
    r = robot or Robot()
    png = lambda f: Environment.from_png(MAPS / f, r)
    start = (1.0, 1.0, 0.0)
    return {
        "paper_cluttered": lambda: (png("cluttered_env.png"), start, PAPER_GOAL),
        "paper_narrow": lambda: (png("narrow_passage.png"), start, PAPER_GOAL),
        "cluttered_exact": lambda: (png("cluttered_env.png"), start, Goal(14.4, 7.4, np.pi / 2)),
        "narrow_exact": lambda: (png("narrow_passage.png"), start, Goal(14.4, 7.4, np.pi / 2)),
        "corridor_70": lambda: (corridor(0.70, r), start, Goal(14.0, 4.09, 0.0)),
        "corridor_66": lambda: (corridor(0.66, r), start, Goal(14.0, 4.09, 0.0)),
        "bend_110": lambda: (bend(1.10, r), start, Goal(14.0, 7.0, 0.0)),
        "bend_90": lambda: (bend(0.90, r), start, Goal(14.0, 7.0, 0.0)),
        "bend_80": lambda: (bend(0.80, r), start, Goal(14.0, 7.0, 0.0)),
        "dock": lambda: (dock(r), (1.0, 3.5, 0.0), Goal(7.65, 4.38, 0.0)),
    }[name]()


ALL = ["paper_cluttered", "paper_narrow", "cluttered_exact", "narrow_exact", "corridor_70", "corridor_66",
       "bend_110", "bend_90", "bend_80", "dock"]
