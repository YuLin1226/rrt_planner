"""Run the original planner (GBM_RRT/rrt.py), unmodified and headless, and store its plans.

    python benchmarks/run_legacy.py --map cluttered_env --seeds 10 --jobs 5

Plans are written as JSON (wheel polynomials per node) so that `compare.py` can judge the
old and the new planner with one and the same independent validator.
"""
import argparse
import contextlib
import io
import json
import random
import sys
import time
import types
from multiprocessing import Pool
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "benchmarks" / "results"


def run(job):
    map_name, seed = job
    # viz.py needs a display and plays no role in planning.
    stub = types.ModuleType("viz")
    stub.Visualization = object
    sys.modules["viz"] = stub
    sys.path.insert(0, str(ROOT / "GBM_RRT"))
    import rrt

    random.seed(seed)
    p = rrt.RRT()
    p.addMapServer(rrt.makeMap(map_name))
    p.T_ = 2  # as in main2() and in the paper
    rec = {"map": map_name, "seed": seed, "error": None}
    t0 = time.perf_counter()
    with contextlib.redirect_stdout(io.StringIO()):
        try:
            p.makePlan(rrt.makeStartNode(), rrt.makeGoalNode())
        except Exception as e:  # the old code can crash; that is a result too
            rec["error"] = f"{type(e).__name__}: {e}"
    rec["wall"] = time.perf_counter() - t0
    rec["success"] = bool(p.goal_reached_)
    rec["tree_nodes"] = len(p.nodes_)
    abc = lambda polys: [[float(q.a_), float(q.b_), float(q.c_)] for q in polys]
    rec["nodes"] = [
        dict(x=n.x_, y=n.y_, yaw=n.yaw_, mode=n.motion_mode_,
             vf=abc(n.front_wheel_.travel_polynomials_), vr=abc(n.rear_wheel_.travel_polynomials_),
             df=abc(n.front_wheel_.steer_polynomials_), dr=abc(n.rear_wheel_.steer_polynomials_))
        for n in p.planned_trajectory_
    ]
    return rec


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--map", default="cluttered_env")
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--jobs", type=int, default=5)
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    recs = []
    with Pool(a.jobs, maxtasksperchild=1) as pool:
        for r in pool.imap_unordered(run, [(a.map, s) for s in range(a.seeds)], chunksize=1):
            recs.append(r)
            print(r["seed"], r["success"], f'{r["wall"]:.1f}s', r["tree_nodes"], len(r["nodes"]), r["error"], flush=True)
            (OUT / f"legacy_{a.map}.json").write_text(json.dumps(sorted(recs, key=lambda q: q["seed"])))
