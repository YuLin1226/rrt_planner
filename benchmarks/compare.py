"""Benchmark the new planner and compare it with plans of the original one.

    python benchmarks/compare.py --jobs 4      # writes results/new.json and prints the tables
    python benchmarks/compare.py --report      # only prints the tables from stored results
"""
import argparse
import json
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parent)]
import legacy_io  # noqa: E402
import scenarios  # noqa: E402
from gbm_planner import Environment, Options, Planner, PrimitiveLibrary, Robot  # noqa: E402
from gbm_planner.model import CRAB, DIFFERENTIAL, TANGENTIAL  # noqa: E402
from gbm_planner.planner import mode_shares  # noqa: E402
from gbm_planner.validate import validate  # noqa: E402

OUT = legacy_io.RESULTS / "new.json"
MODES = {"all": (CRAB, TANGENTIAL, DIFFERENTIAL), "crab": (CRAB,), "tangential": (TANGENTIAL,)}


def jobs():
    for s in scenarios.ALL:
        yield s, "lattice", 0, "all", False
        yield s, "lattice", 0, "all", True
        yield s, "thorough", 0, "all", True
        for m in ("crab", "tangential"):
            yield s, "lattice", 0, m, False
    for s in ("paper_cluttered", "paper_narrow", "cluttered_exact", "narrow_exact"):
        for seed in range(10):
            yield s, "birrt", seed, "all", False


def run(job):
    scenario, front, seed, modes, generalize = job
    env, start, goal = scenarios.make(scenario)
    p = Planner(env, PrimitiveLibrary(env.robot, modes=MODES[modes]))
    r = p.plan(start, goal, Options(front_end=front.replace("thorough", "lattice"), seed=seed,
                                    generalize=generalize, thorough=front == "thorough"))
    rec = dict(scenario=scenario, front=front, seed=seed, modes=modes, generalize=generalize, success=r.success,
               message=r.message, lower_bound=r.lower_bound, nodes=r.nodes, times=r.times)
    if r.success:
        rec |= dict(raw=r.raw.duration, report=r.report.as_dict(), shares=mode_shares(r.trajectory))
    return rec


def report(recs):
    robot = Robot()
    pick = lambda **k: [r for r in recs if all(r[a] == b for a, b in k.items())]
    notes = []
    med = lambda v: float(np.median(v)) if len(v) else float("nan")
    print("\n## Paper scenarios: original code vs. rewrite\n")
    print("| map | planner | runs solved | of these valid* | plan time, median [s] | motion time, median (best) [s] | steering, median [rad] |")
    print("|---|---|---|---|---|---|---|")
    for m, s in (("cluttered_env", "paper_cluttered"), ("narrow_passage", "paper_narrow")):
        env = Environment.from_png(scenarios.MAPS / f"{m}.png", robot)
        old = legacy_io.load(m)
        rows, bad = [], {}
        for r in filter(lambda r: r["success"], old):
            f, D = legacy_io.commands(r["nodes"])
            rep = validate((1, 1, 0), f, D, env.occupied, env.res, robot)[1]
            e = rep.as_dict() | {"wall": r["wall"]}
            last = r["nodes"][-1]
            e["drift"] = float(np.hypot(rep.end_x - last["x"], rep.end_y - last["y"]))
            issues = [i.split(" for")[0] for i in rep.problems(robot)]
            if np.hypot(rep.end_x - 15.18, rep.end_y - 8.18) > 1.005:
                issues.append("goal missed")
            e["valid"] = not [i for i in issues if i != "curvature limit"]
            for i in issues:
                bad[i] = bad.get(i, 0) + 1
            rows.append(e)
        if rows:
            g = lambda k: [e[k] for e in rows]
            print(f"| {m} | original | {len(rows)}/{len(old)} | {sum(g('valid'))} | {med([r['wall'] for r in old]):.0f} | "
                  f"{med(g('duration')):.1f} ({min(g('duration')):.1f}) | {med(g('steer_travel')):.1f} |")
        for front, gen in (("birrt", False), ("lattice", False), ("lattice", True), ("thorough", True)):
            a = pick(scenario=s, front=front, generalize=gen, modes="all")
            ok = [r for r in a if r["success"]]
            if ok:
                d = [r["report"]["duration"] for r in ok]
                name = front + (" + general mode" if gen else "")
                print(f"| {m} | {name} | {len(ok)}/{len(a)} | {len(ok)} | {med([r['times']['total'] for r in a]):.1f} | "
                      f"{med(d):.1f} ({min(d):.1f}) | {med([r['report']['steer_travel'] for r in ok]):.1f} |")
        if rows:
            notes.append(f"Original on {m}: issues {bad}; drift of the replayed end point from the stored one "
                  f"{med(g('drift')):.2f} m (median), {max(g('drift')):.2f} m (max); "
                  f"max curvature {med(g('kappa_max')):.0f} 1/m (median).\n")

    print()
    print("\n".join(notes))
    print("`*` replayed with the independent validator; the original's unbounded curvature is not counted against it.")
    print("\n## All scenarios (lattice front end)\n")
    print("| scenario | lower bound [s] | search only [s] | optimised [s] | + general mode [s] | thorough [s] | gap to bound | plan time: default / thorough [s] | crab only [s] | tangential only [s] |")
    print("|---|---|---|---|---|---|---|---|---|---|")
    dur = lambda r: f"{r['report']['duration']:.1f}" if r["success"] else "–"
    for s in scenarios.ALL:
        a = pick(scenario=s, front="lattice", modes="all", generalize=False)[0]
        b = pick(scenario=s, front="lattice", modes="all", generalize=True)[0]
        c, t = (pick(scenario=s, modes=m)[0] for m in ("crab", "tangential"))
        x = pick(scenario=s, front="thorough")[0]
        best = min((r["report"]["duration"] for r in (a, b, x) if r["success"]), default=np.nan)
        gap = f"{best / a['lower_bound'] - 1:.0%}" if np.isfinite(best) else "–"
        print(f"| {s} | {a['lower_bound']:.1f} | {a['raw'] if a['success'] else '–'} | {dur(a)} | {dur(b)} | {dur(x)} | {gap} | "
              f"{a['times']['total']:.1f} / {x['times']['total']:.1f} | {dur(c)} | {dur(t)} |")
    print("\n## Bi-directional RRT, 10 seeds\n")
    print("| scenario | solved | plan time, median [s] | motion time, median (best) [s] |\n|---|---|---|---|")
    for s in ("paper_cluttered", "paper_narrow", "cluttered_exact", "narrow_exact"):
        a = pick(scenario=s, front="birrt")
        d = [r["report"]["duration"] for r in a if r["success"]]
        print(f"| {s} | {len(d)}/{len(a)} | {med([r['times']['total'] for r in a]):.1f} | {med(d):.1f} ({min(d):.1f}) |")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--report", action="store_true")
    a = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    if not a.report:
        with Pool(a.jobs) as pool:
            recs = pool.map(run, list(jobs()), chunksize=1)
        OUT.parent.mkdir(exist_ok=True)
        OUT.write_text(json.dumps(recs, indent=1, default=float))
    report(json.loads(OUT.read_text()))
