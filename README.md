# RRT PLANNER

**English** | [繁體中文](README.zh-TW.md)

Multi-mode, G2-continuous trajectory planning for robots with two steerable, driven wheels (the generalized
bicycle model, GBM). It builds on Chen, Huang & Chan (2024), *A path planner enabling second-order continuity
across multiple motion modes of the generalized bicycle model*
([doi:10.1177/17298806241277195](https://doi.org/10.1177/17298806241277195)).
If you use the code or the method, please see [Citation](#citation).

![Planned trajectory in the cluttered environment](docs/paper_cluttered.png)

| Path | Contents |
|---|---|
| `gbm_planner/` | the planner, rewritten after publication |
| `maps/`, `tests/`, `benchmarks/` | maps, tests, comparison with the original code |
| `docs/OPTIMIZATIONS.md` | what was changed, why, and the measured effect (in Chinese) |
| `GBM_RRT/`, `bi_rrt.py` | original research code, unmodified; the benchmark baseline |

The method in `gbm_planner/` goes beyond the article: its search, trajectory optimisation and results are **not**
those reported in the paper.

## Usage

```
pip install -r requirements.txt
python -m gbm_planner maps/cluttered_env.png --goal 14.4 7.4 90 --plot out.png --csv out.csv
python -m gbm_planner maps/narrow_passage.png --goal 15.18 8.18 --tol 1 --no-stop     # setting of the paper
python -m pytest tests
python benchmarks/compare.py --jobs 4        # about 2-3 minutes; --report only prints stored results
```

```python
from gbm_planner import Environment, Goal, Options, Planner, Robot
env = Environment.from_png("maps/cluttered_env.png", Robot())
plan = Planner(env).plan((1, 1, 0), Goal(14.4, 7.4, yaw=1.57), Options())
plan.trajectory.commands(t)       # steering angles, wheel speeds and their rates at any time t
plan.trajectory.polynomials()     # (a, b, c) coefficients in the format of the paper
```

`Options`: `front_end="birrt"` selects the bi-directional RRT, `thorough=True` compares several routes, and
`generalize=True` also allows general Ackermann steering.

## Method

In the paper, each wheel state follows a pair of second-order polynomials whose rate is zero at both ends, so motion
modes can be joined smoothly. The rewrite draws three consequences from this.

1. **A motion segment depends only on its first and last wheel state.** Node expansion can therefore be computed once:
   about 1250 motion primitives, built in 22 ms. Searching needs only table look-ups and rigid transforms.
2. **The same table read backwards gives exact backward expansion.** The paper names bi-directional RRT as an open
   problem because path and controls must both stay continuous. Here two nodes are joined only if their wheel states are
   *identical*, which keeps the controls continuous; the optimiser removes the small remaining pose gap.
3. **Wheel states and segment durations can be continuous unknowns.** Sequential linear programming minimises the travel
   time while the polynomials, and hence the continuity, are kept.

Pipeline: `search.py` (weighted A* or Bi-RRT) → `optimize.py` → `validate.py` (independent replay and collision check;
a plan that fails it is not reported as a success).

| Mode | Condition |
|---|---|
| crab | δf = δr, Vf = Vr |
| tangential | δf = −δr, Vf = Vr |
| differential drive | δf = δr = ±90°, Vf and Vr independent |

Modes switch at the wheel states they share. In addition, path curvature is bounded (5 1/m by default): continuous
polynomials alone do not prevent it from growing without limit when the robot steers while its speed tends to zero.

## Results

Start, goal and robot are those of the paper. All trajectories are replayed by the same independent validator.
Full tables: [`benchmarks/results/summary.md`](benchmarks/results/summary.md).

| Map | Planner | Solved | Valid on replay | Planning time | Travel time |
|---|---|---|---|---|---|
| cluttered | original code | 8/10 | 0 | 466 s | 59.0 s |
| | Bi-RRT | 10/10 | 10 | 3.6 s | 56.1 s |
| | lattice A* (default) | 1/1 | 1 | 1.5 s | 53.1 s |
| narrow passage | original code | 7/10 | 0 | 446 s | 60.0 s |
| | Bi-RRT | 10/10 | 10 | 4.5 s | 56.9 s |
| | lattice A* (default) | 1/1 | 1 | 3.4 s | 57.0 s |

- Times are medians. The lattice search is deterministic, so it runs once; the others use 10 seeds. The original code ran
  in 10 parallel processes and the new one in 6, so compare planning times by order of magnitude only.
- The original code in this repository integrates one step too many per half segment. Its drawn paths are essentially
  collision-free, but replaying the exported wheel polynomials ends about 0.5 m off and collides, hence the zeros.

## Limitations

- No solution is found for a 1.0 × 0.6 m robot in a right-angle bend 0.8 m wide (`bend_80`).
- Sideways docking (`dock`) needs about 10 s of search.
- The optimiser finds local optima and does not change the route or the order of the modes.
- Kinematics and static obstacles only; there is no tracking controller.

## Citation

If this code or method helps your research, please cite:

```bibtex
@article{chen2024path,
  title={A path planner enabling second-order continuity across multiple motion modes of the generalized bicycle model},
  author={Chen, Yu-Lin and Huang, Yeh-Chih and Chan, Kuei-Yuan},
  journal={International Journal of Advanced Robotic Systems},
  volume={21},
  number={5},
  pages={17298806241277195},
  year={2024},
  publisher={SAGE Publications, Sage UK: London, England}
}
```

If you use the rewritten planner in `gbm_planner/`, please also mention this repository and the commit you used, since
it differs from the published method.

## License

The code is released under the [MIT License](LICENSE). The article PDF is not covered by it: © The Author(s) 2024,
distributed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
