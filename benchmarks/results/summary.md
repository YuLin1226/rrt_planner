
## Paper scenarios: original code vs. rewrite

| map | planner | runs solved | of these valid* | plan time, median [s] | motion time, median (best) [s] | steering, median [rad] |
|---|---|---|---|---|---|---|
| cluttered_env | original | 8/10 | 0 | 466 | 59.0 (54.0) | 21.0 |
| cluttered_env | birrt | 10/10 | 10 | 3.6 | 56.1 (54.1) | 8.9 |
| cluttered_env | lattice | 1/1 | 1 | 1.5 | 53.1 (53.1) | 4.5 |
| cluttered_env | lattice + general mode | 1/1 | 1 | 2.6 | 53.1 (53.1) | 3.4 |
| cluttered_env | thorough + general mode | 1/1 | 1 | 17.3 | 52.3 (52.3) | 1.7 |
| narrow_passage | original | 7/10 | 0 | 446 | 60.0 (58.0) | 16.9 |
| narrow_passage | birrt | 10/10 | 10 | 4.5 | 56.9 (56.8) | 5.5 |
| narrow_passage | lattice | 1/1 | 1 | 3.4 | 57.0 (57.0) | 5.4 |
| narrow_passage | lattice + general mode | 1/1 | 1 | 4.6 | 56.9 (56.9) | 4.9 |
| narrow_passage | thorough + general mode | 1/1 | 1 | 34.4 | 56.8 (56.8) | 4.5 |

Original on cluttered_env: issues {'collision': 8, 'curvature limit': 8, 'goal missed': 8}; drift of the replayed end point from the stored one 0.50 m (median), 0.51 m (max); max curvature 20 1/m (median).

Original on narrow_passage: issues {'collision': 7, 'curvature limit': 5, 'goal missed': 7}; drift of the replayed end point from the stored one 0.50 m (median), 0.51 m (max); max curvature 20 1/m (median).

`*` replayed with the independent validator; the original's unbounded curvature is not counted against it.

## All scenarios (lattice front end)

| scenario | lower bound [s] | search only [s] | optimised [s] | + general mode [s] | thorough [s] | gap to bound | plan time: default / thorough [s] | crab only [s] | tangential only [s] |
|---|---|---|---|---|---|---|---|---|---|
| paper_cluttered | 50.0 | 54.0 | 53.1 | 53.1 | 52.3 | 5% | 1.5 / 17.3 | 54.4 | 52.4 |
| paper_narrow | 53.5 | 58.0 | 57.0 | 56.9 | 56.8 | 6% | 3.4 / 34.4 | 56.8 | 59.7 |
| cluttered_exact | 50.6 | 58.0 | 56.1 | 55.9 | 55.2 | 9% | 2.5 / 20.6 | – | 55.3 |
| narrow_exact | 53.9 | 60.0 | 58.7 | 58.7 | 58.7 | 9% | 2.6 / 29.6 | – | 58.9 |
| corridor_70 | 48.2 | 54.0 | 52.4 | 52.4 | 52.3 | 9% | 1.5 / 16.6 | 52.4 | – |
| corridor_66 | 48.3 | 56.0 | 52.5 | 52.5 | 52.5 | 9% | 1.7 / 16.5 | 52.5 | – |
| bend_110 | 52.0 | 58.0 | 56.9 | 56.8 | 56.8 | 9% | 2.0 / 23.4 | 59.4 | 57.1 |
| bend_90 | 53.5 | 60.0 | 58.8 | 58.8 | 58.8 | 10% | 2.5 / 32.6 | – | 59.0 |
| bend_80 | 54.2 | – | – | – | – | – | 20.2 / 38.3 | – | – |
| dock | 24.4 | 30.0 | 28.5 | 28.4 | 28.4 | 16% | 10.3 / 24.4 | 28.5 | – |

## Bi-directional RRT, 10 seeds

| scenario | solved | plan time, median [s] | motion time, median (best) [s] |
|---|---|---|---|
| paper_cluttered | 10/10 | 3.6 | 56.1 (54.1) |
| paper_narrow | 10/10 | 4.5 | 56.9 (56.8) |
| cluttered_exact | 10/10 | 3.9 | 60.8 (56.9) |
| narrow_exact | 10/10 | 6.9 | 61.8 (58.6) |
