# Spanning trees vs uncertainty

This folder has three experiments, all run from the repo root. Most of this page covers the spanning trees experiment. The greedy vs brute force experiment and the optimizer animation are at the end.

How certain can the robot's map be? The answer is in the pose graph's Fisher information I. Its log determinant is a hard piece of linear algebra that depends on every pose and every measurement. Khosoussi, Huang and Dissanayake (ICRA 2016) showed that it is almost fully set by a counting number: the weighted number of spanning trees of the graph.

This experiment reproduces that result in our simulator. Then it uses spanning trees to decide which loop closures help the most.

## Run it

```bash
python -m experiments.trees_vs_uncertainty
```

It takes about 10 seconds and opens no window. Every figure, table and number goes to `results/trees_vs_uncertainty/`. These files are not committed to git, so run the script once to make them. The seeds are fixed, so a rerun gives the same files. The math is in `slam/information.py` and its tests are in `tests/test_information.py`.

## What we compute

- **Fisher information I.** For each edge we take the Jacobian J of its measurement between(x_i, x_j) and add J^T Omega J. Then we remove pose 0 (the anchor). We evaluate I at the true poses, like the paper did with ground truth. A bigger log det I means a more certain map.
- **Two weighted graphs.** Each edge has information diag(w_p, w_p, w_theta). Odometry edges have w_p = 100 and w_theta = 400. Loop closures have w_p = 2500 and w_theta = 10000. So the same graph comes with position weights w_p and heading weights w_theta.
- **Tree connectivity tau.** It is log det of the weighted Laplacian with the anchor's row and column removed. By the weighted Matrix-Tree theorem, it is the log of the weighted number of spanning trees. Each tree counts as the product of its edge weights.
- **The bound ell = 2 tau_p + tau_theta.** The paper proves log det I >= ell for any poses. The gap goes to 0 when the poses are close together.
- **RE_w = |log det I - ell| / |log det I|.** The paper's relative error.
- **Effective resistance.** Think of each edge as a resistor with conductance w. Adding a loop closure (i, j) with weight w multiplies the weighted tree count by exactly 1 + w R_eff(i, j). So log(1 + w R_eff) is exactly how much tau grows, and we know it before adding the loop closure.

All logs are natural logs.

## The data

Every run is the autopilot in the current room (`rect_room` with the corner shapes, 360 degree lidar) with oracle loop closures.

- **Standard loop.** The default route around the room, driven 2, 3 or 4 times. That gives 23, 34 and 46 poses.
- **Random routes.** 10 routes with 6 to 10 waypoints drawn in the clear middle of the room (x from 1.5 to 8.5 m, y from 1.5 to 4.5 m), driven 1 or 2 times. They have 15 to 43 poses. A route would be dropped if the robot got stuck or if it had fewer than 3 loop candidates. None were dropped.
- **Seeds.** The seed only changes sensor noise, and the information matrix at the true poses ignores noise. Seeds 0 to 4 gave the same true poses (largest difference 0.0) and the same loop closures. So every run uses seed 0, and the variety comes from the routes.
- **Loop candidates (part C).** Every pair of poses that were truly within 1.2 m of each other and at least 5 poses apart. This is the same rule the oracle uses, without keeping only the nearest pose.

## Figures

**A1_logdet_and_bound_vs_loop_closures.png.** The 2-lap run. We start from odometry only and add the 12 loop closures in the order the robot found them. log det I and the spanning tree bound rise together and never differ by more than 2.01.

**A2_gain_logdet_vs_gain_bound.png.** The same 13 graphs, as the gain over odometry only. The tree count predicts the gain in log det I almost exactly, so every point sits on y = x.

**B_gain_scatter.png.** 965 graphs made from random subsets of each run's loop closures, of every size. Circles are the standard loop and triangles are the random routes. All of them land on y = x.

**C1_theory_gain_vs_poses_apart.png.** The 3-lap odometry path before any loop closure. For every pair of poses, the curve shows how much a loop closure between them would add, log(1 + w_p R_eff) with position weights. On a path R_eff = (j - i) / 100, so the gain is log(1 + 25 (j - i)). Longer loops add more spanning trees, but each extra pose of length adds less. The real candidates are one lap or two laps apart.

**C2_greedy_vs_time_vs_random.png.** The 3-lap run has 62 loop candidates. We add them one at a time in three orders. Greedy takes the one with the biggest tree gain each step. Time order takes them as the robot reached them. Random is the median of 50 shuffles. Greedy gets the most certainty from the same number of loop closures.

**C3_loops_needed_every_run.png.** For each of the 12 runs in part C, how many loop candidates each order needs to reach 90% of the full gain. Greedy needs the fewest in every run.

## Key numbers

All numbers come from `results/trees_vs_uncertainty/numbers.json` and the CSV files next to it.

**A. One run (2 laps, 23 poses, 12 loop closures)**

| graph | log det I | ell | gap | RE_w | spanning trees |
|---|---|---|---|---|---|
| odometry only | 334.44 | 334.44 | 0 | 0 | 1 |
| 1 loop closure | 352.68 | 351.30 | 1.38 | 0.39% | 12 |
| all 12 loop closures | 479.68 | 477.67 | 2.01 | 0.42% | 10,113,815 |

- With all 12 loop closures, log det I gains 145.24 over odometry only and ell gains 143.23. The correlation of the two gains over the 13 steps is r = 0.99998.
- The bound held at every step. The largest RE_w was 0.42%.
- With odometry only the graph is a tree. It has one spanning tree, and log det I equals ell exactly.
- Shrinking every position toward 0 closes the gap, as the paper's Theorem 5 says. At position scale 1, 0.1, 0.01 and 0.001 the gap is 2.0066, 0.02755, 0.000277 and 0.0000028. Once the scale is small, each factor of 10 shrinks the gap by a factor of 100.

**B. 965 graphs**

| graphs | count | r of the gains | median RE_w | largest RE_w | gap |
|---|---|---|---|---|---|
| all | 965 | 0.99993 | 0.30% | 0.75% | 0.20 to 6.20 |
| standard loop (2, 3, 4 laps) | 271 | 0.99994 | 0.47% | 0.75% | 1.36 to 6.20 |
| random routes | 694 | 0.99997 | 0.27% | 0.55% | 0.20 to 3.93 |

The bound held on all 965 graphs.

**C. Which loop closure helps most**

- On the odometry path, one loop closure adds log(1 + 25 (j - i)) with position weights. That is 5.62 for poses 11 apart (one lap) and 6.31 for poses 22 apart (two laps). Twice the length adds only about 0.69, which is log 2.
- In log det I, one loop closure on the 3-lap path adds 18.22 to 18.53 when it spans one lap (11 or 12 poses). It adds 20.30 to 20.59 when it spans two laps (22 to 24 poses).
- The 3-lap run, 62 candidates, full gain 414.54:

| | greedy | time order | random (median of 50) |
|---|---|---|---|
| gain with 5 loop closures | 84.73 | 57.35 | 78.95 |
| gain with 10 loop closures | 145.55 | 106.03 | 136.81 |
| gain with 20 loop closures | 244.36 | 201.72 | 225.34 |
| loop closures for 50% of the full gain | 16 | 21 | 18 |
| loop closures for 90% of the full gain | 44 | 53 | 47 |

- Greedy's first two picks span two laps, (3, 27) and (10, 33). After that it spreads its picks around the route. Its first ten start at poses 3, 10, 0, 7, 14, 17, 21, 5, 1 and 8. Time order adds two loop closures at almost the same spot in a row, (0, 11) then (0, 12), and its first ten all span one lap. Two-lap closures only exist once the robot is on lap 3.
- Over all 12 runs, greedy needed fewer loop closures than time order to reach 90% of the full gain in 12 of 12 runs. It also beat the random median in 12 of 12. For 50% it needed fewer in 11 of 12 and tied in route 8, which has only 10 candidates.
- To reach 90% of the full gain, greedy needed 55.3% to 80.0% of the candidates. Time order needed 76.5% to 90.0%. The random median needed 64.1% to 90.0%.
- The win is clear but modest. Every candidate spans one or two laps, so single loop closures add similar amounts. Greedy wins mostly by not stacking loop closures in the same place.

## Limits

- The graphs are small (15 to 46 poses) because the robot drops a pose every 2 seconds.
- We evaluate I at the true poses. A real robot only has its estimate.
- The loop closures come from the oracle. ICP mode now finds about as many in all three rooms, each within 3 cm of the truth (see the main README), but we have not rerun this experiment on ICP loop closures. The greedy vs brute force experiment below does use ICP loop closures.
- Greedy picks by the tree bound ell. The figures score it on log det I.

## Tests

`tests/test_information.py` checks the Jacobians against finite differences and the Matrix-Tree theorem on small graphs (a path has 1 spanning tree, a 4-cycle has 4, K5 has 125). It checks ell <= log det I on 60 random graphs with random poses and that log det I goes to ell as the positions shrink. It also checks the determinant lemma for adding one edge.

## Greedy vs brute force (`greedy_vs_optimal_icp.py`)

```bash
python -m experiments.greedy_vs_optimal_icp
```

Run it from the repo root. It takes about 10 seconds. It uses the 16 ICP loop closures the robot found in `runs/sample`. For every budget k from 1 to 16, it picks k of them two ways. Greedy uses `greedy_order` from `trees_vs_uncertainty.py`, and brute force tries every subset of size k with `slam/edge_selection.py`. Both are scored by weighted tree connectivity (2 tau_p + tau_theta). Each pick is then optimized and compared against the true poses.

- Greedy came within 0.3% of the brute force score at every budget and matched it at k = 1, 2, 3 and 16.
- Greedy needed 1,496 score evaluations across all 16 budgets. Brute force needed 65,535, up to 12,870 for a single budget (k = 8).
- With 3 greedy loop closures, the position RMSE after optimizing was 5.43 cm, almost the same as 5.42 cm with all 16.

Figures and `results.csv` are in `results/greedy_vs_optimal/`. The timing columns change from run to run.

## Optimizer animation (`optimizer_animation.py`)

```bash
python -m experiments.optimizer_animation
```

It makes a GIF of the robot building its pose graph from `runs/sample`, then batch Gauss-Newton pulling the graph into place. The robot's motion between recorded poses is interpolated for playback, but the solver steps are real. It saves to `results/optimizer_animation/`. Options are `--loops oracle` for the ground-truth loop closures, `--speed 1` for full speed (default 0.5), `--run <folder>` for another saved run and `--output <file>.gif`.

## References

- Khosoussi, Huang, Dissanayake. "Tree-Connectivity: Evaluating the Graphical Structure of SLAM." ICRA 2016. The bound log det I >= 2 tau_p + tau_theta and the relative error RE_w come from here.
- Khosoussi et al. "Reliable Graphs for SLAM." International Journal of Robotics Research, 2019, vol. 38, pp. 260-298. Picks loop closures by tree count, with greedy and convex methods.
- Khosoussi et al. "Designing Sparse Reliable Pose-Graph SLAM." WAFR 2016. The log of the tree count is submodular in the edge set, so greedy edge selection is close to the best possible.
