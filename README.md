# Robot SLAM Analysis

Our final project for Discrete Mathematics at Olin College. We built 2D pose graph SLAM in our own Python simulator and used graph theory to study it. A differential-drive robot drives around a room with walls and obstacles. It has a lidar and wheel odometry, both with noise, and builds a pose graph as it goes. ICP scan matching finds loop closures, and a Gauss-Newton optimizer pulls every pose back into place. We also test how the graph's structure (cycles and spanning trees) predicts how certain the map can be, and whether a fast greedy method picks loop closures almost as well as checking every combination (`experiments/README.md`).

![Simulator demo: the robot gets stuck on a wall, odometry drifts, and loop closures keep the SLAM estimate on the real robot](docs/slam_demo.gif)

*The robot pushes into the right wall for a few seconds while its wheels keep turning, so odometry (gray circle) ends up meters off. ICP loop closures (blue lines) let the optimizer keep the SLAM estimate (blue ring) on the real robot (green), and the spanning tree count at the bottom climbs with every loop closure.*

## Results

- **SLAM vs odometry.** In the committed sample run (`runs/sample/`, autopilot with ICP loop closures, 39 m driven), odometry alone ends 1.78 m from the real robot. SLAM ends 2.3 cm away, using 16 loop closures, and its average position error across its 23 poses (RMSE) is 5.4 cm. Replay it with `python run_sim.py --replay runs/sample`.
- **Spanning trees predict map certainty.** Across 965 pose graphs from our simulator, the gain in certainty predicted from spanning trees alone matched the actual gain with a correlation of 0.9999. Choosing loop closures by how much they add to the spanning tree count reached half of the possible gain with fewer loop closures than adding them in time order. Details and figures are in `experiments/README.md`.
- **Greedy vs brute force loop closure selection.** The sample run has 16 ICP loop closures. For every budget from 1 to 16, greedy selection by spanning tree score came within 0.3% of the best score that checking every combination found. Greedy needed 1,496 score evaluations across all 16 budgets, while brute force needed 65,535. With just 3 loop closures picked by greedy, the average position error after optimizing was 5.43 cm, almost the same as 5.42 cm with all 16. Figures and the full table are in `results/greedy_vs_optimal/`.

## Setup

With [uv](https://docs.astral.sh/uv/) (what the team uses):

```bash
uv sync                      # makes .venv and installs everything (numpy, pygame, matplotlib, sympy, pytest)
uv run run_sim.py            # put "uv run" in front of any command below
```

Without uv: `python3 -m venv .venv && source .venv/bin/activate && pip install -r requirements.txt`, then run the commands below as written.

Adding a package: `uv add <name>` (it updates `pyproject.toml` and `uv.lock`, commit both).

## Run it

```bash
python run_sim.py                     # drive with the arrow keys
python run_sim.py --mode path         # autopilot drives two laps of the room
python run_sim.py --loops oracle      # start with oracle loop closures on
python run_sim.py --loops off         # wheels only, no loop closures (ICP is the default)
python run_sim.py --replay runs/sample # replay a saved run exactly
python run_sim.py --mode path --headless --loops oracle   # no window, simulate two laps and save
python -m pytest                      # tests
```

**Every run saves itself.** When you close the window (or press R to reset), the run is written to its own folder like `runs/2026-12-03_14-22-05_keys/`, named after what drove it (`keys`, `autopilot`, `autopilot-keys` or `replay`). Nothing to press. S saves early, and `--no-save` turns it off. Runs that barely moved are skipped. Your own runs stay out of git. `runs/sample/` is a shared example run that is committed.

The experiments run from the repo root as modules (about 10 seconds each, no window):

```bash
python -m experiments.trees_vs_uncertainty    # spanning trees vs map certainty
python -m experiments.greedy_vs_optimal_icp   # greedy vs brute force loop closure selection
python -m experiments.optimizer_animation     # GIF of the robot building its pose graph and the optimizer pulling it into place
```

## Controls

| Key | Action |
|---|---|
| Arrows | move in screen directions (up = up, right = right, two keys for diagonals), and the robot turns to face that way and drives |
| P | autopilot on/off (pressing an arrow also turns it off) |
| Space | pause |
| + / - | sim speed 1x, 2x, 4x, 8x |
| 1-6 | layers: real robot, odometry estimate + its pose graph and scan points, SLAM estimate, lidar flash, trails, pose graph at the real poses. At start: real robot, lidar and pose graph. |
| N | noise on/off |
| L | loop closures: off, oracle, ICP |
| O | run the optimizer now |
| R | reset (same seed) |
| S | save the run now (it also saves by itself when you close the window or reset) |
| Esc | quit |

## What you're looking at

One view of a 10 x 6 m rectangular room, in the plain white style of the MathWorks Tech Talk "Understanding SLAM Using Pose Graph Optimization". Everything is drawn in the same room.

The window starts with the real robot, its lidar and the pose graph drawn at the real poses. The blue SLAM estimate appears once the first loop closure lets the optimizer run. The odometry estimate, its own copy of the pose graph and its scan points are computed and saved every run. Press 2 to show them and 6 to hide the real-pose graph.

- **Green circle** is the real robot.
- **Gray circle** is where odometry (dead reckoning from the wheel encoders) thinks it is. It drifts because each wheel step has noise and the right wheel reads 0.4% long.
- **Blue ring** is the SLAM estimate of the robot, and each **blue dot** is SLAM's estimate of one pose. After every loop closure the optimizer moves all the poses until the edges agree. A blue dot sitting on its pink pose, and the blue ring around the green robot, mean SLAM got it right.
- **Corner shapes.** A circle, square, triangle and plus sign, one in each corner. A plain rectangle looks the same from opposite corners (turn it 180 degrees and nothing changes), so a scan alone could match the wrong corner. The shapes break that symmetry and give the lidar something to recognize when the robot comes back. The autopilot loop runs 1.5 m in from the walls to stay clear of them.
- **Lidar.** Sees all the way around the robot (360 degrees, 180 beams, one every 2 degrees, 8 m range), like most 2D lidars on small robots. A full sweep sees several walls at once, which pins down position and heading for ICP, and it matches an old scan no matter which way the robot faces when it comes back. Every 2 seconds of driving the robot drops a new pose and takes one scan from its real position. The scan flashes red and fades out. Change the timing with `keyframe_interval_s` and the field of view with `fov` and `num_beams` in `slam/config.py` (`math.radians(90)` with 61 beams is the old front-only sensor).
- **Pose graph (key 6).** Small pink circles are the poses, drawn where the robot really was. Pink lines are odometry edges (the "rubber bands" in the video). Blue lines are loop closures.
- **Odometry pose graph (key 2).** The same nodes and edges in gray, drawn where odometry thinks each pose was. It's what the robot starts from before optimizing. As odometry drifts it slides away from the pink one, and its loop closures stretch across the gap (the tension the optimizer removes). The optimized poses show up as blue dots on top of the pink ones (key 3).
- **Gray dots** (key 2) are each pose's lidar scan drawn at its odometry pose. That's the robot's map from odometry alone, and it slowly slides off the real walls.
- **Stuck on a wall.** Drive into a wall and the robot stops, but the wheels keep spinning, so odometry keeps counting. A red banner says so.
- **Bottom strip.** Poses, loop closures, independent loops (edges - poses + 1) and spanning trees (Kirchhoff's Matrix-Tree theorem on the graph Laplacian). **Certainty gained** is how much more certain the map can be than with odometry alone (the rise in log det of the Fisher information, at the true poses). **Tree prediction** is the same rise predicted from spanning trees alone (2 tau_p + tau_theta). Both start at 0 and climb together with every loop closure. See `experiments/README.md` for the full experiment.
- Other layouts: set `world = "video_room"` (8 x 4.5 m with a round obstacle) or `"office"` (12 x 8 m with a corridor) in `slam/config.py`, or add obstacles to `rect_room()` in `slam/world.py` (`polygon(...)` turns a list of corners into walls). Each room has its own autopilot loop in `ROUTES` in `slam/world.py`, so switching rooms switches the route. Set `waypoints` in `slam/config.py` to drive your own route instead.

## Code map

| File | What it does |
|---|---|
| `slam/config.py` | every tunable number (noise, lidar, keyframes, loop closure thresholds) |
| `slam/geometry.py` | SE(2) helpers: `compose`, `inverse`, `between`, `transform_points` |
| `slam/world.py` | walls, obstacles, raycasting, collisions |
| `slam/robot.py` | true robot motion, gets stuck on walls |
| `slam/sensors.py` | wheel odometry and lidar with noise |
| `slam/controllers.py` | arrow keys and waypoint autopilot |
| `slam/frontend.py` | keyframes, odometry edges, loop-closure search (oracle and ICP) |
| `slam/pose_graph.py` | nodes, edges, edge error, g2o read/write |
| `slam/graph_metrics.py` | Laplacian, connectivity, independent loops, spanning trees |
| `slam/estimator.py` | SLAM estimate shown in blue |
| `slam/icp.py` | ICP scan matching (point-to-plane least squares) |
| `slam/information.py` | Fisher information, weighted spanning trees, effective resistance |
| `slam/optimizer.py` | Gauss-Newton pose graph optimization |
| `slam/recorder.py` | records every step, saves each run to its own folder automatically |
| `slam/dataset.py` | `load_run` / `latest_run`: load a saved run, ICP test pairs, ready-made graphs |
| `slam/metrics.py` | RMSE, final and max position / heading error vs ground truth |
| `slam/sim.py` | wires it all together, no pygame, usable from notebooks |
| `slam/viz.py`, `run_sim.py` | pygame window and command line |
| `slam/hidpi_window.py` | sharp full-resolution window on Retina Macs (set `SLAM_NO_HIDPI=1` to turn it off) |
| `slam/edge_selection.py` | spanning tree score of a set of loop closures, and brute force search over every subset of a given size |
| `experiments/trees_vs_uncertainty.py` | spanning trees vs map certainty, writes its figures and tables to `results/trees_vs_uncertainty/` (not committed, run it to make them) |
| `experiments/greedy_vs_optimal_icp.py` | greedy vs brute force loop closure selection on the sample run's ICP loop closures, figures and `results.csv` in `results/greedy_vs_optimal/` (committed) |
| `experiments/optimizer_animation.py` | GIF of the robot building its pose graph from `runs/sample` and the optimizer pulling it into place, saved to `results/optimizer_animation/` (options: `--loops oracle`, `--speed 1`, `--run <folder>`, `--output <file>.gif`) |
| `tests/` | 67 pytest tests (`python -m pytest`) |
| `test_optimizer_manual.py`, `test_optimizer_dataset.py` | quick optimizer checks on a hand-made 3-pose graph and on `runs/sample` (run with `python <file>`) |
| `pose_graph_pseudocode.md` | the pose graph and optimizer plan, written before the code |
| `runs/sample/` | the committed example run (see below) |
| `docs/slam_demo.gif` | the demo at the top of this page |

## Conventions

- Units are meters and radians. A pose is `np.array([x, y, theta])` with theta in [-pi, pi).
- Point sets are **2xN** arrays (row 0 = x, row 1 = y).
- An edge `i -> j` stores `z` = pose of node j seen from node i, so perfect data gives `between(x_i, x_j) == z`.
- `node.true_pose` is ground truth for evaluation only. SLAM code must never read it.

## How the parts fit

**ICP** (`slam/icp.py`)

```python
pose, stats = icp(source, target, init=None, max_iter=30, tolerance=1e-6, max_correspondence_distance=0.5)
# source: 2xN new scan, target: 2xM old scan, both in their own robot frames
# pose:   [x, y, theta] so that transform_points(pose, source) lands on target
#         (= pose of the new keyframe seen from the old one = the loop-closure z)
# stats:  {"rmse", "point_to_plane_rmse", "correspondences", "inlier_ratio", "iterations", "converged"}
# the front end passes tolerance=icp_tolerance (1e-4) from slam/config.py
```

ICP only uses point pairs within `icp_max_correspondence_distance` (0.5 m by default). Farther pairs are rejected. `rmse` is calculated over those pairs, `point_to_plane_rmse` is the distance from each point to the matching wall, and `inlier_ratio` counts the points matched within 0.1 m. ICP is the default loop closure mode, and L cycles through off, oracle and ICP.

In ICP mode, each new pose looks for old poses within `loop_search_radius` (3.5 m) of where the robot thinks it is and tries ICP on the 3 closest. A match becomes a loop closure only if ICP converged (an update smaller than `icp_tolerance`), `point_to_plane_rmse < icp_max_plane_rmse` (8 cm) and `inlier_ratio > icp_min_inlier_ratio` (50%). These thresholds come from 678 logged attempts in all three rooms with the true answer known. The rule kept 79 to 111 correct matches per setup and accepted no wrong ones. The older rule (nearest-point `rmse` under 5 cm) rejected almost every correct match at 180 beams. Set `icp_verbose = True` in `slam/config.py` to print every attempt.

**Optimizer** (`slam/optimizer.py`)

```python
stats = optimize(graph, iterations=10, anchor=0)
# Gauss-Newton: builds H and b from every edge (graph.edge_error for the residual, edge.info as the weight),
# solves H dx = -b with the anchor pose pinned, and repeats until the correction is tiny
# updates every pose in place with graph.set_poses
# returns {"iterations", "error_before", "error_after"}  (graph.total_error())
```

It runs automatically after every accepted loop closure, or when you press O.

## Using saved runs (ICP, optimizer, plots)

You don't need the window for any of this. Load any run in a notebook or script from the repo root:

```python
from slam.dataset import load_run, latest_run
run = latest_run()            # newest run in runs/, or load_run("runs/sample")
run.summary["odometry_error_every_step"]      # RMSE, final and max position / heading error
```

**ICP.** Scan pairs with a starting guess and the true answer, so you can score ICP right away:

```python
from slam.icp import icp
for pair in run.icp_pairs("loop"):            # or "consecutive"; true_scans=True for noise-free scans
    pose, stats = icp(pair["source"], pair["target"], init=pair["init"])
    print(pair["i"], pair["j"], pose - pair["truth"])
```

**Optimizer.** A pose graph that starts from the odometry guess, plus the answer key:

```python
from slam.optimizer import optimize
graph = run.graph(loops="oracle")             # odometry edges + ground-truth loop closures with noise
optimize(graph)
print(run.evaluate(graph.poses()))            # RMSE / final error against the true poses
```

`run.graph("none")` gives odometry edges only, and `run.graph("recorded")` gives exactly what the robot built.

**What's in each run folder**

| File | What it is |
|---|---|
| `data.npz` | every number from the run (list below) |
| `summary.json` | odometry error and SLAM error: RMSE, mean, max, final position (m) and heading (deg), every step and at the poses. Also graph stats (poses, edges by kind, independent loops, spanning trees), distance driven, time stuck, settings, git commit |
| `replay.json` | the exact commands and settings: `python run_sim.py --replay <folder>` |
| `graph_odom.g2o` | the pose graph the robot built (odometry guess + any loop closures) |
| `graph_oracle.g2o` | odometry edges + ground-truth loop closures with noise, ready to test an optimizer |
| `graph_true.g2o` | same edges, nodes at the true poses (answer key) |
| `graph_est.g2o` | nodes at the current SLAM estimate |
| `loop_attempts.json` | every loop-closure attempt: which poses, ICP starting guess, ICP result, true answer, rmse, point-to-plane fit, inlier ratio, converged, accepted or not |
| `final.png` | the last frame |

`data.npz` arrays (T = physics steps at 1/60 s, K = poses, N = lidar beams, E = edges):

- every step: `t`, `cmd` [v, w], `true_poses`, `odom_poses`, `est_poses` (NaN until the optimizer first runs), `odom_increments`, `wheel_true` and `wheel_measured` [left, right meters], `stuck`, `n_poses`
- every pose: `kf_step`, `kf_stamp`, `kf_true`, `kf_odom`, `kf_pose`, `scan_ranges` and `scan_ranges_true` (K x N, NaN = no return), `beam_angles`
- the graph: `edges`, `edge_z`, `edge_info`, `edge_kind`, plus `oracle_edges`, `oracle_z`, `oracle_z_true`, `oracle_info`
- the room and settings: `world_size`, `world_segments`, `world_circles`, `dt`, `config_json`, `summary_json`

Anything with "true" in the name is ground truth. Use it to check answers, never inside SLAM code. The `.g2o` files use the same format as the public Intel Research Lab dataset, so `PoseGraph.load_g2o` reads both.

## References

- Grisetti, G., Kümmerle, R., Stachniss, C., & Burgard, W. (2010). A tutorial on graph-based SLAM. *IEEE Intelligent Transportation Systems Magazine, 2*(4), 31–43. https://doi.org/10.1109/MITS.2010.939925
- Khosoussi, K., Giamou, M., Sukhatme, G. S., Huang, S., Dissanayake, G., & How, J. P. (2019). Reliable graphs for SLAM. *The International Journal of Robotics Research, 38*(2–3), 260–298. https://doi.org/10.1177/0278364918823086
- Khosoussi, K., Huang, S., & Dissanayake, G. (2016). Tree-connectivity: Evaluating the graphical structure of SLAM. In *2016 IEEE International Conference on Robotics and Automation (ICRA)* (pp. 1316–1322). IEEE. https://doi.org/10.1109/ICRA.2016.7487264
- Macenski, S., & Jambrecic, I. (2021). SLAM Toolbox: SLAM for the dynamic world. *Journal of Open Source Software, 6*(61), 2783. https://doi.org/10.21105/joss.02783
- MathWorks. (2020, July 16). *Understanding SLAM using pose graph optimization | Autonomous Navigation, part 3* [Video]. https://www.mathworks.com/videos/autonomous-navigation-part-3-understanding-slam-using-pose-graph-optimization-1594984678407.html
- Stachniss, C. (2020). *Graph-based SLAM using pose graphs* [Video]. YouTube. https://www.youtube.com/watch?v=uHbRKvD8TWg
