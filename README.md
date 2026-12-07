# Robot-SLAM-analysis

A 2D pose graph SLAM simulator for our discrete math project. A differential-drive robot drives around a room with walls and obstacles. It has a lidar and wheel odometry, both with noise, and builds a pose graph as it goes. The plan is to add ICP loop closures and a Gauss-Newton optimizer, then study how the graph's structure (cycles, spanning trees) relates to map error and uncertainty.

## Setup

With [uv](https://docs.astral.sh/uv/) (what the team uses):

```bash
uv sync                      # makes .venv and installs everything (numpy, pygame, matplotlib, sympy, pytest)
uv run run_sim.py            # put "uv run" in front of any command below
```

Without uv: `python3 -m venv .venv && source .venv/bin/activate && pip install -r requirements.txt`, then run the commands below as written.

Adding a package: `uv add <name>` (it updates `pyproject.toml` and `uv.lock`, commit both).

## ICP draft (`icp.py`)

Current ICP code is a rough draft but has most of the functions needed. Currently just creates some fake data and performs point to plane icp

How to run

Requires Python 3.12 or newer and uv.

```bash
uv sync
uv run icp.py
```

Also can you guys use uv for python packages, its like really easy

## Run it

```bash
python run_sim.py                     # drive with the arrow keys
python run_sim.py --mode path         # autopilot drives two laps of the room
python run_sim.py --loops oracle      # start with oracle loop closures on
python run_sim.py --replay runs/sample # replay a saved run exactly
python run_sim.py --mode path --headless --loops oracle   # no window, simulate two laps and save
python -m pytest                      # tests
```

**Every run saves itself.** When you close the window (or press R to reset), the run is written to its own folder like `runs/2026-12-03_14-22-05_keys/`. Nothing to press. S saves early, and `--no-save` turns it off. Runs that barely moved are skipped. Your own runs stay out of git. `runs/sample/` is a shared example run that is committed.

## Controls

| Key | Action |
|---|---|
| Arrows | move in screen directions (up = up, right = right, two keys for diagonals); the robot turns to face that way and drives |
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

For now the window starts with the real robot, its lidar and the pose graph drawn at the real poses, and the estimated pose stays empty until the SLAM code works. The odometry estimate, its own copy of the pose graph and its scan points are still computed and saved every run. Press 2 to show them and 6 to hide the real-pose graph.

- **Green circle** is the real robot.
- **Gray circle** is where odometry (dead reckoning from the wheel encoders) thinks it is. It drifts because each wheel step has noise and the right wheel reads 0.4% long.
- **Blue circle** is the SLAM estimate. It appears once `slam/optimizer.py` works.
- **Corner shapes.** A circle, square, triangle and plus sign, one in each corner. A plain rectangle looks the same from opposite corners (turn it 180 degrees and nothing changes), so a scan alone could match the wrong corner. The shapes break that symmetry and give the lidar something to recognize when the robot comes back. The autopilot loop runs 1.5 m in from the walls to stay clear of them.
- **Lidar.** Sees all the way around the robot (360 degrees, 180 beams, one every 2 degrees, 8 m range), like most 2D lidars on small robots. A full sweep sees several walls at once, which pins down position and heading for ICP, and it matches an old scan no matter which way the robot faces when it comes back. Every 2 seconds of driving the robot drops a new pose and takes one scan from its real position. The scan flashes red and fades out. Change the timing with `keyframe_interval_s` and the field of view with `fov` and `num_beams` in `slam/config.py` (`math.radians(90)` with 61 beams is the old front-only sensor).
- **Pose graph (key 6).** Small pink circles are the poses, drawn where the robot really was. Pink lines are odometry edges (the "rubber bands" in the video). Blue lines are loop closures.
- **Odometry pose graph (key 2).** The same nodes and edges in gray, drawn where odometry thinks each pose was. It's what the robot starts from before optimizing. As odometry drifts it slides away from the pink one, and its loop closures stretch across the gap (the tension the optimizer removes). Once `slam/optimizer.py` works, the optimized graph shows up in blue with the SLAM estimate (key 3).
- **Gray dots** (key 2) are each pose's lidar scan drawn at its odometry pose. That's the robot's map from odometry alone, and it slowly slides off the real walls.
- **Stuck on a wall.** Drive into a wall and the robot stops, but the wheels keep spinning, so odometry keeps counting. A red banner says so.
- **Bottom strip.** Poses, loop closures, independent loops (edges - poses + 1) and spanning trees (Kirchhoff's Matrix-Tree theorem on the graph Laplacian). **Certainty gained** is how much more certain the map can be than with odometry alone (the rise in log det of the Fisher information, at the true poses). **Tree prediction** is the same rise predicted from spanning trees alone (2 tau_p + tau_theta). Both start at 0 and climb together with every loop closure. See `experiments/README.md` for the full experiment.
- Other layouts: set `world = "video_room"` (8 x 4.5 m with a round obstacle) or `"office"` (12 x 8 m with a corridor) in `slam/config.py`, or add obstacles to `rect_room()` in `slam/world.py` (`polygon(...)` turns a list of corners into walls).

## Code map

| File | What it does | Status |
|---|---|---|
| `slam/config.py` | every tunable number (noise, lidar, keyframes, loop closure thresholds) | done |
| `slam/geometry.py` | SE(2) helpers: `compose`, `inverse`, `between`, `transform_points` | done |
| `slam/world.py` | walls, obstacles, raycasting, collisions | done |
| `slam/robot.py` | true robot motion, gets stuck on walls | done |
| `slam/sensors.py` | wheel odometry and lidar with noise | done |
| `slam/controllers.py` | arrow keys and waypoint autopilot | done |
| `slam/frontend.py` | keyframes, odometry edges, loop-closure search (oracle and ICP) | done, ICP path waits on `icp.py` |
| `slam/pose_graph.py` | nodes, edges, edge error, g2o read/write | done |
| `slam/graph_metrics.py` | Laplacian, connectivity, independent loops, spanning trees | done |
| `slam/estimator.py` | SLAM estimate shown in blue | waits on `optimizer.py` |
| `slam/icp.py` | **ICP scan matching** | **TODO** |
| `slam/optimizer.py` | **Gauss-Newton pose graph optimization** | **TODO** |
| `slam/recorder.py` | records every step, saves each run to its own folder automatically | done |
| `slam/dataset.py` | `load_run` / `latest_run`: load a saved run, ICP test pairs, ready-made graphs | done |
| `slam/metrics.py` | RMSE, final and max position / heading error vs ground truth | done |
| `slam/sim.py` | wires it all together, no pygame, usable from notebooks | done |
| `slam/viz.py`, `run_sim.py` | pygame window and command line | done |
| `slam/hidpi_window.py` | sharp full-resolution window on Retina Macs (set `SLAM_NO_HIDPI=1` to turn it off) | done |

## Conventions

- Units are meters and radians. A pose is `np.array([x, y, theta])` with theta in [-pi, pi).
- Point sets are **2xN** arrays (row 0 = x, row 1 = y), the same as the ICP notebook.
- An edge `i -> j` stores `z` = pose of node j seen from node i, so perfect data gives `between(x_i, x_j) == z`.
- `node.true_pose` is ground truth for evaluation only. SLAM code must never read it.

## Contracts for the TODO parts

**ICP** (`slam/icp.py`)

```python
pose, stats = icp(source, target, init=np.zeros(3), max_iter=30)
# source: 2xN new scan, target: 2xM old scan, both in their own robot frames
# pose:   [x, y, theta] so that transform_points(pose, source) lands on target
#         (= pose of the new keyframe seen from the old one = the loop-closure z)
# stats:  {"rmse", "inlier_ratio", "iterations", "converged"}
```

Press L twice to switch to ICP mode. Matches are accepted when `rmse < icp_max_rmse` and `inlier_ratio > icp_min_inlier_ratio` (`slam/config.py`).

**Optimizer** (`slam/optimizer.py`)

```python
stats = optimize(graph, iterations=10, anchor=0)
# update graph.nodes[k].pose in place (use graph.set_poses), pin the anchor node
# use graph.edge_error(edge) for each residual and edge.info as its weight
# return {"iterations", "error_before", "error_after"}  (graph.total_error())
```

It runs automatically after every accepted loop closure, or when you press O.

## Using saved runs (ICP, optimizer, plots)

You don't need the window for any of this. Load any run in a notebook or script from the repo root:

```python
from slam.dataset import load_run, latest_run
run = latest_run()            # newest run in runs/, or load_run("runs/sample")
run.summary["odometry_error_every_step"]      # RMSE, final and max position / heading error
```

**ICP.** Scan pairs with a starting guess and the true answer, so you can score your ICP right away:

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
| `summary.json` | odometry error (and SLAM error once the optimizer works): RMSE, mean, max, final position (m) and heading (deg), every step and at the poses. Also graph stats (poses, edges by kind, independent loops, spanning trees), distance driven, time stuck, settings, git commit |
| `replay.json` | the exact commands and settings: `python run_sim.py --replay <folder>` |
| `graph_odom.g2o` | the pose graph the robot built (odometry guess + any loop closures) |
| `graph_oracle.g2o` | odometry edges + ground-truth loop closures with noise, ready to test an optimizer |
| `graph_true.g2o` | same edges, nodes at the true poses (answer key) |
| `graph_est.g2o` | nodes at the current SLAM estimate |
| `loop_attempts.json` | every loop-closure attempt: which poses, ICP starting guess, ICP result, true answer, rmse, inlier ratio, accepted or not |
| `final.png` | the last frame |

`data.npz` arrays (T = physics steps at 1/60 s, K = poses, N = lidar beams, E = edges):

- every step: `t`, `cmd` [v, w], `true_poses`, `odom_poses`, `est_poses` (NaN until the optimizer works), `odom_increments`, `wheel_true` and `wheel_measured` [left, right meters], `stuck`, `n_poses`
- every pose: `kf_step`, `kf_stamp`, `kf_true`, `kf_odom`, `kf_pose`, `scan_ranges` and `scan_ranges_true` (K x N, NaN = no return), `beam_angles`
- the graph: `edges`, `edge_z`, `edge_info`, `edge_kind`, plus `oracle_edges`, `oracle_z`, `oracle_z_true`, `oracle_info`
- the room and settings: `world_size`, `world_segments`, `world_circles`, `dt`, `config_json`, `summary_json`

Anything with "true" in the name is ground truth. Use it to check answers, never inside SLAM code. The `.g2o` files use the same format as the public Intel Research Lab dataset, so `PoseGraph.load_g2o` reads both.
