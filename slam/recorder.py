"""Records everything that happens in a run and saves it to its own folder automatically.

Every run (window, headless or replay) is saved to runs/<date>_<time>_<mode>/ with:

    data.npz             all the numbers (see README "Run folders" or slam/dataset.py)
    summary.json         RMSE / final error, graph stats, settings, file list
    replay.json          the exact commands + settings, to replay the run
    graph_odom.g2o       pose graph as the robot built it (odometry initial guess + any loop closures)
    graph_oracle.g2o     odometry edges + ground-truth loop closures with noise, ready for testing an optimizer
    graph_true.g2o       same edges, nodes at the TRUE poses (the answer key)
    graph_est.g2o        nodes at the current SLAM estimate (same as odom until the optimizer works)
    loop_attempts.json   every loop-closure attempt (ICP inputs, outputs, ground truth, accepted or not)
    final.png            screenshot of the last frame (window runs only)

Load a run in a notebook with slam.dataset.load_run(...) or latest_run().
"""
import datetime
import json
import os
import subprocess
import numpy as np

from .geometry import between, wrap_angle
from .metrics import error_report
from .pose_graph import PoseGraph
from . import graph_metrics as gm

NAN3 = (np.nan, np.nan, np.nan)


class Recorder:
    """One row per physics step (1/60 s)."""

    def __init__(self):
        self.t, self.cmd, self.true, self.odom, self.inc, self.stuck = [], [], [], [], [], []
        self.wheel_true, self.wheel_meas, self.est, self.n_poses = [], [], [], []

    def log(self, t, v, w, true_pose, odom_pose, increment, stuck,
            wheel_true=(np.nan, np.nan), wheel_meas=(np.nan, np.nan), est_pose=None, n_poses=0):
        self.t.append(t)
        self.cmd.append((v, w))
        self.true.append(np.array(true_pose))
        self.odom.append(np.array(odom_pose))
        self.inc.append(np.array(increment))
        self.stuck.append(bool(stuck))
        self.wheel_true.append(tuple(wheel_true))
        self.wheel_meas.append(tuple(wheel_meas))
        self.est.append(np.array(NAN3 if est_pose is None else est_pose, dtype=float))
        self.n_poses.append(int(n_poses))

    def __len__(self):
        return len(self.t)


# ---------- helpers ----------
def new_run_dir(root="runs", mode="run"):
    """A fresh folder name like runs/2026-12-03_14-22-05_keys (not created yet)."""
    stamp = datetime.datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    path = os.path.join(root, f"{stamp}_{mode}")
    n = 2
    while os.path.exists(path):
        path = os.path.join(root, f"{stamp}_{mode}_{n}")
        n += 1
    return path


def distance_traveled(sim):
    P = np.array(sim.recorder.true).reshape(-1, 3)
    return float(np.sum(np.hypot(*np.diff(P[:, :2], axis=0).T))) if len(P) > 1 else 0.0


def worth_saving(sim):
    """Skip runs where nothing happened (opened the window and closed it)."""
    return len(sim.recorder) > 0 and (distance_traveled(sim) > 0.3 or sim.t > 3.0)


def oracle_loop_edges(sim):
    """Ground-truth loop closures for every pose that revisits an earlier spot (nearest earlier pose only).

    Returns a list of (i, j, z_noisy, z_true). Same rule and noise as the oracle mode, with its own seeded
    random stream so the saved graph is reproducible.
    """
    fe = sim.cfg.frontend
    rng = np.random.default_rng(sim.cfg.seed + 7919)
    nodes = sim.graph.nodes
    out = []
    for j in range(len(nodes)):
        best = None
        for i in range(j - fe.loop_min_gap + 1):
            d = float(np.hypot(*(nodes[i].true_pose[:2] - nodes[j].true_pose[:2])))
            if d < fe.oracle_max_dist and (best is None or d < best[0]):
                best = (d, i)
        if best:
            i = best[1]
            z_true = between(nodes[i].true_pose, nodes[j].true_pose)
            z = z_true + rng.normal(0.0, fe.oracle_noise)
            z[2] = float(wrap_angle(z[2]))
            out.append((i, j, z, z_true))
    return out


def _git_commit():
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True,
                              cwd=os.path.dirname(os.path.abspath(__file__)), timeout=2).stdout.strip() or None
    except Exception:
        return None


def run_summary(sim, mode, oracle_edges):
    rec, g = sim.recorder, sim.graph
    true_steps = np.array(rec.true).reshape(-1, 3)
    kf_true = np.array([n.true_pose for n in g.nodes]).reshape(-1, 3)
    kf_odom = np.array([n.odom_pose for n in g.nodes]).reshape(-1, 3)
    kf_est = g.poses().reshape(-1, 3)
    n, pairs = len(g.nodes), g.pairs()
    trees = gm.spanning_tree_log10(n, pairs)
    est_live = getattr(sim.estimator, "available", False)
    kinds = {}
    for e in g.edges:
        kinds[e.kind] = kinds.get(e.kind, 0) + 1
    oracle_pairs = [(e.i, e.j) for e in g.edges if e.kind == "odom"] + [(i, j) for i, j, _, _ in oracle_edges]
    oracle_trees = gm.spanning_tree_log10(n, oracle_pairs)
    attempts = sim.frontend.attempts
    return {
        "created": datetime.datetime.now().isoformat(timespec="seconds"),
        "mode": mode,
        "seed": sim.cfg.seed,
        "world": sim.cfg.world,
        "loop_mode": sim.cfg.frontend.loop_mode,
        "noise": bool(sim.cfg.odom.noise),
        "git_commit": _git_commit(),
        "duration_s": round(sim.t, 3),
        "steps": len(rec),
        "distance_m": round(distance_traveled(sim), 3),
        "time_stuck_s": round(sum(rec.stuck) * sim.cfg.dt, 3),
        "graph": {
            "poses": n,
            "edges_by_kind": kinds,
            "independent_loops": gm.independent_loops(n, pairs),
            "spanning_trees_log10": None if trees == -np.inf else round(float(trees), 4),
            "spanning_trees": gm.format_tree_count(trees),
        },
        "graph_with_oracle_loops": {
            "loop_edges": len(oracle_edges),
            "independent_loops": gm.independent_loops(n, oracle_pairs),
            "spanning_trees_log10": None if oracle_trees == -np.inf else round(float(oracle_trees), 4),
            "spanning_trees": gm.format_tree_count(oracle_trees),
        },
        # the comparison metrics from our team meeting (RMSE, final position and heading error)
        "odometry_error_every_step": error_report(np.array(rec.odom), true_steps),
        "odometry_error_at_poses": error_report(kf_odom, kf_true),
        "slam_error_every_step": error_report(np.array(rec.est), true_steps) if est_live else None,
        "slam_error_at_poses": error_report(kf_est, kf_true) if est_live else None,
        "loop_closure_attempts": len(attempts),
        "loop_closures_accepted": sum(1 for a in attempts if a.get("accepted")),
        "optimizer_runs": getattr(sim.estimator, "history", []),
    }


README_TXT = """Run folder saved automatically by run_sim.py.

Load it in Python (from the repo root):
    from slam.dataset import load_run
    run = load_run("{folder}")

Files
  data.npz            every number from the run (see the list in slam/dataset.py)
  summary.json        RMSE / final error of odometry (and SLAM once the optimizer works), graph stats, settings
  replay.json         replay exactly:  python run_sim.py --replay {folder}
  graph_odom.g2o      pose graph as the robot built it (odometry guess + any loop closures it made)
  graph_oracle.g2o    odometry edges + ground-truth loop closures with noise (ready to test an optimizer)
  graph_true.g2o      same edges as graph_odom, nodes at the TRUE poses (the answer key)
  graph_est.g2o       nodes at the current SLAM estimate
  loop_attempts.json  every loop-closure attempt with inputs, outputs and the true answer
  final.png           last frame of the window (window runs only)
"""


def save_run(sim, folder, mode="run"):
    """Write the whole run to `folder` (created if needed). Safe to call again to overwrite."""
    os.makedirs(folder, exist_ok=True)
    rec, g = sim.recorder, sim.graph
    K, N = len(g.nodes), len(sim.lidar.angles)
    oracle = oracle_loop_edges(sim)
    summary = run_summary(sim, mode, oracle)

    def arr(x, shape):
        return np.array(x, dtype=float).reshape(shape)

    np.savez_compressed(
        os.path.join(folder, "data.npz"),
        # one row per physics step (dt = 1/60 s)
        t=np.array(rec.t), cmd=arr(rec.cmd, (-1, 2)),
        true_poses=arr(rec.true, (-1, 3)), odom_poses=arr(rec.odom, (-1, 3)), est_poses=arr(rec.est, (-1, 3)),
        odom_increments=arr(rec.inc, (-1, 3)),
        wheel_true=arr(rec.wheel_true, (-1, 2)), wheel_measured=arr(rec.wheel_meas, (-1, 2)),
        stuck=np.array(rec.stuck, dtype=bool), n_poses=np.array(rec.n_poses, dtype=int),
        # one row per pose (keyframe) in the graph
        kf_step=np.array(sim.keyframe_steps, dtype=int), kf_stamp=np.array([n.stamp for n in g.nodes]),
        kf_true=arr([n.true_pose for n in g.nodes], (-1, 3)), kf_odom=arr([n.odom_pose for n in g.nodes], (-1, 3)),
        kf_pose=g.poses().reshape(-1, 3),
        beam_angles=sim.lidar.angles,
        scan_ranges=arr(sim.keyframe_ranges, (K, N)), scan_ranges_true=arr(sim.keyframe_true_ranges, (K, N)),
        # the pose graph the robot built
        edges=np.array(g.pairs(), dtype=int).reshape(-1, 2), edge_z=arr([e.z for e in g.edges], (-1, 3)),
        edge_info=arr([e.info for e in g.edges], (-1, 3, 3)), edge_kind=np.array([e.kind for e in g.edges], dtype=str),
        # ground-truth loop closures (for testing the optimizer before ICP works)
        oracle_edges=np.array([(i, j) for i, j, _, _ in oracle], dtype=int).reshape(-1, 2),
        oracle_z=arr([z for _, _, z, _ in oracle], (-1, 3)), oracle_z_true=arr([zt for _, _, _, zt in oracle], (-1, 3)),
        oracle_info=np.diag(np.asarray(sim.cfg.frontend.loop_info, dtype=float)),
        # the room, so plots can draw the walls
        world_size=np.array([sim.world.width, sim.world.height]),
        world_segments=sim.world.segments, world_circles=sim.world.circles.reshape(-1, 3),
        dt=np.array(sim.cfg.dt), config_json=np.array(sim.cfg.to_json()), summary_json=np.array(json.dumps(summary)),
    )
    with open(os.path.join(folder, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    with open(os.path.join(folder, "replay.json"), "w") as f:
        json.dump({"seed": sim.cfg.seed, "dt": sim.cfg.dt, "mode": mode,
                   "config": sim.cfg.to_dict(), "commands": [list(c) for c in rec.cmd]}, f)
    with open(os.path.join(folder, "loop_attempts.json"), "w") as f:
        json.dump(sim.frontend.attempts, f, indent=1)
    with open(os.path.join(folder, "README.txt"), "w") as f:
        f.write(README_TXT.format(folder=folder))

    g.save_g2o(os.path.join(folder, "graph_odom.g2o"), "odom")
    g.save_g2o(os.path.join(folder, "graph_true.g2o"), "true")
    g.save_g2o(os.path.join(folder, "graph_est.g2o"), "pose")
    og = PoseGraph()
    for node in g.nodes:
        og.add_node(node.odom_pose, node.odom_pose, node.true_pose)
    for e in g.edges:
        if e.kind == "odom":
            og.add_edge(e.i, e.j, e.z, e.info, "odom")
    for i, j, z, _ in oracle:
        og.add_edge(i, j, z, sim.cfg.frontend.loop_info, "oracle")
    og.save_g2o(os.path.join(folder, "graph_oracle.g2o"), "pose")
    return folder


def load_commands(path):
    """Read replay commands from a run folder or a replay .json file."""
    if os.path.isdir(path):
        path = os.path.join(path, "replay.json")
    with open(path) as f:
        return json.load(f)
