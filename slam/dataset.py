"""Load a saved run for ICP, optimizer or plotting work (no pygame needed).

    from slam.dataset import load_run, latest_run
    run = latest_run()                 # newest folder in runs/   (or load_run("runs/sample"))
    run.summary["odometry_error_every_step"]["rmse_position_m"]

    # ICP (Zaraius): pairs of scans with a starting guess and the true answer
    for pair in run.icp_pairs("loop"):
        pose, stats = icp(pair["source"], pair["target"], init=pair["init"])
        print(pair["i"], pair["j"], pose - pair["truth"])

    # Optimizer (David): a pose graph ready to optimize, plus the answer key
    graph = run.graph(loops="oracle")  # odometry edges + ground-truth loop closures with noise
    optimize(graph)
    print(run.evaluate(graph.poses())) # RMSE / final error vs the true poses

Arrays on a Run (T = physics steps at 1/60 s, K = poses in the graph, N = lidar beams, E = edges)
    t (T,)  cmd (T,2) [v, w]  true_poses / odom_poses / est_poses (T,3) [x, y, theta]
    odom_increments (T,3)  wheel_true / wheel_measured (T,2) [left, right] meters per step
    stuck (T,) bool  n_poses (T,)
    kf_step (K,)  kf_stamp (K,)  kf_true / kf_odom / kf_pose (K,3)
    beam_angles (N,)  scan_ranges / scan_ranges_true (K,N), NaN = no return
    edges (E,2)  edge_z (E,3)  edge_info (E,3,3)  edge_kind (E,)
    oracle_edges (L,2)  oracle_z / oracle_z_true (L,3)  oracle_info (3,3)
    world_size (2,)  world_segments (S,4)  world_circles (C,3)
Anything with "true" in its name is ground truth: use it to check answers, never inside SLAM code.
"""
import glob
import json
import os
import numpy as np

from .config import SimConfig
from .geometry import between, transform_points
from .metrics import error_report
from .pose_graph import PoseGraph
from .world import World


class Run:
    def __init__(self, folder):
        self.folder = folder
        with np.load(os.path.join(folder, "data.npz"), allow_pickle=False) as d:
            for key in d.files:
                setattr(self, key, d[key])
        self.summary = json.loads(str(self.summary_json))
        self.config = SimConfig.from_dict(json.loads(str(self.config_json)))
        self.world = World(float(self.world_size[0]), float(self.world_size[1]),
                           self.world_segments, self.world_circles)

    def __repr__(self):
        return (f"Run({self.folder!r}: {self.summary['duration_s']} s, {len(self.kf_true)} poses, "
                f"{len(self.edges)} edges, {len(self.oracle_edges)} oracle loop closures)")

    @property
    def num_poses(self):
        return len(self.kf_true)

    # ---------- scans ----------
    def scan_points(self, k, true=False):
        """2xM lidar points of pose k in that pose's own frame (noise-free if true=True)."""
        r = (self.scan_ranges_true if true else self.scan_ranges)[k]
        ok = ~np.isnan(r)
        return np.vstack([r[ok] * np.cos(self.beam_angles[ok]), r[ok] * np.sin(self.beam_angles[ok])])

    def scan_points_world(self, k, which="true"):
        """Scan k drawn in the room using the true, odometry ('odom') or estimated ('est') pose."""
        pose = {"true": self.kf_true, "odom": self.kf_odom, "est": self.kf_pose}[which][k]
        return transform_points(pose, self.scan_points(k))

    # ---------- relative poses ----------
    def true_relative(self, i, j):
        """True pose of j seen from i (what a perfect ICP or loop closure would return)."""
        return between(self.kf_true[i], self.kf_true[j])

    def odom_relative(self, i, j):
        """Odometry's guess of the same thing (the usual starting guess for ICP)."""
        return between(self.kf_odom[i], self.kf_odom[j])

    def icp_pairs(self, kind="loop", max_dist=1.5, min_gap=5, true_scans=False):
        """Scan pairs for testing ICP, each a dict with source, target (2xN), init, truth, i, j.

        kind="consecutive": every pose against the one before it.
        kind="loop": pose j against every earlier pose i (at least min_gap back) that was truly within
                     max_dist meters, which are the loop closures ICP should find.
        Matches the ICP contract: transform_points(truth, source) lands on target.
        """
        pairs = []
        if kind == "consecutive":
            ij = [(k - 1, k) for k in range(1, self.num_poses)]
        else:
            ij = [(i, j) for j in range(self.num_poses) for i in range(j - min_gap + 1)
                  if np.hypot(*(self.kf_true[i, :2] - self.kf_true[j, :2])) < max_dist]
        for i, j in ij:
            pairs.append({"i": i, "j": j,
                          "source": self.scan_points(j, true_scans), "target": self.scan_points(i, true_scans),
                          "init": self.odom_relative(i, j), "truth": self.true_relative(i, j)})
        return pairs

    # ---------- pose graph ----------
    def graph(self, loops="recorded"):
        """PoseGraph starting from the odometry guess, with true poses and scans attached.

        loops="recorded": every edge the robot made during the run
        loops="oracle":   odometry edges + ground-truth loop closures with noise (best for testing an optimizer)
        loops="none":     odometry edges only
        """
        g = PoseGraph()
        for k in range(self.num_poses):
            g.add_node(self.kf_odom[k], self.kf_odom[k], self.kf_true[k], self.scan_points(k), float(self.kf_stamp[k]))
        for (i, j), z, info, kind in zip(self.edges, self.edge_z, self.edge_info, self.edge_kind):
            if kind == "odom" or loops == "recorded":
                g.add_edge(i, j, z, info, str(kind))
        if loops == "oracle":
            for (i, j), z in zip(self.oracle_edges, self.oracle_z):
                g.add_edge(i, j, z, self.oracle_info, "oracle")
        return g

    # ---------- evaluation ----------
    def evaluate(self, poses):
        """RMSE / final position and heading error of K estimated poses against the true poses."""
        return error_report(poses, self.kf_true)


def list_runs(root="runs"):
    return sorted(d for d in glob.glob(os.path.join(root, "*")) if os.path.isfile(os.path.join(d, "data.npz")))


def latest_run(root="runs"):
    runs = list_runs(root)
    if not runs:
        raise FileNotFoundError(f"no saved runs in {root}/ yet (drive the simulator, then close it)")
    return Run(max(runs, key=os.path.getmtime))


def load_run(folder):
    return Run(folder)
