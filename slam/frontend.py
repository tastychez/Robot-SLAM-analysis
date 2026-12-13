"""Front end: turns the sensor stream into pose graph nodes and edges.

- a keyframe (node + lidar scan) every keyframe_interval_s seconds of driving, judged by ODOMETRY
- an odometry edge between consecutive keyframes
- loop-closure edges from the oracle (ground truth + noise) or ICP scan matching
"""
import numpy as np

from .geometry import compose, between, wrap_angle
from . import icp as icp_module


class Frontend:
    def __init__(self, cfg, graph, rng):
        self.cfg = cfg
        self.graph = graph
        self.rng = rng
        self.since_keyframe = np.zeros(3)   # odometry motion since the last keyframe
        self.time_since_keyframe = 0.0
        self.last_result = None             # last loop-closure attempt (for the HUD)
        self.attempts = []                  # every loop-closure attempt, saved with the run (for tuning ICP)

    def on_odometry(self, increment, dt):
        self.since_keyframe = compose(self.since_keyframe, increment)
        self.time_since_keyframe += dt

    def keyframe_due(self):
        if self.time_since_keyframe < self.cfg.keyframe_interval_s:
            return False
        s = self.since_keyframe
        return np.hypot(s[0], s[1]) >= self.cfg.keyframe_min_move or abs(s[2]) >= self.cfg.keyframe_min_turn

    def add_keyframe(self, odom_pose, scan_points, true_pose, stamp):
        """Add a node. Its initial guess chains odometry from the previous node's CURRENT estimate."""
        g = self.graph
        if g.nodes:
            prev = g.nodes[-1]
            z = between(prev.odom_pose, odom_pose)
            k = g.add_node(compose(prev.pose, z), odom_pose, true_pose, scan_points, stamp)
            g.add_edge(k - 1, k, z, self.cfg.odom_info, "odom")
        else:
            k = g.add_node(odom_pose, odom_pose, true_pose, scan_points, stamp)
        self.since_keyframe = np.zeros(3)
        self.time_since_keyframe = 0.0
        return k

    # ---------- loop closures ----------
    def try_loop_closure(self, k):
        mode = self.cfg.loop_mode
        if mode == "off":
            return None
        if k < self.cfg.loop_min_gap:
            if mode == "icp" and self.cfg.icp_verbose:
                print(f"ICP node {k}: waiting for {self.cfg.loop_min_gap} keyframes")
            return None
        result = self._oracle(k) if mode == "oracle" else self._icp(k)
        self.last_result = result
        return result

    def _oracle(self, k):
        """Pretend loop closure: 'recognize' a place using ground truth, add a slightly noisy edge.

        Only for testing the graph and optimizer before ICP works. Real SLAM can't do this.
        """
        nodes = self.graph.nodes
        new = nodes[k]
        best = None
        for i in range(k - self.cfg.loop_min_gap + 1):
            d = float(np.hypot(*(nodes[i].true_pose[:2] - new.true_pose[:2])))
            if d < self.cfg.oracle_max_dist and (best is None or d < best[0]):
                best = (d, i)
        if best is None:
            return None
        i = best[1]
        z = between(nodes[i].true_pose, new.true_pose) + self.rng.normal(0.0, self.cfg.oracle_noise)
        z[2] = float(wrap_angle(z[2]))
        self.graph.add_edge(i, k, z, self.cfg.loop_info, "oracle")
        self.attempts.append({"kind": "oracle", "i": i, "j": k, "accepted": True, "z": z.tolist()})
        return {"kind": "oracle", "accepted": True, "i": i, "j": k, "msg": f"oracle loop closure {i} -> {k}"}

    def _icp(self, k):
        """Real loop closure: search near the current ESTIMATE, align scans with ICP, accept good matches."""
        nodes = self.graph.nodes
        new = nodes[k]
        if not self._scan_ok(new):                 # too few lidar returns to match (e.g. nothing in range)
            if self.cfg.icp_verbose:
                print(f"ICP node {k}: scan has too few points, skipping")
            return None
        cands = []
        for i in range(k - self.cfg.loop_min_gap + 1):
            d = float(np.hypot(*(nodes[i].pose[:2] - new.pose[:2])))
            if d < self.cfg.loop_search_radius and self._scan_ok(nodes[i]):
                cands.append((d, i))
        if not cands:
            if self.cfg.icp_verbose:
                print(f"ICP node {k}: no candidates within {self.cfg.loop_search_radius:.2f} m")
            return None
        cands.sort()
        best = None
        for _, i in cands[:3]:
            init = between(nodes[i].pose, new.pose)
            pose, stats = icp_module.icp(
                new.scan, nodes[i].scan, init=init, tolerance=self.cfg.icp_tolerance,
                max_correspondence_distance=self.cfg.icp_max_correspondence_distance,
            )
            ok = self.icp_accepts(stats)
            if self.cfg.icp_verbose:   # tuning output, off by default (icp_verbose in slam/config.py)
                print(
                    f"ICP {i}->{k}: point-plane rmse={stats['point_to_plane_rmse']:.4f} m, "
                    f"nearest rmse={stats['rmse']:.4f} m, "
                    f"inliers={stats['inlier_ratio']:.1%}, "
                    f"correspondences={stats['correspondences']}, "
                    f"iterations={stats['iterations']}, converged={stats['converged']} "
                    f"=> {'ACCEPT' if ok else 'REJECT'}"
                )
            self.attempts.append({"kind": "icp", "i": i, "j": k, "accepted": bool(ok), "init": init.tolist(),
                                  "result": np.asarray(pose, dtype=float).tolist(),
                                  "truth": between(nodes[i].true_pose, new.true_pose).tolist(),
                                  "rmse": float(stats.get("rmse", np.nan)),
                                  "point_to_plane_rmse": float(stats.get("point_to_plane_rmse", np.nan)),
                                  "inlier_ratio": float(stats.get("inlier_ratio", np.nan)),
                                  "converged": bool(stats.get("converged", False)),
                                  "iterations": int(stats.get("iterations", -1))})
            if ok and (best is None or stats["point_to_plane_rmse"] < best[2]["point_to_plane_rmse"]):
                best = (i, pose, stats)
        if best is None:
            return {"kind": "icp", "accepted": False, "msg": f"ICP: no good match for node {k}"}
        i, pose, stats = best
        self.graph.add_edge(i, k, pose, self.cfg.loop_info, "loop")
        return {"kind": "icp", "accepted": True, "i": i, "j": k, "stats": stats,
                "msg": f"ICP loop closure {i} -> {k} (fit {100 * stats['point_to_plane_rmse']:.1f} cm)"}

    @staticmethod
    def _scan_ok(node, min_points=10):
        """ICP needs a real scan on both sides. icp.py raises on an empty one, so skip those poses."""
        return node.scan is not None and node.scan.ndim == 2 and node.scan.shape[1] >= min_points

    def icp_accepts(self, stats):
        """Keep an ICP match only if it converged, fits well, and most points found a partner.

        The fit is the point-to-plane RMSE, which does not depend on how many beams the lidar has.
        Thresholds come from 678 logged attempts in three rooms at 180 and 360 beams: this rule
        accepted 79 to 111 correct matches per setup and no wrong ones.
        """
        return bool(stats["converged"] and stats["point_to_plane_rmse"] < self.cfg.icp_max_plane_rmse
                    and stats["inlier_ratio"] > self.cfg.icp_min_inlier_ratio)
