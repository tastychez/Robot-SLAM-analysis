"""The SLAM estimate shown in blue.

GraphEstimator stays empty (returns None) until slam/optimizer.py is
implemented. After that it lights up on its own: the estimate is the latest
optimized keyframe plus the odometry since that keyframe.
"""
from .geometry import compose, between
from . import optimizer as optimizer_module


class NullEstimator:
    status = "not implemented yet"

    def pose(self):
        return None

    def trajectory(self):
        return None

    def on_loop_closure(self):
        pass

    def run(self):
        pass


class GraphEstimator:
    def __init__(self, graph, odometry, frontend_cfg):
        self.graph = graph
        self.odometry = odometry
        self.cfg = frontend_cfg
        self.available = False
        self.status = "not implemented yet (slam/optimizer.py)"
        self.history = []          # one entry per optimizer run, saved with the run

    def on_loop_closure(self):
        if self.cfg.auto_optimize:
            self.run()

    def run(self):
        try:
            stats = optimizer_module.optimize(self.graph)
        except NotImplementedError:
            self.available = False
            self.status = "not implemented yet (slam/optimizer.py)"
            return None
        self.available = True
        entry = {"nodes": len(self.graph.nodes), "edges": len(self.graph.edges)}
        if isinstance(stats, dict):
            entry.update({k: (float(v) if isinstance(v, (int, float)) else str(v)) for k, v in stats.items()})
        self.history.append(entry)
        if isinstance(stats, dict) and "error_before" in stats:
            self.status = f"optimized, error {stats['error_before']:.1f} -> {stats['error_after']:.1f}"
        else:
            self.status = "optimized"
        return stats

    def pose(self):
        if not self.available or not self.graph.nodes:
            return None
        last = self.graph.nodes[-1]
        return compose(last.pose, between(last.odom_pose, self.odometry.pose))

    def trajectory(self):
        return self.graph.poses() if self.available else None
