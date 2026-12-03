"""Pose graph data structures, plus g2o file reading and writing.

Convention for every edge (i -> j): z is the pose of node j as seen from node i,
so with perfect data  between(nodes[i].pose, nodes[j].pose) == z.
The g2o format is the same one the public Intel / Manhattan datasets use:
    VERTEX_SE2 id x y theta
    EDGE_SE2 i j dx dy dtheta I11 I12 I13 I22 I23 I33
"""
from dataclasses import dataclass, field
from typing import Optional
import numpy as np

from .geometry import between, wrap_angle


@dataclass
class Node:
    id: int
    pose: np.ndarray                    # current estimate (starts as the odometry guess, the optimizer updates it)
    odom_pose: np.ndarray               # dead-reckoned pose when the node was made (never changes)
    true_pose: Optional[np.ndarray] = None   # GROUND TRUTH, for evaluation only. SLAM code must not read it.
    scan: Optional[np.ndarray] = None   # 2xN lidar points in this node's frame
    stamp: float = 0.0                  # sim time (s)


@dataclass
class Edge:
    i: int
    j: int
    z: np.ndarray                       # measured pose of j seen from i
    info: np.ndarray                    # 3x3 information matrix (inverse covariance)
    kind: str = "odom"                  # "odom" | "loop" (from ICP) | "oracle" (ground truth + noise)


@dataclass
class PoseGraph:
    nodes: list = field(default_factory=list)
    edges: list = field(default_factory=list)
    version: int = 0                    # bumps on every change so views know when to redraw

    def add_node(self, pose, odom_pose=None, true_pose=None, scan=None, stamp=0.0):
        pose = np.array(pose, dtype=float)
        node = Node(len(self.nodes), pose.copy(),
                    pose.copy() if odom_pose is None else np.array(odom_pose, dtype=float),
                    None if true_pose is None else np.array(true_pose, dtype=float), scan, stamp)
        self.nodes.append(node)
        self.version += 1
        return node.id

    def add_edge(self, i, j, z, info, kind="odom"):
        info = np.asarray(info, dtype=float)
        if info.ndim == 1:
            info = np.diag(info)
        self.edges.append(Edge(int(i), int(j), np.array(z, dtype=float), info, kind))
        self.version += 1
        return len(self.edges) - 1

    def poses(self):
        return np.array([n.pose for n in self.nodes]) if self.nodes else np.zeros((0, 3))

    def set_poses(self, poses):
        for n, p in zip(self.nodes, poses):
            n.pose = np.array(p, dtype=float)
        self.version += 1

    def pairs(self):
        return [(e.i, e.j) for e in self.edges]

    def count(self, kind):
        return sum(1 for e in self.edges if e.kind == kind)

    def edge_error(self, e, poses=None):
        """Residual of one edge: zero when the current poses agree exactly with the measurement."""
        xi = self.nodes[e.i].pose if poses is None else poses[e.i]
        xj = self.nodes[e.j].pose if poses is None else poses[e.j]
        r = between(e.z, between(xi, xj))
        r[2] = float(wrap_angle(r[2]))
        return r

    def total_error(self, poses=None):
        """Sum over edges of e^T * Info * e (what the optimizer minimizes)."""
        return float(sum(r @ e.info @ r for e in self.edges for r in [self.edge_error(e, poses)]))

    # ---------- g2o ----------
    def save_g2o(self, path, which="pose"):
        """which = "pose" (current estimate), "odom" (initial guess) or "true" (ground truth)."""
        with open(path, "w") as f:
            for n in self.nodes:
                p = {"pose": n.pose, "odom": n.odom_pose, "true": n.true_pose}[which]
                f.write(f"VERTEX_SE2 {n.id} {p[0]:.6f} {p[1]:.6f} {p[2]:.6f}\n")
            for e in self.edges:
                I = e.info
                f.write(f"EDGE_SE2 {e.i} {e.j} {e.z[0]:.6f} {e.z[1]:.6f} {e.z[2]:.6f} "
                        f"{I[0,0]:.6f} {I[0,1]:.6f} {I[0,2]:.6f} {I[1,1]:.6f} {I[1,2]:.6f} {I[2,2]:.6f}\n")

    @classmethod
    def load_g2o(cls, path):
        """Read a 2D g2o file (yours or a public dataset). Edges between consecutive ids are marked "odom"."""
        g = cls()
        verts = {}
        edges = []
        with open(path) as f:
            for line in f:
                t = line.split()
                if not t:
                    continue
                if t[0] == "VERTEX_SE2":
                    verts[int(t[1])] = [float(v) for v in t[2:5]]
                elif t[0] == "EDGE_SE2":
                    i, j = int(t[1]), int(t[2])
                    z = [float(v) for v in t[3:6]]
                    a = [float(v) for v in t[6:12]]
                    info = np.array([[a[0], a[1], a[2]], [a[1], a[3], a[4]], [a[2], a[4], a[5]]])
                    edges.append((i, j, z, info))
        ids = sorted(verts)
        remap = {old: new for new, old in enumerate(ids)}
        for old in ids:
            g.add_node(verts[old])
        for i, j, z, info in edges:
            g.add_edge(remap[i], remap[j], z, info, "odom" if abs(remap[j] - remap[i]) == 1 else "loop")
        return g
