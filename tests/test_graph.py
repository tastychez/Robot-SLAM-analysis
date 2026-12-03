import math
import numpy as np
import pytest

from slam import graph_metrics as gm
from slam.config import SimConfig
from slam.controllers import WaypointController
from slam.geometry import between
from slam.pose_graph import PoseGraph
from slam.sim import Simulation


def path(n):
    return [(i, i + 1) for i in range(n - 1)]


def complete(n):
    return [(i, j) for i in range(n) for j in range(i + 1, n)]


@pytest.mark.parametrize("n,edges,expected", [
    (5, path(5), 1),                          # odometry only: a tree has exactly 1 spanning tree
    (4, path(4) + [(0, 3)], 4),               # one loop closure: cycle of length 4
    (5, complete(5), 125),                    # Cayley: n^(n-2)
    (5, path(5) + [(0, 3), (1, 4)], 12),      # balanced theta graph from the 1D example
    (5, path(5) + [(0, 4), (0, 2)], 11),      # what greedy picks instead
])
def test_spanning_tree_counts(n, edges, expected):
    assert gm.spanning_tree_count(n, edges) == expected
    assert 10 ** gm.spanning_tree_log10(n, edges) == pytest.approx(expected)


def test_independent_loops_and_connectivity():
    assert gm.independent_loops(5, path(5)) == 0
    assert gm.independent_loops(4, path(4) + [(0, 3)]) == 1
    assert gm.independent_loops(5, complete(5)) == 6
    assert not gm.is_connected(4, [(0, 1), (2, 3)])
    assert gm.spanning_tree_log10(4, [(0, 1), (2, 3)]) == -math.inf


def test_g2o_round_trip(tmp_path):
    g = PoseGraph()
    poses = [(0, 0, 0), (1, 0, 0.1), (2, 0.5, 0.3)]
    for p in poses:
        g.add_node(p)
    g.add_edge(0, 1, between(poses[0], poses[1]), (100, 100, 400))
    g.add_edge(1, 2, between(poses[1], poses[2]), (100, 100, 400))
    g.add_edge(0, 2, between(poses[0], poses[2]), (2500, 2500, 10000), "loop")
    f = tmp_path / "g.g2o"
    g.save_g2o(f)
    h = PoseGraph.load_g2o(f)
    assert np.allclose(h.poses(), g.poses(), atol=1e-6)
    assert [(e.i, e.j) for e in h.edges] == [(e.i, e.j) for e in g.edges]
    assert [e.kind for e in h.edges] == ["odom", "odom", "loop"]
    assert np.allclose(h.edges[2].info, g.edges[2].info)
    assert g.total_error() == pytest.approx(0, abs=1e-12)    # consistent data has zero error


def test_oracle_loop_closures_add_cycles():
    cfg = SimConfig(seed=3)
    cfg.frontend.loop_mode = "oracle"
    sim = Simulation(cfg)
    auto = WaypointController(cfg.waypoints, cfg.robot, laps=2)
    while not auto.done and sim.t < 200:
        sim.step(*auto.command(sim.robot.pose))
    m = sim.metrics()
    assert m["loop_edges"] > 0
    assert m["independent_loops"] == m["loop_edges"]          # each closure adds one cycle
    assert m["trees_log10"] > 0
    for e in sim.graph.edges:                                  # oracle edges are close to the truth
        if e.kind == "oracle":
            t = between(sim.graph.nodes[e.i].true_pose, sim.graph.nodes[e.j].true_pose)
            assert np.hypot(*(e.z[:2] - t[:2])) < 0.15
