import numpy as np

from slam.config import FrontendConfig
from slam.frontend import Frontend
from slam.geometry import inverse, transform_points
from slam.icp import get_correspondence_indices, icp
from slam.pose_graph import PoseGraph


def test_icp_aligns_source_to_target_from_initial_guess():
    target = np.concatenate((
        np.vstack((np.linspace(-2, 2, 80), np.full(80, -1.0))),
        np.vstack((np.full(60, 2.0), np.linspace(-1, 2, 60))),
        np.vstack((np.linspace(2, -2, 80), np.full(80, 2.0))),
        np.vstack((np.full(60, -2.0), np.linspace(2, -1, 60))),
    ), axis=1)
    truth = np.array([0.3, -0.2, 0.15])
    source = transform_points(inverse(truth), target)

    pose, stats = icp(source, target, init=truth + [0.02, -0.01, 0.01])

    assert np.allclose(pose, truth, atol=1e-3)
    assert stats["rmse"] < 0.01
    assert stats["point_to_plane_rmse"] < 0.01
    assert stats["inlier_ratio"] > 0.99
    assert stats["correspondences"] == source.shape[1]
    assert stats["converged"] is True


def test_icp_rejects_correspondences_outside_distance_gate():
    points = np.array([[-1.0, 0.0, 1.0, 0.5], [0.0, 1.0, 0.0, -1.0]])
    indices, accepted, distances = get_correspondence_indices(points + 10, points, 0.5)
    assert np.all(indices >= 0)
    assert not accepted.any()
    assert np.all(distances > 0.5)

    initial = np.array([10.0, 0.0, 0.0])
    pose, stats = icp(points, points, init=initial, max_correspondence_distance=0.5)
    assert np.allclose(pose, initial)
    assert stats["inlier_ratio"] == 0.0
    assert stats["converged"] is False


def test_frontend_reports_when_icp_has_no_candidate(capsys):
    graph = PoseGraph()
    graph.add_node([0.0, 0.0, 0.0])
    graph.add_node([2.0, 0.0, 0.0])
    cfg = FrontendConfig(loop_mode="icp", loop_min_gap=1, loop_search_radius=0.5)
    frontend = Frontend(cfg, graph, np.random.default_rng(0))

    frontend.try_loop_closure(1)

    assert "ICP node 1: no candidates within 0.50 m" in capsys.readouterr().out
