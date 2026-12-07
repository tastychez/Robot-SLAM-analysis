"""ICP in the simulator: it recovers the true motion, the accept rule keeps good matches only,
ICP mode finds real loop closures, and every room's autopilot loop is clear of obstacles."""
import numpy as np
import pytest

from slam.config import SimConfig
from slam.controllers import WaypointController
from slam.frontend import Frontend
from slam.geometry import between, wrap_angle
from slam.icp import icp
from slam.sim import Simulation
from slam.world import ROUTES


def drive(cfg, laps):
    sim = Simulation(cfg)
    auto = WaypointController(cfg.route(), cfg.robot, laps=laps)
    stuck = False
    while not auto.done and sim.t < 300:
        sim.step(*auto.command(sim.robot.pose))
        stuck = stuck or bool(sim.robot.stuck)
    return sim, auto.done, stuck


def pose_error(z, truth):
    return float(np.hypot(*(z - truth)[:2])), float(abs(np.degrees(wrap_angle(z[2] - truth[2]))))


@pytest.fixture(scope="module")
def two_laps():
    cfg = SimConfig()                      # loop closures off: we call ICP ourselves
    sim, done, _ = drive(cfg, laps=2)
    assert done
    return cfg, sim


def test_icp_recovers_consecutive_motion(two_laps):
    cfg, sim = two_laps
    nodes = sim.graph.nodes
    for k in range(1, len(nodes)):
        pose, stats = icp(nodes[k].scan, nodes[k - 1].scan, init=between(nodes[k - 1].pose, nodes[k].pose),
                          tolerance=cfg.frontend.icp_tolerance)
        perr, herr = pose_error(pose, between(nodes[k - 1].true_pose, nodes[k].true_pose))
        assert perr < 0.03 and herr < 1.0, f"pose {k}: {perr:.3f} m, {herr:.2f} deg"


def test_icp_closes_loops_from_the_odometry_guess(two_laps):
    cfg, sim = two_laps
    nodes = sim.graph.nodes
    errors = []
    for j in range(len(nodes)):
        for i in range(j - cfg.frontend.loop_min_gap + 1):
            if np.hypot(*(nodes[i].true_pose[:2] - nodes[j].true_pose[:2])) < 1.0:
                pose, _ = icp(nodes[j].scan, nodes[i].scan, init=between(nodes[i].pose, nodes[j].pose),
                              tolerance=cfg.frontend.icp_tolerance)
                errors.append(pose_error(pose, between(nodes[i].true_pose, nodes[j].true_pose))[0])
    assert len(errors) >= 10
    assert np.mean(np.array(errors) < 0.05) >= 0.9, sorted(errors)[-5:]


def test_accept_rule():
    fe = Frontend(SimConfig().frontend, None, None)
    good = {"converged": True, "point_to_plane_rmse": 0.03, "inlier_ratio": 0.85}
    assert fe.icp_accepts(good)
    assert not fe.icp_accepts({**good, "converged": False})
    assert not fe.icp_accepts({**good, "point_to_plane_rmse": 0.24})    # the wrong match seen in testing
    assert not fe.icp_accepts({**good, "inlier_ratio": 0.17})


def test_icp_mode_finds_correct_loop_closures():
    cfg = SimConfig()
    cfg.frontend.loop_mode = "icp"
    sim, done, _ = drive(cfg, laps=2)
    assert done
    g = sim.graph
    loops = [e for e in g.edges if e.kind == "loop"]
    assert len(loops) >= 8
    for e in loops:
        perr, herr = pose_error(e.z, between(g.nodes[e.i].true_pose, g.nodes[e.j].true_pose))
        assert perr < 0.05 and herr < 1.0, f"loop {e.i}->{e.j}: {perr:.3f} m, {herr:.2f} deg"


@pytest.mark.parametrize("world", sorted(ROUTES))
def test_every_room_route_is_clear(world):
    cfg = SimConfig()
    cfg.world = world
    assert cfg.route() == ROUTES[world]
    _, done, stuck = drive(cfg, laps=1)
    assert done and not stuck


def test_custom_waypoints_override_the_room_route():
    cfg = SimConfig()
    cfg.waypoints = [(3.0, 2.0), (6.0, 2.0)]
    assert cfg.route() == [(3.0, 2.0), (6.0, 2.0)]
    assert SimConfig.from_dict(cfg.to_dict()).route() == [(3.0, 2.0), (6.0, 2.0)]
    assert SimConfig.from_dict(SimConfig().to_dict()).route() == ROUTES["rect_room"]
>>>>>>> deaa7e4eee722ce979e9c640f94c0360d96fbc91
