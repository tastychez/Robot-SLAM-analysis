"""Saved runs: everything teammates need is there and consistent with the simulation."""
import json
import os
import numpy as np
import pytest

from slam.config import SimConfig
from slam.controllers import WaypointController
from slam.dataset import load_run, latest_run, list_runs
from slam.geometry import transform_points, between
from slam.metrics import error_report
from slam.recorder import save_run, worth_saving
from slam.sim import Simulation


@pytest.fixture(scope="module")
def saved(tmp_path_factory):
    cfg = SimConfig(seed=5)
    sim = Simulation(cfg)
    auto = WaypointController(cfg.route(), cfg.robot, laps=2)
    while not auto.done and sim.t < 120:
        sim.step(*auto.command(sim.robot.pose))
    root = tmp_path_factory.mktemp("runs")
    folder = save_run(sim, str(root / "run_a"), "autopilot")
    return sim, folder, str(root)


def test_every_file_is_written(saved):
    _, folder, _ = saved
    for name in ["data.npz", "summary.json", "replay.json", "loop_attempts.json", "README.txt",
                 "graph_odom.g2o", "graph_oracle.g2o", "graph_true.g2o", "graph_est.g2o"]:
        assert os.path.isfile(os.path.join(folder, name)), name


def test_run_loads_and_matches_the_sim(saved):
    sim, folder, root = saved
    run = load_run(folder)
    assert len(run.t) == len(sim.recorder)
    assert run.num_poses == len(sim.graph.nodes)
    assert np.allclose(run.true_poses[-1], sim.robot.pose)
    assert np.allclose(run.odom_poses[-1], sim.odometry.pose)
    assert run.wheel_true.shape == run.wheel_measured.shape == (len(run.t), 2)
    assert run.est_poses.shape == run.true_poses.shape
    live = ~np.isnan(run.est_poses[:, 0])                     # NaN until the optimizer first runs
    assert live.any() and live[-1]
    assert np.allclose(run.est_poses[-1], sim.metrics()["est"])
    assert run.scan_ranges.shape == run.scan_ranges_true.shape == (run.num_poses, sim.cfg.lidar.num_beams)
    assert run.world.width == sim.world.width and len(run.world_segments) == len(sim.world.segments)
    assert list_runs(root) == [folder] and latest_run(root).folder == folder


def test_summary_has_the_team_metrics(saved):
    sim, folder, _ = saved
    s = json.load(open(os.path.join(folder, "summary.json")))
    odo = s["odometry_error_every_step"]
    for key in ["rmse_position_m", "final_position_m", "final_heading_deg", "rmse_heading_deg", "max_position_m"]:
        assert key in odo
    true = np.array(sim.recorder.true)
    assert odo == pytest.approx(error_report(np.array(sim.recorder.odom), true))
    assert odo["final_position_m"] == pytest.approx(np.hypot(*(sim.odometry.pose[:2] - sim.robot.pose[:2])))
    slam = s["slam_error_every_step"]
    assert slam is not None
    assert slam["final_position_m"] < odo["final_position_m"]  # the optimizer ends closer to the truth than odometry
    assert s["graph"]["poses"] == len(sim.graph.nodes)


def test_icp_pairs_carry_the_true_answer(saved):
    _, folder, _ = saved
    run = load_run(folder)
    loops = run.icp_pairs("loop")
    assert len(loops) > 0
    for pair in loops[:5] + run.icp_pairs("consecutive")[:5]:
        assert np.allclose(pair["truth"], between(run.kf_true[pair["i"]], run.kf_true[pair["j"]]))

    def dist_to_walls(P):
        a, b = run.world_segments[:, :2], run.world_segments[:, 2:]
        out = []
        for p in P.T:
            t = np.clip(np.einsum("ij,ij->i", p - a, b - a) / np.einsum("ij,ij->i", b - a, b - a), 0, 1)
            d = np.min(np.linalg.norm(a + t[:, None] * (b - a) - p, axis=1))
            if len(run.world_circles):       # round obstacles count as walls too
                c = run.world_circles
                d = min(d, np.min(np.abs(np.linalg.norm(c[:, :2] - p, axis=1) - c[:, 2])))
            out.append(d)
        return np.array(out)

    # noise-free scans moved by the saved TRUE answer land exactly on the real walls (frames are consistent)
    for pair in run.icp_pairs("loop", true_scans=True)[:5]:
        in_target_frame = transform_points(pair["truth"], pair["source"])
        in_world = transform_points(run.kf_true[pair["i"]], in_target_frame)
        assert dist_to_walls(in_world).max() < 1e-6
    # and the odometry guess does not (that's the drift ICP has to fix)
    bad = run.icp_pairs("loop", true_scans=True)[-1]
    assert dist_to_walls(transform_points(run.kf_true[bad["i"]],
                                          transform_points(bad["init"], bad["source"]))).max() > 0.05


def test_graph_for_the_optimizer(saved):
    sim, folder, _ = saved
    run = load_run(folder)
    g_none, g_oracle = run.graph("none"), run.graph("oracle")
    assert len(g_none.edges) == run.num_poses - 1
    assert len(g_oracle.edges) == run.num_poses - 1 + len(run.oracle_edges) > len(g_none.edges)
    assert np.allclose(g_oracle.poses(), run.kf_odom)                  # starts from the odometry guess
    for (i, j), zt in zip(run.oracle_edges, run.oracle_z_true):        # oracle z is the truth plus a little noise
        assert np.allclose(zt, run.true_relative(i, j))
    assert run.evaluate(run.kf_true)["rmse_position_m"] == pytest.approx(0.0)
    assert run.evaluate(run.kf_odom)["rmse_position_m"] > 0.05


def test_empty_runs_are_skipped():
    sim = Simulation(SimConfig())
    assert not worth_saving(sim)
    for _ in range(30):
        sim.step(0.0, 0.0)
    assert not worth_saving(sim)
    for _ in range(120):
        sim.step(1.0, 0.0)
    assert worth_saving(sim)
