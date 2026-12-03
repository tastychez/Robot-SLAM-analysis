import numpy as np
import pytest

from slam.config import SimConfig, LidarConfig, OdometryConfig, RobotConfig
from slam.sim import Simulation
from slam.sensors import Lidar, WheelOdometry
from slam.world import World, default_world


def empty_world():
    return World(100.0, 100.0, np.zeros((0, 4)), np.zeros((0, 3)))


def test_zero_noise_odometry_matches_truth():
    """Catches the classic bug of adding dx to x without rotating by the heading."""
    cfg = SimConfig()
    cfg.robot.start_pose = (50.0, 50.0, 0.3)
    sim = Simulation(cfg, world=empty_world())
    sim.set_noise(False)
    for k in range(1800):                       # 30 s of wiggly driving
        sim.step(0.6, 1.2 * np.sin(k / 90.0))
    assert np.allclose(sim.odometry.pose[:2], sim.robot.pose[:2], atol=1e-9)
    assert abs(sim.odometry.pose[2] - sim.robot.pose[2]) < 1e-9


def test_stuck_on_wall_odometry_keeps_counting():
    cfg = SimConfig()
    sim = Simulation(cfg)
    x0 = sim.world.width - 1.5                   # 1.5 m from the right wall, facing it
    cfg.robot.start_pose = (x0, sim.world.height / 2, 0.0)
    sim = Simulation(cfg)
    sim.set_noise(False)
    for _ in range(180):                         # 3 s full speed into the wall
        sim.step(cfg.robot.max_speed, 0.0)
    assert sim.robot.stuck
    assert sim.robot.pose[0] < sim.world.width - cfg.robot.radius          # truth stopped at the wall
    assert sim.odometry.pose[0] > x0 + 0.95 * 3 * cfg.robot.max_speed     # wheels kept counting


def test_lidar_noise_matches_config():
    rng = np.random.default_rng(0)
    cfg = LidarConfig(dropout_prob=0.0)
    w = default_world()
    lidar = Lidar(cfg, w, rng)
    pose = np.array([6.0, 1.3, 0.0])
    truth, hit = w.raycast(pose[:2], pose[2] + lidar.angles, cfg.max_range)
    errs = np.concatenate([lidar.scan(pose).ranges[hit] - truth[hit] for _ in range(300)])
    assert abs(errs.mean()) < 0.003
    assert errs.std() == pytest.approx(cfg.range_noise, rel=0.05)


def test_lidar_dropout_rate():
    lidar = Lidar(LidarConfig(dropout_prob=0.1, max_range=20.0), default_world(), np.random.default_rng(1))
    scans = [lidar.scan(np.array([6.0, 4.0, 0.0])) for _ in range(200)]
    frac_missing = np.mean([np.isnan(s.ranges).mean() for s in scans])
    assert frac_missing == pytest.approx(0.1, abs=0.02)


def test_wheel_noise_and_bias_match_config():
    cfg = OdometryConfig()
    odo = WheelOdometry(cfg, RobotConfig(), np.random.default_rng(2), (0, 0, 0))
    samples = np.array([odo.measure(1.0, 1.0) for _ in range(5000)])   # 1 m on each wheel
    assert samples[:, 0].mean() == pytest.approx(cfg.left_wheel_scale, abs=0.002)
    assert samples[:, 1].mean() == pytest.approx(cfg.right_wheel_scale, abs=0.002)
    assert samples[:, 0].std() == pytest.approx(cfg.wheel_noise, rel=0.06)


def test_saved_run_replays_exactly(tmp_path):
    from slam.recorder import save_run, load_commands
    cfg = SimConfig(seed=11)
    cfg.odom.wheel_noise = 0.03                  # non-default settings must survive the round trip
    sim = Simulation(cfg)
    for k in range(900):
        sim.step(0.6, 0.5 * np.sin(k / 40.0))
    folder = str(tmp_path / "run")
    save_run(sim, folder)
    rec = load_commands(folder)                 # a run folder works directly
    sim2 = Simulation(SimConfig.from_dict(rec["config"]))
    for v, w in rec["commands"]:
        sim2.step(v, w)
    assert np.array_equal(sim2.robot.pose, sim.robot.pose)
    assert np.array_equal(sim2.odometry.pose, sim.odometry.pose)
    data = np.load(folder + "/data.npz")
    assert data["true_poses"].shape == (900, 3)
    assert data["scan_ranges"].shape == (len(sim.graph.nodes), cfg.lidar.num_beams)


def test_same_seed_same_run():
    def run():
        sim = Simulation(seed=7)
        for k in range(600):
            sim.step(0.5, 0.4 * np.sin(k / 50.0))
        return sim.odometry.pose, sim.robot.pose, len(sim.graph.nodes)
    a, b = run(), run()
    assert np.array_equal(a[0], b[0]) and np.array_equal(a[1], b[1]) and a[2] == b[2]


@pytest.mark.parametrize("keys,direction", [
    (dict(up=True), (0, 1)), (dict(down=True), (0, -1)),
    (dict(left=True), (-1, 0)), (dict(right=True), (1, 0)),
])
def test_arrow_keys_move_in_screen_directions(keys, direction):
    from slam.controllers import KeyboardController
    cfg = SimConfig()
    cfg.robot.start_pose = (5.0, 3.0, 0.0)
    sim = Simulation(cfg)
    kb = KeyboardController(cfg.robot)
    for _ in range(120):                                   # 2 s holding one arrow
        sim.step(*kb.command(sim.robot.pose, **keys))
    moved = sim.robot.pose[:2] - np.array([5.0, 3.0])
    assert moved @ np.array(direction) > 0.8                # went at least 0.8 m the right way
