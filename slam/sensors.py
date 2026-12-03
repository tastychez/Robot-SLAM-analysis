"""Simulated sensors: wheel odometry and a 2D lidar."""
from dataclasses import dataclass
import numpy as np

from .geometry import compose, arc_motion


class WheelOdometry:
    """Dead reckoning from wheel encoders.

    Noise is added to each wheel's travel every step (never to the position
    directly), so errors pile up over time the way they do on a real robot.
    """

    def __init__(self, cfg, robot_cfg, rng, start_pose):
        self.cfg = cfg
        self.wheel_base = robot_cfg.wheel_base
        self.rng = rng
        self.pose = np.array(start_pose, dtype=float)   # dead-reckoned pose
        self.last_measured = (0.0, 0.0)                 # last raw encoder reading (left, right) in meters

    def measure(self, d_l, d_r):
        """What the encoders report for true wheel travel (d_l, d_r)."""
        if not self.cfg.noise:
            return d_l, d_r
        k = self.cfg.wheel_noise
        m_l = d_l * self.cfg.left_wheel_scale + self.rng.normal(0.0, k * np.sqrt(abs(d_l)))
        m_r = d_r * self.cfg.right_wheel_scale + self.rng.normal(0.0, k * np.sqrt(abs(d_r)))
        return m_l, m_r

    def update(self, d_l, d_r):
        """Integrate one step. Returns the measured local motion [dx, dy, dtheta] in the robot frame."""
        m_l, m_r = self.measure(d_l, d_r)
        self.last_measured = (m_l, m_r)
        increment = arc_motion(0.5 * (m_l + m_r), (m_r - m_l) / self.wheel_base)
        self.pose = compose(self.pose, increment)
        return increment


@dataclass
class Scan:
    angles: np.ndarray   # (N,) beam angles in the robot frame
    ranges: np.ndarray   # (N,) measured ranges, NaN where the beam returned nothing
    points: np.ndarray   # (2, M) valid hits as points in the robot frame
    true_ranges: np.ndarray = None   # (N,) noise-free ranges (GROUND TRUTH, for testing only), NaN = no wall in range

    @property
    def valid(self):
        return ~np.isnan(self.ranges)


class Lidar:
    def __init__(self, cfg, world, rng):
        self.cfg = cfg
        self.world = world
        self.rng = rng
        if cfg.fov >= 2 * np.pi - 1e-9:
            self.angles = np.linspace(0.0, 2 * np.pi, cfg.num_beams, endpoint=False)
        else:
            self.angles = np.linspace(-cfg.fov / 2, cfg.fov / 2, cfg.num_beams)
        self.angles = (self.angles + np.pi) % (2 * np.pi) - np.pi

    def scan(self, true_pose):
        """Take a scan from the robot's TRUE pose (the sensor sees the real world)."""
        ranges, hit = self.world.raycast(true_pose[:2], true_pose[2] + self.angles, self.cfg.max_range)
        true_ranges = np.where(hit, ranges, np.nan)
        if self.cfg.noise:
            ranges = ranges + self.rng.normal(0.0, self.cfg.range_noise, ranges.shape)
            hit = hit & (self.rng.random(ranges.shape) >= self.cfg.dropout_prob)
        hit = hit & (ranges > 0)
        ranges = np.where(hit, ranges, np.nan)
        pts = np.vstack([ranges * np.cos(self.angles), ranges * np.sin(self.angles)])[:, hit]
        return Scan(self.angles.copy(), ranges, pts, true_ranges)
