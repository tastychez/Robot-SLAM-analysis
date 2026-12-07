"""Every tunable number in the simulator lives here.

Units: meters, radians, seconds. Change values here (or pass a modified
SimConfig into Simulation) instead of hard-coding numbers in other files.
"""
from dataclasses import dataclass, field, asdict
import json
import math


@dataclass
class RobotConfig:
    radius: float = 0.2           # robot body is a circle (m)
    wheel_base: float = 0.35      # distance between the two wheels (m)
    max_speed: float = 1.0        # forward speed cap (m/s)
    max_turn: float = 3.0         # turn rate cap (rad/s)
    start_pose: tuple = (1.5, 1.5, 0.0)


@dataclass
class OdometryConfig:
    noise: bool = True            # False makes odometry exact (good for debugging)
    left_wheel_scale: float = 1.0     # systematic error: encoder reads this many m per real m
    right_wheel_scale: float = 1.004  # right wheel reads 0.4% long, so the estimate slowly curves
    wheel_noise: float = 0.01     # random error std of each wheel after 1 m of travel (m per sqrt(m))


@dataclass
class LidarConfig:
    noise: bool = True
    num_beams: int = 180          # one beam every 2 degrees
    fov: float = math.radians(360) # sees all the way around (math.radians(90) + 61 beams = front only)
    max_range: float = 8.0        # beams that hit nothing within this are invalid
    range_noise: float = 0.02     # Gaussian std on each range reading (m)
    dropout_prob: float = 0.01    # chance a beam returns nothing


@dataclass
class FrontendConfig:
    # The robot drops a new pose (and takes a lidar scan) every keyframe_interval_s seconds
    # of driving, as long as it moved or turned at least a little since the last one.
    keyframe_interval_s: float = 2.0
    keyframe_min_move: float = 0.3              # m
    keyframe_min_turn: float = math.radians(20)
    odom_info: tuple = (100.0, 100.0, 400.0)    # diag information for odometry edges (1/sigma^2)
    loop_info: tuple = (2500.0, 2500.0, 10000.0)  # diag information for loop-closure edges
    loop_mode: str = "off"                      # "off" | "oracle" | "icp"
    loop_min_gap: int = 5                       # only close loops to nodes at least this many poses back
    loop_search_radius: float = 1.5             # icp mode: candidates within this distance of the current estimate
    oracle_max_dist: float = 1.2                # oracle mode: true distance needed to "recognize" a place
    oracle_noise: tuple = (0.02, 0.02, 0.01)    # oracle mode: noise added to the true relative pose
    icp_max_correspondence_distance: float = 0.5  # reject distant scan-point matches (m)
    icp_tolerance: float = 1e-4                 # icp mode: ICP has converged when an update is smaller than this
    icp_max_plane_rmse: float = 0.08            # icp mode: accept only converged matches whose point-to-plane fit is below this (m)...
    icp_min_inlier_ratio: float = 0.5           # ...and where this fraction of points found a partner within 0.1 m
    icp_verbose: bool = False                   # icp mode: print every attempt (for tuning)
    auto_optimize: bool = True                  # run the optimizer after every new loop closure


@dataclass
class SimConfig:
    dt: float = 1.0 / 60.0        # physics step (s)
    seed: int = 0
    world: str = "rect_room"      # "rect_room" (10 x 6 m, a shape in each corner), "video_room" (8 x 4.5 m + round obstacle), "office" (12 x 8 m)
    laps: int = 2                 # autopilot loops around the room this many times
    robot: RobotConfig = field(default_factory=RobotConfig)
    odom: OdometryConfig = field(default_factory=OdometryConfig)
    lidar: LidarConfig = field(default_factory=LidarConfig)
    frontend: FrontendConfig = field(default_factory=FrontendConfig)
    # autopilot route as (x, y) waypoints. None = the room's own loop (ROUTES in slam/world.py),
    # so switching `world` also switches the route
    waypoints: list = None

    def route(self):
        """The autopilot's waypoints: `waypoints` if set, otherwise the room's default loop."""
        from .world import default_route
        return [tuple(p) for p in self.waypoints] if self.waypoints else default_route(self.world)

    def to_dict(self):
        return asdict(self)

    def to_json(self):
        return json.dumps(self.to_dict())

    @classmethod
    def from_dict(cls, d):
        """Rebuild a config saved with to_dict() (used to replay a run with its original settings)."""
        from dataclasses import fields

        def build(kind, values):
            known = {f.name for f in fields(kind)}          # ignore settings from older versions
            return {k: v for k, v in values.items() if k in known}

        d = build(cls, d)
        parts = {"robot": RobotConfig, "odom": OdometryConfig, "lidar": LidarConfig, "frontend": FrontendConfig}
        for key, sub in parts.items():
            if key in d:
                d[key] = sub(**{k: tuple(v) if isinstance(v, list) else v for k, v in build(sub, d[key]).items()})
        if d.get("waypoints"):
            d["waypoints"] = [tuple(p) for p in d["waypoints"]]
        return cls(**d)
