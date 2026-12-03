"""Simulation: wires the world, robot, sensors, front end and estimator together.

No pygame in here, so it runs the same in the window, headless, in tests, or in a notebook:

    from slam.sim import Simulation
    sim = Simulation(seed=3)
    for _ in range(600):
        sim.step(0.5, 0.2)        # v (m/s), w (rad/s)
"""
from collections import deque
import math
import numpy as np

from .config import SimConfig
from .world import make_world
from .robot import DiffDriveRobot
from .sensors import WheelOdometry, Lidar
from .pose_graph import PoseGraph
from .frontend import Frontend
from .estimator import GraphEstimator
from .recorder import Recorder
from .geometry import wrap_angle
from . import graph_metrics as gm


class Simulation:
    def __init__(self, cfg=None, world=None, seed=None):
        self.cfg = cfg or SimConfig()
        if seed is not None:
            self.cfg.seed = int(seed)
        # separate random streams so e.g. toggling oracle closures doesn't change the odometry noise
        r_odom, r_lidar, r_loop = [np.random.default_rng(s) for s in np.random.SeedSequence(self.cfg.seed).spawn(3)]
        self.world = world or make_world(self.cfg.world)
        self.robot = DiffDriveRobot(self.cfg.robot, self.world)
        self.odometry = WheelOdometry(self.cfg.odom, self.cfg.robot, r_odom, self.robot.pose)
        self.lidar = Lidar(self.cfg.lidar, self.world, r_lidar)
        self.graph = PoseGraph()
        self.frontend = Frontend(self.cfg.frontend, self.graph, r_loop)
        self.estimator = GraphEstimator(self.graph, self.odometry, self.cfg.frontend)
        self.recorder = Recorder()
        self.events = deque(maxlen=5)
        self.t = 0.0
        self.tick = 0
        self.keyframe_ranges = []          # measured lidar ranges at each pose (NaN = no return)
        self.keyframe_true_ranges = []     # the same beams without noise (ground truth, for testing)
        self.keyframe_steps = []           # step number each pose was created at
        self._metrics_cache = (None, None)
        self._add_keyframe(self.lidar.scan(self.robot.pose))

    # ---------- main step ----------
    def step(self, v, w):
        d_l, d_r = self.robot.step(v, w, self.cfg.dt)        # truth (may be stuck on a wall)
        increment = self.odometry.update(d_l, d_r)            # what the wheels report
        self.frontend.on_odometry(increment, self.cfg.dt)
        self.tick += 1
        self.t += self.cfg.dt
        if self.frontend.keyframe_due():                      # drop a pose and take a lidar scan
            self._add_keyframe(self.lidar.scan(self.robot.pose))
        self.recorder.log(self.t, v, w, self.robot.pose, self.odometry.pose, increment, self.robot.stuck,
                          (d_l, d_r), self.odometry.last_measured, self.estimator.pose(), len(self.graph.nodes))

    def _add_keyframe(self, scan):
        self.scan = scan                                      # most recent scan (the viewer flashes it)
        self.scan_pose = self.robot.pose.copy()
        self.scan_time = self.t
        k = self.frontend.add_keyframe(self.odometry.pose, scan.points, self.robot.pose, self.t)
        self.keyframe_ranges.append(scan.ranges)
        self.keyframe_true_ranges.append(scan.true_ranges)
        self.keyframe_steps.append(self.tick)
        # todo send keyframe to icp.py
        result = self.frontend.try_loop_closure(k)
        if result:
            self.events.append(result["msg"])
            if result.get("accepted"):
                self.estimator.on_loop_closure()

    # ---------- toggles ----------
    def set_noise(self, on):
        self.cfg.odom.noise = on
        self.cfg.lidar.noise = on

    def cycle_loop_mode(self):
        order = ["off", "oracle", "icp"]
        fe = self.cfg.frontend
        fe.loop_mode = order[(order.index(fe.loop_mode) + 1) % len(order)]
        self.events.append(f"loop closures: {fe.loop_mode}")
        return fe.loop_mode

    # ---------- numbers for the HUD and experiments ----------
    def metrics(self):
        true, odom, est = self.robot.pose, self.odometry.pose, self.estimator.pose()
        m = {
            "t": self.t,
            "true": true, "odom": odom, "est": est,
            "odom_pos_err": float(np.hypot(*(odom[:2] - true[:2]))),
            "odom_head_err": math.degrees(abs(float(wrap_angle(odom[2] - true[2])))),
            "stuck": self.robot.stuck,
        }
        if est is not None:
            m["est_pos_err"] = float(np.hypot(*(est[:2] - true[:2])))
            m["est_head_err"] = math.degrees(abs(float(wrap_angle(est[2] - true[2]))))
        if self._metrics_cache[0] != self.graph.version:
            n, pairs = len(self.graph.nodes), self.graph.pairs()
            self._metrics_cache = (self.graph.version, {
                "nodes": n,
                "odom_edges": self.graph.count("odom"),
                "loop_edges": len(pairs) - self.graph.count("odom"),
                "independent_loops": gm.independent_loops(n, pairs),
                "trees_log10": gm.spanning_tree_log10(n, pairs),
            })
        m.update(self._metrics_cache[1])
        return m
