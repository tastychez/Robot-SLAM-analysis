"""Ground-truth robot: a differential-drive circle that can get stuck on walls."""
import numpy as np

from .geometry import compose, arc_motion, wrap_angle


class DiffDriveRobot:
    def __init__(self, cfg, world, pose=None):
        self.cfg = cfg
        self.world = world
        self.pose = np.array(cfg.start_pose if pose is None else pose, dtype=float)
        self.stuck = False

    def wheel_travel(self, v, w, dt):
        """Distance each wheel turns (m) for forward speed v and turn rate w over dt."""
        half = self.cfg.wheel_base / 2.0
        return (v - w * half) * dt, (v + w * half) * dt

    def step(self, v, w, dt):
        """Move for one physics step. Returns the wheel travel (d_left, d_right).

        The wheels always turn by the commanded amount. If the robot would hit
        something, it stays where it is (it can still rotate in place), so the
        encoders keep counting while the robot goes nowhere.
        """
        v = float(np.clip(v, -self.cfg.max_speed, self.cfg.max_speed))
        w = float(np.clip(w, -self.cfg.max_turn, self.cfg.max_turn))
        d_l, d_r = self.wheel_travel(v, w, dt)
        d = 0.5 * (d_l + d_r)
        dtheta = (d_r - d_l) / self.cfg.wheel_base
        new_pose = compose(self.pose, arc_motion(d, dtheta))
        if abs(d) > 1e-12 and self.world.collides(new_pose[:2], self.cfg.radius):
            self.pose = np.array([self.pose[0], self.pose[1], float(wrap_angle(self.pose[2] + dtheta))])
            self.stuck = True
        else:
            self.pose = new_pose
            self.stuck = False
        return d_l, d_r
