"""Things that decide the commands (v, w): a human on the arrow keys or the autopilot."""
import numpy as np

from .geometry import wrap_angle


class KeyboardController:
    """Arrow keys move the robot in screen directions: up = up the screen, right = right, etc.

    The robot is still a two-wheeled robot, so it turns to face the direction you
    press and then drives that way. Like the autopilot, it steers with the TRUE
    heading (a person watching the screen). Knows nothing about pygame.
    """

    def __init__(self, robot_cfg):
        self.cfg = robot_cfg

    def command(self, true_pose=None, up=False, down=False, left=False, right=False):
        dx = (1 if right else 0) - (1 if left else 0)
        dy = (1 if up else 0) - (1 if down else 0)
        if (dx == 0 and dy == 0) or true_pose is None:
            return 0.0, 0.0
        err = float(wrap_angle(np.arctan2(dy, dx) - true_pose[2]))
        w = float(np.clip(5.0 * err, -self.cfg.max_turn, self.cfg.max_turn))
        v = self.cfg.max_speed * np.cos(err) if abs(err) < 1.0 else 0.0   # turn first, then drive
        return float(v), w


class WaypointController:
    """Drives a fixed route: turn toward the next waypoint, then drive to it.

    It steers with the TRUE pose. Think of it as a person walking the robot
    along a planned route. The robot's own estimate never sees this.
    """

    def __init__(self, waypoints, robot_cfg, laps=1, reach_tol=0.15):
        self.route = [np.array(p, dtype=float) for p in waypoints] * max(1, laps)
        self.cfg = robot_cfg
        self.reach_tol = reach_tol
        self.index = 0

    @property
    def done(self):
        return self.index >= len(self.route)

    def command(self, true_pose):
        if self.done:
            return 0.0, 0.0
        target = self.route[self.index]
        delta = target - true_pose[:2]
        if np.hypot(*delta) < self.reach_tol:
            self.index += 1
            return self.command(true_pose)
        err = float(wrap_angle(np.arctan2(delta[1], delta[0]) - true_pose[2]))
        w = float(np.clip(3.0 * err, -self.cfg.max_turn, self.cfg.max_turn))
        if abs(err) > 0.35:
            return 0.0, w                                    # turn in place first
        v = self.cfg.max_speed * (1.0 - abs(err) / 0.35) * min(1.0, np.hypot(*delta) / 0.4 + 0.3)
        return v, w
