"""The room: walls are line segments, obstacles are circles."""
from dataclasses import dataclass
import numpy as np


@dataclass
class World:
    width: float
    height: float
    segments: np.ndarray   # (S, 4): x1, y1, x2, y2
    circles: np.ndarray    # (C, 3): cx, cy, r

    def raycast(self, origin, angles, max_range):
        """Distance along each ray (world-frame angles) to the first wall or obstacle.

        Returns (ranges, hit). Rays that hit nothing within max_range get
        ranges = max_range and hit = False.
        """
        ox, oy = float(origin[0]), float(origin[1])
        angles = np.asarray(angles, dtype=float)
        dx, dy = np.cos(angles)[:, None], np.sin(angles)[:, None]          # (N, 1)
        best = np.full(angles.shape, np.inf)

        if len(self.segments):
            ax, ay = self.segments[:, 0], self.segments[:, 1]
            ex, ey = self.segments[:, 2] - ax, self.segments[:, 3] - ay    # (S,)
            wx, wy = ax - ox, ay - oy
            den = dx * ey - dy * ex                                           # (N, S)
            with np.errstate(divide="ignore", invalid="ignore"):
                t = (wx * ey - wy * ex) / den
                u = (wx * dy - wy * dx) / den
            ok = (np.abs(den) > 1e-12) & (t > 1e-9) & (u >= 0.0) & (u <= 1.0)
            best = np.minimum(best, np.where(ok, t, np.inf).min(axis=1))

        if len(self.circles):
            fx, fy = ox - self.circles[:, 0], oy - self.circles[:, 1]       # (C,)
            b = dx * fx + dy * fy                                             # (N, C)
            c = fx * fx + fy * fy - self.circles[:, 2] ** 2
            disc = b * b - c
            with np.errstate(invalid="ignore"):
                t = -b - np.sqrt(disc)
            ok = (disc >= 0) & (t > 1e-9)
            best = np.minimum(best, np.where(ok, t, np.inf).min(axis=1))

        hit = best <= max_range
        return np.where(hit, best, max_range), hit

    def collides(self, xy, radius):
        """True if a circle of this radius centered at xy overlaps any wall or obstacle."""
        p = np.asarray(xy, dtype=float)
        if len(self.segments):
            a, b = self.segments[:, :2], self.segments[:, 2:]
            ab = b - a
            t = np.clip(np.einsum("ij,ij->i", p - a, ab) / np.einsum("ij,ij->i", ab, ab), 0.0, 1.0)
            closest = a + t[:, None] * ab
            if np.min(np.linalg.norm(closest - p, axis=1)) < radius:
                return True
        if len(self.circles):
            if np.min(np.linalg.norm(self.circles[:, :2] - p, axis=1) - self.circles[:, 2]) < radius:
                return True
        return False


def video_room():
    """8 x 4.5 m rectangular room with one round obstacle near a corner, like the MathWorks Tech Talk."""
    W, H = 8.0, 4.5
    segs = [(0, 0, W, 0), (W, 0, W, H), (W, H, 0, H), (0, H, 0, 0)]
    circles = [(6.9, 1.0, 0.45)]
    return World(W, H, np.array(segs, dtype=float), np.array(circles, dtype=float))


def polygon(*corners):
    """Closed shape as wall segments, corners in order."""
    return [(*corners[k], *corners[(k + 1) % len(corners)]) for k in range(len(corners))]


def rect_room():
    """10 x 6 m rectangular room with a different shape in each corner.

    A plain rectangle looks the same from opposite corners (turn it 180 degrees and nothing
    changes), so a scan alone can't tell those corners apart. A circle, square, triangle and
    plus sign break that symmetry, which gives the lidar something to recognize when the robot
    comes back. Each shape sits 0.25 m off the walls, too tight for the robot to squeeze behind.
    """
    W, H = 10.0, 6.0
    segs = [(0, 0, W, 0), (W, 0, W, H), (W, H, 0, H), (0, H, 0, 0)]
    segs += polygon((9.05, 0.25), (9.75, 0.25), (9.75, 0.95), (9.05, 0.95))       # square, bottom right
    segs += polygon((9.0, 5.75), (9.75, 5.75), (9.75, 5.0))                          # triangle, top right
    a, b, cx, cy = 0.40, 0.13, 0.65, 5.35                                            # plus sign, top left
    segs += polygon((cx - b, cy + a), (cx + b, cy + a), (cx + b, cy + b), (cx + a, cy + b),
                    (cx + a, cy - b), (cx + b, cy - b), (cx + b, cy - a), (cx - b, cy - a),
                    (cx - b, cy - b), (cx - a, cy - b), (cx - a, cy + b), (cx - b, cy + b))
    circles = [(0.6, 0.6, 0.35)]                                                     # circle, bottom left
    return World(W, H, np.array(segs, dtype=float), np.array(circles, dtype=float))


WORLDS = {}


def make_world(name):
    return WORLDS[name]()


def default_world():
    return rect_room()


def office_world():
    """12 x 8 m room with a round pillar, a box, and a partition wall.

    The partition makes a 2.6 m wide corridor along the bottom wall, which is a
    good place to test ICP on long, featureless walls later.
    """
    W, H = 12.0, 8.0
    segs = [
        (0, 0, W, 0), (W, 0, W, H), (W, H, 0, H), (0, H, 0, 0),      # outer walls
        (3.0, 2.6, 9.0, 2.6),                                          # partition wall
        (5.0, 4.6, 6.2, 4.6), (6.2, 4.6, 6.2, 5.6),                    # box
        (6.2, 5.6, 5.0, 5.6), (5.0, 5.6, 5.0, 4.6),
    ]
    circles = [(10.3, 6.4, 0.7)]                                       # pillar in the corner
    return World(W, H, np.array(segs, dtype=float), np.array(circles, dtype=float))


WORLDS.update({"rect_room": rect_room, "video_room": video_room, "office": office_world})

# Autopilot loops (counter-clockwise), one per room, each clear of every wall and obstacle in it.
ROUTES = {
    "rect_room": [(8.5, 1.5), (8.5, 4.5), (1.5, 4.5), (1.5, 1.5)],     # 1.5 m in, clear of the corner shapes
    "video_room": [(6.0, 1.2), (6.0, 3.3), (1.2, 3.3), (1.2, 1.2)],    # inside the 8 x 4.5 m room, past the round obstacle
    "office": [(10.5, 1.3), (10.5, 4.0), (1.5, 4.0), (1.5, 1.3)],     # around the partition wall, under the box
}


def default_route(name):
    """The autopilot loop for a room, as a list of (x, y) waypoints."""
    return list(ROUTES[name])
