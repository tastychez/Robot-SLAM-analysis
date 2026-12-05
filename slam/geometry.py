"""2D rigid-body math (SE(2)).

A pose is np.array([x, y, theta]). Scans and point sets are 2xN arrays
(row 0 = x, row 1 = y), the same layout as the ICP notebook.
"""
import numpy as np


def wrap_angle(a):
    """Wrap an angle (or array of angles) into [-pi, pi)."""
    return (np.asarray(a) + np.pi) % (2 * np.pi) - np.pi


def rot(theta):
    c, s = np.cos(theta), np.sin(theta)
    return np.array([[c, -s], [s, c]])


def compose(a, b):
    """a ⊕ b: do motion b starting from pose a (b is expressed in a's frame)."""
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    c, s = np.cos(a[2]), np.sin(a[2])
    return np.array([a[0] + c * b[0] - s * b[1],
                     a[1] + s * b[0] + c * b[1],
                     float(wrap_angle(a[2] + b[2]))])


def inverse(a):
    a = np.asarray(a, dtype=float)
    c, s = np.cos(a[2]), np.sin(a[2])
    return np.array([-c * a[0] - s * a[1],
                     s * a[0] - c * a[1],
                     float(wrap_angle(-a[2]))])


def between(a, b):
    """Pose b as seen from pose a (the relative motion from a to b). compose(a, between(a, b)) == b."""
    return compose(inverse(a), b)


def transform_points(pose, pts):
    """Move 2xN points from a pose's local frame into the frame the pose is expressed in."""
    pose = np.asarray(pose, dtype=float)
    pts = np.asarray(pts, dtype=float)
    return rot(pose[2]) @ pts + pose[:2, None]


def arc_motion(d, dtheta):
    """Local motion [dx, dy, dtheta] of a robot that drives distance d along an arc while turning dtheta."""
    if abs(dtheta) < 1e-9:
        return np.array([d, 0.0, 0.0])
    r = d / dtheta
    return np.array([r * np.sin(dtheta), r * (1.0 - np.cos(dtheta)), dtheta])


def pose_to_matrix(pose):
    """3x3 homogeneous matrix for a pose (handy when comparing with the Stachniss lecture notation)."""
    m = np.eye(3)
    m[:2, :2] = rot(pose[2])
    m[:2, 2] = pose[:2]
    return m


def matrix_to_pose(m):
    return np.array([m[0, 2], m[1, 2], float(wrap_angle(np.arctan2(m[1, 0], m[0, 0])))])
