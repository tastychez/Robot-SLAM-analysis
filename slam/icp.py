"""Point-to-plane ICP scan matching.

Reference: niosus ICP notebook:
https://nbviewer.org/github/niosus/notebooks/blob/master/icp.ipynb
Points use the same 2xN layout as the notebook (row 0 = x, row 1 = y).
"""
import numpy as np

from .geometry import transform_points, wrap_angle


def compute_normals(points):
    """Estimate 2D normals from neighboring points in scan order."""
    tangents = np.zeros_like(points)
    tangents[:, 1:-1] = points[:, 2:] - points[:, :-2]
    if points.shape[1] > 1:
        tangents[:, 0] = points[:, 1] - points[:, 0]
        tangents[:, -1] = points[:, -1] - points[:, -2]
    lengths = np.linalg.norm(tangents, axis=0)
    valid = lengths > np.finfo(float).eps
    normals = np.zeros_like(points)
    normals[0, valid] = -tangents[1, valid] / lengths[valid]
    normals[1, valid] = tangents[0, valid] / lengths[valid]
    return normals, valid


def get_correspondence_indices(source, target, max_distance):
    """Return nearest target indices and a mask for pairs within the distance gate."""
    distances = np.sum((source.T[:, None, :] - target.T[None, :, :]) ** 2, axis=2)
    indices = np.argmin(distances, axis=1)
    matched_distances = np.sqrt(distances[np.arange(source.shape[1]), indices])
    return indices, matched_distances <= max_distance, matched_distances


def point_to_plane_error(source, target, normals):
    """Signed distance from each source point to its matched target plane."""
    return np.sum(normals * (source - target), axis=0)


def jacobian(source, normals):
    """Jacobian of point-to-plane error for an incremental SE(2) pose."""
    return np.column_stack((
        normals[0],
        normals[1],
        -normals[0] * source[1] + normals[1] * source[0],
    ))


def prepare_system(source, target, normals):
    """Build and solve the least-squares point-to-plane update."""
    errors = point_to_plane_error(source, target, normals)
    return np.linalg.lstsq(jacobian(source, normals), -errors, rcond=None)[0]


def icp(source, target, init=None, max_iter=30, tolerance=1e-6,
        max_correspondence_distance=0.5):
    """Align `source` points onto `target` points.

    Args:
        source: 2xN points, the NEW scan in its own robot frame (notebook's P).
        target: 2xM points, the OLD scan in its own robot frame (notebook's Q).
        init:   starting guess [x, y, theta] for the pose of the source frame
                seen from the target frame. The front end passes
                between(old_node.pose, new_node.pose). Defaults to zeros.
        max_iter, tolerance: stopping rules.
        max_correspondence_distance: ignore nearest-neighbor pairs farther away.

    Returns:
        pose:  np.array([x, y, theta]) such that
               transform_points(pose, source) lands on target.
               This is exactly the loop-closure edge measurement z (old -> new).
        stats: dict with
               "rmse"          gated nearest-neighbor RMSE (m; inf if none)
               "point_to_plane_rmse" point-to-plane residual RMSE (m)
               "correspondences" usable point-to-plane pairs
               "inlier_ratio"  fraction of source points with a partner within a gate
               "iterations"    iterations used
               "converged"     bool

    Target normals are estimated from adjacent scan points. Least squares
    minimizes the point-to-plane residual using only correspondences within
    max_correspondence_distance. The inlier ratio counts pairs within 0.1 m.
    """
    source = np.asarray(source, dtype=float)
    target = np.asarray(target, dtype=float)
    if source.ndim != 2 or source.shape[0] != 2 or source.shape[1] == 0:
        raise ValueError("source must be a non-empty 2xN array")
    if target.ndim != 2 or target.shape[0] != 2 or target.shape[1] == 0:
        raise ValueError("target must be a non-empty 2xM array")
    if not np.isfinite(source).all() or not np.isfinite(target).all():
        raise ValueError("source and target must contain only finite points")
    if not isinstance(max_iter, (int, np.integer)) or isinstance(max_iter, bool) or max_iter < 1:
        raise ValueError("max_iter must be a positive integer")
    if not np.isfinite(tolerance) or tolerance < 0:
        raise ValueError("tolerance must be finite and non-negative")
    if not np.isfinite(max_correspondence_distance) or max_correspondence_distance <= 0:
        raise ValueError("max_correspondence_distance must be finite and positive")

    pose = np.zeros(3) if init is None else np.asarray(init, dtype=float).copy()
    if pose.shape != (3,) or not np.isfinite(pose).all():
        raise ValueError("init must be a finite [x, y, theta] pose")
    pose[2] = float(wrap_angle(pose[2]))
    converged = False

    normals, valid_normals = compute_normals(target)

    for iteration in range(1, max_iter + 1):
        moved = transform_points(pose, source)
        indices, within_distance, _ = get_correspondence_indices(
            moved, target, max_correspondence_distance
        )
        matched = target[:, indices]
        matched_normals = normals[:, indices]
        valid = within_distance & valid_normals[indices]
        if np.count_nonzero(valid) < 3:
            break

        p = moved[:, valid]
        q = matched[:, valid]
        n = matched_normals[:, valid]
        system = jacobian(p, n)
        if np.linalg.matrix_rank(system) < 3:
            break
        delta = prepare_system(p, q, n)
        angle = delta[2]
        c, s = np.cos(angle), np.sin(angle)
        correction = np.array([[c, -s], [s, c]])
        pose[:2] = correction @ pose[:2] + delta[:2]
        pose[2] = float(wrap_angle(pose[2] + angle))
        converged = bool(np.linalg.norm(delta) <= tolerance)
        if converged:
            break

    moved = transform_points(pose, source)
    indices, within_distance, distances = get_correspondence_indices(
        moved, target, max_correspondence_distance
    )
    valid = within_distance & valid_normals[indices]
    point_to_plane_rmse = (
        float(np.sqrt(np.mean(point_to_plane_error(
            moved[:, valid], target[:, indices[valid]], normals[:, indices[valid]]
        ) ** 2)))
        if np.any(valid) else float("inf")
    )
    if np.any(within_distance):
        rmse = float(np.sqrt(np.mean(distances[within_distance] ** 2)))
    else:
        rmse = float("inf")
    stats = {
        "rmse": rmse,
        "point_to_plane_rmse": point_to_plane_rmse,
        "correspondences": int(np.count_nonzero(valid)),
        "inlier_ratio": float(np.mean(within_distance & (distances <= 0.1))),
        "iterations": iteration,
        "converged": converged,
    }
    return pose, stats
