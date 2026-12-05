"""ICP scan matching. TEAMMATE TODO: implement `icp` below.

Reference: niosus ICP notebook (SVD version first, then point-to-plane if time):
https://nbviewer.org/github/niosus/notebooks/blob/master/icp.ipynb
Points use the same 2xN layout as the notebook (row 0 = x, row 1 = y).
"""
import numpy as np


def icp(source, target, init=None, max_iter=30, tolerance=1e-6):
    """Align `source` points onto `target` points.

    Args:
        source: 2xN points, the NEW scan in its own robot frame (notebook's P).
        target: 2xM points, the OLD scan in its own robot frame (notebook's Q).
        init:   starting guess [x, y, theta] for the pose of the source frame
                seen from the target frame. The front end passes
                between(old_node.pose, new_node.pose). Defaults to zeros.
        max_iter, tolerance: stopping rules.

    Returns:
        pose:  np.array([x, y, theta]) such that
               transform_points(pose, source) lands on target.
               This is exactly the loop-closure edge measurement z (old -> new).
        stats: dict with
               "rmse"          root-mean-square distance of matched pairs (m)
               "inlier_ratio"  fraction of source points with a partner within a gate
               "iterations"    iterations used
               "converged"     bool

    The front end accepts the match only if rmse < cfg.frontend.icp_max_rmse and
    inlier_ratio > cfg.frontend.icp_min_inlier_ratio (see slam/config.py).
    """
    raise NotImplementedError("ICP is not implemented yet (slam/icp.py)")
