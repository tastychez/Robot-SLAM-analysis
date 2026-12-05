"""Error metrics for comparing an estimate against ground truth (the comparison our team picked).

    from slam.metrics import error_report
    error_report(estimated_poses, true_poses)   # both (N, 3) arrays of [x, y, theta]
"""
import math
import numpy as np

from .geometry import wrap_angle


def pose_errors(est, true):
    """Per-pose position error (m) and heading error (rad). Rows of est that are NaN are skipped."""
    est = np.asarray(est, dtype=float).reshape(-1, 3)
    true = np.asarray(true, dtype=float).reshape(-1, 3)
    keep = ~np.isnan(est).any(axis=1)
    est, true = est[keep], true[keep]
    pos = np.hypot(est[:, 0] - true[:, 0], est[:, 1] - true[:, 1])
    head = np.abs(wrap_angle(est[:, 2] - true[:, 2]))
    return pos, head


def error_report(est, true):
    """RMSE, mean, max and final position error (m) and heading error (deg). None if there is no estimate."""
    pos, head = pose_errors(est, true)
    if len(pos) == 0:
        return None
    return {
        "rmse_position_m": float(np.sqrt(np.mean(pos ** 2))),
        "mean_position_m": float(np.mean(pos)),
        "max_position_m": float(np.max(pos)),
        "final_position_m": float(pos[-1]),
        "rmse_heading_deg": math.degrees(float(np.sqrt(np.mean(head ** 2)))),
        "max_heading_deg": math.degrees(float(np.max(head))),
        "final_heading_deg": math.degrees(float(head[-1])),
        "count": int(len(pos)),
    }
