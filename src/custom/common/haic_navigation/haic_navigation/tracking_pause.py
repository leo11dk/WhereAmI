"""Optional scan-to-scan recovery for a short, stationary skill.

All poses are SE(2) child-to-parent matrices. These helpers are stateless.
They do not publish transforms, modify the odometry node, or change its limits.
"""
import numpy as np

from .geometry import matrix_pose, se2_matrix
from .icp import register_scan


def pause_tracking(points, local_from_scan, stamp):
    """Copy a stable level scan and its pose in the caller's local frame."""
    points = np.asarray(points, dtype=float)
    if (points.ndim != 2 or points.shape[1] != 2 or len(points) < 80
            or not np.isfinite(points).all() or not np.isfinite(stamp)):
        raise ValueError('invalid anchor scan')
    return points.copy(), se2_matrix(matrix_pose(local_from_scan)), float(stamp)


def resume_tracking(anchor, points, odom_from_scan, stamp, *, max_age=10.0):
    """Return (local_from_odom, diagnostics). Reject uncertain matches with None."""
    before, local_from_before, start = anchor
    if not (0 < stamp - start <= max_age):
        return None, dict(reason='expired_anchor')
    points = np.asarray(points, dtype=float)
    if (points.ndim != 2 or points.shape[1] != 2 or len(points) < 80
            or not np.isfinite(points).all()):
        return None, dict(reason='invalid_current_scan')
    params = dict(max_correspondence_m=.45, max_rmse_m=.085,
                  min_inliers=80, min_normal_eigen_ratio=.05)
    forward = register_scan(points, before, **params)
    reverse = register_scan(before, points, **params)
    for match, size in ((forward, len(points)), (reverse, len(before))):
        if not match.accepted:
            return None, dict(reason=match.reason)
        if match.inliers < .55 * size:
            return None, dict(reason='low_overlap')
    motion = matrix_pose(forward.transform)
    cycle = matrix_pose(reverse.transform @ forward.transform)
    metrics = dict(rmse_m=forward.rmse, inliers=forward.inliers,
                   scan_delta=motion.tolist(), cycle_error=cycle.tolist())
    if np.linalg.norm(motion[:2]) > .40 or abs(motion[2]) > .35:
        return None, dict(metrics, reason='excessive_motion')
    if np.linalg.norm(cycle[:2]) > .04 or abs(cycle[2]) > .025:
        return None, dict(metrics, reason='inconsistent_match')
    current = se2_matrix(matrix_pose(odom_from_scan))
    local_from_odom = local_from_before @ forward.transform @ np.linalg.inv(current)
    return local_from_odom, dict(metrics, reason='matched')
