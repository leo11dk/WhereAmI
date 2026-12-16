"""Short-range scan registration after the ball leaves the RGB-D image."""
from typing import NamedTuple

import numpy as np

from haic_navigation.geometry import matrix_pose, transform_points
from haic_navigation.icp import register_scan


class ScanAnchor(NamedTuple):
    time: float
    points: np.ndarray
    pose: np.ndarray
    ball: np.ndarray
    goal: dict


def static_points(points, pose, goal):
    """Exclude goal-area returns that can include the moving keeper."""
    world = transform_points(pose, points)
    relative = world - np.asarray(goal['center'])
    ahead = relative @ np.asarray(goal['normal'])
    across = relative @ np.asarray(goal['axis'])
    near_keeper = ((ahead > -.48) & (ahead < 1.55)
                   & (np.abs(across) < goal['width'] * .5 + .3))
    return points[~near_keeper]


def make_anchor(time, points, pose, ball, goal):
    points = static_points(points, pose, goal)
    if len(points) < 100:
        return None
    ball_scan = np.linalg.inv(pose) @ np.r_[ball[:2], 1.]
    return ScanAnchor(time, points, pose, ball_scan, goal)


def estimate(anchor, points, pose):
    """Return the anchored ball position expressed in the current odometry frame."""
    points = static_points(points, pose, anchor.goal)
    guess = np.linalg.solve(anchor.pose, pose)
    distance = float(np.linalg.norm(guess[:2, 2]))
    if distance > 1.9:
        return None, 'EXCESSIVE_DISTANCE'
    match = register_scan(points, anchor.points, initial=guess,
                          max_correspondence_m=.42, max_rmse_m=.055,
                          min_normal_eigen_ratio=.08, min_inliers=90)
    if not match.accepted or match.inliers < .55 * len(points):
        return None, match.reason
    correction = match.transform @ np.linalg.inv(guess)
    dx, dy, angle = matrix_pose(correction)
    if np.hypot(dx, dy) > .48 or abs(angle) > .10:
        return None, 'EXCESSIVE_CORRECTION'
    point = pose @ np.linalg.solve(match.transform, anchor.ball)
    return point[:2], dict(rmse=match.rmse, inliers=match.inliers,
                           correction_m=[float(dx), float(dy)], correction_rad=float(angle))
