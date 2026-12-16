"""Retain an RGB-D goal observation against static LiDAR returns."""
from dataclasses import dataclass

import numpy as np

from haic_navigation.geometry import matrix_pose, transform_points
from haic_navigation.icp import register_scan
from .strike_scan import static_points


@dataclass(frozen=True)
class GoalTrack:
    reference_points: np.ndarray
    reference_pose: np.ndarray
    observed_goal: dict
    last_pose: np.ndarray
    last_match: np.ndarray
    stamp: float

    @classmethod
    def observe(cls, points, pose, stamp, goal):
        reference = static_points(points, pose, goal)
        if len(reference) < 100:
            return None
        return cls(reference, pose, goal, pose, np.eye(3), stamp)

    def update(self, points, pose, stamp):
        guess = self.last_match @ np.linalg.solve(self.last_pose, pose)
        estimated_pose = self.reference_pose @ guess
        points_static = static_points(points, estimated_pose, self.observed_goal)
        fix = register_scan(
            points_static, self.reference_points, initial=guess,
            max_correspondence_m=.32, max_rmse_m=.055,
            min_inliers=120, min_normal_eigen_ratio=.07,
        )
        if not fix.accepted or fix.inliers < .55 * len(points_static):
            return None, None
        dx, dy, yaw = matrix_pose(fix.transform @ np.linalg.inv(guess))
        if np.hypot(dx, dy) > .19 or abs(yaw) > .10:
            return None, None

        raw_from_observed = pose @ np.linalg.inv(self.reference_pose @ fix.transform)
        seen = self.observed_goal
        center = transform_points(raw_from_observed, np.asarray([seen['center']]))[0]
        posts = transform_points(raw_from_observed, np.asarray(seen['posts']))
        vertices = dict(
            center=center.tolist(), posts=posts.tolist(),
            axis=(raw_from_observed[:2, :2] @ seen['axis']).tolist(),
            normal=(raw_from_observed[:2, :2] @ seen['normal']).tolist(),
            registered_at=stamp, scan_rmse_m=fix.rmse,
        )
        goal = dict(seen, **vertices)
        if np.linalg.norm(fix.transform[:2, 2]) > 1.25:
            track = self.observe(points, pose, stamp, goal)
            if track is not None:
                return track, goal
        track = GoalTrack(self.reference_points, self.reference_pose, seen,
                          pose, fix.transform, stamp)
        return track, goal
