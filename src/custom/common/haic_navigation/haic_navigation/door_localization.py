"""Conservative LiDAR opening observations and bounded world-frame correction.

A known coordinate alone is never a measurement. Require both wall shoulders,
the published opening width, finite returns beyond the opening, a unique nearby
association, and repeated consistent observations before changing an anchor.
"""

from collections import deque
from dataclasses import dataclass
import itertools
import math

import numpy as np

from .geometry import matrix_pose, se2_matrix, transform_points, wrap_angle
from .public_map import DOOR_GEOMETRY


@dataclass(frozen=True)
class DoorObservation:
    landmark: str
    world_from_scan: np.ndarray
    residual_m: float
    width_error_m: float
    support: int


def _wall_line(points, expected_normal):
    if len(points) < 12:
        return None
    indices = np.linspace(0, len(points) - 1, min(14, len(points))).astype(int)
    best = None
    for a, b in itertools.combinations(indices, 2):
        delta = points[b] - points[a]
        length = np.linalg.norm(delta)
        if length < 0.4:
            continue
        normal = np.array([delta[1], -delta[0]]) / length
        if abs(normal @ expected_normal) < math.cos(0.15):
            continue
        keep = np.abs((points - points[a]) @ normal) < 0.035
        score = int(keep.sum())
        if best is None or score > best[0]:
            best = score, keep
    if best is None or best[0] < 12:
        return None
    wall = points[best[1]]
    center = wall.mean(axis=0)
    values, vectors = np.linalg.eigh(np.cov(wall.T))
    normal = vectors[:, 0]
    if normal @ expected_normal < 0:
        normal = -normal
    if normal @ expected_normal < math.cos(0.15):
        return None
    residual = float(np.sqrt(np.mean(((wall - center) @ normal) ** 2)))
    if residual > 0.025:
        return None
    return wall, normal, residual


def observe_doors(scan_points, predicted_world_from_scan):
    local = np.asarray(scan_points, dtype=float)
    if local.ndim != 2 or local.shape[1] != 2 or len(local) < 20:
        return []
    local = local[np.all(np.isfinite(local), axis=1)]
    world = transform_points(predicted_world_from_scan, local)
    predicted = matrix_pose(predicted_world_from_scan)
    observations = []
    for door in DOOR_GEOMETRY:
        center = np.array(door.observed_face_center)
        normal = np.array(door.normal)
        tangent = np.array([-normal[1], normal[0]])
        offset = predicted[:2] - center
        if not -4.0 < offset @ normal < -0.65 or abs(offset @ tangent) > 3.0:
            continue
        delta = world - center
        near = (np.abs(delta @ normal) < 0.7) & (
            np.abs(delta @ tangent) < door.width_m / 2 + 1.0
        )
        fitted = _wall_line(world[near], normal)
        if fitted is None:
            continue
        wall, observed_normal, residual = fitted
        observed_tangent = np.array([-observed_normal[1], observed_normal[0]])
        along = wall @ observed_tangent
        order = np.argsort(along)
        along, wall = along[order], wall[order]
        gaps = np.diff(along)
        for index in np.flatnonzero(np.abs(gaps - door.width_m) < 0.20):
            low, high = along[index:index + 2]
            observed_center = (wall[index] + wall[index + 1]) / 2
            if np.linalg.norm(observed_center - center) > 0.65:
                continue
            left = (along < low + 0.001) & (along > low - 0.7)
            right = (along > high - 0.001) & (along < high + 0.7)
            if (left.sum() < 5 or right.sum() < 5
                    or np.ptp(along[left]) < 0.25 or np.ptp(along[right]) < 0.25):
                continue
            # Missing returns alone cannot establish an opening.
            through_along = world @ observed_tangent
            beyond = ((world - observed_center) @ observed_normal > 0.3)
            beyond &= (through_along > low + 0.1) & (through_along < high - 0.1)
            if beyond.sum() < 4:
                continue
            yaw_delta = wrap_angle(
                math.atan2(normal[1], normal[0])
                - math.atan2(observed_normal[1], observed_normal[0])
            )
            rotation = se2_matrix([0, 0, yaw_delta])
            correction = rotation.copy()
            correction[:2, 2] = center - rotation[:2, :2] @ observed_center
            measured = correction @ predicted_world_from_scan
            if np.linalg.norm(measured[:2, 2] - predicted[:2]) > 0.75:
                continue
            observations.append(DoorObservation(
                door.landmark.value, measured, residual,
                float(abs(gaps[index] - door.width_m)), int(left.sum() + right.sum()),
            ))
    return observations


class DoorCorrector:
    """Temporal validation and small pose updates; reset with the odometry epoch."""

    def __init__(self):
        self.history = deque(maxlen=3)
        self.last_id = None
        self.last_stamp = None
        self.last_applied = -math.inf
        self.observations = 0
        self.corrections = 0
        self.last_residual = None
        self.last_step_m = 0.0

    def update(self, points, backend_from_scan, anchor, stamp):
        if self.last_stamp is not None and stamp <= self.last_stamp:
            return anchor, False
        if self.last_stamp is not None and stamp - self.last_stamp > 0.5:
            self.history.clear()
        self.last_stamp = stamp
        predicted = anchor @ backend_from_scan
        candidates = observe_doors(points, predicted)
        if not candidates:
            self.history.clear()
            return anchor, False
        preferred = [c for c in candidates if c.landmark == self.last_id]
        candidate = min(preferred or candidates,
                        key=lambda c: (c.width_error_m + c.residual_m, -c.support))
        if candidate.landmark != self.last_id:
            self.history.clear()
        self.last_id = candidate.landmark
        self.observations += 1
        self.last_residual = candidate.residual_m
        measured_anchor = candidate.world_from_scan @ np.linalg.inv(backend_from_scan)
        self.history.append(measured_anchor)
        if len(self.history) < 3 or stamp - self.last_applied < 0.5:
            return anchor, False
        # Compare implied sensor poses, so yaw is checked about the robot, not origin.
        poses = np.array([matrix_pose(a @ backend_from_scan) for a in self.history])
        if np.max(np.linalg.norm(poses[:, :2] - poses[-1, :2], axis=1)) > 0.06:
            return anchor, False
        if max(abs(wrap_angle(y - poses[-1, 2])) for y in poses[:, 2]) > 0.03:
            return anchor, False
        current, target = matrix_pose(predicted), poses.mean(axis=0)
        target[2] = current[2] + np.mean([wrap_angle(y - current[2]) for y in poses[:, 2]])
        delta = target[:2] - current[:2]
        yaw = wrap_angle(target[2] - current[2])
        gain = min(0.25, 0.03 / max(np.linalg.norm(delta), 1e-9),
                   0.005 / max(abs(yaw), 1e-9))
        step_m = float(np.linalg.norm(delta) * gain)
        if step_m < 0.001 and abs(yaw * gain) < 0.0002:
            return anchor, False
        updated = se2_matrix([*(current[:2] + gain * delta), current[2] + gain * yaw])
        self.last_step_m = step_m
        self.corrections += 1
        self.last_applied = stamp
        return updated @ np.linalg.inv(backend_from_scan), True

    def status(self):
        return dict(observations=self.observations, corrections=self.corrections,
                    last_id=self.last_id, residual_m=self.last_residual,
                    last_step_m=self.last_step_m)
