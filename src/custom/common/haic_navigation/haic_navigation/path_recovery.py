"""Bounded local path recovery; no room identities or doorway assumptions."""

from collections import deque
import math

import numpy as np

from .planning import inflated_free_grid, segment_free, valid_cell


class PathRecovery:
    """Keep a wall-following target stable across map updates."""

    timeout_sec = 45.0
    max_distance_m = 5.0
    target_tolerance_m = 0.20
    align_tolerance_rad = 0.15
    retry_interval_sec = 0.5
    obstacle_wait_sec = 1.0

    def __init__(self):
        self.active = False
        self.started = None
        self.travel = 0.0
        self.previous = None
        self.entry = None
        self.target = None
        self.direction = None
        self.visited = deque(maxlen=24)
        self.invalidations = deque(maxlen=8)
        self.avoid_live_obstacles = False
        self.last_obstacle_replan = -math.inf

    def invalidate(self, now):
        self.invalidations.append(now)

    def repeated_invalidations(self, now):
        return sum(now - t < 5.0 for t in self.invalidations) >= 3

    def begin(self, position, now):
        if not self.active:
            self.active = True
            self.started = now
            self.entry = np.asarray(position, dtype=float).copy()
            self.previous = self.entry.copy()
            self.travel = 0.0
            self.target = self.direction = None
            self.visited.clear()

    def update(self, position, now):
        if not self.active:
            return None
        position = np.asarray(position, dtype=float)
        self.travel += float(np.linalg.norm(position - self.previous))
        self.previous = position.copy()
        if now - self.started > self.timeout_sec:
            return 'PATH_RECOVERY_TIMEOUT'
        if self.travel > self.max_distance_m:
            return 'PATH_RECOVERY_DISTANCE_LIMIT'
        return None

    def leave(self):
        self.active = False
        self.target = self.direction = None
        self.invalidations.clear()


def observed_obstacle_grid(occupancy, geom, observations):
    """Overlay fresh obstacle XY points without clearing unknown space."""
    result = occupancy.copy()
    for points in observations:
        points = np.asarray(points, dtype=float).reshape(-1, 2)
        points = points[np.all(np.isfinite(points), axis=1)]
        if not len(points):
            continue
        delta = points - [geom.origin_x, geom.origin_y]
        c, s = math.cos(geom.origin_yaw), math.sin(geom.origin_yaw)
        cells = np.floor(delta @ np.array([[c, -s], [s, c]]) / geom.resolution).astype(int)
        keep = ((cells[:, 0] >= 0) & (cells[:, 0] < result.shape[1])
                & (cells[:, 1] >= 0) & (cells[:, 1] < result.shape[0]))
        cells = cells[keep]
        result[cells[:, 1], cells[:, 0]] = 100
    return result


def wall_follow_path(occupancy, geom, start, goal, radius, recovery):
    """Pick an observed-free straight step tangent to the nearby blocking wall.

    PCA is used only on a short, line-like occupied patch. Unknown cells remain
    blocked and never provide an invented wall direction or a traversable route.
    """
    free = inflated_free_grid(occupancy, geom.resolution, radius)
    start, goal = np.asarray(start, dtype=float), np.asarray(goal, dtype=float)
    if not valid_cell(free, geom.cell(start)):
        raise ValueError('WAIT_OBSERVED_START_FOOTPRINT')

    if (recovery.target is not None
            and np.linalg.norm(recovery.target - start) > recovery.target_tolerance_m
            and segment_free(free, geom, start, recovery.target)):
        return [start, recovery.target.copy()], free

    delta = goal - start
    length = float(np.linalg.norm(delta))
    if length < 1e-6:
        raise ValueError('NO_WALL_RECOVERY_NEEDED')
    toward_goal = delta / length
    focus = start + toward_goal * min(2.5, length)
    for distance in np.arange(geom.resolution, min(2.5, length), geom.resolution / 2):
        point = start + toward_goal * distance
        if not valid_cell(free, geom.cell(point)):
            focus = point
            break

    # Crop before extracting occupied points; recovery stays local on large maps.
    cx, cy = geom.cell(focus)
    extent = math.ceil(2.0 / geom.resolution)
    x0, x1 = max(0, cx - extent), min(occupancy.shape[1], cx + extent + 1)
    y0, y1 = max(0, cy - extent), min(occupancy.shape[0], cy + extent + 1)
    ys, xs = np.nonzero(occupancy[y0:y1, x0:x1] >= 65)
    if not len(xs):
        raise ValueError('NO_OBSERVED_WALL_FOR_RECOVERY')
    points = np.array([geom.center((x + x0, y + y0)) for x, y in zip(xs, ys)])
    closest = points[np.argmin(np.linalg.norm(points - focus, axis=1))]
    patch = points[np.linalg.norm(points - closest, axis=1) <= 0.65]
    if len(patch) < 4:
        raise ValueError('INSUFFICIENT_WALL_FOR_RECOVERY')
    values, vectors = np.linalg.eigh(np.cov(patch.T))
    if values[-1] < 0.02 or values[0] > 0.2 * values[-1]:
        raise ValueError('WALL_DIRECTION_AMBIGUOUS')
    tangent = vectors[:, -1]

    candidates = []
    for direction in (tangent, -tangent):
        if recovery.direction is not None and direction @ recovery.direction < -0.1:
            continue
        for distance in (0.8, 0.6, 0.4):
            target = start + direction * distance
            if any(np.linalg.norm(target - old) < 0.3 for old in recovery.visited):
                continue
            if not segment_free(free, geom, start, target):
                continue
            # Prefer progress toward the requested goal; retain direction on ties.
            score = -float(np.linalg.norm(goal - target))
            if recovery.direction is not None:
                score += 0.25 * float(direction @ recovery.direction)
            candidates.append((score, distance, target, direction))
            break
    if not candidates:
        raise ValueError('NO_SAFE_WALL_PARALLEL_STEP')
    _, _, target, direction = max(candidates, key=lambda item: item[:2])
    recovery.visited.append(start.copy())
    recovery.target, recovery.direction = target.copy(), direction.copy()
    return [start, target], free
