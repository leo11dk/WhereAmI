"""Local wall recovery safety, direction persistence and termination."""

import math
import unittest

import numpy as np

from haic_navigation.path_recovery import (
    PathRecovery, observed_obstacle_grid, wall_follow_path,
)
from haic_navigation.planning import GridGeometry, segment_free


class PathRecoveryTests(unittest.TestCase):
    def setUp(self):
        self.grid = np.full((80, 80), -1, dtype=int)
        self.grid[:, :40] = 0
        self.grid[:, 40] = 100
        self.geom = GridGeometry(0.1, 0.0, 0.0)
        self.recovery = PathRecovery()

    def test_parallel_step_is_free_and_continues_same_direction(self):
        start = np.array([3.5, 4.0])
        self.recovery.begin(start, 0.0)
        path, free = wall_follow_path(
            self.grid, self.geom, start, [6.0, 4.8], 0.3, self.recovery
        )
        self.assertAlmostEqual(path[-1][0], start[0])
        self.assertGreater(path[-1][1], start[1])
        self.assertTrue(segment_free(free, self.geom, *path))
        old_direction = self.recovery.direction.copy()
        next_start = path[-1]
        path, free = wall_follow_path(
            self.grid, self.geom, next_start, [6.0, 3.0], 0.3, self.recovery
        )
        self.assertGreater(self.recovery.direction @ old_direction, 0.99)
        self.assertTrue(segment_free(free, self.geom, *path))

    def test_unknown_only_does_not_invent_wall_or_cross_unknown(self):
        self.grid[:, 40] = -1
        with self.assertRaisesRegex(ValueError, 'NO_OBSERVED_WALL'):
            wall_follow_path(self.grid, self.geom, [3.5, 4.0], [6, 4], 0.3, self.recovery)

    def test_blocked_robot_footprint_cannot_start_recovery(self):
        with self.assertRaisesRegex(ValueError, 'START_FOOTPRINT'):
            wall_follow_path(self.grid, self.geom, [3.9, 4.0], [6, 4], 0.3, self.recovery)

    def test_distance_limit_and_rapid_replan_detection(self):
        r = self.recovery
        r.begin([0, 0], 0)
        self.assertIsNone(r.update([2, 0], 1))
        self.assertEqual(r.update([6, 0], 2), 'PATH_RECOVERY_DISTANCE_LIMIT')
        for t in (10, 10.5, 11):
            r.invalidate(t)
        self.assertTrue(r.repeated_invalidations(11))
        self.assertFalse(r.repeated_invalidations(20))

    def test_live_points_respect_rotated_grid_and_preserve_unknown(self):
        geom = GridGeometry(0.1, 3.0, -2.0, math.pi / 2)
        grid = np.full((20, 20), -1, dtype=int)
        point = geom.center((8, 12))
        result = observed_obstacle_grid(
            grid, geom, [np.array([point, [100, 100], [math.nan, 0]])]
        )
        self.assertEqual(result[12, 8], 100)
        self.assertEqual(np.count_nonzero(result == 100), 1)
        self.assertTrue(np.all(grid == -1))


if __name__ == '__main__':
    unittest.main()
