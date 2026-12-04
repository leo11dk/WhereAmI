"""Door observations, ambiguity rejection and bounded live correction."""

import unittest

import numpy as np

from haic_navigation.door_localization import DoorCorrector, observe_doors
from haic_navigation.geometry import matrix_pose, se2_matrix, transform_points


def scene(opening=1.6, through=True, noisy=False):
    # A finite-return scan of a wall, with a farther wall behind an actual opening.
    ys = np.linspace(7.8, 13.2, 350)
    face = 18.0 - 0.005 / 2
    points = np.column_stack((np.full(len(ys), face), ys))
    gap = abs(ys - 10.5) < opening / 2
    if opening:
        points[gap, 0] = 23.0
        if not through:
            points = points[~gap]
    if noisy:
        points = points + np.random.default_rng(7).normal(0, 0.003, points.shape)
    return transform_points(np.linalg.inv(se2_matrix([16, 10.5, 0])), points)


class DoorLocalizationTests(unittest.TestCase):
    def test_real_opening_recovers_biased_position_and_yaw(self):
        prior = se2_matrix([16.25, 10.3, 0.04])
        result = observe_doors(scene(noisy=True), prior)
        result = next(r for r in result if r.landmark == 'middle_room_entrance')
        np.testing.assert_allclose(matrix_pose(result.world_from_scan),
                                   [16, 10.5, 0], atol=0.025)

    def test_closed_wrong_width_or_unobserved_gap_is_not_a_door(self):
        for points in (scene(opening=0), scene(opening=0.7), scene(through=False)):
            with self.subTest(count=len(points)):
                self.assertFalse(observe_doors(points, se2_matrix([16, 10.5, 0])))

    def test_far_prior_does_not_snap_to_known_coordinate(self):
        self.assertFalse(observe_doors(scene(), se2_matrix([14.5, 10.5, 0])))

    def test_temporal_confirmation_small_steps_and_convergence(self):
        engine = DoorCorrector()
        backend = se2_matrix([16.25, 10.3, 0.04])
        anchor = np.eye(3)
        for i in range(70):
            old = matrix_pose(anchor @ backend)
            anchor, changed = engine.update(scene(), backend, anchor, i * 0.1)
            new = matrix_pose(anchor @ backend)
            if i < 2:
                self.assertFalse(changed)
            self.assertLessEqual(np.linalg.norm(new[:2] - old[:2]), 0.030001)
            self.assertLessEqual(abs(new[2] - old[2]), 0.005001)
        self.assertGreater(engine.corrections, 0)
        np.testing.assert_allclose(matrix_pose(anchor @ backend), [16, 10.5, 0], atol=0.035)

    def test_inconsistent_door_centers_do_not_update_anchor(self):
        engine = DoorCorrector()
        backend = se2_matrix([16.2, 10.5, 0])
        for stamp, shift in [(0, 0), (0.1, 0.15), (0.2, 0)]:
            points = scene() + [0, shift]
            anchor, changed = engine.update(points, backend, np.eye(3), stamp)
            self.assertFalse(changed)
        self.assertEqual(engine.corrections, 0)

    def test_single_observation_and_duplicate_timestamps_cannot_change_pose(self):
        engine = DoorCorrector()
        backend = se2_matrix([16.2, 10.5, 0])
        for _ in range(10):
            anchor, changed = engine.update(scene(), backend, np.eye(3), 1.0)
            self.assertFalse(changed)
            np.testing.assert_array_equal(anchor, np.eye(3))


if __name__ == '__main__':
    unittest.main()
