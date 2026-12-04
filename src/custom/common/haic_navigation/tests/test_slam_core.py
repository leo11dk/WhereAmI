import unittest

import numpy as np

from haic_navigation.geometry import se2_matrix, matrix_pose, transform_points
from haic_navigation.slam_core import SlamEpoch, slam_scan_ranges, spawn_anchor


class SlamCoreTests(unittest.TestCase):
    def test_documented_spawn_anchor_preserves_subsequent_sensor_motion(self):
        initial = se2_matrix([0.2, -0.1, 0.3])
        anchor = spawn_anchor(initial)
        np.testing.assert_allclose(matrix_pose(anchor @ initial), [16, 11, 0], atol=1e-12)
        np.testing.assert_allclose(
            matrix_pose(anchor @ initial @ se2_matrix([0, 2, 0])),
            [16, 13, 0], atol=1e-12,
        )

    def test_grid_origin_transform_preserves_cell_world_coordinates(self):
        anchor = spawn_anchor(se2_matrix([0.1, 0.2, 0.3]))
        origin = se2_matrix([-3, -4, 0])
        cell = np.array([[1.05, 2.05]])
        expected = transform_points(anchor, transform_points(origin, cell))
        np.testing.assert_allclose(transform_points(anchor @ origin, cell), expected)

    def test_invalid_ranges_cannot_clear_unobserved_space(self):
        values = slam_scan_ranges(
            [float('inf'), float('nan'), -1, 0.1, 0.3, 2, 20, 21], 0.3, 20
        )
        self.assertTrue(np.isnan(np.array(values)[[0, 1, 2, 3, 7]]).all())
        np.testing.assert_allclose(np.array(values)[[4, 5, 6]], [0.3, 2, 20])

    def test_same_epoch_is_allowed_but_changed_epoch_requires_restart(self):
        session = SlamEpoch()
        session.observe(None)
        session.observe('a:0')
        session.observe('a:0')
        self.assertFalse(session.locked)
        session.observe('a:1')
        self.assertTrue(session.locked)
        session.observe('a:0')
        self.assertTrue(session.locked)

    def test_public_respawn_never_reuses_previous_slam_graph(self):
        session = SlamEpoch()
        session.respawn()
        session.observe('a:0')
        self.assertTrue(session.locked)


if __name__ == '__main__':
    unittest.main()
