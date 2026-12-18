import unittest

import numpy as np

from haic_navigation.cone_door import crossing_target, observed_center
from haic_navigation.planning import GridGeometry, segment_free


def walls(offset=0.0, width=1.4):
    return np.array([(15.5 + offset + side * (width / 2 + i * 0.05), 21.04)
                     for side in (-1, 1) for i in range(8)])


class DoorTests(unittest.TestCase):
    def setUp(self):
        self.geom = GridGeometry(.05, 12., 18.)
        self.free = np.ones((140, 140), bool)
        self.pose = (15.61, 19.10, 1.57)
        self.goal = (15.54, 22.20)
        self.obs = {'scan': (walls(.08),), 'cloud': (walls(.06),)}

    def target(self):
        return crossing_target(self.pose, self.goal, self.free, self.geom, self.obs)

    def test_follows_observed_opening_in_both_directions(self):
        self.assertAlmostEqual(self.target()[0], 15.57)
        self.assertAlmostEqual(self.target()[1], 19.62)
        self.pose, self.goal = (15.6, 21.88, -2.13), (15.5, 20.15)
        self.assertAlmostEqual(self.target()[0], 15.57)
        self.assertAlmostEqual(self.target()[1], 21.36)

    def test_recomputes_instead_of_caching_a_previous_observation(self):
        self.assertAlmostEqual(self.target()[0], 15.57)
        self.obs = {'scan': (walls(-.06),)}
        self.assertAlmostEqual(self.target()[0], 15.44)

    def test_does_not_treat_one_wall_or_clutter_as_a_door(self):
        for cloud in ([], walls()[:8], walls(width=1.05), walls(.23),
                      np.repeat(walls()[[0, 8]], 4, axis=0), [[np.nan, 21.]]):
            with self.subTest(cloud=cloud):
                self.assertIsNone(observed_center(cloud))

    def test_disagreeing_sensors_leave_original_waypoint(self):
        self.obs['cloud'] = (walls(-.09),)
        self.assertIsNone(self.target())

    def test_collinear_obstacle_blocks_intermediate_aim(self):
        self.free[self.geom.cell((15.55, 19.30))[1], :] = False
        self.assertIsNone(self.target())

    def test_blocked_door_rejected_before_reaching_it(self):
        self.free[self.geom.cell((15.5, 21.))[1], :] = False
        self.assertIsNone(self.target())

    def test_unknown_map_does_not_create_a_shortcut(self):
        self.free[:] = False
        self.assertIsNone(self.target())
        self.free = None
        self.assertIsNone(self.target())

    def test_no_change_to_cone_approach_or_unrelated_goals(self):
        for self.goal in ((15.5, 24.05), (13.85, 20.125), (15.5, 19.1),
                          (15.5, 18.), (5.5, 18.), (15.5, 21.)):
            self.assertIsNone(self.target())

    def test_outside_corridor_and_clear_of_door_leave_route_unchanged(self):
        for self.pose in ((14.7, 20., 0.), (15.5, 18.4, 0.), (15.5, 21.5, 0.)):
            self.assertIsNone(self.target())

    def test_rotated_grid_and_no_edges_use_only_checked_free_cells(self):
        self.geom = GridGeometry(.05, 12., 18., .15)
        self.obs = {}
        aim = self.target()
        self.assertAlmostEqual(aim[0], 15.5)
        self.assertTrue(segment_free(self.free, self.geom, self.pose[:2], aim))


class DirectExitTests(unittest.TestCase):
    def test_from_all_cones_via_room_and_corridor(self):
        from haic_navigation.cone_door import exit_stages
        for x in (14., 15.5, 17.):
            for goal in ((13.85, 20.125), (16.8, 4.), (16., 18.)):
                self.assertEqual(exit_stages((x, 24., 1.57), goal),
                                 ((15.5, 21.85), (15.5, 20.15)))

    def test_no_duplicate_leg_or_other_room_change(self):
        from haic_navigation.cone_door import exit_stages
        for start, goal in (((15.5, 21.85), (15.5, 20.15)),
                            ((15.5, 23.9), (15.5, 21.85)),
                            ((15.5, 22.2), (17., 24.05)),
                            ((14., 18.), (16., 2.)),
                            ((20., 18.), (15.5, 3.))):
            self.assertEqual(exit_stages(start, goal), ())

    def test_near_threshold_no_turn_back_into_room(self):
        from haic_navigation.cone_door import exit_stages
        self.assertEqual(exit_stages((15.49, 21.19), (14., 20.)), ((15.5, 20.15),))

    def test_turn_released_only_after_full_clearance(self):
        from haic_navigation.cone_door import reached_stage
        self.assertFalse(reached_stage((15.5, 20.49), (15.5, 20.15)))
        self.assertTrue(reached_stage((15.5, 20.36), (15.5, 20.15)))
        self.assertFalse(reached_stage((16., 20.35), (15.5, 20.15)))
        self.assertFalse(reached_stage((16., 21.85), (15.5, 21.85)))
        self.assertTrue(reached_stage((15.49, 21.94), (15.5, 21.85)))
