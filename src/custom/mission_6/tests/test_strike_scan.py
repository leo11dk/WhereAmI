import unittest

import numpy as np

from custom.mission_6.perception.goal_tracking import GoalTrack
from custom.mission_6.perception.strike_scan import estimate, make_anchor
from haic_navigation.geometry import se2_matrix, transform_points


class StrikeScanTests(unittest.TestCase):
    def setUp(self):
        lateral = np.linspace(-4., 4., 220)
        forward = np.linspace(-3., 6.8, 210)
        self.walls = np.vstack([
            np.column_stack((np.full_like(forward, x), forward))
            for x in (-4., 4.)
        ] + [
            np.column_stack((lateral, np.full_like(lateral, y)))
            for y in (-3., 6.8)
        ])
        self.goal = {'center': [0., 0.], 'normal': [0., 1.],
                     'axis': [1., 0.], 'width': 4.9,
                     'posts': [[-2.45, 0.], [2.45, 0.]], 'observed_at': 12.}
        self.ball = np.array([-.3, 1.6, .11])
        initial_pose = se2_matrix([.2, 3.3, -1.57])
        self.anchor = make_anchor(
            12., self.scan(initial_pose, -1.7), initial_pose, self.ball, self.goal
        )

    def scan(self, pose, keeper_lateral):
        keeper = np.column_stack((
            np.linspace(keeper_lateral - .3, keeper_lateral + .3, 46),
            np.full(46, .7),
        ))
        return transform_points(np.linalg.inv(pose), np.vstack((self.walls, keeper)))

    def test_keeper_motion_does_not_shift_the_ball_anchor(self):
        measured_pose = se2_matrix([.43, 1.71, -1.496])
        actual_pose = se2_matrix([.25, 2.03, -1.53])
        ball_in_measured_frame = measured_pose @ np.linalg.solve(
            actual_pose, np.r_[self.ball[:2], 1.]
        )
        point, info = estimate(self.anchor, self.scan(actual_pose, 1.8), measured_pose)
        self.assertIsNotNone(point, info)
        np.testing.assert_allclose(point, ball_in_measured_frame[:2], atol=.012)

    def test_goal_stays_fixed_when_the_odom_frame_slides(self):
        initial = se2_matrix([0., 5.5, -np.pi/2])
        track = GoalTrack.observe(self.scan(initial, 0.), initial, 12., self.goal)
        self.assertIsNotNone(track)
        for index in range(1, 17):
            y = 5.5 - index * .20
            actual = se2_matrix([0., y, -np.pi/2])
            measured = se2_matrix([.002 * index, y + .048 * index, -np.pi/2])
            target = measured @ np.linalg.solve(actual, [0., 0., 1.])
            track, goal = track.update(
                self.scan(actual, 1.8 * np.sin(index / 3)), measured, 12. + index * .45
            )
            self.assertIsNotNone(track)
            np.testing.assert_allclose(goal['center'], target[:2], atol=.016)

    def test_rejects_unconstrained_wall_geometry(self):
        single_wall = self.walls[:210]
        pose = se2_matrix([.2, 3.3, -1.57])
        points = transform_points(np.linalg.inv(pose), single_wall)
        anchor = make_anchor(12., points, pose, self.ball, self.goal)
        point, _ = estimate(anchor, points, pose)
        self.assertIsNone(point)


if __name__ == '__main__':
    unittest.main()
