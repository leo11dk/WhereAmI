import unittest

import numpy as np

from custom.mission_6.shot_window import crossing, keeper_anchor, latest_keeper_anchor, remembered_forecast
from custom.mission_6.tap_transport import close_tap_target
from custom.mission_6.perception.keeper_scan import keeper_cluster


class CloseShotTests(unittest.TestCase):
    def setUp(self):
        self.goal = {
            'center': [0., 0.], 'axis': [1., 0.],
            'normal': [0., 1.], 'width': 4.9,
        }
        self.observations = [
            {'t': float(t), 'center': [2.2 * np.sin(2 * np.pi * t / 3), .45, 1.]}
            for t in np.arange(0., 16., .25)
        ]

    def test_near_tap_steers_back_toward_the_goal_center(self):
        ball = np.array([.8, 1.68])
        target = close_tap_target(ball, [0., 1.], [1., 0.], 1.68, .8)
        self.assertLess(target[0], ball[0])
        self.assertGreater(target[1], ball[1] - 2.)
        self.assertLess(target[1], ball[1])
        self.assertAlmostEqual(np.linalg.norm(target - ball), 2.)

    def test_close_shot_covers_the_slower_crossing(self):
        ordinary = crossing(self.goal, self.observations, [.5, 1.22], 16.)
        close = crossing(self.goal, self.observations, [.5, 1.22], 16., close=True)
        self.assertIsNotNone(ordinary)
        self.assertIsNotNone(close)
        self.assertLess(close[1][0], ordinary[1][0])
        self.assertGreater(close[1][1], ordinary[1][1])

    def test_recorded_motion_expires_after_the_supported_occlusion(self):
        anchor = keeper_anchor(self.observations, self.goal, 16.)
        self.assertIsNotNone(anchor)
        estimate = remembered_forecast(anchor, 35.)
        self.assertIsNotNone(estimate)
        self.assertLess(estimate[2], .02)
        self.assertIsNone(remembered_forecast(anchor, 55.))

    def test_approach_observations_recover_fit_after_occlusion(self):
        history = [(16., self.goal, self.observations),
                   (17., self.goal, self.observations[-4:])]
        recovered = latest_keeper_anchor(history, 31.)
        self.assertIsNotNone(recovered)
        self.assertEqual(recovered[0], self.observations[-1]['t'])
        self.assertIsNone(latest_keeper_anchor(history, 51.))

    def test_lidar_keeper_excludes_returns_behind_goal(self):
        lateral = np.r_[np.linspace(-2., 2., 30), np.linspace(.5, .8, 11)]
        ahead = np.r_[np.full(30, -.4), np.linspace(.3, .55, 11)]
        center, depth, count = keeper_cluster(lateral, ahead, self.goal['width'])
        self.assertAlmostEqual(center, .65)
        self.assertAlmostEqual(depth, .425)
        self.assertEqual(count, 11)


if __name__ == '__main__':
    unittest.main()
