import unittest

import numpy as np

from custom.mission_6.perception.ball_association import BallAssociation


class BallAssociationTests(unittest.TestCase):
    def setUp(self):
        self.association = BallAssociation()
        self.ball = np.array([1., 1., .11])
        self.fit = {'rmse': .001}

    def accepted(self, x, stamp, *, last_seen=10., release=False):
        point = np.array([x, 1., .11])
        return self.association.accept(point, stamp, self.ball, last_seen, release, self.fit)

    def test_accepts_recent_ball_at_the_normal_and_post_tap_ranges(self):
        self.assertTrue(self.accepted(1.15, 10.1))
        self.assertFalse(self.accepted(1.60, 10.2))
        self.assertTrue(self.accepted(1.60, 10.2, release=True))

    def test_old_track_recovers_from_three_consistent_observations(self):
        self.assertFalse(self.accepted(1.60, 15.0))
        self.assertFalse(self.accepted(1.63, 15.4))
        self.assertTrue(self.accepted(1.62, 15.8))

    def test_false_candidate_does_not_displace_the_track(self):
        self.assertFalse(self.accepted(1.60, 15.0))
        self.assertFalse(self.accepted(1.64, 15.4))
        self.assertFalse(self.accepted(1.86, 15.8))
        self.assertFalse(self.accepted(1.87, 17.2))


if __name__ == '__main__':
    unittest.main()
