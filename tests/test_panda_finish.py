from types import SimpleNamespace as NS
from unittest import TestCase
from unittest.mock import Mock, patch
from custom.mission_5 import placement as p


class ReleaseTests(TestCase):
    def setUp(self):
        self.node = Mock()
        self.sensors = Mock(observation_stamp=3.)
        self.out = Mock()
        self.out.get_subscription_count.return_value = 1

    def finish(self, gaps):
        readings = iter(gaps)
        def get_sample(deadline):
            self.sensors.observation_stamp += 1
            return None, None, [0.]*7+[next(readings)]
        self.sensors.observation.side_effect = get_sample
        with patch.object(p.time, 'sleep'):
            return p.finish_grip(self.node, self.sensors, self.out, NS, 3.)

    def test_release_until_measured_open(self):
        self.assertTrue(self.finish([.024, .04, .071]))
        self.assertEqual(self.out.publish.call_count, 2)
        for call in self.out.publish.call_args_list:
            self.assertEqual(call.args[0].data, [0.]*6+[-1.])

    def test_already_open(self):
        self.assertTrue(self.finish([.067]))
        self.out.publish.assert_not_called()

    def test_bad_joint_state(self):
        self.assertFalse(self.finish([float('nan')]))
        self.out.publish.assert_not_called()

    def test_disconnected(self):
        self.out.get_subscription_count.return_value = 0
        self.assertFalse(self.finish([]))
        self.out.publish.assert_not_called()

    def test_stale_or_missing_feedback(self):
        self.sensors.observation.side_effect = TimeoutError
        self.assertFalse(p.finish_grip(self.node, self.sensors, self.out, NS, 3.))
        self.out.publish.assert_not_called()
