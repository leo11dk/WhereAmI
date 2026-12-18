"""A camera rotation must not chase the old position after settling."""
from collections import deque
from math import pi
from types import SimpleNamespace as NS
from unittest import TestCase
from unittest.mock import Mock

from test_m2_entry import load_mission


class CameraPivotTests(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.m = load_mission()

    def setUp(self):
        task = self.task = object.__new__(self.m.Mission2)
        task._floor_heights = deque()
        task.get_clock = lambda: NS(now=lambda: NS(nanoseconds=5))
        task.log = lambda _: None
        task._enter_room = lambda _: ((15.57, 22.2), ('e', 'm'))
        task._observe = Mock(side_effect=[None, None, (14.0, 24.8)])
        self.go = Mock(return_value=NS(succeeded=True, epoch='e', map_id='m'))
        task.navigation = NS(go_to=self.go)

    def measured_turns(self, starts):
        # Each turn now reads TF again before returning to the camera.
        # Preserve the last measured position and report the final leftward turn.
        samples = []
        for i, start in enumerate(starts):
            end = (starts[i+1] if i+1 < len(starts)
                   else NS(x=start.x, y=start.y, yaw=self.m.SEARCH_HEADINGS[-1]))
            samples.extend([start, end])
        self.task._entry_pose = Mock(side_effect=samples)

    def test_each_turn_uses_measured_pivot(self):
        points = [(15.51, 22.11), (15.46, 22.17), (15.52, 22.24)]
        self.measured_turns([
            NS(x=x, y=y, yaw=yaw) for (x, y), yaw in
            zip(points, (pi / 2, pi / 2 - .55, pi / 2))
        ])
        self.task._find_and_approach('blue')
        self.assertEqual([call.args for call in self.go.call_args_list[:3]], points)
        self.assertEqual(self.go.call_count, 4)

    def test_reject_turn_outside_camera_area(self):
        self.task._entry_pose = lambda _: NS(x=14.85, y=22.16, yaw=pi / 2)
        with self.assertRaisesRegex(RuntimeError, 'outside observation area'):
            self.task._find_and_approach('blue')
        self.go.assert_not_called()

    def test_overshoot_uses_a_fresh_pivot_before_finishing_turn(self):
        self.measured_turns([
            NS(x=15.54, y=22.06, yaw=1.53),
            NS(x=15.54, y=22.10, yaw=.988),
            NS(x=15.47, y=22.16, yaw=1.29),
            NS(x=15.51, y=22.20, yaw=pi / 2),
        ])
        self.task._find_and_approach('blue')
        first, second = self.go.call_args_list[1:3]
        self.assertAlmostEqual(first.kwargs['yaw'], (.988 + pi / 2) / 2)
        self.assertEqual(second.args, (15.47, 22.16))
        self.assertAlmostEqual(second.kwargs['yaw'], pi / 2)
        self.assertEqual(self.go.call_count, 5)

    def test_drift_between_turns_stops_the_sweep(self):
        self.task._entry_pose = Mock(side_effect=[
            NS(x=15.54, y=22.06, yaw=1.65),
            NS(x=14.81, y=22.12, yaw=1.34),
        ])
        with self.assertRaisesRegex(RuntimeError, 'turn left the alignment area'):
            self.task._find_and_approach('blue')
        self.assertEqual(self.go.call_count, 1)
