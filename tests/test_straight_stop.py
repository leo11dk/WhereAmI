from collections import deque
from types import SimpleNamespace as NS
from unittest import TestCase
from unittest.mock import Mock

from test_m2_entry import load_mission


class StraightStopTests(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.m = load_mission()

    def confirm(self, cone, view, expected):
        task = object.__new__(self.m.Mission2)
        task._floor_heights = deque()
        task.get_clock = lambda: NS(now=lambda: NS(nanoseconds=5))
        task.log = lambda _: None
        task._enter_room = lambda _: (view, ("e", "m"))
        task._observe = lambda *args: cone
        go = Mock(return_value=NS(succeeded=True, epoch="e", map_id="m"))
        task.navigation = NS(go_to=go)
        measured, center = task._find_and_approach("blue")
        self.assertEqual(measured, list(cone))
        self.assertEqual(center, [cone[0], cone[1] - 0.75])
        self.assertAlmostEqual(go.call_args.args[0], center[0])
        self.assertAlmostEqual(go.call_args.args[1] - center[1], expected)
        self.assertEqual(go.call_args.kwargs["observation_session"], ("e", "m"))

    def test_straight_approach_keeps_center_and_limits_aim(self):
        self.confirm((15.52, 24.78), (15.5, 22.2), 0.10)

    def test_short_or_diagonal_approach_preserves_target(self):
        self.confirm((15.52, 24.78), (15.5, 23.5), 0.0)
        self.confirm((14.02, 24.77), (15.5, 22.2), 0.0)
        self.confirm((16.98, 24.79), (15.5, 22.2), 0.0)
