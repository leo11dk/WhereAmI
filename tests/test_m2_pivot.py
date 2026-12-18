"""A camera rotation must not chase the old position after settling."""
from collections import deque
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

    def test_each_turn_uses_measured_pivot(self):
        points = [(15.51, 22.11), (15.46, 22.17), (15.52, 22.24)]
        self.task._entry_pose = Mock(side_effect=[NS(x=x, y=y) for x, y in points])
        self.task._find_and_approach('blue')
        self.assertEqual([call.args for call in self.go.call_args_list[:3]], points)
        self.assertEqual(self.go.call_count, 4)

    def test_reject_turn_outside_camera_area(self):
        self.task._entry_pose = lambda _: NS(x=14.85, y=22.16)
        with self.assertRaisesRegex(RuntimeError, 'outside observation area'):
            self.task._find_and_approach('blue')
        self.go.assert_not_called()
