"""Check navigation budgets without a camera or a running ROS graph."""
from pathlib import Path
import sys
from types import SimpleNamespace as NS
import unittest
from unittest.mock import Mock, patch

src = Path(__file__).resolve().parents[1] / 'src'
sys.path[:0] = [str(src), str(src/'custom/common/haic_navigation'),
                str(src/'custom/common/haic_sensors')]
with patch.dict(sys.modules, {'rclpy.node': NS(Node=object),
                              'rclpy.qos': NS(qos_profile_sensor_data=None),
                              'sensor_msgs.msg': NS(Image=object)}):
    from custom.mission_4 import mission_4 as m


class ViewTimeout(unittest.TestCase):
    def setUp(self):
        self.robot = object.__new__(m.Mission4)
        self.robot.navigation = Mock()
        self.robot.log = Mock()
        self.robot._position = Mock(return_value=NS(x=15.5, y=24.05))
        self.move = self.robot.navigation.go_to
        self.move.return_value = NS(succeeded=True, epoch='e', map_id='map')

    def run_view(self, **kw):
        self.robot._move_to_view(m.ROOM_ORDER[0], session=('e', 'map'), **kw)

    def test_exit_unchanged_then_long_view(self):
        self.run_view(inside=False)
        calls = self.move.call_args_list
        self.assertEqual([c.kwargs['timeout'] for c in calls], [100.,100.,400.])
        self.assertEqual([c.kwargs['yaw'] for c in calls], [None,None,0.])
        self.assertEqual(calls[-1].args,(17.,17.5))

    def test_no_extended_limit_inside_classroom(self):
        self.run_view(inside=True)
        for c in self.move.call_args_list:
            self.assertLessEqual(c.kwargs['timeout'], 180.)

    def test_no_retry_when_session_changes(self):
        self.move.return_value = NS(succeeded=True, epoch='changed', map_id='map')
        with self.assertRaisesRegex(RuntimeError, 'localization changed'):
            self.run_view(inside=False)
        self.move.assert_called_once()

    def test_stop_on_safety_failure(self):
        self.move.return_value = NS(succeeded=False, reason='NO_SAFE_RECOVERY_PATH')
        with self.assertRaisesRegex(RuntimeError, 'NO_SAFE_RECOVERY_PATH'):
            self.run_view(inside=False)
        self.move.assert_called_once()


if __name__ == '__main__':
    unittest.main()
