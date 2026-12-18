"""Exercise the end of mission 3 with independent ROS and wall clocks."""
from pathlib import Path
import sys
from types import SimpleNamespace as NS
import unittest
from unittest.mock import Mock, patch

src = Path(__file__).resolve().parents[1] / 'src'
sys.path[:0] = [str(src), str(src/'custom/common/haic_navigation'),
                str(src/'custom/common/haic_sensors')]
with patch.dict(sys.modules, {'rclpy.node': NS(Node=object)}):
    from custom.mission_3.walking import mission as m
    from mission_api import MissionAborted


class CliffReset(unittest.TestCase):
    def setUp(self):
        self.wall = 0.
        self.rate = 1.
        self.events = [5.]
        self.epoch_at = 6.
        self.valid_at = 6.5
        self.reason = 'RESPAWN_NEW_ODOM_EPOCH'
        self.ready = True
        self.robot = object.__new__(m.Mission3)
        self.robot.context = NS(ok=lambda: True)
        self.robot.get_clock = lambda: NS(now=lambda: NS(
            nanoseconds=round((10. + self.rate*self.wall)*1e9)))
        self.robot.begin_mission = Mock()
        self.robot.log = Mock()
        self.robot.stop = Mock()
        self.nav = Mock()
        self.nav._respawn_count.side_effect = lambda: sum(self.wall >= t for t in self.events)
        self.nav._state.side_effect = self.status
        self.nav.get_position.side_effect = self.position
        self.course = Mock()
        self.course.traverse.side_effect = TimeoutError('course_lidar_pose_unavailable')
        self.approach = Mock(return_value=NS(succeeded=True))
        for item in (patch.object(m, 'time', NS(monotonic=lambda: self.wall, sleep=self.advance)),
                     patch.object(m, 'NavigationClient', return_value=self.nav),
                     patch.object(m, 'LidarCourse', return_value=self.course),
                     patch.object(m, 'approach_entrance', self.approach)):
            item.start()
            self.addCleanup(item.stop)

    def advance(self, seconds):
        self.assertGreaterEqual(self.robot.stop.call_count, 2)
        self.wall = round(self.wall + seconds, 5)
        self.assertLess(self.wall, 62.)

    def status(self, name):
        self.assertEqual(name, 'odometry')
        new = self.wall >= self.epoch_at
        return dict(epoch='b' if new else 'a', epoch_reason=self.reason,
                    epoch_start_sim_sec=10.+self.epoch_at if new else 1.,
                    ready=self.ready), self.wall

    def position(self):
        return NS(x=13.85,y=20.125,valid=self.wall == 0 or self.wall >= self.valid_at,
                  epoch='b' if self.wall >= self.epoch_at else 'a',map_id='hall')

    def check_failure(self, text, seconds):
        result = self.robot.run()
        self.assertEqual(result.status, m.FAIL)
        self.assertEqual(result.detail, 'course_lidar_pose_unavailable')
        self.assertIn(text, self.robot.log.call_args.args[0])
        self.assertAlmostEqual(self.wall, seconds, delta=.051)
        self.course.traverse.assert_called_once()
        self.nav.go_to.assert_not_called()

    def test_late_event_and_delayed_pose(self):
        self.check_failure('new position ready', 6.5)

    def test_odometry_before_event(self):
        self.epoch_at = 4.95
        self.valid_at = 4.95
        self.check_failure('new position ready', 5.)

    def test_epoch_alone_is_not_respawn(self):
        self.events = []
        self.check_failure('no respawn', 8.)

    def test_stopped_simulation(self):
        self.events = []
        self.rate = 0.
        self.check_failure('no respawn', 16.)

    def test_wrong_epoch_reason(self):
        self.reason = 'TRACKING_GAP_NEW_ODOM_EPOCH'
        self.check_failure('recovery timed out', 50.)

    def test_not_ready(self):
        self.ready = False
        self.check_failure('recovery timed out', 50.)

    def test_multiple_events_reject_old_pose(self):
        self.events.append(8.)
        self.valid_at = 9.
        self.check_failure('recovery timed out', 50.)

    def test_old_epoch_is_not_recovery(self):
        self.epoch_at = 80.
        self.check_failure('recovery timed out', 50.)

    def test_approach_failure_without_respawn(self):
        self.approach.return_value = NS(succeeded=False, reason='NO_SAFE_RECOVERY_PATH')
        self.assertEqual(self.robot.run().detail, 'NO_SAFE_RECOVERY_PATH')
        self.assertEqual(self.wall, 0.)
        self.course.traverse.assert_not_called()

    def test_success_is_immediate(self):
        self.course.traverse.side_effect = None
        self.assertEqual(self.robot.run().status, m.DONE)
        self.assertEqual(self.wall, 0.)
        self.course.traverse.assert_called_once()

    def test_shutdown(self):
        self.robot.context.ok = lambda: self.wall < 1.
        self.check_failure('interrupted', 1.)

    def test_event_at_traverse_return_is_not_success(self):
        def interrupted(*args):
            self.wall = 5.
        self.course.traverse.side_effect = interrupted
        result = self.robot.run()
        self.assertEqual(result.status, m.FAIL)
        self.assertEqual(result.detail, 'course_interrupted_by_respawn')
        self.assertAlmostEqual(self.wall, 6.5, delta=.051)

    def test_approach_pose_loss_before_event(self):
        self.approach.return_value = NS(succeeded=False, reason='pose lost')
        self.wall = 1.
        self.assertEqual(self.robot.run().detail, 'pose lost')
        self.assertAlmostEqual(self.wall, 6.5, delta=.051)
        self.course.traverse.assert_not_called()

    def test_pose_and_odometry_must_match(self):
        old_status = self.status
        def wrong_session(name):
            msg, stamp = old_status(name)
            return dict(msg, epoch='elsewhere'), stamp
        self.nav._state.side_effect = wrong_session
        self.check_failure('recovery timed out', 50.)

    def test_official_abort_is_not_caught(self):
        self.course.traverse.side_effect = MissionAborted('fall limit')
        with self.assertRaises(MissionAborted):
            self.robot.run()
        self.assertEqual(self.wall, 0.)
        self.assertGreaterEqual(self.robot.stop.call_count, 2)


if __name__ == '__main__':
    unittest.main()
