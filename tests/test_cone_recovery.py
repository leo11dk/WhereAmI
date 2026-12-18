"""Replay the order of public reset, camera, odometry and navigation events."""
from collections import deque
from threading import Lock
from types import SimpleNamespace as NS
from unittest import TestCase
from unittest.mock import Mock, patch

from test_m2_entry import load_mission


class ConeRecovery(TestCase):
    def setUp(self):
        self.m = load_mission()
        self.m.MissionResult = lambda index, state, reason: NS(state=state, reason=reason)
        self.task = t = object.__new__(self.m.Mission2)
        self.tick = 0
        self.events = 0
        self.pose = NS(valid=True, epoch="a", map_id="room", x=16, y=11, yaw=0)
        self.status = dict(ready=True, epoch="a", epoch_reason="WAIT_SCAN")
        t.navigation = NS(get_position=lambda: self.pose, _respawn_count=lambda: self.events,
                          _state=lambda name: (self.status, self.tick))
        t._camera_lock = Lock()
        t._camera = {c: deque([1]) for c in ("color", "info", "depth")}
        t._floor_heights = deque([.3])
        t.begin_mission, t.stop, t.log = Mock(), Mock(), Mock()
        t.params = {"color": "green"}
        t.context = NS(ok=lambda: True)
        t.result = lambda **fields: NS(state="OK", **fields)
        t.get_clock = lambda: NS(now=lambda: NS(nanoseconds=self.tick))
        self.starts = []
        self.hook = lambda: None

    def sleep(self, seconds):
        self.tick += seconds
        self.hook()

    def execute(self):
        with patch.object(self.m, 'monotonic', lambda: self.tick), patch.object(self.m, 'sleep', self.sleep):
            result = self.task.run()
        self.task.begin_mission.assert_called_once_with(2, timeout=20.)
        self.assertFalse(self.task._maintain_balance)
        self.task.stop.assert_called()
        return result

    def new_pose(self, epoch="b", reason="RESPAWN_NEW_ODOM_EPOCH"):
        self.status.update(epoch=epoch, epoch_reason=reason)
        self.pose.epoch = epoch

    def test_public_respawn_changes_target_even_if_old_goal_reports_success(self):
        def enter(door):
            self.task._route_epoch = self.pose.epoch
            self.starts.append(self.pose.epoch)
            if self.events:
                self.assertTrue(all(not q for q in self.task._camera.values()))
                self.assertFalse(self.task._floor_heights)
            return (15.5,22.2), (self.pose.epoch, "room")

        def goto(x, y, **kwargs):
            session = kwargs["observation_session"]
            if not self.events:
                self.task._floor_heights.append(.2)
                self.events = 1
                self.hook = self.new_pose
            return NS(succeeded=True, epoch=session[0], map_id=session[1])

        self.task._enter_room = enter
        self.task._observe = Mock(side_effect=[(14.,24.8),(17.,24.8)])
        self.task.navigation.go_to = Mock(side_effect=goto)
        result = self.execute()
        self.assertEqual(result.state, "OK")
        self.assertEqual(self.starts, ["a","b"])
        self.assertEqual(result.goal_world, [17.,24.05])
        self.assertEqual([c.args[0] for c in self.task._observe.call_args_list], ["green","green"])
        self.assertEqual([c.args[0] for c in self.task.navigation.go_to.call_args_list], [14.,17.])

    def test_two_resets_preserve_the_same_instruction(self):
        def route(color):
            self.starts.append((color, self.pose.epoch))
            self.task._route_epoch = self.pose.epoch
            if self.events < 2:
                self.events += 1
                self.new_pose(str(self.events))
                raise RuntimeError("previous goal canceled")
            return [15.5,24.8], [15.5,24.05]
        self.task._find_and_approach = route
        self.assertEqual(self.execute().state, "OK")
        self.assertEqual(self.starts, [("green","a"),("green","1"),("green","2")])

    def test_no_retry_for_tracking_loss(self):
        self.task._find_and_approach = Mock(side_effect=RuntimeError("map changed"))
        self.assertEqual(self.execute().reason, "map changed")
        self.task._find_and_approach.assert_called_once()

    def test_no_reuse_of_old_or_unrelated_pose(self):
        for epoch,reason in [('a','RESPAWN_NEW_ODOM_EPOCH'),('b','TRACKING_GAP_NEW_ODOM_EPOCH')]:
            with self.subTest(epoch=epoch):
                self.task._route_epoch='a'
                self.events=1
                self.new_pose(epoch,reason)
                with patch.object(self.m,'monotonic',lambda: self.tick), patch.object(self.m,'sleep',self.sleep):
                    with self.assertRaisesRegex(RuntimeError,'no fresh localization'):
                        self.task._recover_after_respawn(0)

    def test_third_respawn_ends_attempt(self):
        def fail(color):
            self.events += 1
            self.new_pose(str(self.events))
            raise RuntimeError("canceled")
        self.task._find_and_approach = fail
        self.assertIn("limit",self.execute().reason)
        self.assertEqual(self.events,3)

    def test_slow_start_waits_for_the_first_pose(self):
        self.pose.valid = False
        self.hook = lambda: setattr(self.pose, 'valid', self.tick >= 5.)
        with patch.object(self.m,'monotonic',lambda: self.tick), patch.object(self.m,'sleep',self.sleep):
            self.assertIs(self.task._entry_pose(timeout=45.), self.pose)

    def test_unsupported_color_never_starts_navigation(self):
        self.task.params['color']='red'
        self.task._find_and_approach=Mock()
        self.assertEqual(self.execute().state, 'FAIL')
        self.task._find_and_approach.assert_not_called()

    def test_every_before_after_cone_order(self):
        # Inject exact detections. This checks the recovery logic, not camera accuracy.
        from itertools import permutations, product
        colors = ('orange', 'green', 'blue')
        slots = (14., 15.5, 17.)
        orders = list(permutations(colors))
        cases = 0
        for old, new, target, stage in product(orders, orders, colors, ('entry', 'camera', 'approach')):
            with self.subTest(old=old, new=new, target=target, stage=stage):
                t = self.task
                self.events = 0
                self.new_pose('a', 'WAIT_SCAN')
                self.pose.x, self.pose.y, self.pose.yaw = 16., 11., 0.
                t.params = {'color': target}
                t.begin_mission.reset_mock()
                t.stop.reset_mock()
                visits = []

                def reset():
                    self.events += 1
                    self.new_pose('b')
                    self.pose.x, self.pose.y, self.pose.yaw = 16., 11., 0.
                    raise RuntimeError('reset during ' + stage)

                def go(x, y, yaw, timeout, observation_session):
                    self.assertEqual(observation_session, (self.pose.epoch, 'room'))
                    if not self.events and (stage == 'entry' or (stage == 'approach' and y > 23)):
                        reset()
                    self.pose.x, self.pose.y = x, y
                    if yaw is not None:
                        self.pose.yaw = yaw
                    return NS(succeeded=True, epoch=self.pose.epoch, map_id='room')

                def observe(color, stamp, session):
                    self.assertEqual(color, target)
                    self.assertEqual(session, (self.pose.epoch, 'room'))
                    visits.append(session[0])
                    if not self.events and stage == 'camera':
                        reset()
                    return slots[(new if self.events else old).index(color)], 24.8

                t.navigation.go_to = go
                t._observe = observe
                result = self.execute()
                self.assertEqual(result.state, 'OK')
                self.assertEqual(self.events, 1)
                self.assertEqual(visits[-1], 'b')
                self.assertEqual(result.goal_world, [slots[new.index(target)], 24.05])
                cases += 1
        self.assertEqual(cases, 324)
