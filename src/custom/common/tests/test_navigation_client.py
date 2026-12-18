"""Shared navigation protocol and Mission1 adapter checks without ROS."""

import ast
import json
import math
from pathlib import Path
import sys
import threading
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT.parent))
from custom.common import navigation_client as navigation
from custom.common.navigation_client import NavigationClient, NavigationResult
from custom.common.regions import RoomKnowledge, region_at
from custom.common.landmarks import LandmarkId, Region


class Clock:
    def __init__(self):
        self.t = 0.0

    def monotonic(self):
        return self.t


class MissionProtocolTests(unittest.TestCase):
    def setUp(self):
        self.clock = Clock()
        self.time_patch = patch.object(navigation, 'time', self.clock)
        self.time_patch.start()
        self.addCleanup(self.time_patch.stop)

    def test_world_to_map_transform_direction(self):
        half = math.sqrt(0.5)
        transform = NS(
            transform=NS(
                rotation=NS(x=0, y=0, z=half, w=half), translation=NS(x=10, y=-4)
            )
        )
        x, y = navigation.world_to_map_xy(16, 18, transform)
        self.assertAlmostEqual(x, -8)
        self.assertAlmostEqual(y, 12)

    def test_goal_accepts_coordinates_outside_competition_region(self):
        for goal in ([16, 12, 90], [13, 4], [16, 21], [-1, -2]):
            self.assertEqual(navigation.finite_goal(goal), tuple(map(float, goal[:2])))
        for bad in ([True, 3], [16, float('nan')], [float('inf'), 5], ['16', 5]):
            with self.assertRaises(ValueError):
                navigation.finite_goal(bad)

    def test_status_expiry_and_clock_skew(self):
        good = dict(ready=True, stamp_sim_sec=8.5)
        self.assertTrue(navigation.status_fresh(good, 10.0, 11.0, 9.0))
        for wall, sim in ((14.0, 9.0), (11.0, 11.0), (11.0, 7.0)):
            self.assertFalse(navigation.status_fresh(good, 10.0, wall, sim))
        self.assertFalse(
            navigation.status_fresh(
                dict(ready=True, stamp_sim_sec=True), 10.0, 11.0, 1.0
            )
        )

    def test_epoch_rejects_counter_without_session(self):
        self.assertTrue(navigation.valid_epoch('a-session:1'))
        for bad in (None, 0, True, '', ' ', ' a', 'x' * 129):
            self.assertFalse(navigation.valid_epoch(bad))

    def fake(self):
        client = object.__new__(NavigationClient)
        client.count = 0
        client.cancelled = []
        client.stops = []
        client.waits = []
        client._state_lock = threading.Condition()
        client._move_lock = threading.Lock()
        client._cancel_event = threading.Event()
        client._active_id = None
        client._last_result = None
        client.node = NS(
            context=NS(ok=lambda: True),
            get_parameter=lambda name: NS(
                value=45.0 if name == 'ready_timeout_sec' else 300.0
            ),
            log=lambda *args: None,
            stop=lambda: client.stops.append('stop'),
        )
        client._respawn_count = lambda: client.count
        client._cancel = lambda goal_id: client.cancelled.append(goal_id)
        client._wait_tick = lambda: setattr(self.clock, 't', self.clock.t + 0.1)
        client._state = lambda name: (
            {'map_id': 'map', 'epoch': 'session:' + str(client.count), 'id': client._active_id},
            self.clock.t,
        )

        def ready(x, y, deadline, previous_epoch=None):
            client.waits.append(previous_epoch)
            return (1.0, 2.0), 'session:' + str(client.count)

        client._wait_ready = ready
        client.position = NS(x=16.0, y=11.0, valid=True, reason='',
                             epoch='session:0', map_id='map')
        client.get_position = lambda: client.position
        def drive(*args):
            client.position.x, client.position.y = client.last_world_goal
        client.last_world_goal = (16.0, 11.0)
        original_ready = client._wait_ready
        def record_ready(x, y, *args, **kwargs):
            client.last_world_goal = (x, y)
            return original_ready(x, y, *args, **kwargs)
        client._wait_ready = record_ready
        client._drive = drive
        return client

    def driving_client(self, bad_until=1.6):
        client = self.fake()
        client._drive = NavigationClient._drive.__get__(client)
        client._String = lambda **kw: NS(**kw)
        client.holds, client.goals = [], []
        states = {
            'localization': dict(epoch='session:0', map_id='map'),
            'alignment': dict(map_id='map'),
            'odometry': dict(epoch='session:0'),
            'navigation': dict(id=None, state='IDLE'),
        }
        client.states = states
        client._state = lambda name: (states[name], self.clock.t)
        client._fresh = lambda *args, **kw: not (1.0 <= self.clock.t < bad_until)
        settings = dict(localization_recovery_timeout_sec=2.0,
                        arrival_tolerance_m=0.25, arrival_settle_sec=0.3,
                        ready_timeout_sec=45.0, mission_timeout_sec=300.0)
        client.node.get_parameter = lambda name: NS(value=settings[name])
        client.node.pose = lambda **kw: (1.0, 2.0, 0.0)
        client._hold_pub = NS(publish=lambda m: client.holds.append(json.loads(m.data)))
        def publish(msg):
            goal = json.loads(msg.data)
            client.goals.append(goal)
            states['navigation'].update(id=goal['id'], state='ACTIVE')
        client._goal_pub = NS(publish=publish)
        def tick():
            self.clock.t += 0.1
            if self.clock.t >= 4.0:
                states['navigation']['state'] = 'SUCCEEDED'
        client._wait_tick = tick
        return client

    def test_transient_localization_gap_holds_then_resumes_same_goal(self):
        client = self.driving_client()
        result = client.go_to(16, 12, timeout=10, max_vx=0.6)
        self.assertTrue(result.succeeded)
        self.assertEqual(client.goals[0]['max_vx'], 0.6)
        self.assertEqual(len(client.goals), 1)
        self.assertTrue(any(m['hold'] for m in client.holds))
        self.assertFalse(client.holds[-1]['hold'])
        self.assertEqual({m['id'] for m in client.holds}, {result.goal_id})
        self.assertEqual(len(client.cancelled), 1)  # cleanup only, no cancel during gap

    def test_persistent_localization_gap_fails_with_bounded_wait(self):
        client = self.driving_client(bad_until=20)
        result = client.go_to(16, 12, timeout=10)
        self.assertEqual(result.state, 'TIMED_OUT')
        self.assertIn('did not recover within 2 seconds', result.reason)
        self.assertLess(self.clock.t, 4.5)
        self.assertTrue(all(m['hold'] for m in client.holds))

    def test_map_or_epoch_change_during_wait_is_not_treated_as_a_blip(self):
        for change, reason in [('map', 'calibration'), ('epoch', 'epoch')]:
            with self.subTest(change=change):
                self.clock.t = 0.0
                client = self.driving_client(bad_until=20)
                tick = client._wait_tick
                def changed_tick():
                    tick()
                    if self.clock.t >= 1.2:
                        if change == 'map':
                            client.states['alignment']['map_id'] = 'new-map'
                        else:
                            client.states['odometry']['epoch'] = 'session:2'
                client._wait_tick = changed_tick
                result = client.go_to(16, 12, timeout=10)
                self.assertEqual(result.state, 'FAILED')
                self.assertIn(reason, result.reason)

    def test_cancel_and_real_controller_failure_are_terminal_while_held(self):
        for event in ('cancel', 'failure'):
            with self.subTest(event=event):
                self.clock.t = 0.0
                client = self.driving_client(bad_until=20)
                tick = client._wait_tick
                def interrupted_tick():
                    tick()
                    if self.clock.t >= 1.2:
                        if event == 'cancel':
                            client._cancel_event.set()
                        else:
                            client.states['navigation'].update(state='FAILED', reason='BLOCKED')
                client._wait_tick = interrupted_tick
                result = client.go_to(16, 12, timeout=10)
                self.assertEqual(result.state, 'CANCELED' if event == 'cancel' else 'FAILED')
                if event == 'failure':
                    self.assertIn('BLOCKED', result.reason)

    def test_goal_deadline_still_applies_during_recovery_wait(self):
        client = self.driving_client(bad_until=20)
        result = client.go_to(16, 12, timeout=1.5)
        self.assertEqual(result.state, 'TIMED_OUT')
        self.assertLess(self.clock.t, 1.7)

    def test_named_entrance_uses_world_coordinates_through_map_conversion(self):
        half = math.sqrt(0.5)
        transform = NS(transform=NS(
            rotation=NS(x=0, y=0, z=half, w=half),
            translation=NS(x=10, y=-4),
        ))
        client = self.fake()
        def ready(x, y, *args, **kw):
            client.last_world_goal = (x, y)
            return navigation.world_to_map_xy(x, y, transform), 'session:0'
        client._wait_ready = ready
        result = client.go_to_entrance(Region.SOUTH_ROOM, timeout=20)
        self.assertTrue(result.succeeded)
        self.assertEqual(result.goal_world, (18.0, 3.59))
        self.assertAlmostEqual(result.goal_map[0], 6.41)
        self.assertAlmostEqual(result.goal_map[1], 14.0)

    def test_named_goal_failure_retains_identity_and_releases_ownership(self):
        client = self.fake()
        def fail(*args):
            raise TimeoutError('test blocked path')
        client._drive = fail
        result = client.go_to_landmark(LandmarkId.MIDDLE_ROOM_ENTRANCE)
        self.assertEqual(result.state, 'TIMED_OUT')
        self.assertEqual(result.goal_world, (18.0, 10.5))
        self.assertFalse(client._move_lock.locked())
        self.assertTrue(client.cancelled)
        self.assertIsNone(client._active_id)

    def test_landmark_route_stops_after_failed_first_leg(self):
        client = self.fake()
        client.position.x, client.position.y = 20.5, 10.5
        calls = []
        def point(x, y, yaw, deadline, **kwargs):
            calls.append((x, y))
            return NavigationResult('FAILED', 'blocked', 'goal', (x, y), None, 'session:0', 'map')
        client._go_to_point = point
        result = client.go_to_landmark(LandmarkId.NORTH_ROOM_CENTER)
        self.assertEqual(calls, [(18.85, 10.5)])
        self.assertEqual(result.goal_world, (20.5, 17.5))
        self.assertIsNone(result.goal_map)
        self.assertEqual(len(result.route), 1)
        self.assertFalse(client._move_lock.locked())

    def test_cancel_between_legs_is_not_cleared_and_ownership_is_retained(self):
        client = self.fake()
        client.position.x, client.position.y = 20.5, 10.5
        calls = []
        def point(x, y, yaw, deadline, **kwargs):
            self.assertTrue(client._move_lock.locked())
            calls.append((x, y))
            client.position.x, client.position.y = x, y
            client._cancel_event.set()
            return NavigationResult('SUCCEEDED', '', 'goal', (x, y), (x, y), 'session:0', 'map')
        client._go_to_point = point
        result = client.go_to_landmark(LandmarkId.NORTH_ROOM_CENTER)
        self.assertEqual(result.state, 'CANCELED')
        self.assertEqual(len(calls), 1)
        self.assertFalse(client._move_lock.locked())

    def test_all_landmark_legs_share_one_deadline_and_yaw_only_at_the_end(self):
        client = self.fake()
        client.position.x, client.position.y = 20.5, 10.5
        calls = []
        def point(x, y, yaw, deadline, **kwargs):
            calls.append((yaw, deadline))
            client.position.x, client.position.y = x, y
            self.clock.t += 0.1
            return NavigationResult('SUCCEEDED', '', 'goal', (x, y), (x, y), 'session:0', 'map')
        client._go_to_point = point
        result = client.go_to_landmark(LandmarkId.NORTH_ROOM_CENTER, yaw=1.0, timeout=10)
        self.assertTrue(result.succeeded)
        self.assertEqual([v[0] for v in calls], [None] * (len(calls) - 1) + [1.0])
        self.assertEqual({v[1] for v in calls}, {10.0})

    def test_landmark_session_change_between_legs_stops_the_route(self):
        client = self.fake()
        client.position.x, client.position.y = 20.5, 10.5
        calls = []
        def point(x, y, yaw, deadline, **kwargs):
            calls.append((x, y))
            client.position.x, client.position.y = x, y
            client.count += 1
            return NavigationResult('SUCCEEDED', '', 'goal', (x, y), (x, y), 'session:0', 'map')
        client._go_to_point = point
        result = client.go_to_landmark(LandmarkId.NORTH_ROOM_CENTER)
        self.assertEqual(result.state, 'FAILED')
        self.assertIn('RESPAWN', result.reason)
        self.assertEqual(len(calls), 1)
        self.assertFalse(client._move_lock.locked())

    def test_unknown_region_does_not_guess_a_route_or_send_a_goal(self):
        client = self.fake()
        client.position.x, client.position.y = 18.0, 13.0
        result = client.go_to_landmark(LandmarkId.NORTH_ROOM_CENTER)
        self.assertEqual(result.state, 'FAILED')
        self.assertEqual(result.reason, 'UNKNOWN_START_REGION')
        self.assertEqual(result.route, ())
        self.assertEqual(client.cancelled, [])
        self.assertFalse(client._move_lock.locked())

    def test_semantic_room_name_is_not_a_fixed_location(self):
        client = self.fake()
        with self.assertRaises(ValueError):
            client.go_to_entrance('classroom')
        self.assertFalse(client.waits)
        self.assertFalse(client._move_lock.locked())


    def test_public_respawn_replans_same_goal_with_new_id_and_epoch(self):
        client = self.fake()
        calls = []

        def drive(*args):
            calls.append(args)
            if len(calls) == 1:
                client.count += 1
                raise RuntimeError('respawn')

        client._drive = drive
        self.assertTrue(client.go_to(16, 12).succeeded)
        self.assertEqual(client.waits, [None, 'session:0'])
        self.assertNotEqual(calls[0][0], calls[1][0])
        self.assertEqual(calls[0][1], calls[1][1])
        self.assertEqual(calls[1][2], 'session:1')

    def test_other_failure_does_not_assume_spawn_or_retry(self):
        client = self.fake()

        def drive(*args):
            raise RuntimeError('blocked')

        client._drive = drive
        self.assertEqual(client.go_to(16, 12).state, 'FAILED')
        self.assertEqual(len(client.waits), 1)
        self.assertTrue(client.stops)

    def test_recovery_is_bounded_and_cleanup_always_runs(self):
        client = self.fake()

        def drive(*args):
            client.count += 1
            raise RuntimeError('respawn')

        client._drive = drive
        self.assertEqual(client.go_to(16, 12).state, 'FAILED')
        self.assertEqual(len(client.waits), 3)
        self.assertFalse(client._move_lock.locked())
        self.assertIsNone(client._active_id)

    def test_cancellation_is_terminal_and_does_not_retry(self):
        client = self.fake()

        def drive(*args):
            client.cancel_navigation()
            client._check_running()

        client._drive = drive
        self.assertEqual(client.go_to(16, 12).state, 'CANCELED')
        self.assertEqual(len(client.waits), 1)
        self.assertTrue(client.cancelled)

    def test_concurrent_call_is_rejected_without_canceling_current_request(self):
        client = self.fake()
        client._move_lock.acquire()
        with self.assertRaisesRegex(RuntimeError, 'already'):
            client.go_to(16, 12)
        self.assertEqual(client.cancelled, [])
        client._move_lock.release()

    def test_cleanup_does_not_stop_another_clients_goal(self):
        client = self.fake()
        client._state = lambda name: (
            {'map_id': 'map', 'id': 'other-client'},
            self.clock.t,
        )
        self.assertTrue(client.go_to(16, 12).succeeded)
        self.assertEqual(client.stops, [])

    def test_sequential_goals_reuse_localization_without_resetting(self):
        client = self.fake()
        first = client.go_to(16, 12)
        second = client.go_to(16, 8)
        self.assertTrue(first.succeeded and second.succeeded)
        self.assertNotEqual(first.goal_id, second.goal_id)
        self.assertEqual(first.epoch, second.epoch)
        self.assertEqual(first.map_id, second.map_id)
        self.assertEqual(client.waits, [None, None])

    def test_invalid_yaw_and_timeout_are_rejected_before_motion(self):
        client = self.fake()
        for kwargs in (
            {'yaw': True},
            {'yaw': float('nan')},
            {'timeout': 0},
            {'timeout': True},
        ):
            with self.assertRaises(ValueError):
                client.go_to(16, 12, **kwargs)
        self.assertEqual(client.waits, [])

    def test_timeout_releases_client_for_a_new_request(self):
        client = self.fake()

        def timeout(*args):
            raise TimeoutError('navigation not ready')

        client._wait_ready = timeout
        self.assertEqual(client.go_to(16, 12).state, 'TIMED_OUT')
        self.assertFalse(client._move_lock.locked())
        self.assertIsNone(client._active_id)

    def test_no_private_topics_or_framework_lifecycle_ownership(self):
        tree = ast.parse((ROOT / 'common/navigation_client.py').read_text())
        calls = [node.func for node in ast.walk(tree) if isinstance(node, ast.Call)]
        attrs = {node.attr for node in calls if isinstance(node, ast.Attribute)}
        for forbidden in ('judge', 'randomize', 'respawn', 'spin', 'shutdown'):
            self.assertNotIn(forbidden, attrs)
        strings = {
            node.value
            for node in ast.walk(tree)
            if isinstance(node, ast.Constant) and isinstance(node.value, str)
        }
        self.assertIn('/g1/respawned', strings)
        self.assertNotIn('/g1/mission_status', strings)


class PositionAndRoomTests(unittest.TestCase):
    def setUp(self):
        self.client = object.__new__(NavigationClient)
        self.client.rooms = RoomKnowledge()
        self.states = {
            'localization': {'epoch': 'session:1', 'map_id': 'map'},
            'alignment': {'map_id': 'map'},
            'odometry': {'epoch': 'session:1', 'epoch_start_sim_sec': 1.0},
        }
        self.client._state = lambda name: (self.states.get(name, {}), 10.0)
        self.client._fresh = lambda *args, **kwargs: True
        self.client._ros_time = lambda: None
        self.transform = NS(
            header=NS(stamp=NS(sec=10, nanosec=0)),
            transform=NS(
                translation=NS(x=20.0, y=17.5), rotation=NS(x=0.0, y=0.0, z=0.0, w=1.0)
            ),
        )
        self.client.node = NS(
            _tf=lambda: NS(lookup_transform=lambda *args: self.transform),
            get_clock=lambda: NS(now=lambda: NS(nanoseconds=10_000_000_000)),
        )

    def test_position_is_world_pose_with_current_identity(self):
        pose = self.client.get_position()
        self.assertTrue(pose.valid)
        self.assertEqual(
            (pose.x, pose.y, pose.yaw, pose.frame), (20.0, 17.5, 0.0, 'world')
        )
        self.assertEqual((pose.epoch, pose.map_id), ('session:1', 'map'))

    def test_stale_or_previous_epoch_transform_is_invalid(self):
        for stamp in (0, 8, 12):
            self.transform.header.stamp.sec = stamp
            self.assertFalse(self.client.get_position().valid)

    def test_epoch_and_alignment_mismatch_invalidate_position(self):
        self.states['odometry']['epoch'] = 'session:2'
        self.assertFalse(self.client.get_position().valid)
        self.states['odometry']['epoch'] = 'session:1'
        self.states['alignment']['map_id'] = 'other'
        self.assertFalse(self.client.get_position().valid)

    def test_stale_localization_cannot_produce_a_room(self):
        self.client._fresh = lambda *args, **kwargs: False
        self.assertFalse(self.client.get_position().valid)
        self.assertEqual(self.client.get_room().region, 'unknown')

    def test_region_and_observed_semantic_label_are_separate(self):
        self.assertEqual(self.client.get_room().region, 'north_room')
        self.assertEqual(self.client.get_room().semantic, 'unknown')
        self.client.set_room_semantics({'north_room': 'classroom'})
        self.assertEqual(self.client.get_room().semantic, 'classroom')
        self.states['localization']['map_id'] = 'new-map'
        self.states['alignment']['map_id'] = 'new-map'
        self.assertEqual(self.client.get_room().semantic, 'unknown')

    def test_respawn_clears_room_labels_for_all_clients(self):
        client = self.client
        client._state_lock = threading.Condition()
        client._respawns = 0
        client.set_room_semantics({'north_room': 'classroom'})
        peer = object.__new__(NavigationClient)
        peer.rooms = client.rooms
        peer.get_position = client.get_position
        self.assertEqual(peer.get_room().semantic, 'classroom')

        client._on_respawn(None)

        self.assertEqual(client._respawn_count(), 1)
        for observer in (client, peer):
            room = observer.get_room()
            self.assertEqual(room.region, 'north_room')
            self.assertEqual(room.semantic, 'unknown')
        client.set_room_semantics({'north_room': 'medical'})
        self.assertEqual(peer.get_room().semantic, 'medical')

    def test_new_odometry_epoch_invalidates_labels_even_if_respawn_was_missed(self):
        client = self.client
        client.set_room_semantics({'north_room': 'classroom', 'middle_room': 'medical'})
        self.states['localization']['epoch'] = 'session:2'
        self.states['odometry']['epoch'] = 'session:2'

        self.assertEqual(client.get_room().semantic, 'unknown')
        client.set_room_semantics({'north_room': 'medical'})
        self.assertEqual(client.get_room().semantic, 'medical')

    def test_boundaries_and_public_regions(self):
        self.assertEqual(region_at(16, 11), 'corridor')
        self.assertEqual(region_at(20.5, 10.5), 'middle_room')
        self.assertEqual(region_at(20.5, 3.5), 'south_room')
        self.assertEqual(region_at(18, 17.5), 'unknown')
        self.assertEqual(region_at(100, 100), 'unknown')

    def test_room_updates_are_validated_atomically_and_can_be_cleared(self):
        rooms = self.client.rooms
        rooms.update('map', {'north_room': 'classroom'})
        with self.assertRaises(ValueError):
            rooms.update('map', {'middle_room': 'classroom'})
        self.assertEqual(rooms.lookup('map', 'north_room'), 'classroom')
        self.assertEqual(rooms.lookup('map', 'middle_room'), 'unknown')
        rooms.clear()
        self.assertEqual(rooms.lookup('map', 'north_room'), 'unknown')


if __name__ == '__main__':
    unittest.main()
