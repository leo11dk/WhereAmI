"""Exercise the real ROS adapter's message handlers without a ROS installation."""

import ast
from collections import OrderedDict, deque
import json
import math
from pathlib import Path
from types import SimpleNamespace
import unittest
import time
from unittest.mock import patch

import numpy as np
from haic_navigation.configuration import MAX_FORWARD_SPEED_MPS, online_localization_source
from haic_navigation.recovery import RecoveryGate
from haic_navigation.path_recovery import (
    PathRecovery, observed_obstacle_grid, wall_follow_path,
)
from haic_navigation.planning import (
    GridGeometry, limit_command, plan_path, plan_observed_path, segment_free, swept_collision,
)
from haic_navigation.ros_helpers import stamp_seconds
from haic_navigation.geometry import wrap_angle


path = Path(__file__).resolve().parents[1] / 'haic_navigation' / 'navigation_node.py'
tree = ast.parse(path.read_text())
namespace = {
    'Node': object,
    'json': json,
    'np': np,
    'math': math,
    'time': time,
    'TransformException': RuntimeError,
    'stamp_seconds': stamp_seconds,
    'wrap_angle': wrap_angle,
    'online_localization_source': online_localization_source,
    'MAX_FORWARD_SPEED_MPS': MAX_FORWARD_SPEED_MPS,
    'PathRecovery': PathRecovery,
    'observed_obstacle_grid': observed_obstacle_grid,
    'wall_follow_path': wall_follow_path,
    'plan_path': plan_path,
    'plan_observed_path': plan_observed_path,
    'segment_free': segment_free,
    'limit_command': limit_command,
    'swept_collision': swept_collision,
}
definitions = [
    node for node in tree.body if isinstance(node, (ast.FunctionDef, ast.ClassDef))
]
exec(
    compile(ast.Module(body=definitions, type_ignores=[]), str(path), 'exec'), namespace
)


class NavigationProtocolTests(unittest.TestCase):
    def setUp(self):
        self.node = object.__new__(namespace['Navigator'])
        node = self.node
        node.goal_id = None
        node.state = 'IDLE'
        node.client_hold_since = node.pose_lost_wall = node.health_lost_wall = None
        node.arrival = None
        node.completed = OrderedDict()
        node.responses = []
        node.odometry_status = {'epoch': 'session:1'}
        node.localization = {'map_id': 'current-map'}
        node.inputs = {'scan': object()}
        node.observation_queue = {'scan': deque(), 'cloud': deque()}
        node.observations = {'cloud': object()}
        node.processed = {'scan': 1.0}
        node.recovery = RecoveryGate()
        node.path_recovery = PathRecovery()
        node.next_plan_at = 0.0
        node.now = lambda: 10.0
        node.process_observations = lambda: None
        node.readiness = lambda: (True, 'READY')
        node.pose = lambda: self.fail('rejected goals must not reach path planning')

        def publish(override=None):
            response = dict(id=node.goal_id, state=node.state)
            response.update(override or {})
            node.responses.append(response)
            return response

        node.publish_status = publish

    def goal(self, **overrides):
        return dict(id='request', frame='map', x=1.0, y=2.0, **overrides)

    def test_cancel_before_goal_prevents_late_motion(self):
        self.node.on_cancel(SimpleNamespace(data=json.dumps({'id': 'request'})))
        self.node.accept_goal(self.goal())
        self.assertEqual(self.node.responses[-1]['state'], 'CANCELED')
        self.assertEqual(self.node.state, 'IDLE')

    def test_old_epoch_request_is_rejected(self):
        self.node.accept_goal(self.goal(epoch='session:0'))
        self.assertEqual(
            self.node.responses[-1]['reason'], 'GOAL_ODOMETRY_EPOCH_MISMATCH'
        )

    def test_other_map_request_is_rejected(self):
        self.node.accept_goal(self.goal(map_id='previous-map'))
        self.assertEqual(self.node.responses[-1]['reason'], 'GOAL_MAP_ID_MISMATCH')

    def test_malformed_goal_does_not_crash_callback(self):
        for invalid in (
            None,
            [],
            {'id': []},
            {'id': '   '},
            {'id': 'request', 'frame': None, 'x': 1, 'y': 2},
            {'id': 'request', 'frame': 'map', 'x': True, 'y': 2},
        ):
            with self.subTest(goal=invalid):
                self.node.completed.clear()
                self.node.accept_goal(invalid)
                self.assertEqual(self.node.responses[-1]['state'], 'FAILED')

    def test_unsafe_goal_speed_is_rejected_before_motion(self):
        for speed in (True, 0., -0.2, 0.61, float('nan')):
            with self.subTest(speed=speed):
                self.node.completed.clear()
                self.node.accept_goal(self.goal(max_vx=speed))
                self.assertEqual(self.node.responses[-1]['reason'], 'GOAL_MAX_VX_OUT_OF_RANGE')

    def test_malformed_cancel_does_not_crash_callback(self):
        for ident in (None, [], {}, 3, ' '):
            self.node.on_cancel(SimpleNamespace(data=json.dumps({'id': ident})))
        self.assertFalse(self.node.responses)

    def test_public_respawn_stops_active_goal_and_discards_previous_observations(self):
        self.node.state = 'ACTIVE'
        stopped = []
        self.node.finish = lambda *args: stopped.append(args)
        self.node.on_respawn(None)
        self.assertEqual(stopped, [('FAILED', 'PUBLIC_RESPAWN_REQUIRES_NEW_GOAL')])
        self.assertEqual(self.node.recovery.request, 'respawn')
        self.assertFalse(self.node.recovery.eligible(self.node.odometry_status))
        self.assertFalse(self.node.inputs)
        self.assertFalse(self.node.observations)
        self.assertFalse(self.node.processed)

    def test_delayed_tf_uses_recent_transformable_scan_instead_of_starving(self):
        def scan(second):
            return SimpleNamespace(
                header=SimpleNamespace(
                    frame_id='level', stamp=SimpleNamespace(sec=second, nanosec=0)
                ),
                ranges=[2.0] * 40,
                angle_min=-2.0,
                angle_increment=0.1,
                range_min=0.3,
                range_max=30.0,
            )

        node = self.node
        node.observation_queue['scan'].extend([(scan(1), 1.0), (scan(2), 2.0)])
        node.processed = {}
        node.observations = {}
        node.now = lambda: 2.1
        node.fresh = lambda *a: True
        node.p = lambda name: 5

        def transform(frame, stamp):
            if stamp.sec == 2:
                raise RuntimeError('future TF not available yet')
            return np.eye(3), np.zeros(3)

        node.transform = transform
        namespace['Navigator'].process_observations(node)
        self.assertEqual(node.processed['scan'], 1.0)
        self.assertEqual(node.observations['scan'][1], 1.0)

    def test_control_stops_after_failed_readiness(self):
        node = self.node
        node.state = 'ACTIVE'
        node.started = 0.0
        node.events = []
        node.process_observations = lambda: node.events.append('observe')
        node._active_goal_ready = lambda now: False
        node.pose = lambda: self.fail('unready control must not query pose')
        node.control()
        self.assertEqual(node.events, ['observe'])

    def test_control_waits_for_observed_path_before_arrival(self):
        node = self.node
        node.state = 'ACTIVE'
        node.started = 0.0
        node._active_goal_ready = lambda now: True
        node.pose = lambda: np.array([0.0, 0.0, 0.0])
        node._refresh_path = lambda pose, now: False
        node._settle_at_goal = lambda *args: self.fail('path wait must stop control')
        node.control()

    def test_control_stops_after_arrival(self):
        node = self.node
        node.state = 'ACTIVE'
        node.started = 0.0
        node.goal = np.array([0.0, 0.0])
        node._active_goal_ready = lambda now: True
        node.pose = lambda: np.array([0.0, 0.0, 0.0])
        node._refresh_path = lambda pose, now: True
        node._settle_at_goal = lambda distance, now: True
        node._advance_waypoint = lambda *args: self.fail('arrival must stop following')
        node.control()

    def test_control_follows_only_a_valid_waypoint(self):
        node = self.node
        node.state = 'ACTIVE'
        node.started = 0.0
        node.goal = np.array([2.0, 0.0])
        node._active_goal_ready = lambda now: True
        node.pose = lambda: np.array([0.0, 0.0, 0.0])
        node._refresh_path = lambda pose, now: True
        node._settle_at_goal = lambda distance, now: False
        followed = []
        node._follow_waypoint = lambda pose, waypoint, now: followed.append(waypoint)
        node._advance_waypoint = lambda *args: None
        node.control()
        self.assertEqual(followed, [])
        waypoint = np.array([1.0, 0.0])
        node._advance_waypoint = lambda *args: waypoint
        node.control()
        np.testing.assert_array_equal(followed[0], waypoint)

    def test_arrival_aligns_yaw_before_reporting_success(self):
        node = self.node
        node.goal_yaw = math.pi / 2
        node.last_pose = np.array([0.0, 0.0, 0.0])
        node.inputs = {
            'odom': (
                SimpleNamespace(
                    twist=SimpleNamespace(
                        twist=SimpleNamespace(
                            linear=SimpleNamespace(x=0.0, y=0.0),
                            angular=SimpleNamespace(z=0.0),
                        )
                    )
                ),
                0.0,
            )
        }
        settings = {
            'goal_tolerance_m': 0.2,
            'goal_yaw_tolerance_rad': 0.1,
            'max_wz': 0.35,
        }
        node.p = lambda name: settings[name]
        settled = []
        node.arrival = SimpleNamespace(
            update=lambda *args: settled.append(args) or True
        )
        motions = []
        node._send_motion = lambda desired, pose, now: motions.append(desired)
        node.command = lambda *args: None
        terminal = []
        node.finish = lambda *args: terminal.append(args)
        self.assertTrue(node._settle_at_goal(0.1, 10.0))
        self.assertEqual(motions, [(0.0, 0.35)])
        self.assertTrue(math.isinf(settled[-1][1]))
        self.assertFalse(terminal)
        node.last_pose[2] = math.pi / 2
        self.assertTrue(node._settle_at_goal(0.1, 11.0))
        self.assertEqual(terminal, [('SUCCEEDED', 'POSITION_AND_STOP_CONFIRMED')])

    def planning_node(self, online=False):
        node = self.node
        node.state = 'ACTIVE'
        node.occupancy = np.zeros((80, 80), dtype=int)
        node.geom = GridGeometry(0.1, 0.0, 0.0)
        node.goal = np.array([6.0, 4.0])
        node.path = []
        node.free = None
        node.map_dirty = True
        node.last_progress = 10.0
        node.best_distance = 4.0
        node.waypoint_best = None
        node.path_index = 0
        node.commands = []
        node.command = lambda *v: node.commands.append(v)
        node.publish_path = lambda: None
        settings = dict(online_mapping=online, robot_radius_m=0.2,
                        safety_margin_m=0.1, stall_timeout_sec=15.0)
        node.p = lambda name: settings[name]
        node.finish = lambda state, reason: setattr(node, 'terminal', (state, reason))
        return node

    def test_blocked_segment_stops_then_replans_around_wall(self):
        node = self.planning_node()
        node.occupancy[25:55, 38:42] = 100
        node.path = [np.array([2.0, 4.0]), node.goal.copy()]
        node.path_index = 1
        node.free = np.ones((80, 80), dtype=bool)
        node.free[25:55, 38:42] = False
        pose = np.array([2.0, 4.0, 0.0])
        self.assertIsNone(node._advance_waypoint(pose, 4.0, 10.0))
        self.assertEqual(node.state, 'ACTIVE')
        self.assertEqual(node.commands[-1], (0.0, 0.0))
        self.assertTrue(node._refresh_path(pose, 10.1))
        self.assertGreater(len(node.path), 2)
        self.assertTrue(all(segment_free(node.free, node.geom, a, b)
                            for a, b in zip(node.path, node.path[1:])))

    def test_unknown_goal_behind_wall_uses_stable_parallel_target(self):
        node = self.planning_node(online=True)
        node.occupancy[:, 40:] = -1
        node.occupancy[:, 40] = 100
        pose = np.array([3.5, 4.0, 0.0])
        self.assertTrue(node._refresh_path(pose, 10.0))
        self.assertTrue(node.path_recovery.active)
        target = node.path[-1].copy()
        self.assertAlmostEqual(target[0], pose[0])
        self.assertGreater(abs(target[1] - pose[1]), 0.3)
        node.map_dirty = True
        self.assertTrue(node._refresh_path(pose, 10.5))
        np.testing.assert_array_equal(node.path[-1], target)
        self.assertEqual(node.reason, 'WALL_RECOVERY')

    def test_initial_map_wait_does_not_start_wall_mode_and_resumes_when_filled(self):
        node = self.planning_node(online=True)
        node.occupancy[:] = -1
        node.occupancy[34:47, 29:42] = 0
        pose = np.array([3.5, 4.0, 0.0])
        self.assertFalse(node._refresh_path(pose, 10.0))
        self.assertTrue(node.reason.startswith('WAIT_OBSERVED_PATH:'))
        self.assertFalse(node.path_recovery.active)
        self.assertIsNone(node.path_recovery.update(pose[:2], 60.0))
        self.assertEqual(node.commands[-1], (0.0, 0.0))
        node.occupancy[:] = 0
        node.map_dirty = True
        self.assertTrue(node._refresh_path(pose, 10.5))
        self.assertEqual(node.reason, 'FOLLOWING_PATH')
        np.testing.assert_array_equal(node.path[-1], node.goal)
        self.assertFalse(node.path_recovery.active)

    def test_complete_route_leaves_wall_mode_without_any_movement(self):
        node = self.planning_node(online=True)
        pose = np.array([3.5, 4.0, 0.0])
        node.path_recovery.begin(pose[:2], 10.0)
        self.assertTrue(node._refresh_path(pose, 10.5))
        self.assertFalse(node.path_recovery.active)
        self.assertEqual(node.reason, 'FOLLOWING_PATH')
        np.testing.assert_array_equal(node.path[-1], node.goal)

    def test_unobserved_start_waits_without_attempting_wall_following(self):
        node = self.planning_node(online=True)
        node.occupancy[:] = -1
        self.assertFalse(node._refresh_path(np.array([3.5, 4.0, 0.0]), 10.0))
        self.assertIn('WAIT_OBSERVED_START_FOOTPRINT', node.reason)
        self.assertTrue(node.reason.startswith('WAIT_OBSERVED_PATH:'))
        self.assertFalse(node.path_recovery.active)
        self.assertEqual(node.commands[-1], (0.0, 0.0))

    def test_partial_route_does_not_interrupt_existing_parallel_wall_target(self):
        node = self.planning_node(online=True)
        node.occupancy[:, 50:] = -1
        node.occupancy[:, 50] = 100
        pose = np.array([3.5, 4.0, 0.0])
        partial, _ = plan_observed_path(node.occupancy, node.geom, pose[:2], node.goal, 0.3)
        self.assertGreater(np.linalg.norm(partial[-1] - node.goal), 0.1)
        node.path_recovery.begin(pose[:2], 10.0)
        node.path_recovery.target = np.array([3.5, 4.8])
        node.path_recovery.direction = np.array([0.0, 1.0])
        self.assertTrue(node._refresh_path(pose, 10.5))
        self.assertTrue(node.path_recovery.active)
        self.assertEqual(node.reason, 'WALL_RECOVERY')
        np.testing.assert_array_equal(node.path[-1], [3.5, 4.8])

    def test_recovery_cannot_run_forever_even_if_waypoints_show_progress(self):
        node = self.planning_node(online=True)
        node.path_recovery.begin([3.5, 4.0], 10.0)
        node.last_progress = 60.0
        self.assertFalse(node._refresh_path(np.array([3.5, 4.0, 0.0]), 60.0))
        self.assertEqual(node.terminal, ('FAILED', 'PATH_RECOVERY_TIMEOUT'))

    def test_live_obstacle_blocks_replanned_map_even_when_height_map_is_clear(self):
        node = self.planning_node()
        node.path_recovery.avoid_live_obstacles = True
        points = np.column_stack((np.full(31, 4.0), np.linspace(2.5, 5.5, 31)))
        node.observations = {'scan': (np.empty((0, 2)),), 'cloud': (points,)}
        self.assertTrue(node._refresh_path(np.array([2.0, 4.0, 0.0]), 10.0))
        self.assertGreater(len(node.path), 2)
        self.assertTrue(np.all(node.occupancy == 0))
        self.assertFalse(segment_free(node.free, node.geom, [2.0, 4.0], node.goal))

    def test_full_route_restores_original_goal_after_parallel_movement(self):
        node = self.planning_node(online=True)
        node.path_recovery.begin([3.5, 4.0], 10.0)
        self.assertTrue(node._refresh_path(np.array([3.5, 4.8, 0.0]), 12.0))
        self.assertFalse(node.path_recovery.active)
        np.testing.assert_array_equal(node.path[-1], node.goal)
        self.assertEqual(node.reason, 'FOLLOWING_PATH')

    def test_persistent_live_obstacle_replans_before_bounded_failure(self):
        node = self.planning_node()
        settings = dict(robot_radius_m=0.35, safety_margin_m=0.15,
                        max_accel=0.15, max_angular_accel=0.4,
                        obstacle_timeout_sec=10.0)
        node.p = lambda name: settings[name]
        node.last_tick = 9.9
        node.last_command = (0.0, 0.0)
        node.blocked_since = None
        node.observations = {'scan': (np.array([[2.2, 4.0]]),),
                             'cloud': (np.empty((0, 2)),)}
        pose = np.array([2.0, 4.0, 0.0])
        node._send_motion((0.15, 0.0), pose, 10.0)
        self.assertEqual(node.reason, 'LIVE_OBSTACLE_STOP')
        node._send_motion((0.15, 0.0), pose, 11.1)
        self.assertEqual(node.reason, 'REPLANNING: LIVE_OBSTACLE')
        self.assertTrue(node.path_recovery.avoid_live_obstacles)
        self.assertEqual(node.state, 'ACTIVE')
        self.assertEqual(node.commands[-1], (0.0, 0.0))
        node._send_motion((0.15, 0.0), pose, 20.1)
        self.assertEqual(node.terminal, ('FAILED', 'OBSTACLE_DID_NOT_CLEAR'))

    def active_wait_node(self):
        node = self.node
        node.state, node.goal_id = 'ACTIVE', 'owned'
        node.goal_epoch = 'session:1'
        node.started = 0.0
        node.p = lambda name: {'max_wall_age_sec': 3.0, 'goal_timeout_sec': 180.0}[name]
        node.commands, node.terminals = [], []
        node.command = lambda *command: node.commands.append(command)
        node.finish = lambda *result: node.terminals.append(result)
        return node

    def test_client_hold_stops_controller_until_explicit_resume(self):
        node = self.active_wait_node()
        node.on_hold(SimpleNamespace(data=json.dumps({'id': 'owned', 'hold': True})))
        self.assertEqual(node.commands[-1], (0.0, 0.0))
        self.assertFalse(node._active_goal_ready(10.0))
        self.assertEqual(node.reason, 'HOLD: CLIENT_LOCALIZATION_WAIT')
        node.on_hold(SimpleNamespace(data=json.dumps({'id': 'owned', 'hold': False})))
        self.assertTrue(node._active_goal_ready(10.1))
        self.assertFalse(node.terminals)

    def test_other_goal_cannot_pause_or_resume_the_current_goal(self):
        node = self.active_wait_node()
        node.on_hold(SimpleNamespace(data=json.dumps({'id': 'other', 'hold': True})))
        self.assertIsNone(node.client_hold_since)
        node.on_hold(SimpleNamespace(data=json.dumps({'id': 'owned', 'hold': True})))
        since = node.client_hold_since
        node.on_hold(SimpleNamespace(data=json.dumps({'id': 'other', 'hold': False})))
        self.assertEqual(node.client_hold_since, since)

    def test_repeated_hold_messages_do_not_reset_controller_timeout(self):
        node = self.active_wait_node()
        with patch.object(time, 'monotonic', return_value=10.0):
            node.on_hold(SimpleNamespace(data=json.dumps({'id': 'owned', 'hold': True})))
        with patch.object(time, 'monotonic', return_value=14.0):
            node.on_hold(SimpleNamespace(data=json.dumps({'id': 'owned', 'hold': True})))
            self.assertFalse(node._active_goal_ready(10.0))
        self.assertEqual(node.terminals[-1], ('FAILED', 'CLIENT_HOLD_TIMEOUT'))

    def test_hold_timeout_still_expires_when_localization_is_unready(self):
        node = self.active_wait_node()
        node.client_hold_since = 10.0
        node.readiness = lambda: (False, 'WAIT_FRESH_LOCALIZATION')
        with patch.object(time, 'monotonic', return_value=13.1):
            self.assertFalse(node._active_goal_ready(10.0))
        self.assertEqual(node.terminals, [('FAILED', 'CLIENT_HOLD_TIMEOUT')])

    def test_hold_resets_arrival_settling_interval(self):
        node = self.active_wait_node()
        samples = []
        node.arrival = SimpleNamespace(update=lambda *args: samples.append(args))
        node.on_hold(SimpleNamespace(data=json.dumps({'id': 'owned', 'hold': True})))
        self.assertEqual(samples[-1][0], node.now())
        self.assertTrue(math.isinf(samples[-1][1]))
        self.assertEqual(samples[-1][2:], (0.0, 0.0))

    def test_real_epoch_reset_is_terminal_even_while_unready_or_held(self):
        node = self.active_wait_node()
        node.readiness = lambda: (False, 'WAIT_FRESH_LOCALIZATION')
        node.odometry_status = {'epoch': 'session:2'}
        self.assertFalse(node._active_goal_ready(10.0))
        self.assertEqual(node.terminals, [('FAILED', 'ODOMETRY_RESET_REQUIRES_RELOCALIZATION')])

    def test_pose_tf_blip_holds_and_recovers_but_persistent_loss_fails(self):
        node = self.active_wait_node()
        node._active_goal_ready = lambda now: True
        node.pose = lambda: (_ for _ in ()).throw(RuntimeError('delayed TF'))
        node._refresh_path = lambda *args: False
        with patch.object(time, 'monotonic', return_value=10.0):
            node.control()
        self.assertFalse(node.terminals)
        self.assertEqual(node.commands[-1], (0.0, 0.0))
        node.pose = lambda: np.array([0.0, 0.0, 0.0])
        node.control()
        self.assertIsNone(node.pose_lost_wall)
        node.pose = lambda: (_ for _ in ()).throw(RuntimeError('lost TF'))
        with patch.object(time, 'monotonic', return_value=20.0):
            node.control()
        with patch.object(time, 'monotonic', return_value=23.1):
            node.control()
        self.assertEqual(node.terminals[-1], ('FAILED', 'POSE_LOST'))

    def test_invalid_yaw_is_rejected_before_planning(self):
        for yaw in (True, 'north', float('nan'), float('inf')):
            self.node.completed.clear()
            self.node.accept_goal(self.goal(yaw=yaw))
            self.assertEqual(
                self.node.responses[-1]['reason'], 'GOAL_YAW_MUST_BE_FINITE_RADIANS'
            )


if __name__ == '__main__':
    unittest.main()
