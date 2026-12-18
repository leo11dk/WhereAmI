"""Gated, conservative map-goal following with live obstacle stops.

Actual robot dimensions and LiDAR-to-floor height MUST be measured first.
No motor commands are sent while idle. Teleop and this navigator must not own
/cmd_vel simultaneously. This is a small prototype, not a validated safety system.
"""

from __future__ import annotations

from collections import OrderedDict, deque
import json
import math
import time
import uuid

import numpy as np
from geometry_msgs.msg import PoseStamped, Twist
from nav_msgs.msg import OccupancyGrid, Odometry, Path
from rclpy.clock import Clock, ClockType
from rclpy.node import Node
from rclpy.qos import (
    DurabilityPolicy,
    QoSProfile,
    ReliabilityPolicy,
    qos_profile_sensor_data,
)
from rclpy.time import Time
from sensor_msgs.msg import LaserScan, PointCloud2
from std_msgs.msg import Empty, String
from tf2_ros import Buffer, TransformException, TransformListener

from haic_sensors.core import quaternion_matrix, read_xyz
from .ros_helpers import stamp_seconds
from .geometry import wrap_angle
from .configuration import NAVIGATION_DEFAULTS, online_localization_source
from .ground import floor_height
from .recovery import RecoveryGate
from .path_recovery import PathRecovery, observed_obstacle_grid, wall_follow_path
from .planning import (
    ArrivalGate,
    GridGeometry,
    limit_command,
    plan_path,
    plan_observed_path,
    segment_free,
    swept_collision,
    waypoint_command,
)


class Navigator(Node):
    # Immutable until a new goal is accepted. Never shared between requests.
    cone_stages = ()
    cone_mission = False

    def __init__(self):
        super().__init__('haic_navigation')
        for k, v in NAVIGATION_DEFAULTS.items():
            self.declare_parameter(k, v)
        self.buffer = Buffer()
        self.listener = TransformListener(self.buffer, self)
        self.occupancy = None
        self.geom = None
        self.map_error = 'WAIT_MAP'
        self.map_dirty = False
        self.observed_floor = None
        self.floor_map_z = self.floor_stamp = None
        self.last_pose = None
        self.health_lost_wall = None
        self.pose_lost_wall = None
        self.client_hold_since = None
        self.inputs = {}
        self.observations = {}
        self.processed = {}
        self.observation_queue = {key: deque(maxlen=20) for key in ('scan', 'cloud')}
        self.localization = {}
        self.odometry_status = {}
        self.localization_wall = self.odom_status_wall = None
        self.recovery = RecoveryGate()
        self.path_recovery = PathRecovery()
        self.next_plan_at = 0.0
        self.state = 'IDLE'
        self.reason = 'WAIT_GOAL'
        self.goal_id = None
        self.goal = None
        self.goal_yaw = None
        self.goal_epoch = None
        self.started = None
        self.path = []
        self.path_index = 0
        self.free = None
        self.last_command = (0.0, 0.0)
        self.last_tick = None
        self.arrival = None
        self.blocked_since = None
        self.last_progress = None
        self.best_distance = None
        self.waypoint_best = None
        self.completed = OrderedDict()
        self.fingerprints = {}
        self.cmd_pub = self.create_publisher(Twist, '/cmd_vel', 10)
        path_qos = QoSProfile(
            depth=1,
            reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.TRANSIENT_LOCAL,
        )
        self.path_pub = self.create_publisher(Path, '/haic/navigation_path', path_qos)
        status_qos = QoSProfile(
            depth=10,
            reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.TRANSIENT_LOCAL,
        )
        self.status_pub = self.create_publisher(
            String, '/haic/navigation_status', status_qos
        )
        self.create_subscription(OccupancyGrid, '/map', self.on_map, status_qos)
        self.create_subscription(
            LaserScan,
            '/scan',
            lambda m: self.observe('scan', m),
            qos_profile_sensor_data,
        )
        self.create_subscription(
            PointCloud2,
            '/haic/lidar/points_level',
            lambda m: self.observe('cloud', m),
            qos_profile_sensor_data,
        )
        self.create_subscription(
            Odometry,
            '/odom',
            lambda m: self.observe('odom', m),
            qos_profile_sensor_data,
        )
        self.create_subscription(
            String,
            '/haic/localization_status',
            lambda m: self.on_json('localization', m),
            10,
        )
        self.create_subscription(
            String,
            '/haic/odometry_status',
            lambda m: self.on_json('odometry_status', m),
            10,
        )
        self.create_subscription(String, '/haic/navigation_goal', self.on_goal, 10)
        self.create_subscription(String, '/haic/navigation_cancel', self.on_cancel, 10)
        self.create_subscription(String, '/haic/navigation_hold', self.on_hold, 10)
        self.create_subscription(Empty, '/g1/respawned', self.on_respawn, 10)
        self.create_subscription(PoseStamped, '/goal_pose', self.on_manual_goal, 10)
        self.create_timer(0.05, self.control)
        self.wall_clock = Clock(clock_type=ClockType.STEADY_TIME)
        self.create_timer(0.5, self.wall_tick, clock=self.wall_clock)
        self.get_logger().info(
            'Navigator loaded; waiting for fresh mapping, pose and obstacle observations.'
        )

    def p(self, name):
        return self.get_parameter(name).value

    def now(self):
        return self.get_clock().now().nanoseconds * 1e-9

    def on_map(self, msg):
        try:
            if msg.header.frame_id.lstrip('/') != 'map':
                raise ValueError('MAP_FRAME_MUST_BE_MAP')
            if not 0 < msg.info.width * msg.info.height <= 4000000:
                raise ValueError('MAP_SIZE_INVALID')
            q = msg.info.origin.orientation
            r = quaternion_matrix([q.x, q.y, q.z, q.w])
            if abs(r[2, 0]) + abs(r[2, 1]) + abs(r[2, 2] - 1) > 0.01:
                raise ValueError('MAP_ORIGIN_NOT_PLANAR')
            occupancy = np.asarray(msg.data, dtype=np.int16).reshape(
                msg.info.height, msg.info.width
            )
            geom = GridGeometry(
                msg.info.resolution,
                msg.info.origin.position.x,
                msg.info.origin.position.y,
                math.atan2(r[1, 0], r[0, 0]),
            )
        except (ValueError, TypeError) as exc:
            self.map_error = str(exc)
            return
        changed = self.occupancy is not None and (
            self.geom != geom or not np.array_equal(self.occupancy, occupancy)
        )
        self.occupancy, self.geom = occupancy, geom
        self.map_error = None
        if changed and self.state == 'ACTIVE':
            self.map_dirty = True

    def observe(self, key, msg):
        value = (msg, time.monotonic())
        self.inputs[key] = value
        if key in self.observation_queue:
            self.observation_queue[key].append(value)

    def on_json(self, key, msg):
        try:
            value = json.loads(msg.data)
        except (ValueError, TypeError):
            return
        if not isinstance(value, dict):
            return
        setattr(self, key, value)
        setattr(
            self,
            'localization_wall' if key == 'localization' else 'odom_status_wall',
            time.monotonic(),
        )

    def on_respawn(self, _msg):
        self.recovery.respawn(self.now())
        self.observed_floor = self.floor_map_z = self.floor_stamp = None
        if self.state == 'ACTIVE':
            self.finish('FAILED', 'PUBLIC_RESPAWN_REQUIRES_NEW_GOAL')
        self.inputs.clear()
        self.observations.clear()
        self.processed.clear()
        for queue in self.observation_queue.values():
            queue.clear()

    def fresh(self, stamp, wall, now):
        try:
            age = now - float(stamp)
        except (TypeError, ValueError):
            return False
        return (
            -0.1 <= age < self.p('input_timeout_sec')
            and wall is not None
            and time.monotonic() - wall < self.p('max_wall_age_sec')
        )

    def transform(self, frame, stamp):
        t = self.buffer.lookup_transform('map', frame, Time.from_msg(stamp))
        q = t.transform.rotation
        v = t.transform.translation
        return quaternion_matrix([q.x, q.y, q.z, q.w]), np.array([v.x, v.y, v.z])

    def pose(self):
        t = self.buffer.lookup_transform('map', 'pelvis', Time())
        q = t.transform.rotation
        r = quaternion_matrix([q.x, q.y, q.z, q.w])
        v = t.transform.translation
        if (
            not -0.1
            <= self.now() - stamp_seconds(t.header.stamp)
            < self.p('max_pose_age_sec')
        ):
            raise ValueError('STALE_POSE_TF')
        return np.array([v.x, v.y, math.atan2(r[1, 0], r[0, 0])])

    def _latest_transformable_observation(self, key):
        # TF arrives after cloud/scan on independent DDS subscriptions.
        # Keep recent inputs so continuously arriving newer clouds cannot
        # starve the last scan whose timestamped TF is already available.
        for candidate in reversed(self.observation_queue[key]):
            msg, wall = candidate
            stamp = stamp_seconds(msg.header.stamp)
            if stamp <= self.processed.get(key, -math.inf):
                continue
            if not self.fresh(stamp, wall, self.now()):
                continue
            try:
                rotation, translation = self.transform(
                    msg.header.frame_id, msg.header.stamp
                )
            except TransformException:
                continue
            return msg, wall, stamp, rotation, translation
        return None

    def process_observations(self):
        for key in ('scan', 'cloud'):
            observation = self._latest_transformable_observation(key)
            if observation is None:
                continue
            msg, wall, stamp, rotation, translation = observation
            try:
                if key == 'scan':
                    ranges = np.asarray(msg.ranges, dtype=float)
                    angle = msg.angle_min + np.arange(len(ranges)) * msg.angle_increment
                    valid = (
                        np.isfinite(ranges)
                        & (ranges >= msg.range_min)
                        & (ranges <= msg.range_max)
                    )
                    if valid.sum() < self.p('min_scan_hits'):
                        raise ValueError('INSUFFICIENT_SCAN_HITS')
                    points = np.column_stack(
                        (
                            ranges[valid] * np.cos(angle[valid]),
                            ranges[valid] * np.sin(angle[valid]),
                            np.zeros(valid.sum()),
                        )
                    )
                else:
                    points = read_xyz(msg)
                    if len(points) > self.p('cloud_point_budget'):
                        raise ValueError('POINT_BUDGET_EXCEEDED')
                    floor = self.p('lidar_floor_z_m')
                    if self.p('online_mapping'):
                        floor = floor_height(points)
                        self.observed_floor = floor
                        self.floor_map_z = float(rotation[2, 2] * floor + translation[2])
                        self.floor_stamp = stamp
                    height = points[:, 2] - floor
                    keep = (
                        np.all(np.isfinite(points), axis=1)
                        & (height >= self.p('obstacle_min_height_m'))
                        & (height <= self.p('obstacle_max_height_m'))
                    )
                    keep &= np.hypot(points[:, 0], points[:, 1]) > self.p(
                        'robot_radius_m'
                    )
                    points = points[keep]
                points = (points @ rotation.T + translation)[:, :2]
                # Keep the unthinned obstacle returns for close-range checks.
                # Navigation and door fitting still see the 5 cm grid.
                dense = points
                if len(points):
                    _, ix = np.unique(
                        np.floor(points / 0.05).astype(np.int64),
                        axis=0,
                        return_index=True,
                    )
                    points = points[ix]
                self.observations[key] = (points, stamp, wall, None, dense)
                self.processed[key] = stamp
            except TransformException:
                # Same input can be retried once timestamped TF arrives.
                continue
            except (ValueError, TypeError, BufferError, OverflowError) as exc:
                self.observations[key] = (np.empty((0, 2)), stamp, wall, str(exc))
                self.processed[key] = stamp

    def readiness(self):
        flags = (
            ('allow_motion',)
            if self.p('online_mapping')
            else (
                'allow_motion',
                'footprint_verified',
                'route_verified',
                'ground_verified',
            )
        )
        for name in flags:
            if self.p(name) is not True:
                return False, 'SET_' + name.upper() + '_AFTER_MEASUREMENT'
        if self.p('online_mapping'):
            expected_source = online_localization_source(self.p('use_slam_toolbox'))
            if self.localization.get('source') != expected_source:
                return False, 'WAIT_WORLD_ANCHORED_SENSOR_MAPPING'
            if self.observed_floor is None:
                return False, 'WAIT_OBSERVED_FLOOR'
        positive = (
            'max_vx',
            'straight_cruise_vx',
            'max_wz',
            'max_accel',
            'max_angular_accel',
            'goal_tolerance_m',
            'settle_sec',
            'goal_yaw_tolerance_rad',
            'max_pose_age_sec',
            'input_timeout_sec',
            'max_wall_age_sec',
            'goal_timeout_sec',
            'stall_timeout_sec',
            'obstacle_timeout_sec',
            'robot_radius_m',
        )
        if any(not math.isfinite(self.p(k)) or self.p(k) <= 0 for k in positive):
            return False, 'INVALID_NONPOSITIVE_NAVIGATION_PARAMETER'
        if (
            not 0.1 <= self.p('robot_radius_m') <= 2
            or not 0 <= self.p('safety_margin_m') <= 1
            or not 0 < self.p('max_vx') <= 0.18
            or not self.p('max_vx') <= self.p('straight_cruise_vx') <= 0.30
            or not 0 < self.p('max_wz') <= 0.35
            or not self.p('goal_tolerance_m') <= 0.3
            or not self.p('settle_sec') >= 0.5
            or not self.p('goal_yaw_tolerance_rad') <= math.pi
            or not -3.0 <= self.p('lidar_floor_z_m') <= -0.2
            or not 0
            < self.p('obstacle_min_height_m')
            < self.p('obstacle_max_height_m')
            <= 3.0
            or self.p('cloud_point_budget') < 1000
            or self.p('min_scan_hits') < 5
        ):
            return False, 'INVALID_OR_EXCESSIVE_MOTION_PARAMETERS'
        if self.map_error is not None:
            return False, self.map_error
        now = self.now()
        if not self.localization.get('ready') or not self.fresh(
            self.localization.get('stamp_sim_sec'), self.localization_wall, now
        ):
            return False, 'WAIT_FRESH_LOCALIZATION'
        if not self.odometry_status.get('ready') or not self.fresh(
            self.odometry_status.get('stamp_sim_sec'), self.odom_status_wall, now
        ):
            return False, 'WAIT_FRESH_ODOMETRY_STATUS'
        epoch = self.odometry_status.get('epoch')
        if (
            not isinstance(epoch, str)
            or not epoch
            or self.localization.get('epoch') != epoch
        ):
            return False, 'LOCALIZATION_ODOMETRY_EPOCH_MISMATCH'
        if self.recovery.request:
            if not self.recovery.eligible(self.odometry_status):
                return False, 'RESPAWN_WAIT_NEW_ODOMETRY_EPOCH'
            self.recovery.consume(epoch)
        odom = self.inputs.get('odom')
        if odom is None or not self.fresh(
            stamp_seconds(odom[0].header.stamp), odom[1], now
        ):
            return False, 'WAIT_FRESH_ODOMETRY'
        for key in ('scan', 'cloud'):
            obs = self.observations.get(key)
            if obs is None or not self.fresh(obs[1], obs[2], now):
                return False, 'WAIT_FRESH_' + key.upper() + '_TF'
            if obs[3]:
                return False, obs[3]
        try:
            self.pose()
        except (TransformException, ValueError):
            return False, 'WAIT_FRESH_MAP_TO_PELVIS_TF'
        return True, 'READY_FOR_GOAL'

    def publish_status(self, override=None):
        ready, health = self.readiness()
        payload = dict(
            id=self.goal_id,
            state=self.state,
            reason=self.reason,
            ready=bool(ready),
            health=health,
            epoch=self.odometry_status.get('epoch'),
            map_id=self.localization.get('map_id'),
            stamp_sim_sec=self.now(),
        )
        if override is not None:
            # Replayed terminal results keep their identity/verdict, while
            # readiness, epoch and observation age describe the current robot.
            payload.update(
                {
                    k: override[k]
                    for k in ('id', 'state', 'reason', 'goal_xy', 'settled_pivot_xy')
                    if k in override
                }
            )
        if self.goal is not None and (
            override is None
            or (
                'goal_xy' not in override
                and override.get('id', self.goal_id) == self.goal_id
            )
        ):
            payload['goal_xy'] = self.goal.tolist()
        if self.last_pose is not None:
            payload['pose_xy'] = self.last_pose[:2].tolist()
            if (override is None and self.state == 'ACTIVE'
                    and getattr(self, 'goal_yaw', None) is not None):
                payload['yaw_error_rad'] = float(wrap_angle(self.goal_yaw - self.last_pose[2]))
            if self.goal is not None:
                payload['distance_m'] = float(
                    np.linalg.norm(self.goal - self.last_pose[:2])
                )
        # Only an accepted in-room stationary turn may finish at a shifted pivot.
        if (override is None and self.state == 'SUCCEEDED'
                and self.reason == 'POSITION_AND_STOP_CONFIRMED'
                and getattr(self, 'pivot_anchor', None) is not None and self.cone_mission
                and self.last_pose is not None):
            payload['settled_pivot_xy'] = self.last_pose[:2].tolist()
        payload['observed_floor_z_m'] = self.observed_floor
        payload['floor_map_z_m'] = self.floor_map_z
        payload['floor_stamp_sim_sec'] = self.floor_stamp
        payload['client_hold'] = self.client_hold_since is not None
        msg = String()
        msg.data = json.dumps(payload, allow_nan=False)
        self.status_pub.publish(msg)
        return payload

    def reject(self, goal_id, reason):
        payload = self.publish_status(dict(id=goal_id, state='FAILED', reason=reason))
        if goal_id is not None:
            self.remember(goal_id, payload)

    def remember(self, goal_id, payload):
        self.completed[goal_id] = payload
        while len(self.completed) > 30:
            self.completed.popitem(last=False)

    def on_goal(self, msg):
        try:
            goal = json.loads(msg.data)
        except (ValueError, TypeError):
            self.reject(None, 'INVALID_GOAL_JSON')
            return
        self.accept_goal(goal)

    def on_manual_goal(self, msg):
        self.accept_goal(
            dict(
                id='rviz-' + uuid.uuid4().hex,
                frame=msg.header.frame_id,
                x=msg.pose.position.x,
                y=msg.pose.position.y,
            )
        )

    _TIGHT_PAD = 0.03
    _LIVE_PAD = 0.075

    def _collision_sample(self, key, narrow):
        # A 5 cm cell may hide a closer hit by up to 7.07 cm. Only drop
        # that allowance when testing every original return from this frame.
        obs = self.observations[key]
        if narrow and len(obs) > 4 and len(obs[4]):
            return obs[4], 0.005
        return obs[0], self._LIVE_PAD

    def _near_door_goal(self, pose, target):
        """Only a commanded approach to a published non-cliff opening."""
        if target is None:
            return False
        from haic_navigation.public_map import DOOR_GEOMETRY, Region, get_landmark
        body = self.p('robot_radius_m')
        for door in DOOR_GEOMETRY:
            mark = get_landmark(door.landmark)
            if mark.region == Region.CLIFF_COURSE:
                continue
            x, y = mark.xy
            if math.hypot(target[0] - x, target[1] - y) > self.geom.resolution:
                continue
            nx, ny = door.normal
            dx, dy = pose[0] - x, pose[1] - y
            return (abs(dx * nx + dy * ny) <= body + self.geom.resolution
                    and abs(dx * ny - dy * nx) < door.width_m / 2 - body)
        return False

    def _clearance(self, pose, cone_mission, target=None):
        """Use the tight footprint only where the normal start disk won't fit.

        The online map is world anchored. Never relax an unknown footprint,
        a border or a cliff approach. Occupied cells and live rays still apply.
        """
        body, extra = self.p('robot_radius_m'), self.p('safety_margin_m')
        normal = body + extra
        if not cone_mission and not self._near_door_goal(pose, target):
            return normal
        if not self.p('online_mapping') or extra <= self._TIGHT_PAD:
            return normal
        from haic_navigation.public_map import REGION_BOUNDS, Region
        x0, x1, y0, y1 = REGION_BOUNDS[Region.CLIFF_COURSE]
        guard = normal + self.geom.resolution
        if (x0 - guard <= pose[0] <= x1 + guard
                and y0 - guard <= pose[1] <= y1 + guard):
            return normal
        grid, step = self.occupancy, self.geom.resolution
        x, y = self.geom.cell(pose[:2])
        cells = math.ceil(normal / step + math.sqrt(0.5))
        if x < cells or y < cells or x + cells >= grid.shape[1] or y + cells >= grid.shape[0]:
            return normal
        window = grid[y-cells:y+cells+1, x-cells:x+cells+1]
        rows, cols = np.nonzero((window < 0) | (window > 35))
        tight = body + self._TIGHT_PAD
        constrained = observed = False
        if rows.size:
            distances = np.hypot(rows - cells, cols - cells) * step - step * math.sqrt(0.5)
            near = distances <= normal
            values = window[rows[near], cols[near]]
            if np.any(values < 65) or np.any(distances <= tight):
                return normal
            constrained = bool(near.any())
        for key in ('scan', 'cloud'):
            points, pad = self._collision_sample(key, True)
            if not len(points):
                continue
            observed = True
            delta = points - pose[:2]
            nearest = float(np.min(np.einsum('ij,ij->i', delta, delta)))
            if not math.isfinite(nearest) or nearest <= (tight + pad) ** 2:
                return normal
            constrained |= nearest <= (normal + self._LIVE_PAD) ** 2
        return tight if constrained and observed else normal

    def accept_goal(self, goal):
        if not isinstance(goal, dict):
            self.reject(None, 'GOAL_MUST_BE_OBJECT')
            return
        ident = goal.get('id')
        if not isinstance(ident, str) or not ident.strip() or len(ident) > 128:
            self.reject(None, 'GOAL_ID_REQUIRED')
            return
        if ident in self.completed:
            self.publish_status(self.completed[ident])
            return
        if self.goal_id == ident:
            self.publish_status()
            return
        if self.state == 'ACTIVE':
            self.reject(ident, 'BUSY_WITH_ANOTHER_GOAL')
            return
        try:
            if goal.get('frame') != 'map':
                raise ValueError('GOAL_FRAME_MUST_BE_MAP')
            if any(type(goal.get(key)) not in (int, float) for key in ('x', 'y')):
                raise ValueError('GOAL_XY_MUST_BE_NUMBERS')
            target = np.array([goal['x'], goal['y']], dtype=float)
            if not np.all(np.isfinite(target)):
                raise ValueError('NONFINITE_GOAL')
            self.process_observations()
            ready, reason = self.readiness()
            if not ready:
                raise ValueError(reason)
            if 'epoch' in goal and goal['epoch'] != self.odometry_status.get('epoch'):
                raise ValueError('GOAL_ODOMETRY_EPOCH_MISMATCH')
            if 'map_id' in goal and goal['map_id'] != self.localization.get('map_id'):
                raise ValueError('GOAL_MAP_ID_MISMATCH')
            yaw = goal.get('yaw')
            if yaw is not None and (
                type(yaw) not in (int, float) or not math.isfinite(yaw)
            ):
                raise ValueError('GOAL_YAW_MUST_BE_FINITE_RADIANS')
            current = self.pose()
            cone_mission = goal.get('cone_mission') is True
            stages = ()
            if self.p('online_mapping'):
                from haic_navigation.cone_door import exit_stages
                stages = exit_stages(current, target)
            planner = plan_observed_path if self.p('online_mapping') else plan_path
            try:
                path, free = planner(
                    self.occupancy,
                    self.geom,
                    current[:2],
                    stages[0] if stages else target,
                    self._clearance(current, cone_mission, target),
                )
            except ValueError:
                if not self.p('online_mapping'):
                    raise
                path, free = (
                    [],
                    None,
                )  # hold still while initial map evidence accumulates
        except (ValueError, TypeError, KeyError, TransformException) as exc:
            self.reject(ident, str(exc))
            return
        self.path_recovery = PathRecovery()
        self.next_plan_at = 0.0
        self.map_dirty = False
        self.client_hold_since = self.pose_lost_wall = None
        self.goal_id, self.goal = ident, target
        self.cone_mission = cone_mission
        self.heading_ok_at = -math.inf
        self.plan_clearance = self._clearance(current, cone_mission, target)
        self.cone_stages = stages
        self.goal_yaw = None if yaw is None else wrap_angle(yaw)
        self.health_lost_wall = None
        self.goal_epoch = self.odometry_status.get('epoch')
        self.path, self.free, self.path_index = path, free, 0
        self.state, self.reason = 'ACTIVE', 'FOLLOWING_PATH'
        self.started = self.last_progress = self.now()
        self.progress_pose = current[:2].copy()
        self.best_distance = float(np.linalg.norm(target - current[:2]))
        self.blocked_since = None
        self.last_tick = self.now()
        self.last_command = (0.0, 0.0)
        self.last_vy = 0.0
        self.waypoint_best = None
        # Repeated yaw acquisition needs a short braking interval.
        # The success gate still requires continuous in-tolerance samples.
        self.pivot_active = False
        self.pivot_braking = False
        self.pivot_stable_since = None
        self.pivot_anchor = None
        self.heading_restarts = 0
        self.turn_brake_until = -math.inf
        self.arrival_radius = self.p('goal_tolerance_m')
        # A stationary camera pan has an orientation target, not a waypoint
        # to drive back to. Permit one step of drift only inside the room.
        if cone_mission and yaw is not None and self.best_distance <= 0.04:
            from haic_navigation.public_map import REGION_BOUNDS, Region
            x0, x1, y0, y1 = REGION_BOUNDS[Region.CONE_ROOM]
            x, y = target
            if min(x - x0, x1 - x, y - y0, y1 - y) > 0.85:
                self.arrival_radius = 0.32
                self.pivot_anchor = target.copy()
        self.arrival = ArrivalGate(self.arrival_radius, self.p('settle_sec'))
        self.publish_path()
        self.publish_status()

    def publish_path(self):
        display = Path()
        display.header.frame_id = 'map'
        display.header.stamp = self.get_clock().now().to_msg()
        for xy in self.path:
            p = PoseStamped()
            p.header = display.header
            p.pose.position.x = float(xy[0])
            p.pose.position.y = float(xy[1])
            p.pose.orientation.w = 1.0
            display.poses.append(p)
        self.path_pub.publish(display)

    def on_cancel(self, msg):
        try:
            payload = json.loads(msg.data)
        except (ValueError, TypeError):
            return
        if not isinstance(payload, dict):
            return
        ident = payload.get('id')
        if not isinstance(ident, str) or not ident.strip() or len(ident) > 128:
            return
        if ident in self.completed:
            self.publish_status(self.completed[ident])
            return
        if self.state == 'ACTIVE' and ident in (self.goal_id, '*'):
            self.finish('CANCELED', 'CANCELED_BY_CLIENT')
        elif ident == self.goal_id:
            self.publish_status()
        elif ident != '*':
            # Cancellation may arrive before the corresponding goal over DDS.
            # Retain a terminal record so a delayed goal cannot start motion.
            self.remember(
                ident,
                self.publish_status(
                    dict(
                        id=ident, state='CANCELED', reason='CANCELED_BEFORE_ACCEPTANCE'
                    )
                ),
            )

    def _stop_for_wait(self, reason):
        self.command(0.0, 0.0)
        self.heading_ok_at = -math.inf
        self.pivot_stable_since = None
        self.turn_brake_until = -math.inf
        self.reason = 'HOLD: ' + reason
        if self.arrival is not None:
            self.arrival.update(self.now(), math.inf, 0.0, 0.0)

    def on_hold(self, msg):
        try:
            payload = json.loads(msg.data)
        except (ValueError, TypeError):
            return
        if (not isinstance(payload, dict) or self.state != 'ACTIVE'
                or payload.get('id') != self.goal_id
                or type(payload.get('hold')) is not bool):
            return
        if payload['hold']:
            if self.client_hold_since is None:
                self.client_hold_since = time.monotonic()
            self._stop_for_wait('CLIENT_LOCALIZATION_WAIT')
        else:
            self.client_hold_since = None
            self.reason = 'FOLLOWING_PATH'
        self.publish_status()

    def command(self, vx, wz, vy=0.0):
        msg = Twist()
        msg.linear.x = float(vx)
        self.last_vy = msg.linear.y = float(vy)
        msg.angular.z = float(wz)
        self.cmd_pub.publish(msg)
        self.last_command = (float(vx), float(wz))

    def finish(self, state, reason):
        if self.state != 'ACTIVE':
            return
        self.command(0.0, 0.0)
        self.state, self.reason = state, reason
        self.client_hold_since = None
        self.remember(self.goal_id, self.publish_status())

    def control(self):
        self.process_observations()
        if self.state != 'ACTIVE':
            return
        now = self.now()
        if now < self.started:
            self.finish('FAILED', 'SIMULATION_TIME_RESET')
            return
        if not self._active_goal_ready(now):
            return
        try:
            pose = self.pose()
        except (TransformException, ValueError):
            self._stop_for_wait('WAIT_FRESH_POSE_TF')
            if self.pose_lost_wall is None:
                self.pose_lost_wall = time.monotonic()
            if time.monotonic() - self.pose_lost_wall >= self.p('max_wall_age_sec'):
                self.finish('FAILED', 'POSE_LOST')
            return
        self.pose_lost_wall = None
        self.last_pose = pose
        if self.cone_stages:
            from haic_navigation.cone_door import reached_stage
            if reached_stage(pose, self.cone_stages[0]):
                self.cone_stages = self.cone_stages[1:]
                self.path_recovery = PathRecovery()
                self.last_progress = now
                self.waypoint_best = None
                self._request_replan('CONE_EXIT_STAGE', now)
                return
        if not self._refresh_path(pose, now):
            return
        distance = float(np.linalg.norm(self.goal - pose[:2]))
        if not self.cone_stages and self._settle_at_goal(distance, now):
            return
        waypoint = self._advance_waypoint(pose, distance, now)
        if waypoint is not None:
            self._follow_waypoint(pose, waypoint, now)

    def _active_goal_ready(self, now):
        if self.odometry_status.get('epoch') != self.goal_epoch:
            self.finish('FAILED', 'ODOMETRY_RESET_REQUIRES_RELOCALIZATION')
            return False
        if now - self.started > self.p('goal_timeout_sec'):
            self.finish('FAILED', 'GOAL_TIMEOUT')
            return False
        if (self.client_hold_since is not None
                and time.monotonic() - self.client_hold_since >= self.p('max_wall_age_sec')):
            self.finish('FAILED', 'CLIENT_HOLD_TIMEOUT')
            return False
        ready, reason = self.readiness()
        if not ready:
            self._stop_for_wait(reason)
            if self.health_lost_wall is None:
                self.health_lost_wall = time.monotonic()
            if time.monotonic() - self.health_lost_wall > self.p('max_wall_age_sec'):
                self.finish('FAILED', reason)
            return False
        self.health_lost_wall = None
        if self.client_hold_since is not None:
            self._stop_for_wait('CLIENT_LOCALIZATION_WAIT')
            return False
        return True

    def _request_replan(self, reason, now):
        self.command(0.0, 0.0)
        self.path = []
        self.free = None
        self.map_dirty = True
        self.next_plan_at = now
        self.reason = 'REPLANNING: ' + reason
        self.publish_path()
        self.publish_status()

    def _planning_grid(self):
        if not self.path_recovery.avoid_live_obstacles:
            return self.occupancy
        return observed_obstacle_grid(
            self.occupancy,
            self.geom,
            [self.observations[key][0] for key in ('scan', 'cloud')],
        )

    def _route_goal(self):
        return np.asarray(self.cone_stages[0]) if self.cone_stages else self.goal

    def _clear_start(self, pose, now, grid):
        """Back out of one grid rounding band, only along the measured outward normal."""
        if not (self.cone_mission and self.p('online_mapping')) or self.path_recovery.active:
            return False
        if getattr(self, 'pivot_active', False) or now - self.started > 4. or now - self.started < .25:
            return False
        body = self.p('robot_radius_m')
        step = self.geom.resolution
        if not 0 < step <= .101 or not np.isfinite(pose).all():
            return False
        from haic_navigation.public_map import REGION_BOUNDS, Region
        x0, x1, y0, y1 = REGION_BOUNDS[Region.CLIFF_COURSE]
        reach = body + self.p('safety_margin_m') + .25
        if x0-reach <= pose[0] <= x1+reach and y0-reach <= pose[1] <= y1+reach:
            return False
        x, y = self.geom.cell(pose[:2])
        n = math.ceil(reach / step) + 1
        if min(x,y,grid.shape[1]-x-1, grid.shape[0]-y-1) < n:
            return False
        window = grid[y-n:y+n+1, x-n:x+n+1]
        ii,jj = np.nonzero((window < 0) | (window > 35))
        if not len(ii) or np.any(window[ii,jj] < 65):
            return False
        # Keep the full body disk. Refine only a square rounding off the wall.
        delta = (np.column_stack((jj-n+x,ii-n+y)) + .5 - self.geom.grid_xy(pose[:2])) * step
        gaps = np.linalg.norm(np.maximum(np.abs(delta) - .5*step,0.),axis=1)
        gap = float(np.min(gaps))
        # A raster face can be slightly closer than the measured wall.
        # Refine up to a tenth of a cell, only with both raw checks below.
        if gap < body - min(.01,step*.10) or gap > body + .10:
            return False
        a = self.geom.origin_yaw
        rot = np.array([[math.cos(a), -math.sin(a)],[math.sin(a),math.cos(a)]])
        direction = -(rot @ delta[np.argmin(gaps)])
        direction /= np.linalg.norm(direction)
        close = gaps < body + .18
        if np.any((delta[close] @ rot.T) @ direction >= -body*.75):
            return False
        # The full normal footprint must fit at the end of this short translation.
        end = delta - .22 * (direction @ rot)
        if np.min(np.linalg.norm(np.maximum(np.abs(end)-step*.5,0.),axis=1)) <= body + self.p('safety_margin_m'):
            return False
        dt = max(0.,min(.2,now-self.last_tick))
        prev = math.hypot(self.last_command[0],self.last_vy)
        # The gait phase signal is disabled below 0.10 m/s.
        speed = min(.12, self.p('max_vx'), prev + self.p('max_accel') * dt)
        if speed <= 0 or speed+speed**2/(2*self.p('max_accel')) > .20:
            return False
        angle = math.atan2(direction[1],direction[0])
        for key in ('cloud','scan'):
            obs = self.observations.get(key,())
            if len(obs) < 5 or obs[3] or not 0 <= now - obs[1] <= .35:
                return False
            points = obs[4]
            if len(points) < 2 or not np.isfinite(points).all():
                return False
            near = points - pose[:2]
            near = near[np.einsum('ij,ij->i',near,near) <= (body+.14)**2]
            if len(near)<2 or np.any(near @ direction >= -body*.75) or np.min(np.linalg.norm(near,axis=1))>gap+step:
                return False
            if swept_collision(points, (pose[0],pose[1],angle), speed, 0.,
                               body+.005, deceleration=self.p('max_accel')):
                return False
        self.path, self.free, self.map_dirty = [], None, True
        self.next_plan_at = self.last_tick = now
        self.command(speed*math.cos(angle-pose[2]),0.,speed*math.sin(angle-pose[2]))
        self.reason = 'CLEARING_START'
        return True

    def _refresh_path(self, pose, now):
        recovery = self.path_recovery
        failure = recovery.update(pose[:2], now)
        if failure:
            self.finish('FAILED', failure)
            return False
        radius = self._clearance(pose, self.cone_mission, getattr(self, 'goal', None))
        if radius != getattr(self, 'plan_clearance', radius):
            self.map_dirty = True
            self.next_plan_at = now
        if not self.map_dirty and self.path:
            return True
        if now < self.next_plan_at:
            return False
        grid = self._planning_grid()
        route_goal = self._route_goal()
        self.plan_clearance = radius
        gx, gy = self.geom.cell(route_goal)
        if (
            0 <= gy < grid.shape[0]
            and 0 <= gx < grid.shape[1]
            and grid[gy, gx] >= 65
        ):
            self.command(0.0, 0.0)
            self.finish('FAILED', 'GOAL_OCCUPIED')
            return False
        planner = plan_observed_path if self.p('online_mapping') else plan_path
        normal_path, free, error = None, None, None
        try:
            normal_path, free = planner(grid, self.geom, pose[:2], route_goal, radius)
        except ValueError as exc:
            error = str(exc)
            if error == "WAIT_OBSERVED_START_FOOTPRINT" and self._clear_start(pose, now, grid):
                return False

        # A complete safe route can resume even while stationary. A partial
        # exploration path must not interrupt an established wall-following step.
        complete = (
            normal_path is not None
            and np.linalg.norm(normal_path[-1] - route_goal) < 1e-6
        )
        can_leave_wall = recovery.active and complete
        use_normal = normal_path is not None and (
            can_leave_wall
            or (not recovery.active and not recovery.repeated_invalidations(now))
        )
        if use_normal:
            path = normal_path
            if recovery.active:
                recovery.leave()
            reason = 'FOLLOWING_PATH'
        else:
            was_active = recovery.active
            observation_waits = {
                'WAIT_OBSERVED_START_FOOTPRINT',
                'GOAL_NOT_OBSERVED_FREE',
                'NO_OBSERVED_WALL_FOR_RECOVERY',
                'INSUFFICIENT_WALL_FOR_RECOVERY',
            }
            try:
                if error in ('WAIT_OBSERVED_START_FOOTPRINT', 'GOAL_NOT_OBSERVED_FREE'):
                    raise ValueError(error)
                recovery.begin(pose[:2], now)
                path, free = wall_follow_path(
                    grid, self.geom, pose[:2], route_goal, radius, recovery
                )
                reason = 'WALL_RECOVERY'
            except ValueError as exc:
                waiting_for_observation = str(exc) in observation_waits
                if waiting_for_observation and not was_active:
                    # No usable wall evidence means we are waiting for a map,
                    # not starting a wall-following session or its travel timer.
                    recovery.leave()
                self.command(0.0, 0.0)
                self.path = []
                self.free = None
                self.publish_path()
                detail = str(exc) if error is None or error == str(exc) else error + '; ' + str(exc)
                waiting_state = 'WAIT_OBSERVED_PATH' if waiting_for_observation else 'WAIT_RECOVERY_PATH'
                self.reason = waiting_state + ': ' + detail
                self.next_plan_at = now + recovery.retry_interval_sec
                if now - self.last_progress > self.p('stall_timeout_sec'):
                    self.finish('FAILED', 'NO_SAFE_RECOVERY_PATH: ' + detail)
                return False
        self.path, self.free = path, free
        self.path_index = 0
        self.waypoint_best = None
        self.map_dirty = False
        self.reason = reason
        self.publish_path()
        return True

    def _pivot_distance(self, now, speed, spin):
        """Brake before moving an in-place camera pivot. Never shift a travel goal."""
        xy = self.last_pose[:2]
        if np.linalg.norm(xy - self.goal) > 0.50 + 1e-9:
            self.finish('FAILED', 'PIVOT_OUTSIDE_OBSERVATION_AREA')
            return None
        distance = float(np.linalg.norm(xy - self.pivot_anchor))
        if not self.pivot_braking and distance <= self.arrival_radius:
            return distance
        self.pivot_braking = True
        if speed > 0.03 or abs(spin) > 0.05:
            self.pivot_stable_since = None
        elif self.pivot_stable_since is None:
            self.pivot_stable_since = now
        if self.pivot_stable_since is None or now - self.pivot_stable_since < 0.30:
            self.command(0., 0.)
            self.reason = 'BRAKING_AT_PIVOT'
            self.arrival.update(now, math.inf, speed, spin)
            return None
        self.pivot_anchor = xy.copy()
        self.pivot_stable_since = None
        self.pivot_braking = False
        return 0.0

    def _settle_at_goal(self, distance, now):
        odom = self.inputs['odom'][0]
        v = odom.twist.twist.linear
        w = odom.twist.twist.angular
        if self.cone_mission and getattr(self, 'pivot_active', False):
            distance = self._pivot_distance(now, math.hypot(v.x, v.y), w.z)
            if distance is None:
                return True
        if distance <= getattr(self, 'arrival_radius', self.p('goal_tolerance_m')):
            if self.goal_yaw is not None:
                error = wrap_angle(self.goal_yaw - self.last_pose[2])
                tolerance = self.p('goal_yaw_tolerance_rad')
                # A single over-threshold IMU sample should not reverse a
                # settling turn. Keep the original success gate and hold time.
                if self.cone_mission:
                    if abs(error) <= tolerance:
                        if self.heading_ok_at == -math.inf:
                            self.heading_restarts += 1
                            if self.heading_restarts >= 2:
                                self.turn_brake_until = now + 0.65
                        self.heading_ok_at = now
                    elif ((abs(error) <= tolerance * 1.20
                           and now - self.heading_ok_at <= 0.20)
                          or now < self.turn_brake_until):
                        self.command(0.0, 0.0)
                        self.arrival.update(now, math.inf, math.hypot(v.x, v.y), w.z)
                        self.reason = 'SETTLING_AT_GOAL'
                        return True
                    else:
                        self.heading_ok_at = -math.inf
                if abs(error) > tolerance:
                    self.arrival.update(now, math.inf, math.hypot(v.x, v.y), w.z)
                    if self.cone_mission and getattr(self, 'pivot_anchor', None) is not None:
                        self.pivot_active = True
                    self.reason = 'ALIGNING_AT_GOAL'
                    desired = (
                        0.0,
                        float(
                            np.clip(1.4 * error, -self.p('max_wz'), self.p('max_wz'))
                        ),
                    )
                    self._send_motion(desired, self.last_pose, now)
                    return True
            self.command(0.0, 0.0)
            self.reason = 'SETTLING_AT_GOAL'
            if self.arrival.update(now, distance, math.hypot(v.x, v.y), w.z):
                self.finish('SUCCEEDED', 'POSITION_AND_STOP_CONFIRMED')
            return True
        self.heading_ok_at = -math.inf
        self.arrival.update(now, distance, math.hypot(v.x, v.y), w.z)
        return False

    def _advance_waypoint(self, pose, distance, now):
        if distance < self.best_distance - 0.03:
            self.best_distance, self.last_progress = distance, now
        # A fresh plan always begins at the robot. Removing that point
        # is not evidence of motion. A real detour can still make progress.
        mark = getattr(self, 'progress_pose', None)
        if mark is None or np.linalg.norm(pose[:2] - mark) > 0.10:
            self.progress_pose = pose[:2].copy()
            if mark is not None:
                self.last_progress = now
        while self.path_index < len(self.path) - 1:
            gap = np.linalg.norm(self.path[self.path_index] - pose[:2])
            if gap >= 0.15:
                break
            # A short corner may be the only safe path around a jamb.
            nxt = self.path[self.path_index + 1]
            if not segment_free(self.free, self.geom, pose[:2], nxt):
                if gap < 1e-6:
                    self.path_recovery.invalidate(now)
                    self._request_replan('PATH_SEGMENT_BLOCKED', now)
                    return None
                break
            self.path_index += 1
            self.waypoint_best = None
        waypoint = self.path[self.path_index]
        waypoint_distance = float(np.linalg.norm(waypoint - pose[:2]))
        if (
            (self.p('online_mapping') or self.path_recovery.active)
            and self.path_index == len(self.path) - 1
            and waypoint_distance < self.path_recovery.target_tolerance_m
        ):
            self.map_dirty = True
        if self.waypoint_best is None:
            self.waypoint_best = waypoint_distance
        elif waypoint_distance < self.waypoint_best - 0.03:
            self.waypoint_best, self.last_progress = waypoint_distance, now
        if now - self.last_progress > self.p('stall_timeout_sec'):
            self.finish('FAILED', 'NO_PROGRESS')
            return None
        if not segment_free(self.free, self.geom, pose[:2], waypoint):
            self.path_recovery.invalidate(now)
            self._request_replan('PATH_SEGMENT_BLOCKED', now)
            return None
        return waypoint

    def _follow_waypoint(self, pose, waypoint, now):
        crossing = None
        if self.p('online_mapping') and not self.path_recovery.active:
            from haic_navigation.cone_door import crossing_target
            crossing = crossing_target(pose, self._route_goal(), self.free, self.geom, self.observations)
            if crossing is not None:
                waypoint = crossing
        delta = np.asarray(waypoint) - pose[:2]
        error = wrap_angle(math.atan2(delta[1], delta[0]) - pose[2])
        max_vx = self.p('max_vx')
        if (
            not self.path_recovery.active
            and np.linalg.norm(delta) >= 1.2
            and np.linalg.norm(self.goal - pose[:2]) >= 1.2
            and abs(error) <= 0.15
        ):
            max_vx = self.p('straight_cruise_vx')
        desired = waypoint_command(
            pose,
            waypoint,
            self._route_goal(),
            max_vx,
            self.p('max_wz'),
            min_vx=min(0.11, self.p('max_vx')),
        )
        if (crossing is None and abs(error) > 1.05
                and self._leaving_wall(pose, delta)):
            self._cross_tight(pose, error, now, turn_away=False)
            return
        if crossing is not None:
            # The learned gait's first turn and first lateral step drift in
            # opposite directions. Pick the one that goes toward the opening.
            normal = self.p('robot_radius_m') + self.p('safety_margin_m')
            narrow = self.cone_mission and self.plan_clearance < normal
            axis = self._route_goal() - np.asarray(crossing)
            right = axis[1] * delta[0] - axis[0] * delta[1]
            if narrow and right > 0 and abs(error) < 1.05:
                self._cross_tight(pose, error, now)
                return
            if abs(error) > 0.23:
                vx = min(desired[0], 0.11) if narrow and abs(error) < 0.55 else 0.0
                desired = (vx, desired[1])
        if self.path_recovery.active and abs(error) > self.path_recovery.align_tolerance_rad:
            desired = (0.0, desired[1])
        self._send_motion(desired, pose, now)

    def _leaving_wall(self, pose, delta):
        """Translate before turning only along an observed route away from a wall."""
        if not self.cone_mission or self.path_recovery.active:
            return False
        normal = self.p('robot_radius_m') + self.p('safety_margin_m')
        distance = float(np.linalg.norm(delta))
        if self.plan_clearance >= normal or distance < .25:
            return False
        direction = delta / distance
        if not segment_free(self.free, self.geom, pose[:2], pose[:2] + direction * .24):
            return False
        observed = False
        for key in ('scan', 'cloud'):
            points, _ = self._collision_sample(key, True)
            if not len(points):
                continue
            disp = points - pose[:2]
            near = disp[np.einsum('ij,ij->i', disp, disp) <= normal ** 2]
            if len(near):
                if np.any(near @ direction >= -.10):
                    return False
                observed = True
        return observed

    def _cross_tight(self, pose, error, now, turn_away=True):
        """Translate toward the checked opening without turning into the jamb."""
        dt = max(0.0, min(now - self.last_tick, 0.2))
        self.last_tick = now
        speed = min(0.12, self.p('max_vx'))
        command = np.array([math.cos(error), math.sin(error)]) * speed
        prev = np.array([self.last_command[0], getattr(self, 'last_vy', 0.)])
        command = prev + np.clip(command - prev, -self.p('max_accel') * dt,
                                 self.p('max_accel') * dt)
        speed = float(np.linalg.norm(command))
        angle = pose[2] + math.atan2(command[1], command[0])
        stop = speed + speed * speed / (2 * self.p('max_accel'))
        aim = pose[:2] + stop * np.array([math.cos(angle), math.sin(angle)])
        if not segment_free(self.free, self.geom, pose[:2], aim):
            self._request_replan('PATH_SEGMENT_BLOCKED', now)
            return
        # Once the first step has landed, avoid walking broadside if
        # heading drift would turn the centerward command into a pure slide.
        limit = self.p('max_angular_accel') * dt
        turn = 0.
        if turn_away and speed >= 0.08 and abs(error) > math.pi / 4:
            turn = math.copysign(min(0.18, self.p('max_wz')), error)
        wz = float(np.clip(turn, self.last_command[1] - limit, self.last_command[1] + limit))
        self._checked_motion((speed, wz), (pose[0], pose[1], angle), now,
                             vector=command)

    def _send_motion(self, desired, pose, now):
        dt = max(0.0, now - self.last_tick)
        self.last_tick = now
        command = limit_command(
            self.last_command,
            desired,
            dt,
            self.p('max_accel'),
            self.p('max_angular_accel'),
        )
        self._checked_motion(command, pose, now)

    def _checked_motion(self, command, pose, now, vector=None):
        base = self._clearance(pose, self.cone_mission, getattr(self, 'goal', None))
        normal = self.p('robot_radius_m') + self.p('safety_margin_m')
        narrow = base < normal
        collision = False
        for key in ('scan', 'cloud'):
            points, pad = self._collision_sample(key, narrow)
            if swept_collision(points, pose, *command, base + pad,
                               deceleration=self.p('max_accel')):
                collision = True
                break
        if collision:
            self.command(0.0, 0.0)
            self.reason = 'LIVE_OBSTACLE_STOP'
            if self.blocked_since is None:
                self.blocked_since = now
            if now - self.blocked_since > self.p('obstacle_timeout_sec'):
                self.finish('FAILED', 'OBSTACLE_DID_NOT_CLEAR')
            elif (
                now - self.blocked_since >= self.path_recovery.obstacle_wait_sec
                and now - self.path_recovery.last_obstacle_replan
                >= self.path_recovery.retry_interval_sec
            ):
                self.path_recovery.avoid_live_obstacles = True
                self.path_recovery.last_obstacle_replan = now
                self.path_recovery.invalidate(now)
                self._request_replan('LIVE_OBSTACLE', now)
            return
        self.blocked_since = None
        if self.reason != 'ALIGNING_AT_GOAL':
            self.reason = (
                'WALL_RECOVERY' if self.path_recovery.active else 'FOLLOWING_PATH'
            )
        if vector is None:
            self.command(*command)
        else:
            self.command(vector[0], command[1], vector[1])

    def wall_tick(self):
        if self.state == 'ACTIVE':
            now = time.monotonic()
            if any(
                key not in self.inputs
                or now - self.inputs[key][1] > self.p('max_wall_age_sec')
                for key in ('scan', 'cloud', 'odom')
            ):
                self.finish('FAILED', 'STALE_INPUT_OR_SIMULATION_PAUSED')
        self.publish_status()

    def close(self):
        if self.state == 'ACTIVE':
            self.finish('CANCELED', 'NODE_SHUTDOWN')


def main(args=None):
    from haic_sensors.runtime import run_node

    run_node(Navigator, args)
