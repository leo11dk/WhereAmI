"""Mission-facing navigation client using the runner's background ROS callbacks.

Coordinates are world metres and radians. go_to blocks in Mission.run(), while
get_position, get_room and get_navigation_state return current snapshots.
The client never initializes or spins ROS and never reads simulator state.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
import json
import math
import threading
import time
import uuid

from .regions import RoomEstimate, region_at, shared_room_knowledge
from .landmarks import LandmarkId, Region, get_entrance, get_landmark
from .landmark_routes import plan_landmark_route, start_region


@dataclass(frozen=True)
class PositionEstimate:
    x: float | None
    y: float | None
    yaw: float | None
    stamp_sim_sec: float | None
    valid: bool
    reason: str
    epoch: str | None = None
    map_id: str | None = None
    frame: str = 'world'


@dataclass(frozen=True)
class NavigationResult:
    state: str
    reason: str
    goal_id: str | None
    goal_world: tuple[float, float]
    goal_map: tuple[float, float] | None
    epoch: str | None
    map_id: str | None

    route: tuple[dict, ...] = ()

    @property
    def succeeded(self):
        return self.state == 'SUCCEEDED'


class NavigationCanceled(RuntimeError):
    pass


def finite_goal(value):
    if (
        not isinstance(value, (list, tuple))
        or len(value) not in (2, 3)
        or any(type(v) not in (float, int) or not math.isfinite(v) for v in value)
    ):
        raise ValueError('navigation needs finite world goal [x,y]')
    x, y = map(float, value[:2])
    return x, y


def world_to_map_xy(x, y, transform):
    """Transform a world XY point using map<-world, not its inverse."""
    t = transform.transform
    q = t.rotation
    # Alignment is planar SE(2), not a GT robot pose.
    norm = math.sqrt(q.x * q.x + q.y * q.y + q.z * q.z + q.w * q.w)
    if not math.isfinite(norm) or norm < 1e-10:
        raise ValueError('invalid map<-world rotation')
    qx, qy, qz, qw = q.x / norm, q.y / norm, q.z / norm, q.w / norm
    if abs(qx) + abs(qy) > 1e-5 or not all(
        math.isfinite(v) for v in (t.translation.x, t.translation.y)
    ):
        raise ValueError('world/map alignment must be finite and planar')
    yaw = math.atan2(2 * (qw * qz + qx * qy), 1 - 2 * (qy * qy + qz * qz))
    c, s = math.cos(yaw), math.sin(yaw)
    return c * x - s * y + t.translation.x, s * x + c * y + t.translation.y


def status_fresh(
    payload, received_wall, now_wall, now_sim, wall_limit=3.0, sim_limit=1.5
):
    if (
        not isinstance(payload, dict)
        or payload.get('ready') is not True
        or received_wall is None
    ):
        return False
    stamp = payload.get('stamp_sim_sec')
    return (
        type(stamp) in (int, float)
        and math.isfinite(stamp)
        and 0 <= now_wall - received_wall <= wall_limit
        and -0.1 <= now_sim - stamp <= sim_limit
    )


def valid_epoch(epoch):
    # Session UUID plus reset counter: a new odometry process must not reuse an
    # old integer epoch after restart, even if its local counter returns to 0.
    return isinstance(epoch, str) and 0 < len(epoch) <= 128 and epoch == epoch.strip()


class NavigationClient:
    def __init__(self, node, rooms=None):
        self.node = node
        self.rooms = rooms if rooms is not None else shared_room_knowledge
        from rclpy.parameter import Parameter
        from std_msgs.msg import Empty, String

        node.set_parameters([Parameter('use_sim_time', Parameter.Type.BOOL, True)])
        self._String = String
        self._state_lock = threading.Condition()
        self._states = {}
        self._respawns = 0
        node.create_subscription(
            Empty, '/g1/respawned', self._on_respawn, 10, callback_group=node._api_group
        )
        self._goal_pub = node.create_publisher(String, '/haic/navigation_goal', 10)
        self._cancel_pub = node.create_publisher(String, '/haic/navigation_cancel', 10)
        self._hold_pub = node.create_publisher(String, '/haic/navigation_hold', 10)
        for name in ('localization', 'alignment', 'navigation', 'odometry'):
            node.create_subscription(
                String,
                '/haic/' + name + '_status',
                lambda msg, n=name: self._on_navigation_state(n, msg),
                10,
                callback_group=node._api_group,
            )
        for name, default in {
            'ready_timeout_sec': 112.5,
            'mission_timeout_sec': 750.0,
            'status_stale_wall_sec': 3.0,
            'localization_stale_sim_sec': 1.5,
            'localization_recovery_timeout_sec': 2.0,
            'arrival_tolerance_m': 0.25,
            'arrival_settle_sec': 0.3,
        }.items():
            if not node.has_parameter(name):
                node.declare_parameter(name, default)
        for name in (
            'ready_timeout_sec',
            'mission_timeout_sec',
            'status_stale_wall_sec',
            'localization_stale_sim_sec',
            'localization_recovery_timeout_sec',
            'arrival_tolerance_m',
            'arrival_settle_sec',
        ):
            value = float(node.get_parameter(name).value)
            if not math.isfinite(value) or value <= 0:
                raise ValueError(name + ' must be finite and positive')
        if float(node.get_parameter('arrival_tolerance_m').value) > 0.35:
            raise ValueError(
                'arrival_tolerance_m must preserve margin below the 0.5 m judge radius'
            )
        node._tf()  # subscribe early; do not wait for TF in a callback
        self._move_lock = threading.Lock()
        self._cancel_event = threading.Event()
        self._active_id = None
        self._last_result = None

    def _on_navigation_state(self, name, msg):
        try:
            payload = json.loads(msg.data)
        except (ValueError, TypeError):
            return
        if not isinstance(payload, dict):
            return
        with self._state_lock:
            self._states[name] = (payload, time.monotonic())
            self._state_lock.notify_all()

    def _state(self, name):
        with self._state_lock:
            return self._states.get(name, ({}, None))

    def _on_respawn(self, _msg):
        # Respawning also rearranges rooms, even when map_id stays the same.
        self.rooms.clear()
        with self._state_lock:
            self._respawns += 1
            self._state_lock.notify_all()

    def _respawn_count(self):
        with self._state_lock:
            return self._respawns

    def _fresh(self, name, sim_limit=None):
        payload, receipt = self._state(name)
        return status_fresh(
            payload,
            receipt,
            time.monotonic(),
            self.node.get_clock().now().nanoseconds * 1e-9,
            wall_limit=float(self.node.get_parameter('status_stale_wall_sec').value),
            sim_limit=sim_limit
            or float(self.node.get_parameter('localization_stale_sim_sec').value),
        )

    def _wait_tick(self):
        with self._state_lock:
            self._state_lock.wait(timeout=0.05)

    def _cancel(self, goal_id):
        if not goal_id:
            return
        msg = self._String(data=json.dumps({'id': goal_id}))
        # Bounded retries while callbacks keep running in the framework thread.
        for _ in range(3):
            if not self.node.context.ok():
                return
            self._cancel_pub.publish(msg)
            time.sleep(0.05)

    def _wait_ready(self, gx, gy, deadline, previous_epoch=None):
        from rclpy.time import Time

        while time.monotonic() < deadline:
            self._check_running()
            localization = self._state('localization')[0]
            epoch = localization.get('epoch')
            map_id = localization.get('map_id')
            if (
                self._fresh('localization')
                and self._fresh('alignment', sim_limit=3.0)
                and self._fresh('odometry')
                and self._state('odometry')[0].get('epoch') == epoch
                and self._fresh('navigation')
                and self._goal_pub.get_subscription_count() > 0
                and self._state('navigation')[0].get('state') != 'ACTIVE'
                and valid_epoch(epoch)
                and epoch != previous_epoch
                and self._state('navigation')[0].get('epoch') == epoch
                and isinstance(map_id, str)
                and bool(map_id)
                and self._state('alignment')[0].get('map_id') == map_id
                and self._state('navigation')[0].get('map_id') == map_id
            ):
                try:
                    transform = self.node._tf().lookup_transform('map', 'world', Time())
                    xy = world_to_map_xy(gx, gy, transform)
                    # Keep the map that produced xy even if the next callback
                    # replaces the current map before the goal is sent.
                    self._ready_map_id = map_id
                    return xy, epoch
                except Exception:
                    pass  # bounded below; no pose/config fallback
            self._wait_tick()
        details = {
            n: self._state(n)[0].get(
                'health',
                self._state(n)[0].get(
                    'reason', self._state(n)[0].get('state', 'missing')
                ),
            )
            for n in ('localization', 'alignment', 'navigation')
        }
        raise TimeoutError(
            'navigation not ready: ' + json.dumps(details, ensure_ascii=False)
        )

    def _set_hold(self, goal_id, hold):
        """Hold the owning controller; repeated zero commands alone can race it."""
        if hold:
            self._stop_owned_goal(goal_id)
        self._hold_pub.publish(self._String(data=json.dumps({
            'id': goal_id, 'hold': hold, 'reason': 'WAIT_FRESH_LOCALIZATION',
        })))

    @staticmethod
    def _arrival_confirmed(nav, pose, target, yaw, epoch, map_id, tolerance):
        if pose is None or len(pose) < 2 or not all(math.isfinite(v) for v in pose):
            return False
        if (yaw is not None and nav and (len(pose) < 3
                or abs(math.remainder(pose[2] - yaw, 2 * math.pi)) > 0.12 + 1e-9)):
            return False
        if 'settled_pivot_xy' not in nav:
            return math.dist(pose[:2], target) <= tolerance + 1e-9
        # A stopped pan is bound to the original request and the same map.
        # Its current pose must agree with the controller's measured stop.
        if (yaw is None or len(pose) < 3 or nav.get('reason') != 'POSITION_AND_STOP_CONFIRMED'
                or nav.get('epoch') != epoch or nav.get('map_id') != map_id):
            return False
        try:
            pivot = finite_goal(nav['settled_pivot_xy'])
            requested = finite_goal(nav.get('goal_xy'))
        except ValueError:
            return False
        return (math.dist(requested, target) < 1e-6
                and math.dist(pivot, target) <= 0.50 + 1e-9
                and math.dist(pose[:2], target) <= 0.50 + 1e-9
                and math.dist(pose[:2], pivot) <= tolerance + 1e-9)

    def _check_session(self, epoch, map_id, respawn_count):
        self._check_running()
        if self._respawn_count() != respawn_count:
            raise RuntimeError('public respawn event requires a new navigation goal')
        loc, align, odom = (self._state(n)[0] for n in ('localization','alignment','odometry'))
        if (loc.get('epoch') != epoch or odom.get('epoch') != epoch
                or align.get('epoch', epoch) != epoch):
            self.node.log(f"[navigation] epoch {epoch} -> odom={odom.get('epoch')} "
                          f"localization={loc.get('epoch')} reason={odom.get('epoch_reason')}")
            raise RuntimeError('odometry epoch changed')
        if loc.get('map_id') != map_id or align.get('map_id') != map_id:
            raise RuntimeError('world/map calibration no longer matches the localized map')

    @staticmethod
    def _check_reply(nav, goal_map, epoch, map_id):
        if nav.get('epoch', epoch) != epoch or nav.get('map_id', map_id) != map_id:
            raise RuntimeError('navigation reply session changed')
        if 'goal_xy' in nav:
            try:
                xy = finite_goal(nav['goal_xy'])
            except ValueError as exc:
                raise RuntimeError('invalid navigation reply target') from exc
            if math.dist(xy, goal_map) >= 1e-6:
                raise RuntimeError('navigation reply target changed')

    def _drive(self, goal_id, goal_map, epoch, respawn_count, deadline, map_id):
        request = self._String(
            data=json.dumps(
                {
                    'id': goal_id,
                    'frame': 'map',
                    'x': goal_map[0],
                    'y': goal_map[1],
                    'epoch': epoch,
                    'map_id': map_id,
                }
            )
        )
        cone = getattr(self.node, 'MISSION', None) == 2
        if cone:
            payload = json.loads(request.data)
            payload['cone_mission'] = True
            request.data = json.dumps(payload)
        if self._requested_yaw is not None:
            transform = self.node._tf().lookup_transform(
                'map', 'world', self._ros_time()
            )
            q = transform.transform.rotation
            yaw_offset = math.atan2(
                2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z)
            )
            payload = json.loads(request.data)
            payload['yaw'] = math.atan2(
                math.sin(self._requested_yaw + yaw_offset),
                math.cos(self._requested_yaw + yaw_offset),
            )
            request.data = json.dumps(payload)
        map_yaw = payload['yaw'] if self._requested_yaw is not None else None
        sent_at = time.monotonic()
        terminal_at = None
        aligning_since = last_alignment = None
        best_angle = math.inf
        last_owned_at = None
        report_at = sent_at + 10.0
        last_publish = -math.inf
        acked = False
        settled_since = None
        unavailable_since = None
        holding = False
        last_hold_publish = -math.inf
        recovery_limit = float(
            self.node.get_parameter('localization_recovery_timeout_sec').value
        )
        while time.monotonic() < deadline:
            self._check_session(epoch, map_id, respawn_count)
            nav, received = self._state('navigation')
            if nav.get('id') == goal_id:
                acked = True
                if received is None or time.monotonic() - received > 3.0:
                    raise TimeoutError('navigation status became stale')
                last_owned_at = received
                state = nav.get('state')
                if state in ('FAILED', 'CANCELED'):
                    raise RuntimeError(
                        'navigation ' + state + ': ' + str(nav.get('reason', ''))
                    )
                self._check_reply(nav, goal_map, epoch, map_id)
            elif acked:
                # Cancel retries may replay an old terminal verdict. It neither
                # owns the robot nor refreshes the current request's heartbeat.
                if (nav.get('id') and nav.get('state') in ('SUCCEEDED','CANCELED','FAILED')
                        and time.monotonic() - last_owned_at <= 3.0):
                    settled_since = None
                    self._wait_tick()
                    continue
                raise RuntimeError('navigation ownership changed to a different goal')
            healthy = (
                self._fresh('localization')
                and self._fresh('alignment', sim_limit=3.0)
                and self._fresh('odometry')
                and self._fresh('navigation')
            )
            if not healthy:
                now = time.monotonic()
                settled_since = terminal_at = None
                if unavailable_since is None:
                    unavailable_since = now
                    self.node.log('[navigation] localization temporarily unavailable; holding goal')
                if not holding or now - last_hold_publish >= 0.25:
                    self._set_hold(goal_id, True)
                    last_hold_publish = now
                    holding = True
                if now - unavailable_since >= recovery_limit:
                    raise TimeoutError(
                        f'localization did not recover within {recovery_limit:g} seconds'
                    )
                self._wait_tick()
                continue
            if holding:
                self._set_hold(goal_id, False)
                self.node.log('[navigation] localization recovered; resuming the same goal')
                holding = False
            unavailable_since = None
            if acked:
                # These states bypass the path follower's progress watchdog.
                now = time.monotonic()
                if nav.get('state') != 'SUCCEEDED':
                    settled_since = terminal_at = None
                if (cone and nav.get('state') == 'ACTIVE' and nav.get('reason') in
                        ('ALIGNING_AT_GOAL', 'BRAKING_AT_PIVOT', 'SETTLING_AT_GOAL')):
                    if aligning_since is None:
                        aligning_since = now
                    last_alignment = now
                    gap = nav.get('yaw_error_rad')
                    if (type(gap) in (float, int) and math.isfinite(gap)
                            and abs(gap) + 0.05 < best_angle):
                        best_angle = abs(gap)
                        aligning_since = now
                    if now - aligning_since >= 20.0:
                        raise TimeoutError(f"arrival stalled: {nav.get('reason')} "
                                           f"target={goal_map} pose={nav.get('pose_xy')}")
                elif last_alignment is not None and now - last_alignment >= 1.0:
                    aligning_since = last_alignment = None
                    best_angle = math.inf
                # A shifted pivot depends on a recent reference. Ordinary
                # stops may wait a little longer for a fresh transform.
                window = 3.0 if 'settled_pivot_xy' in nav else 5.0
                if cone and terminal_at is not None and now - terminal_at > window + float(
                    self.node.get_parameter('arrival_settle_sec').value
                ):
                    raise TimeoutError(f"settled pose not confirmed: target={goal_map} "
                                       f"pose={nav.get('pose_xy')}")
            if nav.get('id') == goal_id and nav.get('state') == 'SUCCEEDED':
                pose = self.node.pose(timeout=0.05)
                tolerance = float(self.node.get_parameter('arrival_tolerance_m').value)
                if terminal_at is None:
                    terminal_at = time.monotonic()
                    self.node.log(f"[navigation] stopped target={goal_map} pose={pose} "
                                  f"pivot={nav.get('settled_pivot_xy')} yaw={map_yaw}")
                # Only M2 has a distinct in-place camera goal. A regular leg
                # always verifies the original map point, including on replay.
                confirmed = self._arrival_confirmed(
                    nav if cone else {}, pose, goal_map, map_yaw, epoch, map_id, tolerance
                )
                if not confirmed:
                    settled_since = None
                else:
                    if settled_since is None:
                        settled_since = time.monotonic()
                    if time.monotonic() - settled_since >= float(
                        self.node.get_parameter('arrival_settle_sec').value
                    ):
                        # pose() may block while a new goal, respawn or cancel arrives.
                        self._check_session(epoch, map_id, respawn_count)
                        current, stamp = self._state('navigation')
                        if (current.get('id') == goal_id and current.get('state') == 'SUCCEEDED'
                                and stamp is not None and time.monotonic() - stamp <= 3.0
                                and time.monotonic() < deadline and self._fresh('navigation')
                                and self._fresh('localization') and self._fresh('odometry')
                                and self._fresh('alignment', sim_limit=3.0)):
                            self._check_reply(current, goal_map, epoch, map_id)
                            if self._arrival_confirmed(
                                current if cone else {}, pose, goal_map, map_yaw, epoch, map_id, tolerance
                            ):
                                return
                        settled_since = None
            if time.monotonic() >= report_at:
                self.node.log(f"[navigation] waiting {goal_id} {nav.get('state')} "
                              f"{nav.get('reason')} target={goal_map} pose={nav.get('pose_xy')}")
                report_at = time.monotonic() + 10.0
            if not acked and time.monotonic() - last_publish >= 1.0:
                self._goal_pub.publish(request)
                last_publish = time.monotonic()
            if not acked and time.monotonic() > sent_at + 10.0:
                raise TimeoutError(
                    'navigation did not acknowledge the goal within 10 seconds'
                )
            self._wait_tick()
        raise TimeoutError('navigation exceeded its timeout')

    @staticmethod
    def _ros_time():
        from rclpy.time import Time

        return Time()

    def _check_running(self):
        if self._cancel_event.is_set():
            raise NavigationCanceled('navigation canceled by client')
        if not self.node.context.ok():
            raise RuntimeError('ROS context stopped')

    def get_position(self) -> PositionEstimate:
        localization = self._state('localization')[0]
        epoch, map_id = localization.get('epoch'), localization.get('map_id')
        reason = 'POSITION_UNAVAILABLE'
        try:
            if not self._fresh('localization') or not self._fresh(
                'alignment', sim_limit=3.0
            ):
                raise ValueError('LOCALIZATION_OR_ALIGNMENT_STALE')
            if not self._fresh('odometry'):
                raise ValueError('ODOMETRY_STALE')
            odometry = self._state('odometry')[0]
            if not valid_epoch(epoch) or odometry.get('epoch') != epoch:
                raise ValueError('ODOMETRY_EPOCH_MISMATCH')
            if not map_id or self._state('alignment')[0].get('map_id') != map_id:
                raise ValueError('MAP_ALIGNMENT_MISMATCH')
            transform = self.node._tf().lookup_transform(
                'world', 'pelvis', self._ros_time()
            )
            stamp = transform.header.stamp.sec + transform.header.stamp.nanosec * 1e-9
            now = self.node.get_clock().now().nanoseconds * 1e-9
            start = odometry.get('epoch_start_sim_sec')
            if (
                type(start) not in (int, float)
                or not math.isfinite(start)
                or stamp < start - 1e-9
                or not -0.1 <= now - stamp <= 1.5
            ):
                raise ValueError('POSE_TF_STALE_OR_PREVIOUS_EPOCH')
            translation, rotation = (
                transform.transform.translation,
                transform.transform.rotation,
            )
            values = (
                translation.x,
                translation.y,
                rotation.x,
                rotation.y,
                rotation.z,
                rotation.w,
            )
            if not all(math.isfinite(value) for value in values):
                raise ValueError('POSE_TF_NONFINITE')
            norm = sum(value * value for value in values[2:])
            if norm < 1e-12:
                raise ValueError('POSE_TF_INVALID_ROTATION')
            yaw = math.atan2(
                2 * (rotation.w * rotation.z + rotation.x * rotation.y) / norm,
                1 - 2 * (rotation.y**2 + rotation.z**2) / norm,
            )
            return PositionEstimate(
                translation.x,
                translation.y,
                yaw,
                stamp,
                True,
                'LOCALIZED',
                epoch,
                map_id,
            )
        except Exception as exc:
            reason = str(exc) or type(exc).__name__
        return PositionEstimate(None, None, None, None, False, reason, epoch, map_id)

    def get_room(self, boundary_margin_m=0.15) -> RoomEstimate:
        position = self.get_position()
        if not position.valid:
            return RoomEstimate('unknown', 'unknown', False, position.reason)
        region = region_at(position.x, position.y, boundary_margin_m)
        semantic = self.rooms.lookup(position.map_id, region, epoch=position.epoch)
        reason = 'NEAR_BOUNDARY_OR_OUTSIDE_REGIONS' if region == 'unknown' else ''
        return RoomEstimate(region, semantic, region != 'unknown', reason)

    def set_room_semantics(self, labels):
        """Store VLM observations as {'north_room': 'classroom', ...} for this map."""
        position = self.get_position()
        if not position.valid:
            raise RuntimeError(
                'room observations require valid localization: ' + position.reason
            )
        self.rooms.update(position.map_id, labels, epoch=position.epoch)

    def clear_room_semantics(self):
        """Call after rearranging a practice scenario within the same map session."""
        self.rooms.clear()

    def get_navigation_state(self) -> dict:
        payload, received = self._state('navigation')
        snapshot = dict(payload)
        snapshot['fresh'] = received is not None and time.monotonic() - received <= 3.0
        with self._state_lock:
            snapshot['requested_id'] = self._active_id
            if self._last_result is not None:
                snapshot['client_state'] = self._last_result.state
                snapshot['client_reason'] = self._last_result.reason
        return snapshot

    def _stop_owned_goal(self, goal_id):
        if goal_id and self._state('navigation')[0].get('id') == goal_id:
            self.node.stop()

    def cancel_navigation(self):
        self._cancel_event.set()
        with self._state_lock:
            goal_id = self._active_id
            self._state_lock.notify_all()
        self._cancel(goal_id)

    def go_to_landmark(
        self, landmark: LandmarkId | str, *, yaw=None, timeout=None, inside_goal=None
    ) -> NavigationResult:
        """Execute one owned, bounded room/corridor route to a published target."""
        target = get_landmark(landmark)
        goal = target.navigation_xy if inside_goal is None else finite_goal(inside_goal)
        yaw = target.yaw if yaw is None else yaw
        deadline = self._navigation_deadline(yaw, timeout)
        self._begin_request()
        legs = []
        result = NavigationResult('FAILED', 'ROUTE_NOT_STARTED', None, goal, None, None, None)
        try:
            ready_deadline = min(deadline, time.monotonic() +
                self.node.get_parameter('ready_timeout_sec').value)
            self._wait_ready(*goal, ready_deadline)
            position = self.get_position()
            while not position.valid and time.monotonic() < ready_deadline:
                self._check_running()
                self._wait_tick()
                position = self.get_position()
            if not position.valid:
                raise RuntimeError('ROUTE_POSITION_UNAVAILABLE: ' + position.reason)
            initial_epoch, initial_map = position.epoch, position.map_id
            respawns = self._respawn_count()
            waypoints = plan_landmark_route(
                (position.x, position.y), target.id,
                inside_goal=goal if inside_goal is not None else None,
            )
            self.node.log('[landmark route] ' + json.dumps([
                dict(stage=w.stage, xy=w.xy) for w in waypoints]))
            for index, waypoint in enumerate(waypoints):
                self._check_running()
                if self._respawn_count() != respawns:
                    raise RuntimeError('LANDMARK_ROUTE_INTERRUPTED_BY_RESPAWN')
                if (self._state('localization')[0].get('epoch') != initial_epoch
                        or self._state('localization')[0].get('map_id') != initial_map):
                    raise RuntimeError('LANDMARK_ROUTE_LOCALIZATION_CHANGED')
                result = self._go_to_point(*waypoint.xy,
                    yaw if index == len(waypoints) - 1 else None, deadline,
                    allow_respawn_retry=False)
                observed = self.get_position()
                until = min(deadline, time.monotonic() + 2.0)
                if result.succeeded and not observed.valid:
                    self.node.log(f'[landmark] {waypoint.stage} waiting for pose: {observed.reason}')
                while result.succeeded and not observed.valid and time.monotonic() < until:
                    self._check_running()
                    if self._respawn_count() != respawns:
                        raise RuntimeError('LANDMARK_ROUTE_INTERRUPTED_BY_RESPAWN')
                    if (observed.epoch not in (None, initial_epoch)
                            or observed.map_id not in (None, initial_map)):
                        raise RuntimeError('LANDMARK_ROUTE_LOCALIZATION_CHANGED')
                    self._wait_tick()
                    observed = self.get_position()
                if result.succeeded and self._respawn_count() != respawns:
                    raise RuntimeError('LANDMARK_ROUTE_INTERRUPTED_BY_RESPAWN')
                region = 'unknown'
                if observed.valid:
                    try:
                        region = start_region(observed.x, observed.y)
                    except ValueError:
                        pass
                leg = dict(stage=waypoint.stage, goal_world=waypoint.xy,
                    goal_id=result.goal_id, state=result.state, reason=result.reason,
                    region=region, position=(observed.x, observed.y),
                    expected_region=waypoint.expected_region)
                legs.append(leg)
                self.node.log('[landmark leg] ' + json.dumps(leg))
                if not result.succeeded:
                    result = replace(result, reason=waypoint.stage + ': ' + result.reason)
                    break
                if (not observed.valid or observed.epoch != initial_epoch
                        or observed.map_id != initial_map):
                    raise RuntimeError('LANDMARK_ROUTE_POSITION_OR_SESSION_CHANGED')
                if waypoint.expected_region and region != waypoint.expected_region:
                    raise RuntimeError('ROUTE_REGION_NOT_CONFIRMED: ' + waypoint.stage)
            result = replace(result, goal_world=goal,
                goal_map=result.goal_map if legs and legs[-1]['stage'] in ('landmark', 'room_goal') else None,
                route=tuple(legs))
        except (RuntimeError, TimeoutError, ValueError) as exc:
            state = ('CANCELED' if isinstance(exc, NavigationCanceled) else
                     'TIMED_OUT' if isinstance(exc, TimeoutError) else 'FAILED')
            result = replace(result, state=state, reason=str(exc), goal_world=goal,
                             goal_map=None, route=tuple(legs))
        finally:
            with self._state_lock:
                self._last_result = result
            self._move_lock.release()
        return result

    def go_to_entrance(
        self, region: Region | str, *, yaw=None, timeout=None, inside_goal=None
    ) -> NavigationResult:
        """Reach a physical doorway via the shared room/corridor route."""
        return self.go_to_landmark(
            get_entrance(region).id, yaw=yaw, timeout=timeout, inside_goal=inside_goal,
        )

    def _navigation_deadline(self, yaw, timeout):
        if yaw is not None and (type(yaw) not in (int, float) or not math.isfinite(yaw)):
            raise ValueError('yaw must be finite radians or None')
        limit = self.node.get_parameter('mission_timeout_sec').value if timeout is None else timeout
        if type(limit) not in (int, float) or not math.isfinite(limit) or limit <= 0:
            raise ValueError('timeout must be finite and positive')
        return time.monotonic() + limit

    def _begin_request(self):
        if not self._move_lock.acquire(blocking=False):
            raise RuntimeError('this client already has a navigation request')
        self._cancel_event.clear()
        with self._state_lock:
            self._last_result = None

    def go_to(self, x, y, yaw=None, timeout=None, *, observation_session=None) -> NavigationResult:
        """Move to world XY, optionally bound to the (epoch, map_id) of a sensor observation."""
        gx, gy = finite_goal([x, y])
        deadline = self._navigation_deadline(yaw, timeout)
        self._begin_request()
        try:
            return self._go_to_point(
                gx, gy, yaw, deadline, allow_respawn_retry=observation_session is None,
                observation_session=observation_session,
            )
        finally:
            self._move_lock.release()

    def _go_to_point(self, gx, gy, yaw, deadline, allow_respawn_retry=True,
                     observation_session=None):
        goal_id = goal_map = epoch = map_id = None
        result = None
        self._requested_yaw = yaw
        with self._state_lock:
            self._last_result = None
        try:
            previous_epoch = None
            recoveries = 0
            while time.monotonic() < deadline:
                observed = self._respawn_count()
                self._ready_map_id = None
                goal_map, epoch = self._wait_ready(
                    gx,
                    gy,
                    min(
                        deadline,
                        time.monotonic()
                        + self.node.get_parameter('ready_timeout_sec').value,
                    ),
                    previous_epoch,
                )
                if self._respawn_count() != observed:
                    if not allow_respawn_retry:
                        raise RuntimeError('LANDMARK_ROUTE_INTERRUPTED_BY_RESPAWN')
                    continue
                map_id = self._ready_map_id or self._state('localization')[0].get('map_id')
                if observation_session is not None and (epoch, map_id) != observation_session:
                    raise RuntimeError('navigation observation is from an old localization session')
                goal_id = uuid.uuid4().hex
                with self._state_lock:
                    self._active_id = goal_id
                self.node.log(
                    f'[navigation] world goal ({gx:.3f},{gy:.3f}), map goal {goal_map}; request {goal_id}'
                )
                try:
                    self._drive(goal_id, goal_map, epoch, observed, deadline, map_id)
                    result = NavigationResult(
                        'SUCCEEDED',
                        'POSITION_AND_STOP_CONFIRMED',
                        goal_id,
                        (gx, gy),
                        goal_map,
                        epoch,
                        map_id,
                    )
                    break
                except NavigationCanceled:
                    raise
                except (RuntimeError, TimeoutError):
                    self._cancel(goal_id)
                    self._stop_owned_goal(goal_id)
                    grace = min(deadline, time.monotonic() + 1.0)
                    while (
                        self._respawn_count() == observed and time.monotonic() < grace
                    ):
                        self._check_running()
                        self._wait_tick()
                    if self._respawn_count() == observed or recoveries >= 2:
                        raise
                    if not allow_respawn_retry:
                        raise RuntimeError('LANDMARK_ROUTE_INTERRUPTED_BY_RESPAWN')
                    recoveries += 1
                    previous_epoch = epoch
                    self.node.log(
                        '[navigation] public respawn: waiting for localization, then replanning'
                    )
            else:
                raise TimeoutError('navigation exceeded its timeout')
        except (RuntimeError, TimeoutError) as exc:
            if isinstance(exc, NavigationCanceled):
                state = 'CANCELED'
            elif isinstance(exc, TimeoutError):
                state = 'TIMED_OUT'
            else:
                state = 'FAILED'
            result = NavigationResult(
                state, str(exc), goal_id, (gx, gy), goal_map, epoch, map_id
            )
        finally:
            try:
                self._cancel(goal_id)
                self._stop_owned_goal(goal_id)
            finally:
                with self._state_lock:
                    self._active_id = None
                    self._last_result = result
        return result
