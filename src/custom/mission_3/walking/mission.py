"""Walk the inside links of the cliff course using 3D LiDAR and LiDAR odometry."""

from collections import deque
from dataclasses import dataclass
import json
import math
import time

import numpy as np

from custom.common.landmarks import REGION_BOUNDS, ROOM_SLOTS, LandmarkId, Region, get_landmark
from custom.common.regions import region_at
from custom.common.navigation_client import NavigationClient
from haic_navigation.geometry import matrix_pose, se2_matrix
from haic_sensors.core import read_xyz
from custom.common.walking.mission import WalkingMission as Mission
from mission_api import DONE, FAIL, MissionResult

from .floor_map import BANKS, BANK_WIDTH, EAST_LINK, WEST_LINK, FloorMap

STRAIGHT_SPEED = .45
TURN_SPEED = .70
# Keep 22.5 cm between the estimated centre and the nominal edge of a 1.15 m bank.
BANK_RECOVERY_LIMIT = BANK_WIDTH / 2 - .225
CONTROL_INTERVAL = .05
# Interior faces of the two public end walls, each 8 cm thick.
END_WALLS = (10.54, 20.96)
SIDE_WALLS = {WEST_LINK: 5.54, EAST_LINK: 12.96}


def wrap(angle):
    return math.remainder(angle, math.tau)


def stamp_seconds(stamp):
    return stamp.sec + stamp.nanosec * 1e-9


def rotation(yaw):
    c, s = math.cos(yaw), math.sin(yaw)
    return np.array(((c, -s), (s, c)))


@dataclass
class Reading:
    xy: np.ndarray
    yaw: float
    stamp: float
    obstacles: np.ndarray


class LidarCourse:
    def __init__(self, mission, navigation):
        from rclpy.qos import qos_profile_sensor_data
        from sensor_msgs.msg import PointCloud2
        from std_msgs.msg import String

        self.mission = mission
        self.navigation = navigation
        self.tf = mission._tf()
        self.status = None
        self.cloud = None
        self.floor = FloorMap()
        self.world_from_odom = None
        self.epoch = None
        self.last_cloud = -1.
        self.obstacles = np.empty((0, 2))
        self.cloud_stamp = -1.
        self.wall_north_shift = None
        self.wall_shifts = deque(maxlen=4)
        self.tracked_wall_axis = None
        self.tracked_side_wall = None
        mission.create_subscription(PointCloud2, "/haic/lidar/points_level", self._receive_cloud,
                                    qos_profile_sensor_data, callback_group=mission._api_group)
        mission.create_subscription(String, "/haic/odometry_status", self._receive_status,
                                    10, callback_group=mission._api_group)

    def _receive_cloud(self, message):
        self.cloud = message, time.monotonic()

    def _receive_status(self, message):
        try:
            value = json.loads(message.data)
        except (ValueError, TypeError):
            return
        if isinstance(value, dict):
            self.status = value, time.monotonic()

    @staticmethod
    def _transform(message):
        t = message.transform.translation
        q = message.transform.rotation
        yaw = math.atan2(2. * (q.w * q.z + q.x * q.y), 1. - 2. * (q.y**2 + q.z**2))
        return se2_matrix((t.x, t.y, yaw))

    def now(self):
        return self.mission.get_clock().now().nanoseconds * 1e-9

    def anchor(self, position):
        from rclpy.time import Time
        from tf2_ros import TransformException

        deadline = time.monotonic() + 4.
        stamp = Time(nanoseconds=round(position.stamp_sim_sec * 1e9))
        while time.monotonic() < deadline and self.mission.context.ok():
            try:
                odom = self.tf.lookup_transform("odom", "pelvis", stamp)
            except TransformException:
                time.sleep(CONTROL_INTERVAL)
                continue
            world = se2_matrix((position.x, position.y, position.yaw))
            self.world_from_odom = world @ np.linalg.inv(self._transform(odom))
            self.epoch = position.epoch
            return
        raise RuntimeError("course_anchor_has_no_matching_lidar_odometry")

    def _reading(self):
        from rclpy.time import Time
        from tf2_ros import TransformException

        if self.status is None or self.cloud is None:
            return None
        status, received = self.status
        now = self.now()
        if status.get("epoch") != self.epoch:
            raise RuntimeError("course_lidar_odometry_epoch_changed")
        status_stamp = status.get("stamp_sim_sec")
        if (status.get("ready") is not True or not isinstance(status_stamp, (int, float))
                or not -.05 <= now - status_stamp <= .45 or time.monotonic() - received > 1.):
            return None
        nav = self.navigation.get_navigation_state()
        if nav.get("state") == "ACTIVE" or nav.get("requested_id"):
            raise RuntimeError("walking_command_conflicts_with_navigation")
        message, received = self.cloud
        cloud_stamp = stamp_seconds(message.header.stamp)
        if (message.header.frame_id != "haic_lidar_level"
                or time.monotonic() - received > .50 or not -.05 <= now - cloud_stamp <= .35):
            return None
        try:
            pose = self.tf.lookup_transform("odom", "pelvis", Time())
            pose_stamp = stamp_seconds(pose.header.stamp)
            if not -.05 <= now - pose_stamp <= .35:
                return None
            if cloud_stamp > self.last_cloud:
                frame = self.tf.lookup_transform("odom", message.header.frame_id,
                                                 Time.from_msg(message.header.stamp))
                self._observe_cloud(message, self.world_from_odom @ self._transform(frame), cloud_stamp)
        except (TransformException, ValueError):
            return None
        if now - self.cloud_stamp > .35:
            return None
        x, y, yaw = matrix_pose(self.world_from_odom @ self._transform(pose))
        return Reading(np.array((x, y)), yaw, pose_stamp, self.obstacles)

    def _observe_cloud(self, message, world_from_cloud, stamp):
        points = read_xyz(message)
        self.last_cloud = stamp
        origin = world_from_cloud[:2, 2]
        facing = world_from_cloud[:2, :2]
        if 5.2 <= origin[0] <= 13.25 and 10.4 <= origin[1] <= 20.9:
            self.floor.observe(points, facing, origin, stamp)
        floor_z = float(np.median(self.floor.heights)) if self.floor.heights else -1.35
        height = points[:, 2] - floor_z
        mask = ((height >= .13) & (height <= 1.05)
                & (np.hypot(points[:, 0], points[:, 1]) >= .29))
        self.obstacles = points[mask, :2] @ facing.T + origin
        self.wall_north_shift = self._wall_shift(1, END_WALLS, (6.25, 12.25))
        self.cloud_stamp = stamp
        axis = self.tracked_wall_axis
        if axis is None:
            return
        shift = self.wall_north_shift if axis == 1 else self._wall_shift(
            0, (self.tracked_side_wall,), (10.9, 20.6))
        if shift is None:
            self.wall_shifts.clear()
            return
        self.wall_shifts.append(shift)
        if len(self.wall_shifts) == 4 and np.ptp(self.wall_shifts) <= .08:
            delta = float(np.clip(.30 * np.median(self.wall_shifts), -.018, .018))
            self._shift_origin(axis, delta)
            self.wall_shifts = deque((shift - delta for shift in self.wall_shifts), maxlen=4)

    def _wall_shift(self, axis, walls, span):
        normal = self.obstacles[:, axis]
        tangent = self.obstacles[:, 1 - axis]
        central = (tangent >= span[0]) & (tangent <= span[1])
        corrections = []
        for wall in walls:
            close = central & (abs(normal - wall) < .28)
            candidates = normal[close]
            if len(candidates) < 24:
                continue
            inliers = abs(candidates - np.median(candidates)) <= .045
            if np.count_nonzero(inliers) >= 24 and np.ptp(tangent[close][inliers]) >= 1.25:
                corrections.append(wall - float(np.median(candidates[inliers])))
        if not corrections or np.ptp(corrections) > .09:
            return None
        return float(np.median(corrections))

    def _shift_origin(self, axis, delta):
        self.world_from_odom[axis, 2] += delta
        self.obstacles[:, axis] += delta
        self.floor.shift_origin(axis, delta)

    def align_room_north(self):
        """Refresh axial registration on the public walls before crossing a bank."""
        shifts = []
        last = -1.
        deadline = time.monotonic() + 1.5
        while time.monotonic() < deadline and len(shifts) < 4:
            self.wait_pose()
            if self.cloud_stamp > last:
                last = self.cloud_stamp
                if self.wall_north_shift is not None:
                    shifts.append(self.wall_north_shift)
            time.sleep(CONTROL_INTERVAL)
        if len(shifts) < 3 or np.ptp(shifts) > .07:
            return
        delta = float(np.median(shifts))
        self._shift_origin(1, delta)
        if abs(delta) >= .025:
            self.mission.log(f"[mission 3 map] corrected north position {delta:+.3f} m from end walls")

    def wait_pose(self, seconds=7.5):
        deadline = time.monotonic() + seconds
        while time.monotonic() < deadline and self.mission.context.ok():
            reading = self._reading()
            if reading is not None:
                return reading
            self.mission.stop()
            time.sleep(CONTROL_INTERVAL)
        raise TimeoutError("course_lidar_pose_unavailable")

    def turn(self, yaw):
        start = self.wait_pose()
        deadline = time.monotonic() + 135.
        settled = None
        try:
            while self.mission.context.ok() and time.monotonic() < deadline:
                pose = self.wait_pose()
                if pose.stamp - start.stamp >= 18.:
                    break
                error = wrap(yaw - pose.yaw)
                if abs(error) < .06:
                    self.mission.stop()
                    if settled is None:
                        settled = pose.stamp
                    elif pose.stamp - settled >= .22:
                        return
                else:
                    settled = None
                    speed = max(.14, min(TURN_SPEED, 1.4 * abs(error)))
                    hold = rotation(-pose.yaw) @ (start.xy - pose.xy)
                    vx, vy = np.clip(.9 * hold, -.065, .065)
                    self.mission.cmd_vel(vx=float(vx), vy=float(vy), wz=math.copysign(speed, error))
                time.sleep(CONTROL_INTERVAL)
        finally:
            self.mission.stop()
        raise TimeoutError("course_turn_did_not_settle")

    def walk(self, target, yaw, speed, *, lane_error=.20, side_wall=None, across_bank=False):
        target = np.asarray(target)
        forward = rotation(yaw)[:, 0]
        left = rotation(yaw)[:, 1]
        self.turn(yaw)
        start = self.wait_pose()
        original = float((target - start.xy) @ forward)
        if original <= .04:
            if original < -.16:
                raise RuntimeError("walk_started_past_waypoint")
            return
        travel_time = 20. + 5. * original
        deadline = time.monotonic() + 7.5 * travel_time
        peak = 0.
        settled = None
        blocked_at = None
        correcting_since = None
        previous_stamp = start.stamp
        speed_command = 0.
        if side_wall is not None:
            self.tracked_side_wall = side_wall
            self.tracked_wall_axis = 0
        elif abs(forward[0]) > .99 and BANKS[-1][0] < target[1] < BANKS[0][1]:
            self.tracked_wall_axis = 1
        self.wall_shifts.clear()
        try:
            while self.mission.context.ok() and time.monotonic() < deadline:
                pose = self.wait_pose()
                if pose.stamp - start.stamp >= travel_time:
                    break
                delta = target - pose.xy
                remaining = float(delta @ forward)
                lateral = float(delta @ left)
                heading = wrap(yaw - pose.yaw)
                # The existing slow lateral feedback can recover a moderate drift.
                # Keep the original tolerance at turns, links and the final stop.
                if abs(lateral) <= lane_error:
                    correcting_since = None
                elif correcting_since is None:
                    correcting_since = pose.stamp
                correcting = (across_bank and remaining > .30
                              and abs(lateral) <= BANK_RECOVERY_LIMIT
                              and correcting_since is not None
                              and pose.stamp - correcting_since < 3.)
                if (remaining < -.22 or abs(heading) > .28
                        or (abs(lateral) > lane_error and not correcting)):
                    raise RuntimeError(f"left_walking_strip ({remaining:.2f} m left, {lateral:.2f} m off)")
                if remaining <= .065:
                    self.mission.stop()
                    if settled is None:
                        settled = pose.stamp
                    elif pose.stamp - settled >= .40:
                        self.mission.log(f"[mission 3 walk] reached {target.round(2).tolist()} "
                                         f"at {pose.xy.round(2).tolist()}, peak command {peak:.2f} m/s")
                        return
                else:
                    settled = None
                    obstacles = (pose.obstacles - pose.xy) @ rotation(yaw)
                    reach = min(remaining + .16, .30 + .46 * speed_command)
                    blocked = np.any((obstacles[:, 0] > .08) & (obstacles[:, 0] < reach)
                                     & (abs(obstacles[:, 1]) < .25))
                    if blocked:
                        self.mission.stop()
                        speed_command = 0.
                        blocked_at = time.monotonic() if blocked_at is None else blocked_at
                        if time.monotonic() - blocked_at >= 1.5:
                            raise RuntimeError("obstacle_in_lidar_walking_corridor")
                    else:
                        blocked_at = None
                        desired = min(speed, max(.115, .88 * remaining))
                        if abs(lateral) > .065:
                            desired = min(desired, .24)
                        interval = max(0., min(.15, pose.stamp - previous_stamp))
                        speed_command = min(desired, max(.115, speed_command + .8 * interval))
                        velocity = rotation(heading) @ np.array(
                            (speed_command, float(np.clip(lateral * 1.45, -.12, .12))))
                        self.mission.cmd_vel(vx=float(velocity[0]), vy=float(velocity[1]), wz=1.6 * heading)
                        peak = max(peak, float(velocity[0]))
                previous_stamp = pose.stamp
                time.sleep(CONTROL_INTERVAL)
        finally:
            self.tracked_wall_axis = None
            self.mission.stop()
        raise TimeoutError("course_waypoint_not_reached")

    def bank_center(self, index):
        if index in (0, len(BANKS) - 1):
            edges = BANKS[index]
            source = "fixed end bank"
        else:
            source = "LiDAR"
            deadline = time.monotonic() + 3.
            edges = self.floor.bank_edges(index)
            while edges is None and time.monotonic() < deadline:
                self.wait_pose()
                edges = self.floor.bank_edges(index)
                time.sleep(CONTROL_INTERVAL)
            if edges is None:
                edges = self.floor.bank_edges(index, scan_age=6.)
            if edges is None:
                raise RuntimeError(f"course_bank_{index}_edges_not_observed")
        middle = (edges[0] + edges[1]) / 2.
        self.mission.log(f"[mission 3 map] bank {index} edges {edges[0]:.3f} to {edges[1]:.3f} m "
                         f"({source}), center {middle:.3f} m")
        return middle

    def traverse(self, entrance, exit_door):
        direction = math.pi
        row_y = self.bank_center(0)
        self.walk((EAST_LINK, row_y), direction, .22,
                  lane_error=.24 + abs(row_y - entrance.y))
        self.align_room_north()
        for bank in range(5):
            link_x = WEST_LINK if bank % 2 == 0 else EAST_LINK
            self.walk((link_x, row_y), direction, STRAIGHT_SPEED, lane_error=.18, across_bank=True)
            self.align_room_north()
            row_y = self.bank_center(bank + 1)
            self.walk((link_x, row_y), -math.pi / 2, .30, side_wall=SIDE_WALLS[link_x])
            self.align_room_north()
            y_error = row_y - self.wait_pose().xy[1]
            if abs(y_error) > .08:
                yaw = math.copysign(math.pi / 2, y_error)
                self.walk((link_x, row_y), yaw, .20, side_wall=SIDE_WALLS[link_x])
            direction = 0. if direction == math.pi else math.pi
        self.walk((EAST_LINK, row_y), 0., STRAIGHT_SPEED, across_bank=True)
        self.walk((exit_door.x + .58, exit_door.y), 0., .22, lane_error=.22)


def approach_entrance(navigation, entrance, context):
    """Allow a side-on approach to settle away from the outer wall."""
    deadline = time.monotonic() + 300.
    ready_by = time.monotonic() + 112.5
    pose = navigation.get_position()
    while not pose.valid:
        if not context.ok() or time.monotonic() >= ready_by:
            raise RuntimeError("course_approach_pose_unavailable")
        time.sleep(CONTROL_INTERVAL)
        pose = navigation.get_position()

    target = (entrance.x + .85, entrance.y)
    # Preserve direct approaches from the corridor, cone room and nearby rooms.
    # A long approach along the corridor ends almost perpendicular to the door.
    if (region_at(pose.x, pose.y) not in ROOM_SLOTS
            or abs(pose.y - entrance.y) <= abs(pose.x - target[0])):
        return navigation.go_to(*target, yaw=math.pi, timeout=deadline - time.monotonic())

    x0, x1, _, _ = REGION_BOUNDS[Region.CORRIDOR]
    session = (pose.epoch, pose.map_id)
    stage = navigation.go_to((x0 + x1) / 2, entrance.y,
                             timeout=deadline - time.monotonic(), observation_session=session)
    if not stage.succeeded:
        return stage
    reached = navigation.get_position()
    if (not reached.valid or (reached.epoch, reached.map_id) != session
            or region_at(reached.x, reached.y) != Region.CORRIDOR.value
            or abs(reached.y - entrance.y) > .24):
        raise RuntimeError("course_staging_pose_not_confirmed")
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        raise TimeoutError("course_approach_timeout")
    return navigation.go_to(*target, yaw=math.pi, timeout=remaining, observation_session=session)


class Mission3(Mission):
    MISSION = 3

    def _wait_for_reset(self, navigation, before, old_epoch, since):
        """Keep a late fall from resetting the next mission mid-stride."""
        start = self.get_clock().now().nanoseconds
        deadline = time.monotonic() + 16.
        # A lost scan is not a fall. The simulator waits five simulated seconds.
        while self.context.ok() and navigation._respawn_count() == before:
            if (self.get_clock().now().nanoseconds - start >= 8_000_000_000
                    or time.monotonic() >= deadline):
                return "no respawn observed"
            time.sleep(CONTROL_INTERVAL)

        # The event and the new odometry session may arrive in either order.
        deadline = time.monotonic() + 45.
        count = navigation._respawn_count()
        while self.context.ok() and time.monotonic() < deadline:
            observed = navigation._respawn_count()
            if observed != count:
                # Match the newest event even if odometry was delivered first.
                count = observed
                since = self.get_clock().now().nanoseconds * 1e-9 - 1.
            status, _ = navigation._state("odometry")
            pose = navigation.get_position()
            reset_at = status.get("epoch_start_sim_sec")
            if (count > before and pose.valid and pose.map_id and pose.epoch
                    and type(reset_at) in (int, float) and math.isfinite(reset_at)
                    and since <= reset_at
                    and pose.epoch != old_epoch and status.get("ready") is True
                    and status.get("epoch") == pose.epoch
                    and status.get("epoch_reason") == "RESPAWN_NEW_ODOM_EPOCH"
                    and count == navigation._respawn_count()):
                return "respawn confirmed, new position ready"
            time.sleep(CONTROL_INTERVAL)
        return "reset wait interrupted" if not self.context.ok() else "position recovery timed out"

    def run(self):
        entrance = get_landmark(LandmarkId.CLIFF_ENTRANCE)
        exit_door = get_landmark(LandmarkId.CLIFF_EXIT)
        self.begin_mission(3)
        self.stop()
        navigation = NavigationClient(self)
        since = self.get_clock().now().nanoseconds * 1e-9
        before = navigation._respawn_count()
        entry_epoch = None
        course = LidarCourse(self, navigation)
        try:
            result = approach_entrance(navigation, entrance, self.context)
            if not result.succeeded:
                raise RuntimeError(result.reason)
            before_entry = navigation._respawn_count()
            position = navigation.get_position()
            if (not position.valid or position.x < entrance.x + .30
                    or abs(position.y - entrance.y) > .24):
                raise RuntimeError("course_entrance_pose_not_confirmed")
            # Approach navigation can already have recovered from an earlier reset.
            before = before_entry
            entry_epoch = position.epoch
            course.anchor(position)
            course.traverse(entrance, exit_door)
            if navigation._respawn_count() != before:
                raise RuntimeError("course_interrupted_by_respawn")
            return MissionResult(3, DONE, "walked_through_cliff_course")
        except (RuntimeError, TimeoutError, ValueError, OSError) as error:
            self.stop()
            self.log(f"[mission 3 walk] {error}")
            if self.context.ok() and (entry_epoch is not None
                                      or navigation._respawn_count() > before
                                      or not navigation.get_position().valid):
                outcome = self._wait_for_reset(navigation, before, entry_epoch, since)
                self.log(f"[mission 3 walk] {outcome}")
            return MissionResult(3, FAIL, str(error))
        finally:
            self.stop()
