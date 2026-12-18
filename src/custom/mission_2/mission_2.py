#!/usr/bin/env python3
"""Find the requested cone and stop in its approach box."""

from __future__ import annotations

import sys
from collections import Counter, deque
from math import cos, dist, isfinite, pi, remainder
from pathlib import Path
from statistics import median
from threading import Lock
from time import monotonic, sleep

import numpy as np
from rclpy.qos import qos_profile_sensor_data
from rclpy.time import Time
from sensor_msgs.msg import CameraInfo, Image
from tf2_ros import TransformException

SRC_ROOT = Path(__file__).resolve().parents[2]
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from custom.common.landmarks import DOOR_GEOMETRY, REGION_BOUNDS, Region, get_entrance
from custom.common.navigation_client import NavigationClient
from custom.common.regions import region_at
from custom.common.landmark_routes import plan_landmark_route, start_region
from custom.mission_2.cone_perception import COLORS, cone_candidates, cone_position, floor_z_from_depth
from custom.common.walking.mission import WalkingMission as Mission
from mission_api import FAIL, MissionResult, run_standalone


CAMERA_BUFFER_SIZE = 16
CAMERA_MAX_AGE_NS = 1_200_000_000
RGBD_MAX_SKEW_NS = 120_000_000
RGBD_PAIR_WAIT_NS = 180_000_000
EMPTY_VIEW_FRAMES = 8
SEARCH_HEADINGS = (pi / 2, pi / 2 - 0.55, pi / 2 + 0.55)


def aligned_entry(pose, entrance):
    if not getattr(pose, "valid", False) or not (pose.epoch and pose.map_id):
        return None
    values = [getattr(pose, name, None) for name in ("x", "y", "yaw")]
    if any(v is None or not isfinite(v) for v in values):
        return None
    x, y, yaw = values
    approach = entrance.y - y
    lateral = x - entrance.x
    heading = abs(remainder(yaw - pi / 2, 2 * pi))
    near = 0.85 <= approach < 2.5 and abs(lateral) <= 0.16 and heading <= 0.12
    if not near:
        return None
    # Aim through the centre line. The bounded 4 cm term compensates for
    # lateral drift observed in the offline walk, not a change in clearance.
    offset = max(-0.08, min(0.12, 0.04 - lateral * 1.20 / approach))
    return (entrance.x + offset, entrance.y + 1.20)


def _stamp(message):
    stamp = message.header.stamp
    return stamp.sec * 1_000_000_000 + stamp.nanosec


def _image(message, dtype, channels):
    return np.ndarray(
        (message.height, message.width, channels),
        dtype=dtype,
        buffer=bytes(message.data),
        strides=(message.step, channels * dtype.itemsize, dtype.itemsize),
    )


def _camera_is_still(first, second):
    delta = dist(
        (first.translation.x, first.translation.y, first.translation.z),
        (second.translation.x, second.translation.y, second.translation.z),
    )
    a, b = first.rotation, second.rotation
    dot = abs(a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w)
    return delta <= 0.025 and dot >= cos(pi / 180)


class Mission2(Mission):
    MISSION = 2

    def __init__(self) -> None:
        super().__init__()
        from std_msgs.msg import Empty
        self._steady = self.create_publisher(Empty, "/haic/walk/steady_view", 1)
        self._view_request = Empty()
        self._maintain_balance = False
        self.create_timer(.1, self._refresh_balance, callback_group=self._api_group)
        self.navigation = NavigationClient(self)
        self._camera_lock = Lock()
        self._floor_heights = deque(maxlen=12)
        self._camera = {
            name: deque(maxlen=CAMERA_BUFFER_SIZE) for name in ("color", "depth", "info")
        }
        for name, suffix, message_type in (
            ("color", "color/image_raw", Image),
            ("depth", "depth/image_raw", Image),
            ("info", "camera_info", CameraInfo),
        ):
            self.create_subscription(
                message_type, f"/camera/{suffix}",
                lambda message, channel=name: self._remember(channel, message),
                qos_profile_sensor_data, callback_group=self._api_group,
            )

    def _refresh_balance(self):
        if self._maintain_balance:
            self._steady.publish(self._view_request)

    def _remember(self, channel, message):
        with self._camera_lock:
            self._camera[channel].append(message)

    def _observe(self, color, after_stamp, session, timeout=15.0):
        start = monotonic()
        deadline = start + 3 * timeout
        counts = Counter()
        observations = deque(maxlen=8)
        estimate = None
        while self.context.ok() and monotonic() < deadline:
            if monotonic() - start >= timeout and not observations and counts["valid_frames"] >= 3:
                break
            position = self.navigation.get_position()
            if position.valid and (position.epoch, position.map_id) != session:
                raise RuntimeError("localization changed during cone search")
            if position.valid:
                observation = self._camera_observation(color, after_stamp, counts, session)
                if observation is not None:
                    after_stamp, xy = observation
                    if xy is not None:
                        observations.append(xy)
                        consistent = [p for p in observations if np.linalg.norm(p - xy) < 0.24]
                        if len(consistent) >= 3:
                            estimate = np.median(consistent, axis=0)
                            break
                    if counts["valid_frames"] >= EMPTY_VIEW_FRAMES and not observations:
                        break
            else:
                counts[f"localization:{position.reason}"] += 1
            sleep(0.06)
        self._maintain_balance = False
        self.log(f"[mission 2] camera {monotonic() - start:.2f}s {dict(counts)}")
        return estimate

    def _lidar_floor(self, stamp, image_time, session):
        if session is None:
            return None
        status = self.navigation.get_navigation_state()
        if not status.get("fresh") or (status.get("epoch"), status.get("map_id")) != session:
            return None
        floor_z, floor_stamp = status.get("floor_map_z_m"), status.get("floor_stamp_sim_sec")
        if not all(type(v) in (int, float) and isfinite(v) for v in (floor_z, floor_stamp)):
            return None
        if abs(stamp * 1e-9 - floor_stamp) > 0.65:
            return None
        try:
            transform = self._tf().lookup_transform("world", "map", image_time).transform
        except TransformException:
            return None
        q = transform.rotation
        if max(abs(q.x), abs(q.y)) > 0.001:
            return None
        return floor_z + transform.translation.z

    def _camera_observation(self, color, after_stamp, counts, session=None):
        with self._camera_lock:
            colors = list(self._camera["color"])
            depths = {_stamp(msg): msg for msg in self._camera["depth"]}
            infos = self._camera["info"]
            info = infos[-1] if infos else None
        if info is None:
            counts["no_camera_info"] += 1
            return None
        if not colors:
            counts["no_rgb_checks"] += 1
            return None
        for rgb in reversed(colors):
            stamp = _stamp(rgb)
            age = self.get_clock().now().nanoseconds - stamp
            frame = rgb.header.frame_id
            if stamp <= after_stamp:
                counts["already_processed_checks"] += 1
                continue
            if age < 0:
                counts["ahead_of_clock_checks"] += 1
                continue
            if age > CAMERA_MAX_AGE_NS:
                counts["stale_rgb_checks"] += 1
                continue
            depth = depths.get(stamp)
            if depth is None and age >= RGBD_PAIR_WAIT_NS:
                closest = min(
                    (candidate for candidate in depths if candidate > after_stamp),
                    key=lambda candidate: abs(candidate - stamp), default=None,
                )
                if closest is not None and abs(closest - stamp) <= RGBD_MAX_SKEW_NS:
                    depth = depths[closest]
            if depth is None:
                counts["unpaired_checks"] += 1
                continue
            if (
                not frame or depth.header.frame_id != frame or info.header.frame_id != frame
                or rgb.encoding != "rgb8" or depth.encoding != "32FC1"
                or (rgb.width, rgb.height) != (depth.width, depth.height)
                or (rgb.width, rgb.height) != (info.width, info.height)
            ):
                counts["invalid_image_checks"] += 1
                continue
            image_time = Time.from_msg(rgb.header.stamp)
            try:
                tf = self._tf().lookup_transform("world", frame, image_time)
                if _stamp(depth) != stamp:
                    depth_tf = self._tf().lookup_transform(
                        "world", frame, Time.from_msg(depth.header.stamp),
                    )
                    if not _camera_is_still(tf.transform, depth_tf.transform):
                        counts["moving_pair_checks"] += 1
                        continue
                    counts["adjacent_pairs"] += 1
            except TransformException:
                counts["missing_transform_checks"] += 1
                continue
            q = tf.transform.rotation
            # World vertical component of the optical forward axis.
            if 1 - 2 * (q.x * q.x + q.y * q.y) > -.08:
                self._maintain_balance = True
                counts["raised_view"] += 1
                return stamp, None
            plane = np.dtype(">f4" if depth.is_bigendian else "<f4")
            try:
                rgb_array = _image(rgb, np.dtype("u1"), 3)
                depth_array = _image(depth, plane, 1)[:, :, 0]
            except (ValueError, TypeError):
                counts["invalid_image_frames"] += 1
                return stamp, None
            k = info.k
            intrinsics = (k[0], k[4], k[2], k[5])
            observed_floor = median(self._floor_heights) if self._floor_heights else None
            floor_z = self._lidar_floor(stamp, image_time, session)
            if floor_z is None:
                floor_z = floor_z_from_depth(depth_array, intrinsics, tf.transform)
            else:
                counts["lidar_floor_frames"] += 1
                if observed_floor is not None and abs(floor_z - observed_floor) > 0.10:
                    self._floor_heights.clear()
                    observed_floor = None
            if floor_z is not None and (
                observed_floor is None or abs(floor_z - observed_floor) <= 0.10
            ):
                self._floor_heights.append(floor_z)
                floor_z = median(self._floor_heights)
            elif len(self._floor_heights) >= 3:
                counts["reused_floor_frames"] += 1
                floor_z = observed_floor
            else:
                counts["missing_floor_frames"] += 1
                return stamp, None
            counts["valid_frames"] += 1
            for points in cone_candidates(rgb_array, depth_array, intrinsics, color):
                counts["color_depth_candidates"] += 1
                xy = cone_position(
                    points, tf.transform, REGION_BOUNDS[Region.CONE_ROOM], floor_z=floor_z,
                    counts=counts, depth=depth_array, intrinsics=intrinsics,
                )
                if xy is not None:
                    counts["cone_frames"] += 1
                    return stamp, xy
            return stamp, None
        return None

    def _entry_pose(self, session=None, *, timeout=3.0):
        deadline = monotonic() + timeout
        while True:
            p = self.navigation.get_position()
            if p.valid and p.epoch and p.map_id and all(
                v is not None and isfinite(v) for v in (p.x, p.y, p.yaw)
            ):
                if getattr(p, "frame", "world") != "world":
                    raise RuntimeError("entry pose is outside world frame")
                if session is not None and (p.epoch, p.map_id) != session:
                    raise RuntimeError("localization changed during entry")
                return p
            if monotonic() >= deadline:
                raise RuntimeError("entry pose unavailable")
            sleep(0.05)

    def _turn_at(self, xy, direction, region, anchor, radius, session, deadline):
        """Retry one stalled stationary turn, never a travel or a safety failure."""
        for attempt in range(2):
            remaining = deadline - monotonic()
            if remaining <= 0:
                raise RuntimeError("turn deadline exceeded")
            result = self.navigation.go_to(
                *xy, yaw=direction, timeout=min(remaining, 80.0), observation_session=session,
            )
            if (result.epoch, result.map_id) != session:
                raise RuntimeError("turn session changed")
            if not result.succeeded:
                if (attempt or result.state != "TIMED_OUT" or not result.reason.startswith(
                        ("settled pose not confirmed", "arrival stalled"))):
                    raise RuntimeError(f"turn: {result.reason}")
                self.log(f"[mission 2] recheck stopped turn: {result.reason}")
            end = self._entry_pose(session)
            current = (end.x, end.y)
            if (start_region(*current) != region or dist(current, anchor) > radius + 1e-9
                    or dist(current, xy) > 0.50 + 1e-9):
                raise RuntimeError("turn left the alignment area")
            if result.succeeded:
                if abs(remainder(direction - end.yaw, 2 * pi)) <= 0.12 + 1e-9:
                    return end
                if attempt:
                    raise RuntimeError("turn heading unconfirmed")
                self.log("[mission 2] recheck turn heading after stop")
            xy = current

    def _enter_room(self, door):
        pose = self._entry_pose(timeout=112.5)
        self._route_epoch = pose.epoch
        session = (pose.epoch, pose.map_id)
        center = (door.x, door.y + 1.20)
        deadline = monotonic() + 750.0
        source = start_region(pose.x, pose.y)
        self.log(f"[mission 2] start {source} {pose}")

        def leg(stage, xy, yaw, region):
            remaining = deadline - monotonic()
            if remaining <= 0:
                raise RuntimeError("room route deadline exceeded")
            result = self.navigation.go_to(
                *xy, yaw=yaw, timeout=remaining, observation_session=session,
            )
            if not result.succeeded:
                raise RuntimeError(f"{stage}: {result.reason}")
            if (result.epoch, result.map_id) != session:
                raise RuntimeError(f"{stage}: route session changed")
            end = self._entry_pose(session)
            if region and start_region(end.x, end.y) != region:
                raise RuntimeError(f"{stage}: unexpected region")
            self.log(f"[mission 2] {stage} -> {(end.x, end.y, end.yaw)}")
            return end

        def align_in_place(pose, anchor, region, radius, direction=SEARCH_HEADINGS[0]):
            # Re-anchor each partial turn at the measured position. Chasing the
            # original pivot during a half-turn can lead to repeated U-turns.
            for _ in range(6):
                gap = remainder(direction - pose.yaw, 2 * pi)
                if abs(gap) <= 0.12:
                    return pose
                yaw = remainder(pose.yaw + max(-0.66, min(0.66, gap)), 2 * pi)
                pose = self._turn_at((pose.x, pose.y), yaw, region, anchor, radius, session, deadline)
                self.log(f"[mission 2] align -> {(pose.x, pose.y, pose.yaw)}")
            if abs(remainder(direction - pose.yaw, 2 * pi)) > 0.12:
                raise RuntimeError("alignment heading unconfirmed")
            return pose

        # Keep the published exits, then use the measured corridor pose.
        if source != Region.CONE_ROOM.value:
            if source == Region.SOCCER_FIELD.value:
                gate = get_entrance(Region.SOCCER_FIELD)
                if (0.60 <= gate.x - pose.x <= 1.25
                        and abs(pose.y - gate.y) < 0.45 and cos(pose.yaw) < -0.5):
                    # Leave space for the half turn; the swing can carry the feet toward a jamb.
                    anchor = (gate.x - 1.65, gate.y)
                    pose = leg("field_turn_area", anchor, None, source)
                    if dist((pose.x, pose.y), anchor) > 0.30:
                        raise RuntimeError("field turn area not reached")
                    pose = align_in_place(pose, anchor, source, 0.50, 0.0)
            crossed = False
            for w in plan_landmark_route((pose.x, pose.y), door.id, inside_goal=center):
                if w.stage in ("exit_room_approach", "exit_to_corridor", "corridor_departure"):
                    pose = leg(w.stage, w.xy, None, w.expected_region)
                    crossed = w.stage == "corridor_departure"
            d = door.y - pose.y
            target = aligned_entry(pose, door)
            if (crossed and target is None and 1.0 <= d < 1.65
                    and abs(pose.x - door.x) <= 0.19):
                # A retreat just to face the entrance can cause a second U-turn.
                # Keep both the corridor check and the measured entry gate.
                door_anchor = (door.x, pose.y)
                for _ in range(6):
                    gap = remainder(SEARCH_HEADINGS[0] - pose.yaw, 2 * pi)
                    if abs(gap) <= 0.12:
                        break
                    heading = pose.yaw + max(-0.66, min(0.66, gap))
                    pose = self._turn_at((pose.x, pose.y), remainder(heading, 2 * pi),
                                         Region.CORRIDOR.value, door_anchor, 0.50, session, deadline)
                    if abs(pose.x - door.x) > 0.30 or door.y - pose.y < 0.85:
                        break
                d = door.y - pose.y
                target = aligned_entry(pose, door)
            # Turning around on the threshold can sweep the body into the jamb.
            width = next(g.width_m for g in DOOR_GEOMETRY if g.landmark == door.id)
            offset = abs(pose.x - door.x)
            # Within one body radius of the sill do not request a U-turn
            # when a forward crossing still fits the swept footprint.
            in_opening = d <= 0.35 and width / 2 - offset >= 0.35 + 0.03 + 0.075
            heading_error = abs(remainder(pose.yaw - pi / 2, 2 * pi))
            near_entry = (0 <= d < 0.85 and (
                (offset <= 0.15 and heading_error <= 0.35)
                or (in_opening and heading_error <= 0.60)
            ))
            if target is None and not near_entry:
                stage = (door.x, door.y - 1.90)
                if d > 3.5 and cos(pose.yaw - SEARCH_HEADINGS[0]) < -0.5:
                    pose = leg("stage", stage, None, Region.CORRIDOR.value)
                    pose = align_in_place(pose, stage, Region.CORRIDOR.value, 0.35)
                else:
                    pose = leg("stage", stage, SEARCH_HEADINGS[0], Region.CORRIDOR.value)
                target = aligned_entry(pose, door)
                if target is None and (abs(pose.x - door.x) > 0.21
                        or abs(remainder(pose.yaw - pi / 2, 2 * pi)) > 0.20
                        or not 1.6 <= door.y - pose.y <= 2.2):
                    raise RuntimeError("door alignment unconfirmed")
            viewpoint = target or center
        else:
            viewpoint = center
            if pose.y > center[1] + 0.55:
                reached = leg("return_to_view", center, None, Region.CONE_ROOM.value)
                if dist((reached.x, reached.y), center) > 0.30:
                    raise RuntimeError("return to observation area unconfirmed")
                align_in_place(reached, center, Region.CONE_ROOM.value, 0.50)
                return center, session
        # Stop translation before steering the camera. Align about the measured
        # resting pose so a lateral step cannot trigger a return to the old pivot.
        end = leg("room", viewpoint, None, Region.CONE_ROOM.value)
        end = align_in_place(end, viewpoint, Region.CONE_ROOM.value, 0.50)
        if region_at(end.x, end.y) != Region.CONE_ROOM.value:
            raise RuntimeError("cone room not confirmed")
        return viewpoint, session

    def _pivot(self, turn, viewpoint, session, direction):
        if (region_at(turn.x, turn.y) != Region.CONE_ROOM.value
                or dist((turn.x, turn.y), viewpoint) > 0.55):
            raise RuntimeError("camera turn outside observation area")
        self._turn_at((turn.x, turn.y), direction, Region.CONE_ROOM.value,
                      viewpoint, 0.55, session, monotonic() + 65.0)

    def _find_and_approach(self, color):
        entrance = get_entrance(Region.CONE_ROOM)
        start = monotonic()
        viewpoint, session = self._enter_room(entrance)
        self.log(f"[mission 2] drive to viewpoint {monotonic() - start:.2f}s")
        self._floor_heights.clear()

        for index, heading in enumerate(SEARCH_HEADINGS):
            if index:
                start = monotonic()
                # Split the side-to-side sweep. Update the pivot after settling.
                headings = (SEARCH_HEADINGS[0], heading) if index == 2 else (heading,)
                for direction in headings:
                    turn = self._entry_pose(session)
                    gap = remainder(direction - turn.yaw, 2 * pi)
                    # If the last turn overshot, avoid chasing the old pivot
                    # as the gait drifts past the position tolerance.
                    if abs(gap) > 0.56:
                        self._pivot(turn, viewpoint, session, turn.yaw + gap / 2)
                        turn = self._entry_pose(session)
                    self._pivot(turn, viewpoint, session, direction)
                self.log(f"[mission 2] camera turn {index} {monotonic() - start:.2f}s")
            xy = self._observe(color, self.get_clock().now().nanoseconds, session)
            if xy is not None:
                break
        else:
            raise RuntimeError(f"could not locate a {color} cone with RGB-D")

        x, y = map(float, xy)
        goal = (x, y - 0.75)
        # The navigator can stop 20 cm short on a straight approach.
        # Aim half that distance deeper, still inside the 50 cm square.
        # Retain the estimated box center as the reported goal.
        straight = index == 0 and abs(x - viewpoint[0]) <= 0.25 and goal[1] - viewpoint[1] >= 1.0
        aim = (x, goal[1] + 0.10) if straight else goal
        self.log(f"[mission 2] cone ({x:.2f}, {y:.2f}); center {goal}; aim {aim}")
        start = monotonic()
        arrival = self.navigation.go_to(
            *aim, yaw=None, timeout=275.0, observation_session=session,
        )
        self.log(f"[mission 2] cone approach {monotonic() - start:.2f}s")
        if (arrival.epoch, arrival.map_id) != session:
            raise RuntimeError("localization changed at cone")
        if not arrival.succeeded:
            raise RuntimeError(f"cone approach: {arrival.reason}")
        return [x, y], list(goal)

    def _recover_after_respawn(self, initial_count):
        self._maintain_balance = False
        self.stop()
        self._floor_heights.clear()
        with self._camera_lock:
            for frames in self._camera.values():
                frames.clear()

        # The public reset and the new odometry epoch can arrive in either order.
        deadline = monotonic() + 112.5
        while self.context.ok() and monotonic() < deadline:
            count = self.navigation._respawn_count()
            if count - initial_count > 2:
                raise RuntimeError("respawn limit exceeded")
            status, _ = self.navigation._state("odometry")
            pose = self.navigation.get_position()
            if (pose.valid and pose.epoch and pose.map_id and pose.epoch != self._route_epoch
                    and status.get("ready") and status.get("epoch") == pose.epoch
                    and status.get("epoch_reason") == "RESPAWN_NEW_ODOM_EPOCH"
                    and count == self.navigation._respawn_count()):
                self.log("[mission 2] respawn confirmed, searching again")
                return count
            sleep(0.05)
        raise RuntimeError("no fresh localization after respawn")

    def run(self) -> MissionResult:
        try:
            initial = attempt = self.navigation._respawn_count()
            self._route_epoch = None
            self.begin_mission(2, timeout=20.0)
            color = self.params["color"] if "color" in self.params else self.m2_color
            if not isinstance(color, str) or color not in COLORS:
                raise ValueError("expected a green, blue, or orange cone")
            self.log(f"[mission 2] target cone: {color}")

            while True:
                try:
                    cone, goal = self._find_and_approach(color)
                except RuntimeError:
                    if self.navigation._respawn_count() == attempt:
                        raise
                else:
                    if self.navigation._respawn_count() == attempt:
                        return self.result(color=color, cone_world=cone, goal_world=goal)
                attempt = self._recover_after_respawn(initial)
        except (RuntimeError, ValueError) as exc:
            self.log(f"[mission 2] {exc}")
            return MissionResult(2, FAIL, str(exc))
        finally:
            self._maintain_balance = False
            self.stop()


if __name__ == "__main__":
    raise SystemExit(run_standalone(Mission2))
