#!/usr/bin/env python3
"""Find the requested cone and stop in its approach box."""

from __future__ import annotations

import sys
from collections import Counter, deque
from math import cos, dist, isfinite, pi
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

from custom.common.landmarks import REGION_BOUNDS, Region, get_entrance
from custom.common.navigation_client import NavigationClient
from custom.mission_2.cone_perception import COLORS, cone_candidates, cone_position, floor_z_from_depth
from mission_api import FAIL, Mission, MissionResult, run_standalone


CAMERA_BUFFER_SIZE = 16
CAMERA_MAX_AGE_NS = 1_200_000_000
RGBD_MAX_SKEW_NS = 120_000_000
RGBD_PAIR_WAIT_NS = 180_000_000
EMPTY_VIEW_FRAMES = 8
SEARCH_HEADINGS = (pi / 2, pi / 2 - 0.55, pi / 2 + 0.55)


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

    def _remember(self, channel, message):
        with self._camera_lock:
            self._camera[channel].append(message)

    def _observe(self, color, after_stamp, session, timeout=6.0):
        start = monotonic()
        deadline = start + timeout
        counts = Counter()
        observations = deque(maxlen=8)
        estimate = None
        while self.context.ok() and monotonic() < deadline:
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
                )
                if xy is not None:
                    counts["cone_frames"] += 1
                    return stamp, xy
            return stamp, None
        return None

    def run(self) -> MissionResult:
        try:
            self.begin_mission(2, timeout=20.0)
            color = self.params["color"] if "color" in self.params else self.m2_color
            if not isinstance(color, str) or color not in COLORS:
                raise ValueError("expected a green, blue, or orange cone")
            self.log(f"[mission 2] target cone: {color}")

            entrance = get_entrance(Region.CONE_ROOM)
            viewpoint = (entrance.x, entrance.y + 1.20)
            start = monotonic()
            view = self.navigation.go_to_entrance(
                Region.CONE_ROOM, yaw=SEARCH_HEADINGS[0], inside_goal=viewpoint,
            )
            self.log(f"[mission 2] drive to viewpoint {monotonic() - start:.2f}s")
            if not view.succeeded:
                raise RuntimeError(f"cone room route: {view.reason}")
            self._floor_heights.clear()
            session = (view.epoch, view.map_id)

            for index, heading in enumerate(SEARCH_HEADINGS):
                if index:
                    start = monotonic()
                    view = self.navigation.go_to(*viewpoint, yaw=heading, timeout=30.0)
                    self.log(f"[mission 2] camera turn {index} {monotonic() - start:.2f}s")
                    if not view.succeeded:
                        raise RuntimeError(f"cone room observation point: {view.reason}")
                if (view.epoch, view.map_id) != session:
                    raise RuntimeError("localization changed between cone views")
                xy = self._observe(color, self.get_clock().now().nanoseconds, session)
                if xy is not None:
                    break
            else:
                raise RuntimeError(f"could not locate a {color} cone with RGB-D")

            x, y = map(float, xy)
            goal = (x, y - 0.75)
            self.log(f"[mission 2] cone ({x:.2f}, {y:.2f}); goal ({goal[0]:.2f}, {goal[1]:.2f})")
            start = monotonic()
            arrival = self.navigation.go_to(
                *goal, yaw=pi / 2, timeout=50.0, observation_session=session,
            )
            self.log(f"[mission 2] cone approach {monotonic() - start:.2f}s")
            if not arrival.succeeded:
                raise RuntimeError(f"cone approach: {arrival.reason}")
            return self.result(color=color, cone_world=[x, y], goal_world=list(goal))
        except (RuntimeError, ValueError) as exc:
            self.log(f"[mission 2] {exc}")
            return MissionResult(2, FAIL, str(exc))
        finally:
            self.stop()


if __name__ == "__main__":
    raise SystemExit(run_standalone(Mission2))
