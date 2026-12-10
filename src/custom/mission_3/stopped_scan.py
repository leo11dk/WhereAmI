"""Sensor-only ROS scan at a stopped G1 pose; never publishes motion commands."""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, replace
import json
import math
import threading
import time

import numpy as np

from .gap_guard import (
    MAX_CORRECTION_AGE_S, MAX_LEAD_IN_AGE_S, Camera, DepthGrid, GateResult, StandStatus,
    decode_depth32, mount_transform,
)

OPTICAL_FRAME = "camera_color_optical_frame"
IMU_FRAME = "imu_in_pelvis"
MAX_SCAN_REGISTRATION_YAW_RAD = math.radians(5)
MAX_TAKEOFF_CORRECTION_M = .08
# Conservative outer corners of the four sole spheres in each ankle-roll frame.
SOLE = np.array([[-.055, -.030, -.035], [-.055, .030, -.035],
                 [.125, -.035, -.035], [.125, .035, -.035]])


def stamp_s(header):
    return header.stamp.sec + header.stamp.nanosec * 1e-9


def in_heading(delta, yaw):
    c, s = math.cos(yaw), math.sin(yaw)
    return np.asarray(delta) @ np.array(((c, -s), (s, c)))


def project_depth_frames(frames, displacement, yaw):
    """Reproject stopped images when the takeoff frame's anchor is refined."""
    c, s = math.cos(yaw), math.sin(yaw)
    frame = np.eye(4)
    frame[:2, :2] = ((c, -s), (s, c))
    frame[:2, 3] = displacement
    grid = DepthGrid()
    projected = []
    for depth, camera, camera_to_ground, stamp in frames:
        item = (depth, camera, frame @ camera_to_ground, stamp)
        grid.add(*item)
        projected.append(item)
    return grid, projected


@dataclass
class DepthSnapshot:
    grid: DepthGrid
    epoch: str
    origin: np.ndarray
    yaw: float
    stance: StandStatus
    stamp: float
    toe: float
    pitch: float
    frames: list[tuple[np.ndarray, Camera, np.ndarray, float]]

    def registered_to(self, takeoff: DepthSnapshot, *, correction_m: float = 0.,
                      correction_from: DepthSnapshot | None = None) -> DepthGrid | None:
        """Allow extra baseline only for a bounded, verified takeoff correction."""
        displacement = in_heading(self.origin - takeoff.origin, takeoff.yaw)
        yaw = math.remainder(self.yaw - takeoff.yaw, math.tau)
        first_stop = takeoff if correction_from is None else correction_from
        if (not 0 <= correction_m <= MAX_TAKEOFF_CORRECTION_M or self.epoch != takeoff.epoch
                or self.epoch != first_stop.epoch or not 0 < first_stop.stamp - self.stamp <= MAX_LEAD_IN_AGE_S
                or not -.34 - correction_m <= displacement[0] <= -.08 or abs(displacement[1]) > .045
                or abs(yaw) > MAX_SCAN_REGISTRATION_YAW_RAD):
            return None
        if correction_from is None:
            if correction_m != 0.:
                return None
        elif not 0 < takeoff.stamp - first_stop.stamp <= MAX_CORRECTION_AGE_S or correction_m == 0.:
            return None
        grid, _ = project_depth_frames(self.frames, displacement, yaw)
        return grid


def matrix(msg):
    t, q = msg.translation, msg.rotation
    quat = np.array([q.x, q.y, q.z, q.w], dtype=float)
    norm = np.linalg.norm(quat)
    p = np.array([t.x, t.y, t.z], dtype=float)
    if not np.isfinite(norm) or norm < 1e-8 or not np.isfinite(p).all():
        raise ValueError("invalid TF")
    x, y, z, w = quat / norm
    mat = np.eye(4)
    mat[:3, :3] = (
        (1 - 2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)),
        (2*(x*y+z*w), 1 - 2*(x*x+z*z), 2*(y*z-x*w)),
        (2*(x*z-y*w), 2*(y*z+x*w), 1 - 2*(x*x+y*y)),
    )
    mat[:3, 3] = p
    return mat


def camera_pitch_in_torso(torso_from_optical: np.ndarray, pitch_deg: float | None):
    """Use TF pitch by default; for a calibrated preview, change rotation only."""
    if pitch_deg is None:
        return torso_from_optical
    if not 0 <= pitch_deg <= 85 or not math.isfinite(pitch_deg):
        raise ValueError("camera pitch must be 0–85 degrees down")
    forward = torso_from_optical[:3, 2]
    tf_pitch = math.atan2(-forward[2], math.hypot(forward[0], forward[1]))
    delta = math.radians(pitch_deg) - tf_pitch
    c, s = math.cos(delta), math.sin(delta)
    result = torso_from_optical.copy()
    result[:3, :3] = np.array(((c, 0., s), (0., 1., 0.), (-s, 0., c))) @ result[:3, :3]
    return result


class StoppedScan:
    def __init__(self, node, *, calibrated_pitch_deg: float | None = None):
        from rclpy.qos import qos_profile_sensor_data
        from sensor_msgs.msg import CameraInfo, Image, Imu
        from std_msgs.msg import String

        self.node = node
        self.tf = node._tf()
        self.calibrated_pitch_deg = calibrated_pitch_deg
        self._lock = threading.Lock()
        self.frames = deque(maxlen=20)
        self.infos = deque(maxlen=20)
        self.imu = deque(maxlen=150)
        self.odom_status = None
        group = node._api_group
        for typ, topic, queue in (
            (Image, "/camera/depth/image_raw", self.frames),
            (CameraInfo, "/camera/camera_info", self.infos),
            (Imu, "/imu", self.imu),
        ):
            node.create_subscription(typ, topic, lambda msg, q=queue: self._append(q, msg),
                                     qos_profile_sensor_data, callback_group=group)
        node.create_subscription(String, "/haic/odometry_status", self._on_odometry, 10,
                                 callback_group=group)

    def _append(self, queue, msg):
        with self._lock:
            queue.append(msg)

    def _on_odometry(self, msg):
        try:
            payload = json.loads(msg.data)
        except (TypeError, ValueError):
            return
        if isinstance(payload, dict):
            with self._lock:
                self.odom_status = payload, time.monotonic()

    def odometry_at(self, now):
        with self._lock:
            status = self.odom_status
        if status is None:
            return None
        content, received = status
        sim_stamp, epoch = content.get("stamp_sim_sec"), content.get("epoch")
        start = content.get("epoch_start_sim_sec")
        if (content.get("ready") is not True or not isinstance(epoch, str) or not epoch
                or content.get("planar_z_gauge") is not True
                or type(start) not in (int, float) or not math.isfinite(start)
                or type(sim_stamp) not in (int, float) or not -.10 <= now - sim_stamp <= .50
                or time.monotonic() - received > 2.):
            return None
        return epoch, start

    def _inputs(self, after, now):
        odometry = self.odometry_at(now)
        if odometry is None:
            return None
        epoch, start = odometry
        with self._lock:
            frames = tuple(self.frames)
            infos = {stamp_s(i.header): i for i in self.infos}
            imus = tuple(self.imu)
        for depth in frames:
            stamp = stamp_s(depth.header)
            if stamp + 1e-9 < start:
                continue
            if not after < stamp or not .0 <= now - stamp <= .40 or stamp not in infos:
                continue
            imu = min(imus, key=lambda sample: abs(stamp_s(sample.header) - stamp), default=None)
            if imu is not None and abs(stamp_s(imu.header) - stamp) <= .035:
                return depth, infos[stamp], imu, epoch
        return None

    def _frame(self, depth, info, imu):
        from rclpy.time import Time

        if (depth.encoding != "32FC1" or depth.header.frame_id != OPTICAL_FRAME
                or info.header.frame_id != OPTICAL_FRAME or imu.header.frame_id != IMU_FRAME
                or (info.width, info.height) != (depth.width, depth.height)):
            raise ValueError("unexpected depth, camera calibration or IMU frame")
        stamp = Time.from_msg(depth.header.stamp)

        def lookup(parent, child):
            return matrix(self.tf.lookup_transform(parent, child, stamp).transform)

        # odom->pelvis is deliberately used only with fresh team odometry status.
        pose = lookup("odom", "pelvis")
        torso = lookup("pelvis", "torso_link")
        optical = camera_pitch_in_torso(
            lookup("torso_link", OPTICAL_FRAME), self.calibrated_pitch_deg
        )
        soles = []
        for side in ("left", "right"):
            foot = lookup("pelvis", side + "_ankle_roll_link")
            soles.append(SOLE @ foot[:3, :3].T + foot[:3, 3])
        accel = imu.linear_acceleration
        gyro = imu.angular_velocity
        array = decode_depth32(depth.data, depth.width, depth.height, depth.step,
                               bool(depth.is_bigendian))
        return (array, Camera(info.k[0], info.k[4], info.k[2], info.k[5]), pose,
                torso @ optical, np.vstack(soles), np.array((accel.x, accel.y, accel.z)),
                np.array((gyro.x, gyro.y, gyro.z)))

    def now(self):
        return self.node.get_clock().now().nanoseconds * 1e-9

    def snapshot(self, wall_timeout=5.0) -> DepthSnapshot:
        from tf2_ros import TransformException

        deadline = time.monotonic() + wall_timeout
        newest = self.now()
        grid = DepthGrid()
        frames = []
        reference = previous = None
        reason = "waiting_for_synchronized_depth_imu_and_team_odometry"
        while self.node.context.ok() and time.monotonic() < deadline:
            now = self.now()
            packet = self._inputs(newest, now)
            if packet is None:
                time.sleep(.025)
                continue
            depth, info, imu, epoch = packet
            stamp = stamp_s(depth.header)
            try:
                image, camera, pose, mount, soles, accel, gyro = self._frame(depth, info, imu)
            except TransformException:
                # A same-stamp transform can arrive just after the depth image.
                time.sleep(.025)
                if now - stamp >= .25:
                    newest = stamp
                continue
            except ValueError as error:
                newest = stamp
                reason = str(error)
                continue
            newest = stamp
            xy = pose[:2, 3]
            heading = math.atan2(pose[1, 0], pose[0, 0])
            if reference is None or reference[0] != epoch:
                grid, reference, previous = DepthGrid(), (epoch, xy.copy(), heading, stamp), None
                frames = []
            _, base, yaw0, stable_since = reference
            local_xy = in_heading(xy - base, yaw0)
            dyaw = math.atan2(math.sin(heading-yaw0), math.cos(heading-yaw0))
            speed = (float(np.linalg.norm(xy - previous[0]) / (stamp - previous[1]))
                     if previous is not None and stamp > previous[1] else 0.)
            previous = xy.copy(), stamp
            if speed > .06 or np.linalg.norm(local_xy) > .025 or abs(dyaw) > math.radians(3):
                grid, reference, previous = DepthGrid(), None, None
                frames = []
                reason = "robot_moved_during_scan"
                continue
            try:
                camera_ground, _ = mount_transform(mount, soles, accel, gyro, local_xy, dyaw)
                grid.add(image, camera, camera_ground, stamp)
            except ValueError as error:
                grid, reference, previous = DepthGrid(), None, None
                frames = []
                reason = str(error)
                continue
            frames = [entry for entry in frames if stamp - entry[3] <= .8]
            frames.append((image, camera, camera_ground, stamp))
            stance = StandStatus(float(np.linalg.norm(local_xy)), math.degrees(dyaw),
                                 speed, stamp - stable_since)
            forward = camera_ground[:3, 2]
            pitch = math.degrees(math.atan2(-forward[2], math.hypot(forward[0], forward[1])))
            if stance.aligned() and len(frames) >= 2:
                # Use the pose at the end of settling, not the slightly
                # displaced first image of the stop. All frames and the toe
                # measurement must be represented in that same frame.
                final_grid, final_frames = project_depth_frames(frames, in_heading(base - xy, heading), -dyaw)
                _, final_toe = mount_transform(mount, soles, accel, gyro, (0., 0.), 0.)
                return DepthSnapshot(final_grid, epoch, xy.copy(), heading, stance, stamp,
                                     final_toe, pitch, final_frames)
        raise TimeoutError(reason)

    def collect(self, wall_timeout=10.0):
        try:
            scan = self.snapshot(wall_timeout)
        except TimeoutError as error:
            return GateResult("HOLD", str(error))
        result = scan.grid.decide(self.now(), scan.stance, toe_x_m=scan.toe)
        return replace(result, camera_floor_pitch_deg=scan.pitch)
