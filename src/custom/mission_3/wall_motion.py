"""Use the team's leveled /scan and odometry to bound Mission 3 /cmd_vel moves."""
from __future__ import annotations

import math
import time

import numpy as np

from .stopped_scan import in_heading, matrix, stamp_s
from .wall_route import (
    CORRECTION_LATERAL_LIMIT_M, CORRECTION_OVERRUN_M, CORRECTION_YAW_LIMIT_RAD,
    MAX_TAKEOFF_CORRECTION_M, MAX_TAKEOFF_STEP_M, WALK_LATERAL_LIMIT_M,
    WALK_STEP_HEADING_LIMIT_RAD, WALL_DISTANCE_M,
    left_wall, steering,
)

STAND_VX_BIAS_MPS = .006
WALK_VX_MPS = .13


class WallMotion:
    def __init__(self, node, depth, navigation):
        from rclpy.qos import qos_profile_sensor_data
        from sensor_msgs.msg import LaserScan

        self.node = node
        self.depth = depth
        self.navigation = navigation
        self.packet = None
        node.create_subscription(LaserScan, "/scan", self._receive, qos_profile_sensor_data,
                                 callback_group=node._api_group)

    def _receive(self, scan):
        self.packet = scan, time.monotonic()

    def _observe(self, epoch):
        from haic_navigation.geometry import scan_points
        from rclpy.time import Time
        from tf2_ros import TransformException

        status = self.navigation.get_navigation_state()
        if not status.get("fresh") or status.get("state") == "ACTIVE" or status.get("requested_id"):
            raise RuntimeError("walk_controller_not_released_by_navigation")
        odom = self.depth.odometry_at(self.depth.now())
        if odom is None or self.packet is None:
            return None
        if epoch != odom[0]:
            raise RuntimeError("wall_follow_odometry_epoch_changed")
        message, received = self.packet
        stamp = stamp_s(message.header)
        if (message.header.frame_id != "haic_lidar_level" or stamp < odom[1]
                or not 0 <= self.depth.now() - stamp <= .28 or time.monotonic() - received > .55):
            return None
        when = Time.from_msg(message.header.stamp)
        try:
            tf = self.depth.tf
            pose = matrix(tf.lookup_transform("odom", "pelvis", when).transform)
            lidar = matrix(tf.lookup_transform("odom", message.header.frame_id, when).transform)
            odom_points = scan_points(message) @ lidar[:2, :2].T + lidar[:2, 3]
        except (TransformException, ValueError):
            return None
        xy = pose[:2, 3]
        yaw = math.atan2(pose[1, 0], pose[0, 0])
        points = in_heading(odom_points - xy, yaw)
        return xy, yaw, points, stamp

    def align(self, start, world_yaw, target_world_yaw, *, world_start_y, safe_world_y):
        goal = start.yaw + math.remainder(target_world_yaw - world_yaw, math.tau)
        odom_rotation = world_yaw - start.yaw
        world_north = np.array((math.sin(odom_rotation), math.cos(odom_rotation)))

        def allowed(delta):
            world_y = world_start_y + float(delta @ world_north)
            return np.linalg.norm(delta) <= .21 and safe_world_y[0] <= world_y <= safe_world_y[1]

        return self._align_wall(start, goal, allowed)

    def realign_after_landing(self, start, heading):
        """Turn only within the platform patch checked by WallRoute."""
        return self._align_wall(start, heading, lambda delta: np.linalg.norm(delta) <= .08)

    def _align_wall(self, start, goal, allowed):
        deadline = time.monotonic() + 24.
        settled = None
        try:
            while self.node.context.ok() and time.monotonic() < deadline:
                observation = self._observe(start.epoch)
                if observation is not None:
                    xy, yaw, points, _ = observation
                    if not allowed(xy - start.origin):
                        raise RuntimeError("wall_turn_displaced_robot")
                    if np.any(np.linalg.norm(points, axis=1) < .30):
                        raise RuntimeError("obstacle_in_entry_turn")
                    yaw_error = math.remainder(goal - yaw, math.tau)
                    if abs(yaw_error) > math.radians(15):
                        self.node.cmd_vel(wz=max(-.28, min(.28, yaw_error)))
                        settled = None
                    else:
                        wall = left_wall(points)
                        if wall is not None and abs(yaw_error - wall.heading_rad) < math.radians(15):
                            if abs(wall.heading_rad) > math.radians(3):
                                speed = min(.16, max(.10, abs(wall.heading_rad)))
                                self.node.cmd_vel(wz=math.copysign(speed, wall.heading_rad))
                                settled = None
                            else:
                                self.node.stop()
                                now = self.depth.now()
                                settled = now if settled is None else settled
                                if now - settled >= .30:
                                    return wall
                        else:
                            self.node.stop()
                            settled = None
                else:
                    self.node.stop()
                    settled = None
                time.sleep(.05)
        finally:
            self.node.stop()
        raise TimeoutError("could_not_align_parallel_to_left_wall")

    def advance(self, distance_m, start, *, correction=False):
        limit = MAX_TAKEOFF_CORRECTION_M if correction else MAX_TAKEOFF_STEP_M
        lateral_limit = CORRECTION_LATERAL_LIMIT_M if correction else WALK_LATERAL_LIMIT_M
        yaw_limit = CORRECTION_YAW_LIMIT_RAD if correction else WALK_STEP_HEADING_LIMIT_RAD
        overrun = CORRECTION_OVERRUN_M if correction else .065
        if not 0 < distance_m <= limit + 1e-6:
            raise ValueError("walking step outside the verified travel budget")
        deadline = time.monotonic() + 10.
        # Stop commanding forward motion before the requested point. The stock
        # gait takes another fraction of a step to settle after the command.
        brake_at = distance_m - min(.055, .30 * distance_m)
        braking = False
        previous = settled = None
        try:
            while self.node.context.ok() and time.monotonic() < deadline:
                observation = self._observe(start.epoch)
                if observation is None:
                    self.node.stop()
                    previous = settled = None
                    time.sleep(.05)
                    continue
                xy, yaw, points, stamp = observation
                forward, lateral = in_heading(xy - start.origin, start.yaw)
                if (abs(lateral) > lateral_limit or forward < -.04
                        or abs(math.remainder(yaw - start.yaw, math.tau)) > yaw_limit):
                    raise RuntimeError("wall_follow_departed_verified_floor_corridor")
                x, y = points.T
                if np.any((x > 0.) & (x < .48) & (abs(y) < .25)):
                    raise RuntimeError("lidar_obstacle_in_forward_corridor")
                if forward > distance_m + overrun:
                    raise RuntimeError("walk_stop_overran_forward_budget")
                if not braking and forward >= brake_at:
                    braking = True
                    previous = settled = None
                if braking:
                    self.node.stop()
                    if previous is None:
                        previous = xy.copy(), stamp
                    elif stamp > previous[1]:
                        speed = np.linalg.norm(xy - previous[0]) / (stamp - previous[1])
                        previous = xy.copy(), stamp
                        if speed <= .035:
                            settled = (xy.copy(), stamp) if settled is None else settled
                            if np.linalg.norm(xy - settled[0]) > .015:
                                settled = xy.copy(), stamp
                            if stamp - settled[1] >= .35:
                                return
                        else:
                            settled = None
                    time.sleep(.05)
                    continue
                wall = left_wall(points)
                if wall is None or abs(wall.distance_m - WALL_DISTANCE_M) > .20:
                    self.node.stop()
                else:
                    self.node.cmd_vel(vx=WALK_VX_MPS - STAND_VX_BIAS_MPS, wz=steering(wall))
                time.sleep(.05)
        finally:
            self.node.stop()
        raise TimeoutError("left_wall_or_step_target_not_reached")
