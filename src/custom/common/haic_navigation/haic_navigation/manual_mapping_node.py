"""Manual mapping: build a local 2D map from accepted sensor odometry and scans."""

import json
import math
from pathlib import Path
import time

import numpy as np
from geometry_msgs.msg import TransformStamped
from rclpy.time import Time
from std_msgs.msg import String
from tf2_ros import TransformException

from .geometry import scan_points, transform_points
from .mapping_core import timestamp_in_epoch


from .mapping_base import MappingBaseNode
from .ros_helpers import map_message, stamp_seconds, transform_2d


class MappingNode(MappingBaseNode):
    """Manual mapping policy, with a fixed odometry origin until the map is saved."""

    def on_odometry(self, msg):
        try:
            data = json.loads(msg.data)
        except (ValueError, TypeError):
            return
        if not isinstance(data, dict):
            return
        epoch = data.get('epoch')
        if epoch is not None and epoch != self.epoch:
            if self.epoch is not None and self.grid.scans:
                self.locked = True
                self.reason = 'ODOMETRY_RESET_START_NEW_MAP'
            self.epoch = epoch
            self.pending.clear()
        self.odometry = data
        self.odometry_wall = time.monotonic()

    def process(self):
        if self.locked:
            return
        if not self.odometry_ready():
            self.reason = 'WAIT_FRESH_ACCEPTED_ODOMETRY'
            return
        if not self.pending:
            return
        scan, received = self.pending[0]
        if time.monotonic() - received > self.p['max_wall_age_sec']:
            self.pending.popleft()
            self.reason = 'STALE_SCAN'
            return
        stamp = stamp_seconds(scan.header.stamp)
        if not timestamp_in_epoch(stamp, self.odometry.get('epoch_start_sim_sec')):
            self.pending.popleft()
            self.reason = 'SCAN_FROM_PREVIOUS_ODOMETRY_EPOCH'
            return
        now = self.get_clock().now().nanoseconds * 1e-9
        if not -0.1 <= now - stamp < self.p['max_sensor_age_sec']:
            self.pending.popleft()
            self.reason = 'SCAN_TIME_MISMATCH_OR_STALE'
            return
        if self.accepted_stamp is not None and stamp <= self.accepted_stamp:
            self.pending.popleft()
            return
        try:
            tf = self.buffer.lookup_transform(
                self.p['odom_frame'],
                scan.header.frame_id,
                Time.from_msg(scan.header.stamp),
            )
        except TransformException:
            self.reason = 'WAIT_ODOM_SCAN_TF_AT_STAMP'
            return
        self.pending.popleft()
        try:
            transform = transform_2d(tf)
            endpoints = transform_points(
                transform, scan_points(scan, max_points=self.p['max_scan_points'])
            )
            hits = self.grid.update(transform[:2, 2], endpoints)
        except (ValueError, TypeError) as exc:
            self.reason = 'MAP_UPDATE_REJECTED: ' + str(exc)
            return
        if not hits:
            self.reason = 'NO_VALID_MAP_HITS'
            return
        if self.initial_reference is None:
            self.initial_reference = dict(
                scan_frame=scan.header.frame_id,
                scan_origin_map=transform[:2, 2].tolist(),
                stamp_sim_sec=stamp,
            )
        self.accepted_stamp = stamp
        self.accepted_wall = time.monotonic()
        self.last_frame = scan.header.frame_id
        out = TransformStamped()
        out.header.stamp = scan.header.stamp
        out.header.frame_id = self.p['map_frame']
        out.child_frame_id = self.p['odom_frame']
        out.transform.rotation.w = 1.0
        self.broadcaster.sendTransform(out)
        if time.monotonic() - self.last_map_wall >= 1.0:
            self.map_pub.publish(
                map_message(self.grid, self.p['map_frame'], scan.header.stamp)
            )
            self.last_map_wall = time.monotonic()
        self.reason = 'MAPPING_ACTIVE'
        self.publish_status()

    def publish_status(self):
        age = (
            None
            if self.accepted_wall is None
            else time.monotonic() - self.accepted_wall
        )
        ready = (
            not self.locked
            and self.odometry_ready()
            and age is not None
            and age < self.p['max_wall_age_sec']
            and self.reason == 'MAPPING_ACTIVE'
        )
        data = dict(
            ready=bool(ready),
            state=self.reason,
            epoch=self.epoch,
            epoch_start_sim_sec=self.odometry.get('epoch_start_sim_sec'),
            stamp_sim_sec=self.accepted_stamp,
            scans=self.grid.scans,
            hit_rays=self.grid.hit_rays,
            occupied_cells=int(
                np.count_nonzero(
                    self.grid.observed & (self.grid.log_odds >= math.log(0.65 / 0.35))
                )
            ),
            data_dir=str(Path(self.p['data_dir']).expanduser().resolve()),
        )
        msg = String()
        msg.data = json.dumps(data, allow_nan=False)
        self.status_pub.publish(msg)


def main(args=None):
    from haic_sensors.runtime import run_node

    run_node(MappingNode, args)
