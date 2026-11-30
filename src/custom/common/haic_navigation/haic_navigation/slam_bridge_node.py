"""Anchor a live slam_toolbox graph at the documented spawn for the common API.

No saved map or simulator pose is consumed. SLAM owns slam_map->odom; this
adapter owns the landmark-corrected map->slam_map alignment and the public map/status topics.
Respawn or an odometry reset requires a fresh SLAM session, never a stale graph.
"""

from copy import deepcopy
import json
import math
import time
import uuid

from geometry_msgs.msg import PoseWithCovarianceStamped, TransformStamped
from nav_msgs.msg import OccupancyGrid
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy, qos_profile_sensor_data
from rclpy.time import Time
from sensor_msgs.msg import LaserScan
from std_msgs.msg import Empty, String
from tf2_ros import Buffer, StaticTransformBroadcaster, TransformBroadcaster, TransformException, TransformListener

from .configuration import online_localization_source
from .door_localization import DoorCorrector
from .geometry import matrix_pose, se2_matrix, scan_points
from .mapping_core import timestamp_in_epoch
from .recovery import RecoveryGate
from .ros_helpers import anchored_map_message, stamp_seconds, transform_2d
from .slam_core import SlamEpoch, slam_scan_ranges, spawn_anchor


class SlamBridge(Node):
    def __init__(self):
        super().__init__('haic_slam_bridge')
        self.buffer = Buffer()
        self.listener = TransformListener(self.buffer, self)
        self.static = StaticTransformBroadcaster(self)
        self.anchor_pub = TransformBroadcaster(self)
        self.declare_parameter('door_landmark_correction', True)
        self.corrector = (
            DoorCorrector() if self.get_parameter('door_landmark_correction').value else None
        )
        self.session = SlamEpoch()
        self.recovery = RecoveryGate(auto_start=True)
        self.map_id = 'slam_' + uuid.uuid4().hex
        self.anchor = None
        self.odometry = {}
        self.odometry_wall = None
        self.pending_scan = None
        self.pending_map = None
        self.last_map = None
        self.map_wall = None
        self.forwarded_stamp = None
        self.matches = 0
        self.match_stamp = None
        self.reason = 'WAIT_SLAM_MAP'
        qos = QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE,
                         durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.map_pub = self.create_publisher(OccupancyGrid, '/map', qos)
        self.scan_pub = self.create_publisher(LaserScan, '/haic/slam/scan', 10)
        self.status_pub = self.create_publisher(String, '/haic/localization_status', 10)
        self.alignment_pub = self.create_publisher(String, '/haic/alignment_status', 10)
        self.create_subscription(OccupancyGrid, '/haic/slam/map', self.on_map, qos)
        self.create_subscription(LaserScan, '/scan', self.on_scan, qos_profile_sensor_data)
        self.create_subscription(String, '/haic/odometry_status', self.on_odometry, 10)
        self.create_subscription(
            PoseWithCovarianceStamped, '/haic/slam/pose', self.on_pose, 10
        )
        self.create_subscription(Empty, '/g1/respawned', self.on_respawn, 10)
        self._static_transform('world', 'map', se2_matrix([0, 0, 0]))
        self.create_timer(0.05, self.process)
        self.create_timer(0.2, self.publish_status)

    def _static_transform(self, parent, child, matrix, broadcaster=None):
        x, y, yaw = matrix_pose(matrix)
        transform = TransformStamped()
        transform.header.stamp = self.get_clock().now().to_msg()
        transform.header.frame_id, transform.child_frame_id = parent, child
        transform.transform.translation.x = float(x)
        transform.transform.translation.y = float(y)
        transform.transform.rotation.z = math.sin(yaw / 2)
        transform.transform.rotation.w = math.cos(yaw / 2)
        (self.static if broadcaster is None else broadcaster).sendTransform(transform)

    def _publish_anchor(self):
        if self.anchor is not None:
            self._static_transform('map', 'slam_map', self.anchor, self.anchor_pub)

    def on_odometry(self, msg):
        try:
            status = json.loads(msg.data)
        except (ValueError, TypeError):
            return
        if not isinstance(status, dict):
            return
        self.session.observe(status.get('epoch'))
        self.odometry, self.odometry_wall = status, time.monotonic()

    def on_respawn(self, _msg):
        self.session.respawn()
        if self.corrector is not None:
            self.corrector = DoorCorrector()
        self.pending_scan = self.pending_map = None

    def on_scan(self, msg):
        self.pending_scan = (msg, time.monotonic())

    def on_map(self, msg):
        if msg.header.frame_id != 'slam_map':
            return
        self.pending_map = self.last_map = msg
        self.map_wall = time.monotonic()

    def on_pose(self, msg):
        self.matches += 1
        self.match_stamp = stamp_seconds(msg.header.stamp)

    def odometry_ready(self):
        stamp = self.odometry.get('stamp_sim_sec')
        now = self.get_clock().now().nanoseconds * 1e-9
        return (
            not self.session.locked
            and self.odometry.get('ready') is True
            and self.odometry_wall is not None
            and time.monotonic() - self.odometry_wall < 3.0
            and timestamp_in_epoch(stamp, self.odometry.get('epoch_start_sim_sec'))
            and -0.1 <= now - stamp < 0.5
        )

    def process(self):
        if not self.odometry_ready():
            return
        if self.pending_scan is not None:
            msg, received = self.pending_scan
            stamp = stamp_seconds(msg.header.stamp)
            if (time.monotonic() - received < 1.0
                    and timestamp_in_epoch(stamp, self.odometry.get('epoch_start_sim_sec'))
                    and (self.forwarded_stamp is None or stamp > self.forwarded_stamp)):
                try:
                    self.buffer.lookup_transform('odom', msg.header.frame_id,
                                                 Time.from_msg(msg.header.stamp))
                except TransformException:
                    return
                scan = deepcopy(msg)
                scan.ranges = slam_scan_ranges(msg.ranges, msg.range_min, msg.range_max)
                self.scan_pub.publish(scan)
                self.forwarded_stamp = stamp
                if self.anchor is not None and self.corrector is not None:
                    try:
                        backend = self.buffer.lookup_transform(
                            'slam_map', msg.header.frame_id, Time.from_msg(msg.header.stamp)
                        )
                        self.anchor, changed = self.corrector.update(
                            scan_points(msg), transform_2d(backend), self.anchor, stamp
                        )
                        if changed and self.last_map is not None:
                            self.pending_map = self.last_map
                    except (TransformException, ValueError):
                        pass
            self.pending_scan = None
        self._publish_anchor()
        if self.pending_map is None:
            return
        msg = self.pending_map
        if self.anchor is None:
            if not self.recovery.eligible(self.odometry):
                return
            try:
                transform = self.buffer.lookup_transform(
                    'slam_map', 'pelvis', Time.from_msg(msg.header.stamp)
                )
                self.anchor = spawn_anchor(transform_2d(transform))
            except (TransformException, ValueError):
                return
            self._publish_anchor()
            self.recovery.consume(self.session.epoch)
        mapped = anchored_map_message(msg, self.anchor)
        mapped.header.stamp = self.get_clock().now().to_msg()
        self.map_pub.publish(mapped)
        self.pending_map = None
        self.reason = 'SLAM_MAPPING_ACTIVE'

    def publish_status(self):
        ready = False
        reason = self.reason
        if self.session.locked:
            reason = 'SLAM_RESTART_REQUIRED_AFTER_ODOMETRY_RESET'
        elif self.odometry_ready() and self.anchor is not None:
            try:
                transform = self.buffer.lookup_transform('slam_map', 'odom', Time())
                stamp = stamp_seconds(transform.header.stamp)
                now = self.get_clock().now().nanoseconds * 1e-9
                ready = (
                    self.matches > 0 and self.forwarded_stamp is not None
                    and -0.3 <= now - stamp < 0.5
                    and self.map_wall is not None
                    and time.monotonic() - self.map_wall < 3.0
                )
            except TransformException:
                pass
            if not ready:
                reason = 'WAIT_FRESH_SLAM_MAP_AND_TF'
        payload = dict(
            ready=bool(ready), state=reason, map_id=self.map_id,
            epoch=self.session.epoch, stamp_sim_sec=self.forwarded_stamp,
            source=online_localization_source(True), scans=self.matches,
            last_match_stamp=self.match_stamp,
            door_landmarks=self.corrector.status() if self.corrector else None,
        )
        message = String(data=json.dumps(payload))
        self.status_pub.publish(message)
        self.alignment_pub.publish(message)

    def close(self):
        pass


def main(args=None):
    from haic_sensors.runtime import run_node
    run_node(SlamBridge, args)
