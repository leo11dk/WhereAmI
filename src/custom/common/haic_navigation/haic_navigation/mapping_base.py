"""ROS infrastructure shared by manual and world-anchored online mapping."""

from collections import deque
import json
import math
from pathlib import Path
import time

from nav_msgs.msg import OccupancyGrid
from rclpy.clock import Clock, ClockType
from rclpy.node import Node
from rclpy.qos import (
    DurabilityPolicy,
    QoSProfile,
    ReliabilityPolicy,
    qos_profile_sensor_data,
)
from sensor_msgs.msg import LaserScan
from std_msgs.msg import String
from std_srvs.srv import Trigger
from tf2_ros import Buffer, TransformBroadcaster, TransformListener

from .mapping_core import GridConfig, OccupancyMap, save_map, timestamp_in_epoch


class MappingBaseNode(Node):
    """Share map storage, sensor wiring, freshness checks and saving.

    Each mapping mode supplies on_odometry, process and publish_status.
    Timers and subscriptions are connected to those mode-specific callbacks.
    """

    def __init__(self):
        super().__init__('haic_mapping')
        defaults = dict(
            data_dir='custom/common/data/navigation',
            map_frame='map',
            odom_frame='odom',
            scan_topic='/scan',
            resolution=0.10,
            origin_x=-30.0,
            origin_y=-30.0,
            width=600,
            height=600,
            max_scan_points=180,
            max_sensor_age_sec=0.5,
            max_wall_age_sec=3.0,
            minimum_save_scans=5,
        )
        for key, value in defaults.items():
            self.declare_parameter(key, value)
        self.p = {key: self.get_parameter(key).value for key in defaults}
        self.grid = OccupancyMap(
            GridConfig(
                self.p['resolution'],
                self.p['origin_x'],
                self.p['origin_y'],
                self.p['width'],
                self.p['height'],
            )
        )
        self.buffer = Buffer()
        self.listener = TransformListener(self.buffer, self)
        self.broadcaster = TransformBroadcaster(self)
        qos = QoSProfile(
            depth=1,
            reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.TRANSIENT_LOCAL,
        )
        self.map_pub = self.create_publisher(OccupancyGrid, '/map', qos)
        self.status_pub = self.create_publisher(String, '/haic/mapping_status', 10)
        self.create_subscription(
            LaserScan, self.p['scan_topic'], self.on_scan, qos_profile_sensor_data
        )
        self.create_subscription(String, '/haic/odometry_status', self.on_odometry, 10)
        self.create_service(Trigger, '/haic/save_map', self.on_save)
        self.pending = deque(maxlen=15)
        self.odometry = {}
        self.odometry_wall = None
        self.epoch = None
        self.locked = False
        self.reason = 'WAIT_ODOMETRY'
        self.accepted_stamp = None
        self.accepted_wall = None
        self.last_frame = None
        self.initial_reference = None
        self.last_map_wall = -math.inf
        self.wall_clock = Clock(clock_type=ClockType.STEADY_TIME)
        self.create_timer(0.05, self.process, clock=self.wall_clock)
        self.create_timer(1.0, self.publish_status, clock=self.wall_clock)

    def on_scan(self, msg):
        self.pending.append((msg, time.monotonic()))

    def odometry_ready(self):
        if not self.odometry.get('ready') or self.odometry_wall is None:
            return False
        stamp = self.odometry.get('stamp_sim_sec')
        if not timestamp_in_epoch(stamp, self.odometry.get('epoch_start_sim_sec')):
            return False
        now = self.get_clock().now().nanoseconds * 1e-9
        return (
            time.monotonic() - self.odometry_wall < self.p['max_wall_age_sec']
            and -0.1 <= now - stamp < self.p['max_sensor_age_sec']
        )

    def on_save(self, request, response):
        del request
        if self.locked:
            response.success = False
            response.message = self.reason
            return response
        if (
            not self.odometry_ready()
            or self.accepted_wall is None
            or time.monotonic() - self.accepted_wall >= self.p['max_wall_age_sec']
            or self.reason != 'MAPPING_ACTIVE'
        ):
            response.success = False
            response.message = (
                'Save requires fresh accepted odometry and mapping evidence.'
            )
            return response
        try:
            manifest = save_map(
                self.grid,
                self.p['data_dir'],
                metadata=dict(
                    odometry_epoch=self.epoch,
                    map_frame=self.p['map_frame'],
                    initial_reference=self.initial_reference,
                ),
                min_scans=self.p['minimum_save_scans'],
            )
        except (ValueError, OSError, TypeError) as exc:
            response.success = False
            response.message = str(exc)
            return response
        response.success = True
        response.message = json.dumps(
            dict(
                map_id=manifest['map_id'],
                data_dir=str(Path(self.p['data_dir']).expanduser().resolve()),
                yaml=manifest['yaml'],
            )
        )
        self.get_logger().info('Saved map ' + response.message)
        return response
