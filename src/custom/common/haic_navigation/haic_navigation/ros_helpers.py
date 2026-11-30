"""Conversions shared by ROS adapters; importing this module needs no ROS runtime."""

import math
import numpy as np


def stamp_seconds(stamp):
    return stamp.sec + stamp.nanosec * 1e-9


def transform_2d(transform):
    translation = transform.transform.translation
    rotation = transform.transform.rotation
    norm = math.sqrt(
        rotation.x * rotation.x
        + rotation.y * rotation.y
        + rotation.z * rotation.z
        + rotation.w * rotation.w
    )
    if not math.isfinite(norm) or norm < 1e-12:
        raise ValueError('invalid TF quaternion')
    x, y, z, w = (
        rotation.x / norm,
        rotation.y / norm,
        rotation.z / norm,
        rotation.w / norm,
    )
    yaw = math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
    cosine, sine = math.cos(yaw), math.sin(yaw)
    return np.array(
        [[cosine, -sine, translation.x], [sine, cosine, translation.y], [0.0, 0.0, 1.0]]
    )


def map_message(grid, frame, stamp):
    from nav_msgs.msg import OccupancyGrid

    msg = OccupancyGrid()
    msg.header.frame_id = frame
    msg.header.stamp = stamp
    config = grid.config
    msg.info.resolution = config.resolution
    msg.info.width = config.width
    msg.info.height = config.height
    msg.info.origin.position.x = config.origin_x
    msg.info.origin.position.y = config.origin_y
    msg.info.origin.orientation.w = 1.0
    msg.data = grid.occupancy().ravel().tolist()
    return msg


def anchored_map_message(message, world_from_grid):
    """Rigidly move a grid's origin together with its corrected pose frame."""
    from copy import deepcopy
    from .geometry import matrix_pose, se2_matrix

    result = deepcopy(message)
    origin = message.info.origin
    yaw = 2 * math.atan2(origin.orientation.z, origin.orientation.w)
    matrix = world_from_grid @ se2_matrix([origin.position.x, origin.position.y, yaw])
    x, y, yaw = matrix_pose(matrix)
    result.header.frame_id = 'map'
    result.info.origin.position.x = float(x)
    result.info.origin.position.y = float(y)
    result.info.origin.orientation.z = math.sin(yaw / 2)
    result.info.origin.orientation.w = math.cos(yaw / 2)
    return result
