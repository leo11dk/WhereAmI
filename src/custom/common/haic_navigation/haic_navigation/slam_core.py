"""Planar frame conversion and epoch fencing for an optional online SLAM backend."""

import numpy as np

from .public_map import SPAWN_POSE
from .geometry import se2_matrix


def spawn_anchor(slam_from_pelvis):
    """Use only the documented initial spawn to fix the SLAM map's gauge."""
    pose = np.asarray(slam_from_pelvis, dtype=float)
    if pose.shape != (3, 3) or not np.all(np.isfinite(pose)):
        raise ValueError('expected finite planar transform')
    return se2_matrix(SPAWN_POSE) @ np.linalg.inv(pose)


def slam_scan_ranges(ranges, minimum, maximum):
    """Karto excludes NaN in both its matcher and occupancy ray tracing."""
    ranges = np.asarray(ranges, dtype=float)
    valid = np.isfinite(ranges) & (ranges >= minimum) & (ranges <= maximum)
    return np.where(valid, ranges, np.nan).tolist()


class SlamEpoch:
    """A changed odometry epoch invalidates this SLAM graph until restart."""

    def __init__(self):
        self.epoch = None
        self.locked = False

    def observe(self, epoch):
        if not isinstance(epoch, str) or not epoch:
            return
        if self.epoch is not None and epoch != self.epoch:
            self.locked = True
        self.epoch = epoch

    def respawn(self):
        self.locked = True
