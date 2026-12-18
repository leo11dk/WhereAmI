"""Accumulate leveled LiDAR floor observations across the cliff room."""

from collections import deque
from itertools import permutations

import numpy as np

from haic_navigation.ground import floor_height

# The public course has six 1.15 m banks and alternating west/east links.
# Only the order of the five published gap widths varies between runs.
WIDTHS = (.35, .50, .65, .75, .85)
BANK_WIDTH = 1.15
NORTH_EDGE = 20.75
WEST_LINK = 6.075
EAST_LINK = 12.425
CELL = .05
GRID_ORIGIN = np.array((5.5, 10.75))


def bank_bounds():
    """Common floor strips that exist for every published ordering."""
    layouts = []
    for widths in permutations(WIDTHS):
        north = NORTH_EDGE
        banks = []
        for width in (*widths, 0.):
            south = north - BANK_WIDTH
            banks.append((south, north))
            north = south - width
        layouts.append(banks)
    return tuple((max(bounds[0] for bounds in group), min(bounds[1] for bounds in group))
                 for group in zip(*layouts, strict=True))


BANKS = bank_bounds()


class FloorMap:
    def __init__(self):
        self.floor_seen = np.full((201, 151), -np.inf)
        self.heights = deque(maxlen=9)
        self.stamp = -1.
        self.remaining_shift = np.zeros(2)

    def shift_origin(self, axis, delta):
        """Keep grid cells aligned when the room walls correct the map origin."""
        self.remaining_shift[axis] += delta
        shift = round(self.remaining_shift[axis] / CELL)
        if shift:
            rows = self.floor_seen if axis == 1 else self.floor_seen.T
            rows[:] = np.roll(rows, shift, axis=0)
            outside = slice(None, shift) if shift > 0 else slice(shift, None)
            rows[outside] = -np.inf
            self.remaining_shift[axis] -= shift * CELL

    def observe(self, points, world_rotation, world_origin, stamp):
        if stamp <= self.stamp:
            return
        self.stamp = stamp
        try:
            self.heights.append(floor_height(points))
        except ValueError:
            if not self.heights:
                return
        floor_z = float(np.median(self.heights))
        floor_points = points[np.abs(points[:, 2] - floor_z) <= .07, :2]
        world = floor_points @ world_rotation.T + world_origin
        cells = np.rint((world - GRID_ORIGIN) / CELL).astype(int)
        valid = ((cells >= 0) & (cells < self.floor_seen.shape[::-1])).all(axis=1)
        self.floor_seen[cells[valid, 1], cells[valid, 0]] = stamp

    def bank_edges(self, index, *, scan_age=2.5):
        """Find the two LiDAR floor edges bracketing a bank's shared strip."""
        shared_south, shared_north = BANKS[index]
        seed = round(((shared_south + shared_north) / 2. - GRID_ORIGIN[1]) / CELL)
        # Restrict the profile to the middle of the room, away from both side links.
        seen = self.floor_seen[:, 33:120] >= self.stamp - scan_age
        coverage = np.count_nonzero(seen, axis=1)
        level = float(np.median(coverage[seed - 3:seed + 4]))
        if level < 10:
            return None
        threshold = max(5., .35 * level)
        supported = coverage >= threshold
        # An isolated missing row can result from the spacing of LiDAR beams.
        supported[1:-1] |= supported[:-2] & supported[2:]
        if not supported[seed]:
            return None
        gaps = np.flatnonzero(~supported)
        south_gap = gaps[gaps < seed]
        north_gap = gaps[gaps > seed]
        if not len(south_gap) or not len(north_gap):
            return None
        south = GRID_ORIGIN[1] + CELL * (south_gap[-1] + .5)
        north = GRID_ORIGIN[1] + CELL * (north_gap[0] - .5)
        middle = (south + north) / 2.
        if (abs(north - south - BANK_WIDTH) > .20
                or not shared_north - BANK_WIDTH / 2. - .13 <= middle
                <= shared_south + BANK_WIDTH / 2. + .13):
            return None
        return float(south), float(north)
