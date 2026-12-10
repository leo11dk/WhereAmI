"""Regression checks for Mission 3's sensor geometry and hold behavior."""
import math
import struct
import threading
import time
from types import SimpleNamespace
import unittest

import numpy as np

from custom.mission_3.gap_guard import (
    Camera, DepthGrid, DROP, FLOOR, OBSTACLE, StandStatus, decode_depth32,
)
from custom.mission_3.stopped_scan import StoppedScan, camera_pitch_in_torso

STILL = StandStatus(0., 0., 0., .30)


def floor_scan(width, invalid=False, camera_pitch=60.):
    # Raycast an ideal 640x480 depth image including a lower pit floor. The
    # first 0.50 m of drop is close enough to be seen from a 60-degree mount.
    optics = Camera(617.2, 617.2, 320., 240.)
    pixels_x, pixels_y = np.meshgrid(np.arange(640), np.arange(480))
    rays = np.stack(((pixels_x - optics.cx)/optics.fx,
                     (pixels_y - optics.cy)/optics.fy, np.ones_like(pixels_x)), axis=-1)
    angle = math.radians(camera_pitch)
    c, s = math.cos(angle), math.sin(angle)
    cam = np.eye(4)
    cam[:3, :3] = ((0., -s, c), (-1., 0., 0.), (0., -c, -s))
    cam[:3, 3] = (.073, 0., 1.22)
    world_ray = rays @ cam[:3, :3].T
    dz = np.where(world_ray[..., 2] < -.05, world_ray[..., 2], -.05)
    depth = -cam[2, 3] / dz
    ground_x = cam[0, 3] + depth * world_ray[..., 0]
    in_gap = (ground_x >= .30) & (ground_x < .30 + width)
    depth[in_gap] = np.nan if invalid else -(1.5 + cam[2, 3]) / dz[in_gap]
    result = DepthGrid()
    result.add(depth, optics, cam, 1.)
    result.add(depth, optics, cam, 1.1)
    return result


class GapGuardTests(unittest.TestCase):
    def test_depth_padding_and_endianness(self):
        raw = struct.pack(">ff", 1.3, np.nan) + b"pad!" + struct.pack(">ff", 2.2, 3.1) + b"pad!"
        values = decode_depth32(raw, 2, 2, 12, True)
        self.assertAlmostEqual(float(values[1, 0]), 2.2, places=6)
        self.assertTrue(np.isnan(values[0, 1]))
        with self.assertRaises(ValueError):
            decode_depth32(raw, 2, 2, 8, True)

    def test_pitch_override_keeps_measured_mount_origin(self):
        rotation = np.eye(4)
        rotation[:3, :3] = ((0., 0., 1.), (-1., 0., 0.), (0., -1., 0.))
        rotation[:3, 3] = (.075, 0., .443)
        replacement = camera_pitch_in_torso(rotation, 57.)
        np.testing.assert_array_equal(rotation[:3, 3], replacement[:3, 3])
        self.assertAlmostEqual(math.degrees(math.asin(-replacement[2, 2])), 57.)
        self.assertIs(camera_pitch_in_torso(rotation, None), rotation)

    def test_depth_requires_safe_floor_and_qualified_policy(self):
        grid = floor_scan(.50)
        result = grid.decide(1.15, STILL, toe_x_m=.10, target_m=1.3)
        self.assertEqual(result.status, "HOLD")
        self.assertEqual(result.reason, "terrain_ok_jump_unqualified")
        self.assertTrue(result.footprint_has_floor)
        self.assertAlmostEqual(result.toe_to_edge_m, .20, delta=.035)
        self.assertAlmostEqual(result.gap_width_m, .50, delta=.06)
        self.assertEqual(grid.decide(1.15, STILL, toe_x_m=.10, target_m=1.3,
                                     policy_qualified=True).status, "ARM")

    def test_invalid_or_stale_depth_and_motion_stop(self):
        grid = floor_scan(.50, invalid=True)
        self.assertEqual(grid.decide(1.20, STILL, toe_x_m=.10).reason, "no_confirmed_drop")
        grid = floor_scan(.50)
        self.assertFalse(grid.decide(1.55, STILL, toe_x_m=.10).footprint_has_floor)
        moving = StandStatus(0., 0., .12, .25)
        self.assertEqual(grid.decide(1.15, moving, toe_x_m=.10).reason,
                         "pose_not_aligned_or_still")

    def test_far_wall_unknown_is_bracketed_without_ignoring_obstacles(self):
        grid = DepthGrid()
        cells = np.zeros(grid.points.shape[:2], dtype=np.uint8)
        cells[grid.x < .30] = FLOOR
        cells[(grid.x >= .30) & (grid.x <= .90)] = DROP
        cells[grid.x >= 1.04] = FLOOR
        grid.history = [(1., cells.copy()), (1.1, cells.copy())]
        first = grid.decide(1.15, STILL, toe_x_m=.10)
        self.assertTrue(first.footprint_has_floor)
        cells[np.argmin(abs(grid.x - .98))] = OBSTACLE
        grid.history.append((1.12, cells))
        self.assertEqual(grid.decide(1.15, STILL, toe_x_m=.10).reason, "far_edge_occluded")

    def test_landing_envelope_rejects_widest_gap(self):
        grid = floor_scan(.85)
        self.assertFalse(grid.decide(1.15, STILL, toe_x_m=.10, target_m=1.3).footprint_has_floor)

    def test_registered_earlier_view_only_supplies_near_lip(self):
        grid, prior = DepthGrid(), DepthGrid()
        cells = np.zeros(grid.points.shape[:2], dtype=np.uint8)
        cells[(grid.x >= .42) & (grid.x < 1.17)] = DROP
        cells[grid.x >= 1.17] = FLOOR
        earlier = cells.copy()
        earlier[grid.x < .31] = FLOOR
        earlier[(grid.x >= .31) & (grid.x < .42)] = DROP
        grid.history = [(3., cells), (3.1, cells)]
        prior.history = [(1., earlier), (1.1, earlier)]
        kwargs = dict(toe_x_m=.12, policy_qualified=True)
        self.assertEqual(grid.decide(3.15, STILL, **kwargs).status, "HOLD")
        self.assertEqual(grid.decide(3.15, STILL, registered_lead_in=prior, **kwargs).status, "ARM")
        self.assertEqual(grid.decide(3.15, STILL, registered_lead_in=prior, target_m=1.3,
                                     **kwargs).reason, "landing_envelope_not_supported")
        # Even if the early view saw the whole shelf, the final scan has to.
        cells[grid.x > 1.68] = 0
        self.assertEqual(grid.decide(3.15, STILL, registered_lead_in=prior, **kwargs).reason,
                         "landing_envelope_not_supported")
        # A disagreement about the lip is not treated as support or a drop.
        earlier[(grid.x >= .42) & (grid.x <= .46)] = FLOOR
        self.assertEqual(grid.decide(3.15, STILL, registered_lead_in=prior, **kwargs).reason,
                         "registered_views_disagree_near_lip")

    def test_scan_only_pairs_frames_from_fresh_team_odometry_epoch(self):
        def msg(ns):
            return SimpleNamespace(header=SimpleNamespace(stamp=SimpleNamespace(sec=5, nanosec=ns)))

        scan = StoppedScan.__new__(StoppedScan)
        scan._lock = threading.Lock()
        old, new = msg(0), msg(100_000_000)
        scan.frames, scan.infos, scan.imu = (old, new), (old, new), (old, new)
        status = {"ready": True, "planar_z_gauge": True, "epoch": "odom-2",
                  "stamp_sim_sec": 5.15, "epoch_start_sim_sec": 5.06}
        scan.odom_status = status, time.monotonic()
        self.assertEqual(scan._inputs(4.9, 5.2), (new, new, new, "odom-2"))
        scan.infos = (old,)
        self.assertIsNone(scan._inputs(4.9, 5.2))
        scan.infos = (old, new)
        self.assertIsNone(scan._inputs(4.9, 6.0))
        del status["planar_z_gauge"]
        self.assertIsNone(scan._inputs(4.9, 5.2))
