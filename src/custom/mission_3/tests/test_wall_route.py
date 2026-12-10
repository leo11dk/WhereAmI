"""Exercise the three-crossing route with independent range-image fixtures."""
from dataclasses import replace
import math
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from custom.mission_3.gap_guard import Camera, DepthGrid, DROP, FLOOR, OBSTACLE, StandStatus
from custom.mission_3.stopped_scan import DepthSnapshot
from custom.mission_3.wall_motion import WallMotion
from custom.mission_3.wall_route import MAX_TAKEOFF_STEP_M, WallRoute, left_wall, steering, survey_floor


class Strip:
    GAPS = ((.525, .875), (3.675, 4.325), (7.375, 8.225))

    def __init__(self):
        self.x = 0.
        self.time = 0.
        self.steps = []
        self.jumps = []
        self.camera = Camera(617.2, 617.2, 320., 240.)
        u, v = np.meshgrid(np.arange(640), np.arange(480))
        optics = self.camera
        rays = np.stack(((u - optics.cx) / optics.fx, (v - optics.cy) / optics.fy,
                         np.ones_like(u)), axis=-1)
        c, s = math.cos(math.radians(51.2)), math.sin(math.radians(51.2))
        self.pose = np.eye(4)
        self.pose[:3, :3] = ((0., -s, c), (-1., 0., 0.), (0., -c, -s))
        self.pose[:3, 3] = (.073, 0., 1.14)
        world_ray = rays @ self.pose[:3, :3].T
        dz = np.minimum(world_ray[..., 2], -.05)
        self.flat = -self.pose[2, 3] / dz
        self.pit = -(1.5 + self.pose[2, 3]) / dz
        self.lane_x = self.pose[0, 3] + self.flat * world_ray[..., 0]

    def snapshot(self):
        self.time += .4
        x = self.lane_x + self.x
        gap = x >= 9.375
        for near, far in self.GAPS:
            gap |= (x >= near) & (x < far)
        depth = np.where(gap, self.pit, self.flat).astype(np.float32)
        frames = [(depth, self.camera, self.pose, self.time - .1),
                  (depth, self.camera, self.pose, self.time)]
        grid = DepthGrid()
        for sample in frames:
            grid.add(*sample)
        return DepthSnapshot(grid, "episode", np.array((self.x, 0.)), 0.,
                             StandStatus(0., 0., 0., .30), self.time, .12, 51.2, frames)

    def advance(self, run, start, *, correction=False):
        assert -.001 < run <= MAX_TAKEOFF_STEP_M and start.origin[0] == self.x
        goal = self.x + run
        self.steps.append((self.x, goal))
        self.x = goal
        self.time += run / .13

    def jump(self, command):
        self.jumps.append((self.x, command))
        self.x += 1.54  # An offline route fixture, not a measured jump or ROS command.
        self.time += 3.5
        return True


class WallRouteTests(unittest.TestCase):
    def test_advance_brakes_early_and_waits_for_fresh_settled_odometry(self):
        motion = WallMotion.__new__(WallMotion)
        commands = []
        reads = []
        motion.node = SimpleNamespace(context=SimpleNamespace(ok=lambda: True),
                                      cmd_vel=lambda **kw: commands.append(kw["vx"]),
                                      stop=lambda: commands.append(0.))
        x = np.linspace(-.5, 1.5, 30)
        wall = np.column_stack((x, np.full(len(x), .65)))
        packets = iter(((0., 0.), (.09, .1), (.15, .2), (.15, .2), (.18, .3),
                        (.182, .4), (.184, .5), (.186, .65), (.187, .8)))

        def observe(_):
            forward, stamp = next(packets)
            reads.append(stamp)
            return np.array((forward, 0.)), 0., wall, stamp

        motion._observe = observe
        with patch("custom.mission_3.wall_motion.time.sleep"):
            motion.advance(.20, SimpleNamespace(epoch="e", origin=np.zeros(2), yaw=0.))
        self.assertGreater(commands[0], 0.)
        self.assertGreater(commands[1], 0.)
        self.assertTrue(all(command == 0. for command in commands[2:]))
        self.assertEqual(reads[-1], .8)

    def test_fit_left_wall_by_continuity_despite_door_and_clutter(self):
        x = np.linspace(-.6, 2.1, 90)
        x = x[(x < -.25) | (x > .55)]
        returns = np.column_stack((x, .73 + .07 * x))
        noise = np.random.default_rng(81).uniform((-.7, -.9), (2.2, 1.2), size=(46, 2))
        wall = left_wall(np.vstack((returns, noise)))
        self.assertIsNotNone(wall)
        self.assertAlmostEqual(wall.distance_m, .73, delta=.02)
        self.assertAlmostEqual(wall.heading_rad, math.atan(.07), delta=.02)
        self.assertGreater(steering(wall), 0.)
        self.assertIsNone(left_wall(np.column_stack((x, -.65 + x * 0))))

    def test_slanted_lip_does_not_extend_confirmed_walking_floor(self):
        snapshot = Strip().snapshot()
        grid = snapshot.grid
        cells = np.zeros(grid.points.shape[:2], dtype=np.uint8)
        cells[(grid.x >= .34) & (grid.x < .52)] = FLOOR
        slanted = (grid.x >= .52) & (grid.x < .56)
        cells[np.ix_(slanted, grid.y >= 0)] = DROP
        cells[np.ix_(slanted, grid.y < 0)] = FLOOR
        cells[(grid.x >= .56) & (grid.x < .85)] = DROP
        grid.history = [(snapshot.stamp - .10, cells), (snapshot.stamp, cells)]
        result = survey_floor(snapshot)
        self.assertIsNotNone(result)
        self.assertEqual(result.lip_m, result.end_m)
        self.assertAlmostEqual(result.lip_m, .51)
        cells[np.ix_(slanted, grid.y >= 0)] = OBSTACLE
        self.assertIsNone(survey_floor(snapshot).lip_m)

    def test_route_reaches_three_stops_and_requires_verified_jump_recovery(self):
        strip = Strip()
        gate, count = WallRoute(strip, strip, jump=strip.jump).crosses(
            strip.snapshot(), .48, lambda number, gate: None,
        )
        self.assertEqual((gate.status, count), ("DONE", 3), gate)
        for (location, command), (lip, _) in zip(strip.jumps, strip.GAPS, strict=True):
            self.assertEqual(command, 1.6)
            self.assertAlmostEqual(lip - location - .12, .20, delta=.035)
        self.assertFalse(any(start < lip < end + .12 for start, end in strip.steps
                             for lip, _ in strip.GAPS))

    def test_route_realigns_a_landing_on_observed_floor(self):
        class WithYawDrift(Strip):
            yaw = 0.
            realignments = 0

            def snapshot(self):
                return replace(super().snapshot(), yaw=self.yaw)

            def jump(self, command):
                self.yaw = math.radians(9)
                return super().jump(command)

            def realign_after_landing(self, start, heading):
                self.yaw = heading
                self.realignments += 1

        strip = WithYawDrift()
        gate, count = WallRoute(strip, strip, jump=strip.jump).crosses(
            strip.snapshot(), .48, lambda number, gate: None,
        )
        self.assertEqual((gate.status, count, strip.realignments), ("DONE", 3, 2), gate)

    def test_stop_with_no_jump_adapter_or_no_positive_support(self):
        strip = Strip()
        start = strip.snapshot()
        result, count = WallRoute(strip, strip).crosses(start, .48, lambda number, gate: None)
        self.assertEqual((result.reason, count), ("terrain_ok_jump_unqualified", 0))
        self.assertAlmostEqual(result.toe_to_edge_m, .20, delta=.035)
        self.assertEqual(strip.jumps, [])
        before = list(strip.steps)
        result, _ = WallRoute(strip, strip).next_lip(replace(start, grid=DepthGrid()), .48)
        self.assertEqual(result.reason, "walking_floor_not_confirmed")
        self.assertEqual(strip.steps, before)

        strip = Strip()
        result, count = WallRoute(strip, strip, jump=lambda _: False).crosses(
            strip.snapshot(), .48, lambda number, gate: None,
        )
        self.assertEqual((result.reason, count), ("jump_or_recovery_failed", 0))
        self.assertEqual(len(strip.steps), 1)

    def test_confirmed_lip_allows_one_longer_takeoff_approach(self):
        strip = Strip()
        strip.GAPS = ((.61, .96),)
        gate, _ = WallRoute(strip, strip).next_lip(strip.snapshot(), .48)
        self.assertEqual(gate.reason, "terrain_ok_jump_unqualified")
        self.assertEqual(len(strip.steps), 1)
        self.assertGreater(strip.steps[0][1], .26)

    def test_early_stop_is_corrected_once_and_rechecked(self):
        class EarlyStop(Strip):
            GAPS = ((.61, 1.46),)
            corrections = 0
            undershoot = .06
            blocked = False

            def advance(self, run, start, *, correction=False):
                if correction:
                    self.corrections += 1
                super().advance(run, start, correction=correction)
                if not correction:
                    self.x -= self.undershoot
                    self.steps[-1] = (self.steps[-1][0], self.x)

            def snapshot(self):
                scan = super().snapshot()
                if self.blocked and len(self.steps) == 1:
                    x = (scan.grid.x >= .14) & (scan.grid.x <= .20)
                    y = (scan.grid.y >= .16) & (scan.grid.y <= .20)
                    for _, frame in scan.grid.history:
                        frame[np.ix_(x, y)] = OBSTACLE
                return scan

        for blocked, undershoot, expected, attempts in (
            (False, .06, "depth_and_qualification_ok", 1),
            (True, .06, "takeoff_correction_floor_not_confirmed", 0),
            (False, -.045, "stopped_outside_takeoff_band", 0),
        ):
            with self.subTest(blocked=blocked, undershoot=undershoot):
                strip = EarlyStop()
                strip.blocked, strip.undershoot = blocked, undershoot
                gate, _ = WallRoute(strip, strip, jump=strip.jump).next_lip(strip.snapshot(), .48)
                self.assertEqual(gate.reason, expected)
                self.assertEqual(strip.corrections, attempts)
                self.assertEqual(len(strip.steps), 1 + attempts)

    def test_refuse_lead_in_from_different_epoch(self):
        strip = Strip()
        before = strip.snapshot()
        strip.advance(.20, before)
        after = strip.snapshot()
        self.assertIsNotNone(before.registered_to(after))
        self.assertIsNone(before.registered_to(replace(after, epoch="reset")))
        self.assertIsNotNone(before.registered_to(replace(after, yaw=math.radians(4.2))))
        self.assertIsNone(before.registered_to(replace(after, yaw=math.radians(5.2))))
        midpoint = replace(after, stamp=before.stamp + 3.)
        farther = replace(after, origin=np.array((.36, 0.)), stamp=before.stamp + 5.2)
        self.assertIsNone(before.registered_to(farther))
        self.assertIsNotNone(before.registered_to(farther, correction_m=.06, correction_from=midpoint))
        self.assertIsNone(before.registered_to(replace(farther, stamp=before.stamp + 6.1),
                                               correction_m=.06, correction_from=midpoint))
        self.assertIsNone(before.registered_to(farther, correction_m=.06,
                                               correction_from=replace(midpoint, epoch="reset")))


if __name__ == "__main__":
    unittest.main()
