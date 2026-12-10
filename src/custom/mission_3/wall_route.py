"""Mission 3 geometry and route logic. No map of gap positions or simulator state."""
from __future__ import annotations

from dataclasses import dataclass, replace
import math

import numpy as np

from .gap_guard import CELL, DROP, FLOOR, JUMP_DISTANCE, OBSTACLE, TOE_CLEARANCE, GateResult
from .stopped_scan import (
    MAX_SCAN_REGISTRATION_YAW_RAD, MAX_TAKEOFF_CORRECTION_M, DepthSnapshot, in_heading,
)

WALL_DISTANCE_M = .65
LEAD_IN_M = .20
STOP_BAND_M = 2 * CELL
MAX_STEP_M = .26
MAX_TAKEOFF_STEP_M = .31
WALK_LATERAL_LIMIT_M = .07
WALK_CORRIDOR_HALF_WIDTH_M = .24
WALK_STEP_HEADING_LIMIT_RAD = math.radians(7.)
CORRECTION_OVERRUN_M = .045
CORRECTION_LATERAL_LIMIT_M = .035
CORRECTION_YAW_LIMIT_RAD = math.radians(4.)


@dataclass(frozen=True)
class Wall:
    distance_m: float
    heading_rad: float


def left_wall(points: np.ndarray) -> Wall | None:
    """Fit a forward-running wall in robot XY; tolerate doorways and outliers."""
    x, y = points.T
    candidates = points[(x >= -.70) & (x <= 2.20) & (y >= .25) & (y <= 1.25)]
    if len(candidates) < 8:
        return None
    candidates = candidates[np.argsort(candidates[:, 0])]
    sampled = candidates[np.linspace(0, len(candidates) - 1, 20).astype(int)]
    best = None
    for i, first in enumerate(sampled[:-1]):
        delta = sampled[i+1:] - first
        for dx, dy in delta[(delta[:, 0] >= .45) & (abs(delta[:, 1]) <= .38 * delta[:, 0])]:
            slope = dy / dx
            residual = abs(candidates[:, 1] - first[1] - slope * (candidates[:, 0] - first[0]))
            mask = residual <= .045
            if best is None or int(mask.sum()) > best[0]:
                best = int(mask.sum()), mask
    if best is None or best[0] < 8:
        return None
    inliers = candidates[best[1]]
    if np.ptp(inliers[:, 0]) < .55 or not np.any(inliers[:, 0] >= .25):
        return None
    slope, intercept = np.linalg.lstsq(
        np.column_stack((inliers[:, 0], np.ones(len(inliers)))), inliers[:, 1], rcond=None,
    )[0]
    distance = intercept / math.hypot(1., slope)
    if not .30 <= distance <= 1.10 or abs(slope) > .38:
        return None
    return Wall(float(distance), math.atan(slope))


def steering(wall: Wall, desired_m: float = WALL_DISTANCE_M) -> float:
    return max(-.20, min(.20, 1.20 * wall.heading_rad + 1.05 * (wall.distance_m - desired_m)))


@dataclass(frozen=True)
class FloorSurvey:
    start_m: float
    end_m: float
    lip_m: float | None


def survey_floor(scan: DepthSnapshot) -> FloorSurvey | None:
    """Measure a single uninterrupted WALK corridor, not the landing shelf."""
    grid = scan.grid
    # Keep the certified strip wider than the peak lateral excursion seen
    # during gait startup. A missing return anywhere in it is not walkable.
    lane = grid.fused(scan.stamp)[:, abs(grid.y) <= WALK_CORRIDOR_HALF_WIDTH_M + 1e-9]
    floor = np.all(lane == FLOOR, axis=1)
    drops = np.all(lane == DROP, axis=1)
    observed = np.flatnonzero((grid.x >= scan.toe) & (floor | drops))
    if not len(observed):
        return None
    start = int(observed[0])
    if not floor[start] or grid.x[start] - scan.toe > .46:
        return None
    near_blind_band = lane[(grid.x >= scan.toe) & (grid.x < grid.x[start])]
    if np.any((near_blind_band == DROP) | (near_blind_band == OBSTACLE)):
        return None
    end = start
    while end < len(floor) and floor[end]:
        end += 1
    floor_end = float(grid.x[end - 1] + CELL / 2)
    # A slightly angled lip can span multiple rows across the lane. Count
    # WALK support only up to the first unconfirmed row, but label it a lip
    # if a continuous drop follows just beyond it without a blocking return.
    lip = None
    for first_drop in range(end, min(end + 3, len(drops) - 3)):
        if np.any(lane[end:first_drop] == OBSTACLE):
            break
        if np.all(drops[first_drop:first_drop+4]):
            lip = floor_end
            break
    return FloorSurvey(float(grid.x[start] - CELL / 2), floor_end, lip)


class WallRoute:
    """Stop-scan, make a bounded advance, and rescan. Only a qualified jump resumes the route."""

    def __init__(self, motion, depth, *, jump=None):
        self.motion = motion
        self.depth = depth
        self.jump = jump

    def _takeoff_decision(self, lead: DepthSnapshot, final: DepthSnapshot, *, correction_m=0.,
                          correction_from: DepthSnapshot | None = None) -> GateResult:
        registered = lead.registered_to(final, correction_m=correction_m, correction_from=correction_from)
        if registered is None:
            return GateResult("HOLD", "lead_in_registration_out_of_bounds")
        elapsed = final.stamp - correction_from.stamp if correction_from is not None else 0.
        result = final.grid.decide(final.stamp, final.stance, toe_x_m=final.toe,
                                   registered_lead_in=registered, correction_elapsed_s=elapsed,
                                   policy_qualified=self.jump is not None)
        if (result.toe_to_edge_m is not None
                and abs(result.toe_to_edge_m - TOE_CLEARANCE) > STOP_BAND_M):
            result = replace(result, status="HOLD", reason="stopped_outside_takeoff_band")
        return replace(result, camera_floor_pitch_deg=final.pitch)

    def _finish_takeoff_approach(self, lead: DepthSnapshot, floor: FloorSurvey, remaining: float):
        self.motion.advance(remaining - TOE_CLEARANCE, lead)
        final = self.depth.snapshot()
        result = self._takeoff_decision(lead, final)
        clearance = result.toe_to_edge_m
        if (result.reason != "stopped_outside_takeoff_band" or clearance is None
                or floor.lip_m is None or clearance <= TOE_CLEARANCE):
            return result, final

        correction = clearance - TOE_CLEARANCE
        if not STOP_BAND_M < correction <= MAX_TAKEOFF_CORRECTION_M:
            return result, final

        # The lead-in's walking strip already overlaps the certified floor
        # behind it. Keep the correction's entire swept patch inside that
        # strip, including room for coasting and changes in the leading toe.
        forward, lateral = in_heading(final.origin - lead.origin, lead.yaw)
        yaw = math.remainder(final.yaw - lead.yaw, math.tau)
        c, s = math.cos(yaw), abs(math.sin(yaw))
        expected_clearance = (floor.lip_m - forward) / c - final.toe
        swept_front = final.toe + correction + CORRECTION_OVERRUN_M + .025
        swept_side = .21
        if (abs(expected_clearance - clearance) > 2 * CELL
                or forward + c * swept_front + s * swept_side > floor.end_m
                or abs(lateral) + s * swept_front + c * swept_side > WALK_CORRIDOR_HALF_WIDTH_M):
            return replace(result, reason="takeoff_correction_floor_not_confirmed"), final
        grid = final.grid
        swept = grid.fused(final.stamp)[np.ix_(
            (grid.x >= final.toe - CELL) & (grid.x <= swept_front), abs(grid.y) <= swept_side,
        )]
        if np.any((swept == DROP) | (swept == OBSTACLE)):
            return replace(result, reason="takeoff_correction_floor_not_confirmed"), final

        self.motion.advance(correction, final, correction=True)
        adjusted = self.depth.snapshot()
        dx, dy = in_heading(adjusted.origin - final.origin, final.yaw)
        turn = abs(math.remainder(adjusted.yaw - final.yaw, math.tau))
        if (adjusted.epoch != final.epoch or not .015 <= dx <= correction + CORRECTION_OVERRUN_M
                or abs(dy) > CORRECTION_LATERAL_LIMIT_M or turn > CORRECTION_YAW_LIMIT_RAD):
            return GateResult("HOLD", "takeoff_correction_motion_not_confirmed"), adjusted
        return self._takeoff_decision(lead, adjusted, correction_m=correction, correction_from=final), adjusted

    def next_lip(self, start: DepthSnapshot, trusted_front_m: float) -> tuple[GateResult, DepthSnapshot]:
        scan = start
        for _ in range(26):
            floor = survey_floor(scan)
            if floor is None or floor.start_m > trusted_front_m + .01:
                return GateResult("HOLD", "walking_floor_not_confirmed"), scan
            if floor.lip_m is not None:
                remaining = floor.lip_m - scan.toe
                if remaining < TOE_CLEARANCE + .08:
                    return GateResult("HOLD", "need_earlier_view_of_near_lip", remaining), scan
                # A positively bracketed lip supports one slightly longer
                # final advance. Don't insert an extra stop where the camera
                # might have lost its view of the near lip.
                if remaining <= TOE_CLEARANCE + MAX_TAKEOFF_STEP_M:
                    return self._finish_takeoff_approach(scan, floor, remaining)

            # Stop far enough back to see the lip in the shallow camera view.
            # An unknown cell is the end of verified floor, not permission to walk.
            advance = min(MAX_STEP_M, floor.end_m - scan.toe - TOE_CLEARANCE - LEAD_IN_M)
            if advance < .035:
                return GateResult("HOLD", "no_safe_forward_step"), scan
            self.motion.advance(advance, scan)
            new = self.depth.snapshot()
            offset = in_heading(new.origin - scan.origin, scan.yaw)
            yaw_change = abs(math.remainder(new.yaw - scan.yaw, math.tau))
            if (new.epoch != scan.epoch or not .015 <= offset[0] <= advance + .065
                    or abs(offset[1]) > .035 or yaw_change > WALK_STEP_HEADING_LIMIT_RAD):
                return GateResult("HOLD", "walking_scan_registration_out_of_bounds"), new
            # This is only a bounded handoff between walking steps; the new
            # scan must still overlap certified floor. Two-view takeoff
            # registration separately enforces the tighter five degrees.
            trusted_front_m = float(floor.end_m - offset[0] - .045)
            scan = new
        return GateResult("HOLD", "no_lip_within_bounded_search"), scan

    def crosses(self, start: DepthSnapshot, trusted_front_m: float, on_result):
        """Return the first hold or all three verified crossings."""
        for number in range(1, 4):
            gate, takeoff = self.next_lip(start, trusted_front_m)
            on_result(number, gate)
            if gate.status != "ARM" or self.jump is None:
                return gate, number - 1
            # Contract: a qualified adapter returns only after a real flight and
            # verified stable two-foot recovery (False on failed transfer/jump).
            if not self.jump(JUMP_DISTANCE):
                return GateResult("HOLD", "jump_or_recovery_failed"), number - 1
            if number == 3:
                return GateResult("DONE", "three_crossings_recovered"), number
            start = self.depth.snapshot()
            displacement = in_heading(start.origin - takeoff.origin, takeoff.yaw)
            yaw = abs(math.remainder(start.yaw - takeoff.yaw, math.tau))
            if (start.epoch != takeoff.epoch or not 1.30 <= displacement[0] <= 1.85
                    or abs(displacement[1]) > .08 or yaw > math.radians(15.)):
                return GateResult("HOLD", "landing_pose_outside_route_corridor"), number
            grid = takeoff.grid
            cells = grid.fused(takeoff.stamp)
            if yaw > MAX_SCAN_REGISTRATION_YAW_RAD:
                # Leave enough observed platform around both feet for the
                # correction. A large yaw must not start an unplanned turn
                # near an unobserved lip.
                patch_x = abs(grid.x - displacement[0]) <= .26
                patch_y = abs(grid.y - displacement[1]) <= .26
                if not np.all(cells[np.ix_(patch_x, patch_y)] == FLOOR):
                    return GateResult("HOLD", "landing_turn_floor_not_confirmed"), number
                self.motion.realign_after_landing(start, takeoff.yaw)
                aligned = self.depth.snapshot()
                movement = float(np.linalg.norm(aligned.origin - start.origin))
                start = aligned
                displacement = in_heading(start.origin - takeoff.origin, takeoff.yaw)
                yaw = abs(math.remainder(start.yaw - takeoff.yaw, math.tau))
                if (start.epoch != takeoff.epoch or movement > .09 or abs(displacement[1]) > .08
                        or yaw > MAX_SCAN_REGISTRATION_YAW_RAD
                        or not 1.30 <= displacement[0] <= 1.85):
                    return GateResult("HOLD", "landing_wall_realignment_not_confirmed"), number
            # Check a wider strip of the previously measured platform to
            # account for alignment error; don't assume floor beyond it.
            width = WALK_CORRIDOR_HALF_WIDTH_M + abs(displacement[1]) + .04
            supported = np.all(cells[:, abs(grid.y) <= width] == FLOOR, axis=1)
            beginning = int(np.searchsorted(grid.x, displacement[0]))
            end = beginning
            while end < len(supported) and supported[end]:
                end += 1
            if end == beginning:
                return GateResult("HOLD", "cannot_confirm_floor_after_landing"), number
            trusted_front_m = float(grid.x[end - 1] - displacement[0] - .065)
        raise AssertionError("crossing count is fixed")
