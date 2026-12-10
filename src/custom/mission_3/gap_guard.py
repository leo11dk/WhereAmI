"""Depth-only gap measurements in a level, takeoff-centred frame.

The caller estimates the camera transform from allowed sensors at the image
stamp; no simulator state, layout or global map coordinates are used here.
"""
from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np

UNKNOWN, FLOOR, DROP, OBSTACLE = range(4)
CELL = .02
TOE_CLEARANCE = .20
JUMP_DISTANCE = 1.60
MAX_JUMP_DISTANCE = 2.00
FAR_EDGE_TRANSITION_M = .16
MAX_LEAD_IN_AGE_S = 5.
MAX_CORRECTION_AGE_S = 3.


@dataclass(frozen=True)
class Camera:
    fx: float
    fy: float
    cx: float
    cy: float


@dataclass(frozen=True)
class StandStatus:
    xy_error_m: float
    yaw_error_deg: float
    speed_mps: float
    still_s: float

    def aligned(self) -> bool:
        return (0 <= self.xy_error_m <= .05 and abs(self.yaw_error_deg) <= 5
                and 0 <= self.speed_mps <= .06 and self.still_s >= .25)


@dataclass(frozen=True)
class GateResult:
    status: str
    reason: str
    toe_to_edge_m: float | None = None
    gap_width_m: float | None = None
    footprint_has_floor: bool = False
    camera_floor_pitch_deg: float | None = None


def decode_depth32(data, width: int, height: int, step: int, big_endian: bool) -> np.ndarray:
    """Decode sensor_msgs/Image 32FC1 in metres, including row padding."""
    if width <= 0 or height <= 0 or step < width * 4 or len(data) != height * step:
        raise ValueError("Invalid 32FC1 dimensions, stride or byte count.")
    dtype = np.dtype(">f4" if big_endian else "<f4")
    return np.ndarray((height, width), dtype=dtype, buffer=memoryview(data),
                      strides=(step, 4)).astype(np.float32, copy=True)


def mount_transform(camera_in_pelvis: np.ndarray, sole_points_in_pelvis: np.ndarray,
                    imu_accel_in_pelvis: np.ndarray, imu_gyro_in_pelvis: np.ndarray,
                    pelvis_xy_in_takeoff: tuple[float, float],
                    yaw_from_takeoff_rad: float) -> tuple[np.ndarray, float]:
    """Build the level camera pose from static IMU, joint TF and sensor odometry.

    Use synchronized values when standing; odom supplies only planar XY/yaw.
    Sole points must be computed from both feet's joint transforms (4 per foot).
    Raises rather than treating a moving IMU or inconsistent feet as a floor.
    """
    if (camera_in_pelvis.shape != (4, 4) or sole_points_in_pelvis.shape != (8, 3)
            or imu_accel_in_pelvis.shape != (3,) or imu_gyro_in_pelvis.shape != (3,)
            or not np.isfinite(camera_in_pelvis).all()
            or not np.isfinite(sole_points_in_pelvis).all()):
        raise ValueError("Camera, both sole footprints and IMU vectors are required.")
    magnitude = float(np.linalg.norm(imu_accel_in_pelvis))
    if not (9.3 <= magnitude <= 10.3 and np.linalg.norm(imu_gyro_in_pelvis) <= .12):
        raise ValueError("IMU is not stationary enough to infer the ground normal.")
    ux, uy, uz = imu_accel_in_pelvis / magnitude
    pitch = math.asin(float(-ux))
    roll = math.atan2(uy, uz)
    pitch_c, pitch_s = math.cos(pitch), math.sin(pitch)
    roll_c, roll_s = math.cos(roll), math.sin(roll)
    yaw_c, yaw_s = math.cos(yaw_from_takeoff_rad), math.sin(yaw_from_takeoff_rad)
    level = np.array([[pitch_c, pitch_s * roll_s, pitch_s * roll_c],
                      [0., roll_c, -roll_s],
                      [-pitch_s, pitch_c * roll_s, pitch_c * roll_c]])
    heading = np.array([[yaw_c, -yaw_s, 0.], [yaw_s, yaw_c, 0.], [0., 0., 1.]])
    rotation = heading @ level
    soles = sole_points_in_pelvis @ rotation.T
    foot_heights = soles[:, 2].reshape(2, 4).min(axis=1)
    if abs(float(foot_heights[0] - foot_heights[1])) > .045:
        raise ValueError("Feet are not consistent with one local ground plane.")
    pelvis_transform = np.eye(4)
    pelvis_transform[:3, :3] = rotation
    pelvis_transform[:3, 3] = (*pelvis_xy_in_takeoff, -float(foot_heights.mean()))
    return pelvis_transform @ camera_in_pelvis, float(soles[:, 0].max() + pelvis_xy_in_takeoff[0])


class DepthGrid:
    """Fuse synchronized axial-depth images in the planned takeoff frame.

    For each XY cell, compare the observed depth against the depth of a ray
    hitting the nominal floor at that cell. Missing depth is unknown, not a gap.
    """
    def __init__(self):
        self.x = np.arange(-.14, MAX_JUMP_DISTANCE + .26, CELL)
        self.y = np.arange(-.42, .44, CELL)
        x_grid, y_grid = np.meshgrid(self.x, self.y, indexing="ij")
        self.points = np.stack((x_grid, y_grid, np.zeros_like(x_grid)), axis=-1)
        self.history: list[tuple[float, np.ndarray]] = []

    def add(self, depth_m: np.ndarray, optics: Camera, camera_to_ground: np.ndarray,
            stamp_s: float):
        if depth_m.ndim != 2 or camera_to_ground.shape != (4, 4):
            raise ValueError("Expected a 2D axial-depth image and a 4x4 rigid transform.")
        if not math.isfinite(stamp_s) or (self.history and stamp_s <= self.history[-1][0]):
            raise ValueError("Frames require distinct, increasing source timestamps.")
        rotation, origin = camera_to_ground[:3, :3], camera_to_ground[:3, 3]
        if (not np.isfinite(camera_to_ground).all() or not .4 < origin[2] < 2.0
                or not np.allclose(rotation.T @ rotation, np.eye(3), atol=.002)
                or not np.isclose(np.linalg.det(rotation), 1.0, atol=.002)
                or not np.allclose(camera_to_ground[3], (0., 0., 0., 1.))
                or not all(map(math.isfinite, (optics.fx, optics.fy, optics.cx, optics.cy)))
                or min(optics.fx, optics.fy) <= 0):
            raise ValueError("Invalid camera transform or intrinsics.")
        optical = (self.points - origin) @ rotation
        expected = optical[..., 2]
        denominator = np.where(expected > .10, expected, 1.)
        u = np.rint(optics.fx * optical[..., 0] / denominator + optics.cx).astype(int)
        v = np.rint(optics.fy * optical[..., 1] / denominator + optics.cy).astype(int)
        height, width = depth_m.shape
        visible = (expected > .10) & (u >= 0) & (u < width) & (v >= 0) & (v < height)
        hit = np.zeros_like(expected)
        hit[visible] = depth_m[v[visible], u[visible]]
        valid = visible & np.isfinite(hit) & (hit >= .20) & (hit <= 10.)
        hit_height = origin[2] * (1. - hit / denominator)
        cell = np.zeros(expected.shape, dtype=np.uint8)
        cell[valid & (abs(hit_height) <= .045)] = FLOOR
        cell[valid & (hit_height <= -.14)] = DROP
        cell[valid & (hit_height >= .08)] = OBSTACLE
        # The local scan is meant for one stopped pose, not a persistent map.
        self.history = [pair for pair in self.history if stamp_s - pair[0] <= .8]
        self.history.append((stamp_s, cell))

    def fused(self, now_s: float) -> np.ndarray:
        fused = np.zeros(self.points.shape[:2], dtype=np.uint8)
        if not self.history or not 0 <= now_s - self.history[-1][0] <= .40:
            return fused
        recent = [cell for stamp, cell in self.history if 0 <= now_s - stamp <= .8]
        if len(recent) < 2:
            return fused
        seen = np.stack(recent)
        floors = np.sum(seen == FLOOR, axis=0)
        drops = np.sum(seen == DROP, axis=0)
        blocks = np.sum(seen == OBSTACLE, axis=0)
        fused[(floors >= 2) & (drops == 0) & (blocks == 0)] = FLOOR
        fused[(drops >= 2) & (floors == 0) & (blocks == 0)] = DROP
        fused[blocks > 0] = OBSTACLE
        return fused

    def decide(self, now_s: float, stance: StandStatus, *, toe_x_m: float,
               target_m: float = JUMP_DISTANCE, policy_qualified: bool = False,
               registered_lead_in: DepthGrid | None = None, correction_elapsed_s: float = 0.) -> GateResult:
        """The optional earlier view must already use this takeoff frame.

        It can supplement the near lip only, never provide landing support.
        The caller must verify the relative pose and unchanged odometry epoch.
        A correction extends the lead-in window only by its actual elapsed
        time, after a separately verified stop at the end of the first move.
        """
        if not 0 < target_m <= MAX_JUMP_DISTANCE:
            raise ValueError("Unsupported jump target distance.")
        if not 0 <= correction_elapsed_s <= MAX_CORRECTION_AGE_S:
            raise ValueError("Takeoff correction took too long.")
        if not stance.aligned() or not .04 <= toe_x_m <= .18:
            return GateResult("HOLD", "pose_not_aligned_or_still")
        cells = self.fused(now_s)
        lane_y = abs(self.y) <= .16
        lane = cells[:, lane_y]
        if registered_lead_in is not None and registered_lead_in.history and self.history:
            earlier = registered_lead_in.history[-1][0]
            latest = self.history[-1][0]
            if 0 < latest - earlier <= MAX_LEAD_IN_AGE_S + correction_elapsed_s and 0 <= now_s - latest <= .40:
                near = (self.x >= toe_x_m) & (self.x <= toe_x_m + TOE_CLEARANCE + .15)
                prior = registered_lead_in.fused(earlier)[np.ix_(near, lane_y)]
                live = lane[near]
                conflict = (live != UNKNOWN) & (prior != UNKNOWN) & (live != prior)
                if conflict.any():
                    return GateResult("HOLD", "registered_views_disagree_near_lip")
                lane[near] = np.where(live == UNKNOWN, prior, live)
        support = np.all(lane == FLOOR, axis=1)
        drop = np.all(lane == DROP, axis=1)

        # Look for the first confirmed depression starting ahead of the toe.
        candidates = np.flatnonzero((self.x >= toe_x_m) & drop)
        if not len(candidates):
            return GateResult("HOLD", "no_confirmed_drop")
        near = int(candidates[0])
        before = np.arange(max(0, near - 3), near)
        near_edge_m = float(self.x[near] - CELL / 2)
        clearance = near_edge_m - toe_x_m
        if not any(support[before]) or abs(clearance - TOE_CLEARANCE) > .065:
            return GateResult("HOLD", "edge_unbracketed_or_not_0p2m", clearance)
        if not np.all(drop[near:near+4]):
            return GateResult("HOLD", "drop_not_continuous", clearance)
        end = near
        while end < len(drop) and drop[end]:
            end += 1
        # Rays just before the far lip often hit the vertical face. Those
        # columns are unknown, so bracket the lip with measured floor rather
        # than assuming the first non-drop column is itself the far edge.
        limit = end + round(FAR_EDGE_TRANSITION_M / CELL) + 1
        after = np.flatnonzero(support[end:limit])
        if not len(after):
            return GateResult("HOLD", "far_edge_not_visible", clearance)
        first_floor = end + int(after[0])
        if np.any(lane[end:first_floor] == OBSTACLE):
            return GateResult("HOLD", "far_edge_occluded", clearance)
        if first_floor + 2 > len(support) or not np.all(support[first_floor:first_floor+2]):
            return GateResult("HOLD", "far_edge_not_confirmed", clearance)
        far_edge_m = float(self.x[first_floor] - CELL / 2)
        width = far_edge_m - near_edge_m

        # Approximate rectangular sole polygons from the archived G1 collision
        # geometry, inflated for clearance and up to 7 cm forward error.
        # The qualified deployment policy must actually meet that bound.
        heel = target_m - .08 - .07 - .05
        toe = target_m + .10 + .07 + .05
        x_indices = (self.x >= heel - CELL / 2) & (self.x <= toe + CELL / 2)
        left = (self.y >= .04 - CELL / 2) & (self.y <= .21 + CELL / 2)
        right = (self.y >= -.21 - CELL / 2) & (self.y <= -.04 + CELL / 2)
        footprint = cells[np.ix_(x_indices, left | right)]
        if not footprint.size or not np.all(footprint == FLOOR):
            return GateResult("HOLD", "landing_envelope_not_supported", clearance, width)
        if not policy_qualified:
            return GateResult("HOLD", "terrain_ok_jump_unqualified", clearance, width, True)
        return GateResult("ARM", "depth_and_qualification_ok", clearance, width, True)
