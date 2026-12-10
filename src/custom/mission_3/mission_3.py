#!/usr/bin/env python3

from __future__ import annotations

from dataclasses import asdict
import json
import math
import os
import sys
from pathlib import Path

SRC_ROOT = Path(__file__).resolve().parents[2]
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from mission_api import FAIL, Mission, MissionResult, run_standalone  # noqa: E402
from custom.mission_3.stopped_scan import StoppedScan  # noqa: E402
from custom.mission_3.wall_motion import WallMotion  # noqa: E402
from custom.mission_3.wall_route import WALL_DISTANCE_M, WallRoute  # noqa: E402


class Mission3(Mission):
    MISSION = 3

    def __init__(self) -> None:
        super().__init__()
        from rclpy.parameter import Parameter

        self.set_parameters([Parameter("use_sim_time", Parameter.Type.BOOL, True)])
        raw_pitch = os.environ.get("HAIC_M3_CALIBRATED_PITCH_DEG")
        pitch = None if raw_pitch is None else float(raw_pitch)
        self.scan = StoppedScan(self, calibrated_pitch_deg=pitch)

    def follow_from_door(self):
        from custom.common.landmarks import LandmarkId, get_landmark
        from custom.common.navigation_client import NavigationClient

        nav = NavigationClient(self)
        motion = WallMotion(self, self.scan, nav)
        doorway = get_landmark(LandmarkId.CLIFF_ENTRANCE)
        approach = nav.go_to_landmark(doorway.id, yaw=math.pi, timeout=140.)
        if not approach.succeeded:
            return MissionResult(3, FAIL, approach.reason)
        # The in-place turn still swings the support feet. Turn farther back
        # on the public entry platform so the first depth view still sees floor.
        stage_x, stage_y = doorway.x - (WALL_DISTANCE_M - .07), doorway.y + .28
        stage = nav.go_to(stage_x, stage_y, yaw=math.pi, timeout=35.)
        if not stage.succeeded:
            return MissionResult(3, FAIL, stage.reason)
        self.stop()
        position = nav.get_position()
        if (not position.valid or abs(position.x - stage_x) > .20
                or abs(position.y - stage_y) > .14
                or abs(math.remainder(position.yaw - math.pi, math.tau)) > math.radians(18.)):
            return MissionResult(3, FAIL, "entry_staging_pose_not_confirmed")
        start = self.scan.snapshot()
        if start.epoch != position.epoch:
            return MissionResult(3, FAIL, "entry_staging_odometry_epoch_changed")
        wall = motion.align(start, position.yaw, -math.pi / 2,
                            world_start_y=position.y,
                            safe_world_y=(doorway.y - .20, doorway.y + .42))
        self.log(f"[mission 3 wall] left distance {wall.distance_m:.3f} m")

        aligned_position = nav.get_position()
        scan = self.scan.snapshot()
        if (not aligned_position.valid or scan.epoch != start.epoch
                or aligned_position.epoch != scan.epoch
                or abs(aligned_position.x - stage_x) > .22
                or abs(aligned_position.y - doorway.y) > .18):
            return MissionResult(3, FAIL, "entry_platform_pose_not_confirmed")
        # Use only the interior of the public entry platform to seed the
        # camera's underfoot blind band. No stored lip locations are used.
        known_entry_support_m = .48 + (aligned_position.y - doorway.y)

        def log_crossing(number, gate):
            self.log("[mission 3 crossing] " + json.dumps({"number": number, **asdict(gate)}))

        # The simulator's walking interface exists; no competition-qualified
        # G1 jump command/observation adapter is wired to it yet.
        result, crossings = WallRoute(motion, self.scan).crosses(scan, known_entry_support_m, log_crossing)
        return MissionResult(3, FAIL, result.reason, data={**asdict(result), "crossings": crossings})

    def run(self) -> MissionResult:
        try:
            self.begin_mission(3)
            self.stop()
            if os.environ.get("HAIC_M3_ROUTE") == "1":
                return self.follow_from_door()
            if os.environ.get("HAIC_M3_STAGE_AT_ENTRANCE") == "1":
                from custom.common.landmarks import LandmarkId, get_landmark
                from custom.common.navigation_client import NavigationClient

                nav = NavigationClient(self)
                doorway = get_landmark(LandmarkId.CLIFF_ENTRANCE)
                approach = nav.go_to_landmark(doorway.id, yaw=math.pi, timeout=50.)
                if not approach.succeeded:
                    return MissionResult(3, FAIL, approach.reason)
                # Public door geometry, not a stored gap location or a launch point.
                stage = nav.go_to(doorway.x - .65, doorway.y, yaw=-math.pi/2, timeout=20.)
                if not stage.succeeded:
                    return MissionResult(3, FAIL, stage.reason)
                self.stop()
            result = self.scan.collect()
            record = asdict(result)
            self.log("[mission 3 depth] " + json.dumps(record))
            # The geometry result is usable; the airborne actor's legal sensor
            # observations/command handover have not been qualified in ROS.
            return MissionResult(3, FAIL, result.reason, data=record)
        except (RuntimeError, TimeoutError, ValueError) as error:
            self.log(f"[mission 3] {error}")
            return MissionResult(3, FAIL, str(error))
        finally:
            self.stop()


if __name__ == "__main__":
    raise SystemExit(run_standalone(Mission3))
