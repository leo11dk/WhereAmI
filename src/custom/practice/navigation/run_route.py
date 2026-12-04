#!/usr/bin/env python3
"""Practice several world goals in one simulator; officially judge the final goal."""

import argparse
from dataclasses import asdict
import json
import math
from pathlib import Path
import subprocess
import sys
import tempfile
import time

SRC_ROOT = Path(__file__).resolve().parents[3]
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))


from custom.practice.navigation.session import environment, write_inputs, stop_process


def landmark_argument(value):
    from custom.common.landmarks import get_landmark

    try:
        return get_landmark(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(str(exc)) from exc


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    goals = parser.add_mutually_exclusive_group(required=True)
    goals.add_argument('--goal', type=float, nargs=2, action='append')
    goals.add_argument(
        '--landmark', type=landmark_argument, action='append',
        help='Published name, e.g. north_room_entrance; repeat for a route',
    )
    parser.add_argument(
        '--final-yaw', type=float, default=None, help='Optional world yaw, radians'
    )
    parser.add_argument(
        '--timeout', type=float, default=180.0, help='Timeout per requested goal, including its room/corridor waypoints'
    )
    parser.add_argument('--headless', action='store_true')
    parser.add_argument('--slam', action='store_true', help='Use online slam_toolbox mapping')
    parser.add_argument('--door-correction', action=argparse.BooleanOptionalAction, default=True)
    args = parser.parse_args(argv)
    if args.landmark:
        args.goal = [list(target.navigation_xy) for target in args.landmark]
    if any(not math.isfinite(value) for goal in args.goal for value in goal):
        parser.error('goals must contain finite world coordinates')
    if not math.isfinite(args.timeout) or args.timeout <= 0:
        parser.error('--timeout must be finite and positive')
    if args.final_yaw is not None and not math.isfinite(args.final_yaw):
        parser.error('--final-yaw must be finite radians')

    return args


def main(argv=None):
    args = parse_args(argv)
    from mission_api import (
        FAIL,
        FallWatch,
        Mission,
        MissionAborted,
        MissionResult,
        MissionRunner,
    )
    from referee import Referee, default_results_path
    from custom.common.navigation_client import NavigationClient
    from custom.common.landmark_routes import plan_coordinate_route

    class RouteMission(Mission):
        MISSION = 1

        def __init__(self):
            super().__init__()
            self.navigation = NavigationClient(self)

        def run(self):
            self.begin_mission(1, timeout=20.0)
            legs = []
            for index, (x, y) in enumerate(args.goal):
                yaw = args.final_yaw if index == len(args.goal) - 1 else None
                if args.landmark:
                    result = self.navigation.go_to_landmark(
                        args.landmark[index].id, yaw=yaw, timeout=args.timeout
                    )
                    position = self.navigation.get_position()
                    leg = dict(stage='landmark', navigation=asdict(result),
                        position=asdict(position), room=asdict(self.navigation.get_room()))
                    legs.append(leg)
                    self.log('[route] ' + json.dumps(leg))
                    if not result.succeeded:
                        return MissionResult(1, FAIL, result.reason, data={'route': legs})
                    if not position.valid:
                        return MissionResult(1, FAIL, position.reason, data={'route': legs})
                    continue

                goal_deadline = time.monotonic() + args.timeout
                position = self.navigation.get_position()
                while not position.valid and time.monotonic() < goal_deadline:
                    time.sleep(0.05)
                    position = self.navigation.get_position()
                if not position.valid:
                    return MissionResult(1, FAIL, position.reason, data={'route': legs})
                waypoints = plan_coordinate_route((position.x, position.y), (x, y))
                for waypoint in waypoints:
                    remaining = goal_deadline - time.monotonic()
                    if remaining <= 0:
                        return MissionResult(1, FAIL, 'coordinate route timed out',
                                             data={'route': legs})
                    result = self.navigation.go_to(*waypoint.xy,
                        yaw=yaw if waypoint is waypoints[-1] else None,
                        timeout=remaining)
                    position = self.navigation.get_position()
                    room = self.navigation.get_room()
                    leg = dict(stage=waypoint.stage, navigation=asdict(result),
                        position=asdict(position), room=asdict(room),
                        expected_region=waypoint.expected_region)
                    legs.append(leg)
                    self.log('[route] ' + json.dumps(leg))
                    if not result.succeeded:
                        return MissionResult(1, FAIL, result.reason, data={'route': legs})
                    if not position.valid:
                        return MissionResult(1, FAIL, position.reason, data={'route': legs})
                    if (waypoint.expected_region
                            and (not room.valid or room.region != waypoint.expected_region)):
                        return MissionResult(1, FAIL,
                            'ROUTE_REGION_NOT_CONFIRMED: ' + waypoint.stage,
                            data={'route': legs})
            return self.result(route=legs)

    child_environment = environment(args.headless)
    with tempfile.TemporaryDirectory(prefix='haic_route_') as directory:
        directory = Path(directory)
        runtime = json.loads((SRC_ROOT / 'custom/common/config/navigation.json').read_text())
        runtime['door_landmark_correction'] = args.door_correction
        if args.slam:
            runtime.update(online_mapping=True, use_slam_toolbox=True)
        runtime_path = directory / 'runtime.json'
        runtime_path.write_text(json.dumps(runtime))
        child_environment['HAIC_NAV_CONFIG'] = str(runtime_path)
        scenario, config = write_inputs(directory, args.goal[-1], args.headless)
        command = [
            sys.executable,
            str(SRC_ROOT / 'main.py'),
            '--sim-only',
            '--scenario',
            str(scenario),
            '--config',
            str(config),
        ]
        child = subprocess.Popen(
            command, cwd=SRC_ROOT, env=child_environment, start_new_session=True
        )
        referee = Referee(
            default_results_path(SRC_ROOT),
            run={
                'mode': 'continuous-route',
                'mapping_backend': 'slam_toolbox' if args.slam else 'configured-default',
                'goals_world': args.goal,
                'door_landmark_correction': args.door_correction,
                'landmark_references_world': (
                    [target.xy for target in args.landmark] if args.landmark else None
                ),
                'landmark_ids': (
                    [target.id.value for target in args.landmark]
                    if args.landmark else None
                ),
                'final_yaw_world': args.final_yaw,
                'intermediate_checks': 'sensor estimates; official referee judges final goal',
            },
        )
        try:
            with MissionRunner('route_runner') as runner:
                runner.api.wait_for_sim(timeout=90.0)
                mission = runner.start(RouteMission)
                referee.begin(1, rooms=runner.api.m4_rooms)
                try:
                    with FallWatch(runner.api):
                        result = mission.run()
                except MissionAborted as exc:
                    result = MissionResult(1, FAIL, str(exc))
                finally:
                    mission.stop()
                record = referee.finish(runner.api, result)
                runner.finish(mission)
            referee.close(complete=True)
            return 0 if record['success'] and result.status != FAIL else 1
        except KeyboardInterrupt:
            return 130
        finally:
            stop_process(child)


if __name__ == '__main__':
    raise SystemExit(main())
