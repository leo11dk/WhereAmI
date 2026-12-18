#!/usr/bin/env python3
"""Mission 1 delegates reusable movement to the common navigation client."""

from pathlib import Path
import sys

SRC_ROOT = Path(__file__).resolve().parents[2]
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from custom.common.walking.mission import WalkingMission as Mission
from mission_api import FAIL, MissionResult, run_standalone
from custom.common.navigation_client import NavigationClient, finite_goal


class Mission1(Mission):
    MISSION = 1

    def __init__(self):
        super().__init__()
        self.navigation = NavigationClient(self)

    def run(self) -> MissionResult:
        try:
            self.begin_mission(1, timeout=20.0)
            value = self.params.get('goal')
            if value is None:
                value = self.m1_goal
            x, y = finite_goal(value)
            result = self.navigation.go_to(x, y)
            if not result.succeeded:
                return MissionResult(1, FAIL, result.reason)
            return self.result(
                goal_world=list(result.goal_world),
                goal_map=list(result.goal_map),
                navigation_id=result.goal_id,
            )
        except Exception as exc:
            self.log('[mission 1] ' + type(exc).__name__ + ': ' + str(exc))
            return MissionResult(1, FAIL, type(exc).__name__ + ': ' + str(exc))
        finally:
            self.stop()


if __name__ == '__main__':
    raise SystemExit(run_standalone(Mission1))
