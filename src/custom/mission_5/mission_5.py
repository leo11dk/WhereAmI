#!/usr/bin/env python3
"""Mission 5. Drive the Panda with Team 14's fine-tuned pi0.5 policy."""

from __future__ import annotations

import sys
import time
from pathlib import Path

SRC_ROOT = Path(__file__).resolve().parents[2]
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from mission_api import Mission, MissionResult, run_standalone
from custom.mission_5.gpu_connection import GpuPolicy
from custom.mission_5.panda_policy import CAMERAS, Sensors, world_command

CHUNK = 10
MOTION_SECONDS = 120.0
ACTION_PERIOD = 0.1


class Mission5(Mission):
    MISSION = 5

    def __init__(self) -> None:
        super().__init__()

    def _rollout(self):
        from rclpy.qos import qos_profile_sensor_data
        from sensor_msgs.msg import Image, JointState
        from std_msgs.msg import Float64MultiArray

        sensors = Sensors()
        for key, kind, topic in (
            ("desk", Image, CAMERAS[0]),
            ("wrist", Image, CAMERAS[1]),
            ("joints", JointState, "/panda/joint_states"),
        ):
            self.create_subscription(
                kind, topic, lambda msg, key=key: sensors.update(key, msg),
                qos_profile_sensor_data,
            )
        commands = self.create_publisher(Float64MultiArray, "/panda/eef_delta_command", 10)

        self.log("[Panda] Waiting for live cameras and joint sensors")
        sensors.observation(time.monotonic() + 12.)
        self.log("[Panda] Starting Team 14 final50 policy, step 79999")
        with GpuPolicy() as policy:
            # As in the evaluated client, discard the first inference (JAX warm-up).
            preview = sensors.observation(time.monotonic() + 5.)
            policy.infer(preview, time.monotonic() + 120.)
            ready_by = time.monotonic() + 5.
            while not commands.get_subscription_count():
                if time.monotonic() >= ready_by:
                    raise RuntimeError("Simulator did not subscribe to Panda commands")
                time.sleep(.05)

            self.log(f"[Panda] Policy ready. Executing up to {CHUNK} actions per fresh observation")
            end = time.monotonic() + MOTION_SECONDS
            sent = 0
            while time.monotonic() < end:
                try:
                    obs = sensors.observation(min(end, time.monotonic() + 5.))
                    actions = policy.infer(obs, min(end, time.monotonic() + 15.))
                except TimeoutError:
                    if time.monotonic() < end:
                        raise
                    break
                for action in actions[:CHUNK]:
                    if time.monotonic() >= end:
                        break
                    sensors.check_live()
                    if not commands.get_subscription_count():
                        raise RuntimeError("Lost the simulator command subscriber")
                    commands.publish(Float64MultiArray(data=world_command(action)))
                    sent += 1
                    time.sleep(min(ACTION_PERIOD, max(0., end - time.monotonic())))
            self.log(f"[Panda] Sent {sent} commands. Returning control to the referee.")

    def run(self) -> MissionResult:
        self.begin_mission(5)
        self.stop()
        try:
            self._rollout()
        except Exception as exc:
            self.log(f"[Panda] Stopped early. {type(exc).__name__} {exc}")
        finally:
            self.stop()
        return self.result()


if __name__ == "__main__":
    raise SystemExit(run_standalone(Mission5))
