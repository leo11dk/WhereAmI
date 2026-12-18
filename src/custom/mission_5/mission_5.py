#!/usr/bin/env python3
"""Team 14 Panda. Use the fine-tuned policy for pickup and transport.

The desk camera and arm encoders guide drift correction and final insertion.
Set M5_XY_TEST=0 and M5_PLACE_TEST=0 to turn off those two corrections.
"""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path

import numpy as np

SRC_ROOT = Path(__file__).resolve().parents[2]
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from custom.mission_5.feedback import Feedback
from custom.mission_5.gpu_connection import GpuPolicy
from custom.mission_5.panda_policy import CAMERAS, Sensors, world_command
from custom.mission_5.placement import place
from custom.mission_5.transport import Dome
from mission_api import Mission, MissionResult, run_standalone

MOTION_SECONDS = 120.0
ACTION_PERIOD = 0.1


def motion_trace(number, phase, start, current, executed, limit, inference_ms):
    """Compare one published prefix with the next fresh joint observation.

    Both translations are in the Panda base frame. A sum of commanded
    deltas is a reference, since the physical response can lag the command.
    """
    requested = executed[:, :3].clip(-1, 1).sum(axis=0) * 5.0
    measured = (current[:3] - start[:3]) * 100.0
    grip = "".join("C" if row[6] >= 0 else "O" for row in executed)
    start_gap = abs(start[6] - start[7]) * 1000
    end_gap = abs(current[6] - current[7]) * 1000

    def vector(values):
        return ",".join(f"{component:+.2f}" for component in values)

    return (
        f"[trace] #{number} {phase} n={len(executed)}/{limit} infer={inference_ms:.0f}ms "
        f"grip={grip or '-'} jaw={start_gap:.1f}->{end_gap:.1f}mm "
        f"cmd_cm=({vector(requested)}) measured_cm=({vector(measured)})"
    )


class Mission5(Mission):
    MISSION = 5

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
                kind,
                topic,
                lambda msg, key=key: sensors.update(key, msg),
                qos_profile_sensor_data,
            )
        commands = self.create_publisher(Float64MultiArray, "/panda/eef_delta_command", 10)

        self.log("[Panda] Waiting for live cameras and joint sensors")
        sensors.observation(time.monotonic() + 12.0)
        self.log("[Panda] Starting Team 14 final50 policy, step 79999")
        with GpuPolicy() as policy:
            # As in the evaluated client, discard the first inference (JAX warm-up).
            preview = sensors.observation(time.monotonic() + 5.0)
            policy.infer(preview, time.monotonic() + 120.0)
            ready_by = time.monotonic() + 5.0
            while not commands.get_subscription_count():
                if time.monotonic() >= ready_by:
                    raise RuntimeError("Simulator did not subscribe to Panda commands")
                time.sleep(0.05)

            use_placement = os.getenv("M5_PLACE_TEST", "1") == "1"
            self.log(f"[Panda] Policy ready. Carry limit 5, visual placement={use_placement}.")
            monitor = Feedback(self.log)
            grasp = None
            dome = Dome()
            end = time.monotonic() + MOTION_SECONDS
            sent = predictions = 0
            previous = None
            finished = False
            while time.monotonic() < end:
                try:
                    obs = sensors.observation(min(end, time.monotonic() + 5.0))
                    if previous is not None:
                        phase, start, executed, limit, inference_ms = previous
                        if phase == "carrying" and dome.center is not None:
                            dome.track(start, obs[2], self.log)
                        self.log(
                            motion_trace(
                                predictions, phase, start, obs[2], executed, limit, inference_ms
                            )
                        )
                    # At the chunk boundary we are already about to replan.
                    if monitor.observe(sensors.observation_stamp, *obs) == "finish":
                        finished = True
                        break
                    if (
                        use_placement
                        and grasp is not None
                        and monitor.phase == "carrying"
                        and dome.center is not None
                        and monitor.ref is not None
                        and obs[2][2] >= 0.29
                        and np.linalg.norm(obs[2][:2] - dome.center[:2]) < 0.12
                    ):
                        place(
                            self,
                            sensors,
                            commands,
                            Float64MultiArray,
                            end,
                            monitor.holder,
                            monitor.ref,
                            grasp,
                        )
                        return
                    started = time.monotonic()
                    actions = policy.infer(obs, min(end, started + 15.0))
                    inference_ms = 1000 * (time.monotonic() - started)
                    predictions += 1
                except TimeoutError:
                    if time.monotonic() < end:
                        raise
                    break
                # Apply any horizontal recovery to a copy of the predicted actions.
                # Inspect new frames even while the previous plan has steps left.
                phase = monitor.phase
                limit = monitor.horizon(actions)
                before = sent
                actions = actions.copy()
                for action in actions[:limit]:
                    tick = time.monotonic()
                    if tick >= end:
                        break
                    sensors.check_live()
                    frame = sensors.feedback_sample(monitor.last_stamp)
                    if frame is not None:
                        event = monitor.observe(*frame)
                        if event:
                            finished = event == "finish"
                            break
                    if not commands.get_subscription_count():
                        raise RuntimeError("Lost the simulator command subscriber")
                    if time.monotonic() >= end:
                        break
                    if not dome.allow(monitor, action):
                        break
                    commands.publish(Float64MultiArray(data=world_command(action)))
                    sent += 1
                    if use_placement and action[6] >= 0 and not monitor.closed:
                        grasp = (frame[3] if frame is not None else obs[2]).copy()
                    monitor.sent(action[6])
                    # Include monitoring time in this tick, without catching up
                    # after a slow prediction or dropped camera frame.
                    time.sleep(max(0.0, min(tick + ACTION_PERIOD, end) - time.monotonic()))
                previous = (phase, obs[2].copy(), actions[: sent - before], limit, inference_ms)
                if finished:
                    break
            reason = "stable placement estimate" if finished else "motion time budget"
            self.log(
                f"[Panda] Ended on {reason}. {sent} commands, {predictions} predictions, "
                f"{monitor.refreshes} feedback triggers. Returning to referee."
            )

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
