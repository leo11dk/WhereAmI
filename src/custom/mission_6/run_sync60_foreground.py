#!/usr/bin/env python3
"""Run one randomized WhereAmI Mission 6 trial with a visible MuJoCo window."""

import argparse
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import threading
import time
import traceback

import yaml

SRC = Path(__file__).resolve().parents[2]
REPO = SRC.parent


def write_json(path, data):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def read_policy_hash(directory):
    metadata = json.loads((directory / "metadata.json").read_text(encoding="utf-8"))
    digest = hashlib.sha256((directory / "policy.onnx").read_bytes()).hexdigest()
    if digest != metadata["policy_sha256"]:
        raise ValueError(f"Policy hash mismatch in {directory}")
    return digest, metadata


def build_config():
    config = yaml.safe_load((SRC / "main_config.yaml").read_text(encoding="utf-8"))
    config["simulator"].update(
        view=True,
        start_pose=[13.75, 9.1, 180],
        extra_args=["--camera-hz", "10", "--panda-camera-hz", "0"],
    )
    return config


def relay_output(process, log_path):
    with log_path.open("w", buffering=1, encoding="utf-8") as log:
        for line in process.stdout:
            log.write(line)
            print(line, end="", flush=True)
    process.stdout.close()


def launch(out, name, *command):
    process = subprocess.Popen(
        [sys.executable, *map(str, command)],
        cwd=SRC,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
        start_new_session=True,
    )
    relay = threading.Thread(
        target=relay_output, args=(process, out / f"{name}.log"), daemon=True
    )
    relay.start()
    return process, relay


def stop(child):
    process, relay = child
    for sig, seconds in ((signal.SIGINT, 25), (signal.SIGTERM, 8), (signal.SIGKILL, 5)):
        if process.poll() is not None:
            break
        try:
            os.killpg(process.pid, sig)
        except ProcessLookupError:
            break
        try:
            process.wait(timeout=seconds)
            break
        except subprocess.TimeoutExpired:
            continue
    relay.join(timeout=3)


def run(out):
    sys.path.insert(0, str(SRC))
    os.environ["PYTHONPATH"] = os.pathsep.join(
        part for part in (str(SRC), os.environ.get("PYTHONPATH")) if part
    )
    from custom.mission_6.kick_client import SYNC60_SHA
    from custom.mission_6.mission_6 import Mission6
    from mission_api import MissionRunner

    models = SRC / "custom" / "mission_6" / "models"
    tap_directory = models / "sync60"
    tap_hash, tap_metadata = read_policy_hash(tap_directory)
    if tap_hash != SYNC60_SHA or not tap_metadata.get("synchronized_tap"):
        raise ValueError("Expected the ROS-validated sync60 model")

    robot = yaml.safe_load((SRC / "custom" / "robot.yaml").read_text(encoding="utf-8"))
    kick_path = robot.get("policies", {}).get("kick")
    if kick_path != "mission_6/models/kick_stable_v2":
        raise ValueError("The matched field trial expects kick_stable_v2 in robot.yaml")
    kick_hash, _ = read_policy_hash(SRC / "custom" / kick_path)

    out.mkdir(parents=True, exist_ok=False)
    config_path = out / "config.yaml"
    config_path.write_text(yaml.safe_dump(build_config()), encoding="utf-8")
    started = datetime.now().astimezone().isoformat(timespec="seconds")
    revision = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=REPO, text=True
    ).strip()
    write_json(out / "contract.json", {
        "code_commit": revision,
        "tap_policy": "sync60",
        "tap_sha256": tap_hash,
        "kick_policy": "kick_stable_v2",
        "kick_sha256": kick_hash,
        "balance_recovery": True,
        "tap_stance_bounds_m": [0.18, 0.245],
        "g1_camera_hz": 10,
        "panda_camera_hz": 0,
        "entrance": [13.75, 9.1, 180],
        "keeper": "official default",
        "randomization": "official ROS API",
        "entrypoint": "Mission6.run",
        "viewer": True,
    })

    def state(name, **extra):
        data = {"state": name, "started": started, **extra}
        write_json(out / "status.json", data)
        print(json.dumps(data, ensure_ascii=False), flush=True)

    children = []
    state("simulator_starting")
    try:
        children.append(launch(out, "simulator", SRC / "main.py", "--sim-only", "--config", config_path))
        children.append(launch(
            out, "perception", "-m", "custom.mission_6.perception.node",
            "--output", out / "perception",
        ))
        with MissionRunner("mission6_sync60_foreground") as runner:
            runner.api.wait_for_sim(timeout=200)
            mission = runner.start(Mission6)
            try:
                mission.policies["tap"] = tap_directory
                mission.params.update(
                    balance_recovery=True,
                    tap_stance_bounds=(0.18, 0.245),
                    practice_start_at_field_entrance=True,
                    perception_output=str(out / "mission"),
                )
                mission.randomize()
                state("mission_running")
                outcome = mission.run().data["action_chain"]
                write_json(out / "outcome.json", outcome)
                if outcome.get("succeeded"):
                    estimates = mission.prepare_ball_estimates()
                    before = estimates.clock
                    deadline = time.monotonic() + 100
                    while before is not None and estimates.clock - before < 6 and time.monotonic() < deadline:
                        mission.stop()
                        time.sleep(0.1)
                result = runner.api.judge(6)
                write_json(out / "referee.json", result)
                state("complete", official_goal=result.get("success"),
                      action_succeeded=outcome.get("succeeded"), falls=runner.api.falls)
            except Exception as error:
                mission.stop()
                write_json(out / "failure.json", {"error": repr(error), "traceback": traceback.format_exc()})
                score = None
                try:
                    result = runner.api.judge(6)
                    write_json(out / "referee.json", result)
                    score = result.get("success")
                except Exception as judge_error:
                    print(f"Could not get referee result: {judge_error}", file=sys.stderr)
                state("mission_failed", error=repr(error), official_goal=score, falls=runner.api.falls)
                return 1
            finally:
                mission.stop()
                runner.finish(mission)
    except KeyboardInterrupt:
        state("stopped")
        return 130
    except Exception as error:
        write_json(out / "failure.json", {"error": repr(error), "traceback": traceback.format_exc()})
        state("worker_failed", error=repr(error))
        return 1
    finally:
        for child in reversed(children):
            stop(child)
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="New directory for this trial")
    args = parser.parse_args()
    return run(args.output.expanduser().resolve())


if __name__ == "__main__":
    raise SystemExit(main())
