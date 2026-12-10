"""Run the Mission 2 color and cone-order matrix on ROS 2 and MuJoCo."""

import argparse
import csv
from itertools import permutations
import json
import os
from pathlib import Path
import re
import subprocess
import sys

import yaml


SRC = Path(__file__).resolve().parents[2]
COLORS = ("blue", "green", "orange")


def cases():
    orders = list(permutations(COLORS))
    first = [("orange", "green", "blue"), ("blue", "green", "orange")]
    for order in first + [order for order in orders if order not in first]:
        for target in COLORS:
            yield "".join(color[0] for color in order) + "-" + target, order, target


def run_case(config, scenario, log, environment, timeout):
    command = [
        sys.executable, "-u", "main.py", "--config", str(config),
        "--scenario", str(scenario), "--missions", "2", "--no-wait", "--no-step",
    ]
    timed_out = False
    with log.open("w") as output:
        process = subprocess.Popen(
            command, cwd=SRC, stdin=subprocess.DEVNULL, stdout=output,
            stderr=subprocess.STDOUT, env=environment,
        )
        try:
            process.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            timed_out = True
        finally:
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()
    lines = log.read_text().splitlines()
    result_files = [line.split("results file: ", 1)[1] for line in lines if "results file: " in line]
    result = Path(result_files[-1]) if result_files else None
    metrics = " | ".join(
        line.removeprefix("[mission 2] ") for line in lines
        if re.match(r"\[mission 2\] (drive|camera|cone approach).*\ds", line)
    )
    if result is None:
        return {
            "verdict": "TIMEOUT" if timed_out else "NO_RESULT",
            "summary": lines[-1] if lines else "no simulator output", "timing": metrics,
        }
    payload = json.loads(result.read_text())
    mission = next((item for item in payload["missions"] if item["mission"] == 2), {})
    judge = mission.get("referee", {})
    return {
        "verdict": mission.get("verdict", "TIMEOUT" if timed_out else "NO_RESULT"),
        "seconds": mission.get("seconds"),
        "dx_m": judge.get("dx_m"), "dy_m": judge.get("dy_m"),
        "respawns": payload["total"].get("respawns"),
        "summary": judge.get("summary"), "reported": mission.get("reported", {}).get("detail"),
        "timing": metrics, "result": str(result),
    }


def main():
    options = argparse.ArgumentParser(description=__doc__)
    options.add_argument("--output", required=True, type=Path)
    options.add_argument("--case", action="append", choices=[name for name, _, _ in cases()])
    options.add_argument("--cruise", type=float, default=0.18)
    options.add_argument("--timeout", type=float, default=220)
    args = options.parse_args()
    if not 0.18 <= args.cruise <= 0.30 or args.timeout <= 0:
        options.error("cruise must be between 0.18 and 0.30 and timeout must be positive")
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    base = yaml.safe_load((SRC / "scenarios/default.yaml").read_text())
    settings = yaml.safe_load((SRC / "main_config.yaml").read_text())
    settings["simulator"].update(view=False, extra_args=["--camera-hz", "10"])
    config = output / "config.yaml"
    config.write_text(yaml.safe_dump(settings))
    navigation = json.loads((SRC / "custom/common/config/navigation.json").read_text())
    navigation["straight_cruise_vx"] = args.cruise
    navigation_config = output / "navigation.json"
    navigation_config.write_text(json.dumps(navigation, indent=2))
    environment = os.environ | {
        "MUJOCO_GL": "egl", "HAIC_NAV_CONFIG": str(navigation_config), "HAIC_NAV_SHOW_MAP": "false",
    }
    fields = [
        "case", "target", "order", "verdict", "seconds", "dx_m", "dy_m", "respawns",
        "summary", "reported", "timing", "result",
    ]
    failed = False
    with (output / "results.csv").open("w", newline="") as csvfile:
        writer = csv.DictWriter(csvfile, fieldnames=fields)
        writer.writeheader()
        for name, order, target in cases():
            if args.case and name not in args.case:
                continue
            scenario = output / (name + ".yaml")
            scenario.write_text(yaml.safe_dump(dict(base, cone_order=list(order), m2_color=target)))
            print(f"START {name}", flush=True)
            result = run_case(config, scenario, output / (name + ".log"), environment, args.timeout)
            writer.writerow(dict(case=name, target=target, order="/".join(order), **result))
            csvfile.flush()
            print(f"{name} {result['verdict']} {result.get('seconds', '-')}s", flush=True)
            failed |= result["verdict"] != "PASS"
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())
