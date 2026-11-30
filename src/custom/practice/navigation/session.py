"""Shared simulator setup and cleanup for practice commands only."""
import json
import os
from pathlib import Path
import signal
import subprocess


def environment(headless=False, no_map=False):
    return dict(os.environ, PYTHONDONTWRITEBYTECODE='1',
                HAIC_NAV_SHOW_MAP='false' if headless or no_map else 'true')


def write_inputs(directory, goal, headless=False):
    """Create practice-only input files; controllers never read these files."""
    directory = Path(directory)
    scenario = directory / 'goal.yaml'
    scenario.write_text(json.dumps({'m1_goal': [*goal, 0.0]}))
    simulator = {'view': not headless}
    if headless:
        simulator.update(shadow_size=2048,
            extra_args=['--camera-hz', '0', '--panda-camera-hz', '0', '--no-panda'])
    config = directory / 'config.yaml'
    config.write_text(json.dumps({'simulator': simulator}))
    return scenario, config


def stop_process(child):
    for signum, timeout in ((signal.SIGINT, 30), (signal.SIGTERM, 10), (signal.SIGKILL, 5)):
        if child.poll() is not None:
            return
        try:
            os.killpg(child.pid, signum)
        except ProcessLookupError:
            return
        try:
            child.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            continue
