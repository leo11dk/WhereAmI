#!/usr/bin/env python3
"""Practice one supplied world goal with the official runner and referee."""
import argparse
import json
import math
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile


SRC_ROOT = Path(__file__).resolve().parents[3]
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))
from custom.practice.navigation.session import environment, write_inputs, stop_process


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--goal', type=float, nargs=2, required=True, metavar=('X', 'Y'))
    parser.add_argument('--headless', action='store_true')
    parser.add_argument('--no-map', action='store_true', help='Keep the simulator window without opening RViz')
    parser.add_argument('--timeout', type=float, default=360.)
    args = parser.parse_args(argv)
    x, y = args.goal
    if not (math.isfinite(x) and math.isfinite(y)):
        parser.error('Goal must contain finite world coordinates X Y')
    if not math.isfinite(args.timeout) or args.timeout <= 0:
        parser.error('--timeout must be positive and finite')
    src = Path(__file__).resolve().parents[3]
    child_environment = environment(args.headless, args.no_map)
    # This is a practice scenario CREATED from the CLI goal. Mission code never
    # opens a scenario or reads hidden targets; the official runner owns it.
    with tempfile.TemporaryDirectory(prefix='haic_goal_practice_') as directory:
        directory = Path(directory)
        scenario, config = write_inputs(directory, [x, y], args.headless)
        command = [sys.executable, str(src/'main.py'), '--missions', '1', '--no-wait',
                   '--no-step', '--scenario', str(scenario), '--config', str(config)]
        print(f'Mission 1 practice: world goal ({x}, {y}); official referee radius 0.5m', flush=True)
        child = subprocess.Popen(command, cwd=src, env=child_environment, start_new_session=True)
        try:
            return child.wait(timeout=args.timeout)
        except (KeyboardInterrupt, subprocess.TimeoutExpired) as exc:
            stop_process(child)
            return 130 if isinstance(exc, KeyboardInterrupt) else 124


if __name__ == '__main__':
    raise SystemExit(main())
