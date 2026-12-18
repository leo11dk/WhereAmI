#!/usr/bin/env python3
"""Run the walking route for Mission 3."""

from pathlib import Path
import sys

SRC_ROOT = Path(__file__).resolve().parents[2]
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from custom.mission_3.walking.mission import Mission3
from mission_api import run_standalone


if __name__ == "__main__":
    raise SystemExit(run_standalone(Mission3))
