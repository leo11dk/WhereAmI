#!/usr/bin/env python3
"""Run common, mission and practice checks without ROS nodes or a simulator."""
from pathlib import Path
import sys
import unittest


def main():
    custom = Path(__file__).resolve().parents[2]
    sys.path.insert(0, str(custom.parent))
    packages = [custom / 'common' / name for name in ('haic_sensors', 'haic_navigation')]
    for package in packages:
        sys.path.insert(0, str(package))
    roots = [p / 'tests' for p in packages] + [custom / 'common/tests', custom / 'practice/tests']
    roots += sorted(custom.glob('mission_*/tests'))
    suites = [unittest.TestLoader().discover(str(root), top_level_dir=str(root)) for root in roots]
    result = unittest.TextTestRunner(verbosity=2).run(unittest.TestSuite(suites))
    return 0 if result.wasSuccessful() else 1


if __name__ == '__main__':
    raise SystemExit(main())
