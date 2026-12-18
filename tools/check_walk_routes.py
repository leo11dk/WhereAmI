"""Check the source tree that will be packaged. Does not certify live ROS traffic."""
import ast
from pathlib import Path
import sys


def check(root):
    problems = []
    launch = (root / 'bringup.launch.py').read_text()
    if 'custom.common.walking.node' not in launch or "SetRemap(src='/cmd_vel', dst='/haic/walk/cmd_vel')" not in launch:
        problems.append('Navigation is not routed to the sensor walker')
    for number in (1, 2, 3, 4, 6):
        folder = root / f'mission_{number}'
        entry = folder / f'mission_{number}.py'
        if number == 3 and (folder / 'walking/mission.py').exists():
            entry = folder / 'walking/mission.py'
        body = ast.parse(entry.read_text()).body
        names = {a.asname or a.name for node in body if isinstance(node, ast.ImportFrom)
                 and node.module == 'custom.common.walking.mission'
                 for a in node.names if a.name == 'WalkingMission'}
        routed = any(isinstance(node, ast.ClassDef) and node.name == f'Mission{number}'
                     and any(isinstance(b, ast.Name) and b.id in names for b in node.bases)
                     for node in body)
        calls = []
        for file in sorted(folder.rglob('*.py')):
            if 'tests' in file.parts:
                continue
            for node in ast.walk(ast.parse(file.read_text())):
                if isinstance(node, ast.Call) and getattr(node.func, 'attr', '') == 'cmd_vel':
                    calls.append(f'{file.name}:{node.lineno}')
                if isinstance(node, ast.Constant) and node.value == '/cmd_vel':
                    problems.append(f'Inspect direct /cmd_vel topic in {file.name}:{node.lineno}')
        status = 'sensor wrapper' if routed else 'default base'
        print(f'M{number} {status}, explicit velocity calls: {", ".join(calls) or "none"}')
        if not routed:
            problems.append(f'{entry.relative_to(root)} needs review before combined runs')
    return problems


if __name__ == '__main__':
    root = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parents[1] / 'src/custom'
    issues = check(root)
    for message in issues:
        print(message)
    sys.exit(1 if issues else 0)
