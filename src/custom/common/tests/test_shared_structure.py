"""Protect the boundary between shared robot code and mission/practice code."""
import ast
from pathlib import Path
import unittest

CUSTOM = Path(__file__).resolve().parents[2]


class SharedStructureTests(unittest.TestCase):
    def test_shared_runtime_does_not_import_mission_or_practice_code(self):
        for path in (CUSTOM / 'common').rglob('*.py'):
            if 'tests' in path.parts:
                continue
            for node in ast.walk(ast.parse(path.read_text())):
                modules = []
                if isinstance(node, ast.Import):
                    modules = [alias.name for alias in node.names]
                elif isinstance(node, ast.ImportFrom) and node.module:
                    modules = [node.module]
                for module in modules:
                    self.assertFalse(module.startswith(('custom.practice', 'custom.mission_')),
                                     f'{path}: {module}')

    def test_official_entry_points_remain_in_place(self):
        self.assertTrue((CUSTOM / 'bringup.launch.py').is_file())
        self.assertTrue((CUSTOM / 'planner/planner.py').is_file())
        for number in range(1, 7):
            path = CUSTOM / f'mission_{number}/mission_{number}.py'
            tree = ast.parse(path.read_text())
            classes = {node.name for node in tree.body if isinstance(node, ast.ClassDef)}
            # The Mission 3 entry point re-exports its LiDAR implementation.
            if number == 3:
                for node in tree.body:
                    if (isinstance(node, ast.ImportFrom)
                            and node.module == 'custom.mission_3.walking.mission'
                            and any(a.name == 'Mission3' and a.asname is None for a in node.names)):
                        implementation = path.parent / 'walking' / 'mission.py'
                        body = ast.parse(implementation.read_text()).body
                        classes.update(n.name for n in body if isinstance(n, ast.ClassDef))
            self.assertIn(f'Mission{number}', classes)
