import ast
from pathlib import Path
from types import SimpleNamespace as NS
import unittest
from custom.common import navigation_client as navigation
ROOT = Path(__file__).resolve().parents[2]


class Mission1AdapterTests(unittest.TestCase):
    def test_mission_adapter_delegates_goal_and_preserves_result(self):
            tree = ast.parse((ROOT / 'mission_1/mission_1.py').read_text())
            namespace = dict(
                Mission=object,
                MissionResult=lambda *args: args,
                FAIL='FAIL',
                finite_goal=navigation.finite_goal,
            )
            definitions = [node for node in tree.body if isinstance(node, ast.ClassDef)]
            exec(
                compile(ast.Module(body=definitions, type_ignores=[]), 'mission1', 'exec'),
                namespace,
            )
            mission = object.__new__(namespace['Mission1'])
            client = NS(go_to=lambda x, y: NS(succeeded=True, goal_world=(x, y), goal_map=(1.0, 2.0), goal_id='test'))
            mission.navigation = client
            mission.params = {'goal': [16, 12]}
            mission.begin_mission = lambda *args, **kwargs: None
            mission.result = lambda **kwargs: kwargs
            mission.stop = lambda: None
            mission.log = lambda *args: None
            result = mission.run()
            self.assertEqual(result['goal_world'], [16.0, 12.0])
            self.assertEqual(result['goal_map'], [1.0, 2.0])
