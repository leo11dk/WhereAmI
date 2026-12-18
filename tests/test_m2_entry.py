"""Exercise the real entry decision without launching a ROS graph."""
from importlib.util import module_from_spec, spec_from_file_location
from math import pi
from pathlib import Path
import sys
from types import SimpleNamespace as NS
from unittest import TestCase
from unittest.mock import patch


def load_mission():
    # Import extension modules before patch.dict restores the module cache.
    from custom.mission_2 import cone_perception  # noqa: F401
    source = Path(__file__).resolve().parents[1] / 'src/custom/mission_2/mission_2.py'
    spec = spec_from_file_location('m2_entry', source)
    module = module_from_spec(spec)
    with patch.dict(sys.modules, {
        'rclpy.qos': NS(qos_profile_sensor_data=None),
        'rclpy.time': NS(Time=None),
        'sensor_msgs.msg': NS(CameraInfo=object, Image=object),
        'tf2_ros': NS(TransformException=LookupError),
        'mission_api': NS(FAIL='FAIL', Mission=object, MissionResult=object, run_standalone=None),
    }):
        spec.loader.exec_module(module)
    return module


class EntryTests(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.m = load_mission()
        cls.door = cls.m.get_entrance(cls.m.Region.CONE_ROOM)

    def route(self, yaw, change_map=False):
        door = self.door
        pose = NS(x=door.x + .02, y=door.y - .5, yaw=yaw, valid=True,
                  epoch='e', map_id='map', frame='world')
        calls = []

        def go(x, y, yaw, timeout, observation_session):
            self.assertEqual(observation_session, ('e', 'map'))
            calls.append((x, y))
            if yaw is None and (pose.x, pose.y) != (x, y):
                from math import atan2
                yaw = atan2(y - pose.y, x - pose.x)
            pose.x, pose.y, pose.yaw = x, y, yaw if yaw is not None else pose.yaw
            if change_map:
                pose.map_id = 'new'
            return NS(succeeded=True, epoch='e', map_id='map')

        task = object.__new__(self.m.Mission2)
        task.navigation = NS(get_position=lambda: pose, go_to=go)
        task.log = lambda _: None
        task._enter_room(door)
        return calls

    def test_facing_door_stays_direct(self):
        for yaw in (pi / 2, pi / 2 + .34, pi / 2 - .34, -3 * pi / 2):
            with self.subTest(yaw=yaw):
                points = self.route(yaw)
                self.assertEqual(len(points), 1)
                self.assertGreater(points[0][1], self.door.y)

    def test_turn_with_space_in_corridor(self):
        for yaw in (-pi / 2, 0, pi, pi / 2 + .36, pi / 2 - .36):
            with self.subTest(yaw=yaw):
                points = self.route(yaw)
                self.assertAlmostEqual(points[0][1], self.door.y - 1.90)
                self.assertGreater(points[-1][1], self.door.y)

    def test_map_replaced_at_staging_point(self):
        with self.assertRaisesRegex(RuntimeError, 'localization changed'):
            self.route(-pi / 2, change_map=True)
