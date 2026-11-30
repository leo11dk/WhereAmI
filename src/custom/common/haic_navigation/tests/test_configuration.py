import json
from pathlib import Path
import tempfile
import unittest

from haic_navigation.configuration import navigation_nodes, load_runtime


class ConfigurationTests(unittest.TestCase):
    def test_production_backends_are_mutually_exclusive(self):
        self.assertEqual(navigation_nodes(True), ['odometry', 'online_mapping', 'navigation'])
        self.assertEqual(navigation_nodes(True, True), ['odometry', 'slam_bridge', 'navigation'])
        self.assertEqual(navigation_nodes(False), ['odometry', 'localization', 'alignment', 'navigation'])
        with self.assertRaises(ValueError):
            navigation_nodes(False, True)

    def runtime(self, value):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'runtime.json'
            path.write_text(json.dumps(value))
            return load_runtime(path)






    def test_older_runtime_defaults_to_manual_initialization_and_no_motion(self):
        values = self.runtime({'robot_radius_m': .4})
        self.assertFalse(values['auto_seed_on_start'])
        self.assertFalse(values['allow_motion'])
        self.assertEqual(values['robot_radius_m'], .4)

    def test_integer_numbers_are_normalized_for_ros_double_parameters(self):
        self.assertIs(type(self.runtime({'lidar_floor_z_m': -1})['lidar_floor_z_m']), float)

    def test_misspelled_nonfinite_and_wrong_type_settings_rejected(self):
        for value in ({'allow_motoin': True}, {'allow_motion': 'false'},
                      {'allow_motion': 1}, {'max_vx': True}, {'max_vx': float('nan')},
                      {'lidar_floor_z_m': float('inf')}, {'min_scan_hits': 20.5}, []):
            with self.subTest(value=value), self.assertRaises(ValueError):
                self.runtime(value)


if __name__ == '__main__':
    unittest.main()
