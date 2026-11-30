import json
from pathlib import Path
import tempfile
import unittest
import importlib.util
from haic_navigation.configuration import load_runtime

CUSTOM = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location('development_modes', CUSTOM / 'practice/launch/development_modes.py')
modes = importlib.util.module_from_spec(spec)
spec.loader.exec_module(modes)
chapter_nodes = modes.chapter_nodes


class DevelopmentModeTests(unittest.TestCase):
    def runtime(self, value):
            with tempfile.TemporaryDirectory() as directory:
                path = Path(directory) / 'runtime.json'
                path.write_text(json.dumps(value))
                return load_runtime(path)

    def test_chapters_start_only_the_required_nodes(self):
            self.assertEqual(chapter_nodes(1), [])
            self.assertEqual(chapter_nodes(2), ['odometry'])
            self.assertEqual(chapter_nodes(3), ['odometry', 'mapping'])
            self.assertEqual(chapter_nodes(4), ['odometry', 'localization', 'alignment'])
            for chapter in (5, 6):
                self.assertEqual(chapter_nodes(chapter),
                                 ['odometry', 'localization', 'alignment', 'navigation'])

    def test_online_mode_selects_mapping_without_fixed_map_localization(self):
            for chapter in (1, 2, 3):
                self.assertEqual(chapter_nodes(chapter, online_mapping=True),
                                 chapter_nodes(chapter))
            self.assertEqual(chapter_nodes(4, online_mapping=True),
                             ['odometry', 'online_mapping'])
            for chapter in (5, 6):
                self.assertEqual(chapter_nodes(chapter, online_mapping=True),
                                 ['odometry', 'online_mapping', 'navigation'])

    def test_mapping_and_localization_never_run_together(self):
            for chapter in range(1, 7):
                active = chapter_nodes(chapter)
                self.assertFalse('mapping' in active and 'localization' in active)

    def test_slam_backend_replaces_online_mapping_without_duplicate_tf_owner(self):
            self.assertEqual(
                chapter_nodes(6, online_mapping=True, use_slam_toolbox=True),
                ['odometry', 'slam_bridge', 'navigation'],
            )
            self.assertFalse(self.runtime({})['use_slam_toolbox'])
            with self.assertRaisesRegex(ValueError, 'requires online_mapping'):
                self.runtime({'use_slam_toolbox': True})
            with self.assertRaisesRegex(ValueError, 'requires online_mapping'):
                chapter_nodes(6, use_slam_toolbox=True)

    def test_invalid_chapter_rejected(self):
            for chapter in (0, 7, True, 3., '3'):
                with self.subTest(chapter=chapter), self.assertRaises(ValueError):
                    chapter_nodes(chapter)
