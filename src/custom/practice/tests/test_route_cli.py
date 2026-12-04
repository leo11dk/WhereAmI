import importlib.util
from pathlib import Path
import unittest
from unittest.mock import patch


path = Path(__file__).resolve().parents[2] / 'practice/navigation/run_route.py'
spec = importlib.util.spec_from_file_location('route_cli', path)
cli = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cli)


class RouteCliTests(unittest.TestCase):
    def test_named_route_preserves_order_and_backend_choice(self):
        args = cli.parse_args([
            '--slam', '--landmark', 'north_room_entrance',
            '--landmark', 'south_room_entrance',
        ])
        self.assertEqual(args.goal, [[18.0, 17.5], [18.0, 3.59]])
        self.assertTrue(args.slam)

    def test_unknown_and_mixed_targets_do_not_start_simulation(self):
        for args in [
            ['--landmark', 'classroom'],
            ['--goal', '16', '12', '--landmark', 'north_room_entrance'],
        ]:
            with self.subTest(args=args), patch.object(cli.subprocess, 'Popen') as start:
                with self.assertRaises(SystemExit) as caught:
                    cli.main(args)
                self.assertEqual(caught.exception.code, 2)
                start.assert_not_called()


if __name__ == '__main__':
    unittest.main()
