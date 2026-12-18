import ast
import json
import runpy
import sys
from unittest.mock import patch
import unittest
from pathlib import Path
from types import SimpleNamespace as NS

import numpy as np

from custom.common.walking.node import Controller
from custom.common.walking.policy import (
    ACTION_SCALE, DEFAULT_POS, JOINTS, SensorWalk, VELOCITY_TOPIC, load_policy,
)


def header(ms):
    return NS(stamp=NS(sec=ms // 1000, nanosec=ms % 1000 * 1000000))


def xyz(x, y, z):
    return NS(x=x, y=y, z=z)


class SensorWalkTests(unittest.TestCase):
    def setUp(self):
        self.samples, self.sent, self.errors = [], [], []

        def infer(values):
            self.samples.append(values.copy())
            return np.ones(29, np.float32)

        self.p = SensorWalk(infer, [1., .4, .7])
        self.c = Controller(self.p, lambda *msg: self.sent.append(msg), self.errors.append)

    def imu(self, t, gyro=0.):
        self.c.imu(NS(header=header(t), angular_velocity=xyz(gyro, 0., 0.),
                      linear_acceleration=xyz(0., 0., 9.81)))

    def command(self, x=.6):
        self.c.velocity(NS(linear=xyz(x, 0., 0.), angular=xyz(0., 0., 0.)))

    def encoder(self, t, names=JOINTS):
        self.c.encoders(NS(header=header(t), name=names,
                           position=[DEFAULT_POS[JOINTS.index(n)] for n in names],
                           velocity=[JOINTS.index(n) for n in names]))

    def start(self):
        self.imu(0)
        self.command()
        self.encoder(0)
        self.assertEqual(len(self.sent), 1)

    def test_onnx_real_model(self):
        p = load_policy()
        p.read_imu(0., [0., 0., 0.], [0., 0., 9.81])
        p.set_command(.1, 0., 0.)
        q = p.read_encoders(.01, DEFAULT_POS, np.zeros(29))
        self.assertEqual(q.shape, (29,))
        self.assertTrue(np.all(np.isfinite(q)))

    def test_contract_order_and_slew(self):
        self.imu(0, .1)
        self.command(20.)
        self.encoder(0, tuple(reversed(JOINTS)))
        obs = self.samples[0]
        self.assertEqual(obs.shape, (98,))
        np.testing.assert_allclose(obs[:9], [.1, 0, 0, 0, 0, -1, .024, 0, 0])
        np.testing.assert_allclose(obs[11:40], 0.)
        np.testing.assert_allclose(obs[40:69], np.arange(29))
        np.testing.assert_allclose(obs[69:], 0.)
        np.testing.assert_allclose(self.sent[0][1], DEFAULT_POS + ACTION_SCALE)
        self.assertEqual(self.p.goal[0], 1.)
        self.imu(10)
        self.encoder(20)
        np.testing.assert_allclose(self.samples[-1][69:], 1.)
        self.assertEqual([out[-1] for out in self.sent], [True, False])

    def test_no_data_no_movement(self):
        self.command()
        self.encoder(0)
        self.imu(1)
        self.encoder(20)
        self.assertFalse(self.sent)

    def test_invalid_input_stops_and_forgets_velocity(self):
        self.start()
        self.command(float('nan'))
        self.imu(20)
        self.encoder(20)
        self.assertEqual(len(self.sent), 1)
        self.assertEqual(len(self.errors), 1)

    def test_joint_order_validation(self):
        for bad in (JOINTS[:-1], JOINTS[:-1] + (JOINTS[0],)):
            self.imu(0)
            self.command()
            self.encoder(0, bad)
        self.assertEqual(len(self.errors), 2)
        self.assertFalse(self.sent)

    def test_duplicate_frame_and_old_imu(self):
        self.start()
        self.encoder(0)
        self.encoder(20)
        self.encoder(120)
        self.assertEqual(len(self.sent), 1)
        self.assertFalse(self.p.active)

    def test_velocity_watchdog_decelerates_to_idle(self):
        self.start()
        for t in range(20, 1200, 20):
            self.imu(t)
            self.encoder(t)
        self.assertFalse(self.p.active)
        self.assertLess(self.sent[-1][0].sec, 1)
        self.assertTrue(np.all(self.p.action == 0))

    def test_drop_command_on_respawn_and_time_reset(self):
        self.start()
        self.c.respawn(None)
        self.imu(20)
        self.encoder(20)
        self.command()
        self.imu(10)
        self.encoder(10)
        self.assertEqual(len(self.sent), 1)

    def test_action_handoff_requires_fresh_command(self):
        self.start()
        self.c.hold("action", True)
        for stage in ("PREPARING", "RUNNING", "RELEASING", "SUCCEEDED"):
            self.c.kick_state(NS(data=json.dumps({"state":stage})))
            self.imu(20)
            self.command()
            self.encoder(20)
        self.assertEqual(len(self.sent), 1)
        self.c.hold("action", False)
        self.imu(40)
        self.encoder(40)
        self.assertEqual(len(self.sent), 1)
        self.command()
        self.imu(60)
        self.encoder(60)
        self.assertTrue(self.sent[-1][-1])
        self.assertEqual(len(self.sent), 2)


    def test_view_has_zero_velocity_and_expires_after_last_request(self):
        self.imu(0)
        self.c.steady_view(None)
        self.encoder(0)
        np.testing.assert_array_equal(self.samples[-1][6:9], np.zeros(3))
        self.imu(20)
        self.command(.02)
        self.encoder(20)
        self.command(0.)
        for t in range(40, 401, 20):
            self.imu(t)
            if t == 100:
                self.c.steady_view(None)
            self.encoder(t)
        self.assertTrue(self.p.active)
        np.testing.assert_array_equal(self.samples[-1][6:9], np.zeros(3))
        for t in range(420, 501, 20):
            self.imu(t)
            self.encoder(t)
        self.assertFalse(self.p.active)

    def test_view_cannot_override_kick_or_respawn(self):
        self.start()
        self.c.steady_view(None)
        self.c.hold("kick", True)
        self.c.steady_view(None)
        self.assertIsNone(self.p.view_t)
        self.c.hold("kick", False)
        self.imu(20)
        self.c.steady_view(None)
        self.c.respawn(None)
        self.assertIsNone(self.p.view_t)
        self.assertFalse(self.p.active)

    def test_runtime_does_not_load_simulator(self):
        root = Path(__file__).resolve().parents[1] / "walking"
        for file in root.glob('*.py'):
            for node in ast.walk(ast.parse(file.read_text())):
                if isinstance(node, ast.ImportFrom):
                    self.assertFalse((node.module or "").startswith(("mujoco", "ros2_bridge", "hidden")))
                elif isinstance(node, ast.Import):
                    self.assertFalse(any(a.name.startswith(("mujoco", "ros2_bridge", "hidden")) for a in node.names))
                elif isinstance(node, ast.Attribute):
                    self.assertNotIn(node.attr, ("qpos", "qvel", "xpos", "xquat", "sensordata"))

    def test_official_launch_and_mission_wiring(self):
        root = Path(__file__).resolve().parents[2]
        launch = (root / "bringup.launch.py").read_text()
        self.assertIn("custom.common.walking.node", launch)
        self.assertIn(f"SetRemap(src='/cmd_vel', dst='{VELOCITY_TOPIC}')", launch)
        # The combined tree is checked separately by tools/check_walk_routes.py.
        entry = root / "mission_2" / "mission_2.py"
        self.assertIn("WalkingMission as Mission", entry.read_text())

    def test_kick_blocks_walking_until_new_command_after_release(self):
        self.start()
        for timing, stage in enumerate(("PREPARING", "RUNNING", "RELEASING"), start=1):
            self.c.kick_state(NS(data=json.dumps({"state": stage})))
            self.imu(20 * timing)
            self.command()
            self.encoder(20 * timing)
        self.assertEqual(len(self.sent), 1)
        self.c.kick_state(NS(data='{"state":"SUCCEEDED"}'))
        self.imu(80)
        self.encoder(80)
        self.assertEqual(len(self.sent), 1)
        self.imu(100)
        self.command()
        self.encoder(100)
        self.assertEqual(len(self.sent), 2)

    def test_direct_velocity_and_stop_stay_on_team_topic(self):
        sent = []

        class BaseMission:
            def create_publisher(self, kind, topic, depth):
                return NS(publish=lambda msg: sent.append((topic, msg.linear.x, msg.linear.y, msg.angular.z)))

            def stop(self):
                self.cmd_vel(0., 0., 0.)

        def twist():
            return NS(linear=xyz(0., 0., 0.), angular=xyz(0., 0., 0.))

        modules = {"mission_api": NS(Mission=BaseMission), "geometry_msgs.msg": NS(Twist=twist)}
        with patch.dict(sys.modules, modules):
            wrapper = runpy.run_module("custom.common.walking.mission")["WalkingMission"]
            robot = wrapper()
            robot.cmd_vel(.9, .02, -.1)
            robot.stop()
        self.assertEqual(sent, [(VELOCITY_TOPIC, .9, .02, -.1), (VELOCITY_TOPIC, 0., 0., 0.)])
