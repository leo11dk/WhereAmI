from math import pi, remainder
from types import SimpleNamespace as Pose
from unittest import TestCase

from test_m2_entry import load_mission


class ReturnToView(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.m = load_mission()

    def enter(self, x, y, yaw, failure=""):
        m = self.m
        pose = Pose(x=x, y=y, yaw=yaw, valid=True, epoch="e", map_id="a", frame="world")
        calls = []

        def go(x, y, yaw, timeout, observation_session):
            self.assertEqual(observation_session, ("e", "a"))
            calls.append((x, y, yaw))
            pose.x, pose.y = x, y
            if len(calls) == 1 and failure == "short":
                pose.y += .42
            if yaw is not None:
                if failure != "stuck":
                    pose.yaw = yaw
                if failure == "map":
                    pose.map_id = "b"
                if failure == "drift":
                    pose.x += .52
            return Pose(succeeded=True, epoch="e", map_id="a")

        obj = object.__new__(m.Mission2)
        obj.navigation = Pose(get_position=lambda: pose, go_to=go)
        obj.log = lambda _: None
        obj._enter_room(m.get_entrance(m.Region.CONE_ROOM))
        return calls

    def test_turns_advance_by_at_most_one_increment(self):
        calls = self.enter(15.5, 23.85, -pi / 2)
        self.assertIsNone(calls[0][2])
        prev = -pi / 2
        for _, _, yaw in calls[1:]:
            self.assertLessEqual(abs(remainder(yaw - prev, 2 * pi)), .66001)
            prev = yaw
        self.assertLessEqual(abs(remainder(prev - pi / 2, 2 * pi)), .12)

    def test_realign_only_when_approaching_from_behind(self):
        self.assertIsNone(self.enter(15.5, 1.15, -pi / 2)[0][2])
        self.assertEqual(self.enter(15.5, 1.15, pi / 2)[0][2], pi / 2)

    def test_reject_displacement_map_change_and_stalled_turn(self):
        for fault in ("map", "short", "drift", "stuck"):
            with self.subTest(fault=fault), self.assertRaises(RuntimeError):
                self.enter(15.5, 23.85, -pi / 2, fault)
