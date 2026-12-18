"""Test only the approach to the cliff, never the traverse or the judge."""
import math
from pathlib import Path
import sys
from types import SimpleNamespace as NS
import unittest
from unittest.mock import Mock, patch

src = Path(__file__).resolve().parents[1] / 'src'
sys.path[:0] = [str(src), str(src/'custom/common/haic_navigation'),
                str(src/'custom/common/haic_sensors')]
with patch.dict(sys.modules, {"rclpy.node": NS(Node=object)}):
    from custom.mission_3.walking import mission as m

door = m.get_landmark(m.LandmarkId.CLIFF_ENTRANCE)
context = NS(ok=lambda: True)


def pose(x=18.87, y=3.67, map_id='one'):
    return NS(x=x, y=y, valid=True, epoch=7, map_id=map_id)


def nav_at(*positions):
    nav = Mock()
    nav.get_position.side_effect = positions
    nav.go_to.return_value = NS(succeeded=True)
    return nav


class Handoff(unittest.TestCase):
    def test_side_approach(self):
        for y in (3.67, 10.5):
            nav = nav_at(pose(y=y), pose(15.49,20.01))
            self.assertTrue(m.approach_entrance(nav,door,context).succeeded)
            first, last = nav.go_to.call_args_list
            self.assertEqual(first.args, (15.5,20.125))
            self.assertEqual(last.args, (13.85,20.125))
            self.assertEqual(last.kwargs['yaw'],math.pi)
            for call in (first,last):
                self.assertEqual(call.kwargs['observation_session'],(7,'one'))
                self.assertLessEqual(call.kwargs['timeout'],120.)

    def test_unchanged_direct(self):
        for p in (pose(16,11), pose(15.5,24), pose(18.95,17.5),pose(10,6)):
            nav = nav_at(p)
            m.approach_entrance(nav,door,context)
            self.assertEqual(nav.go_to.call_count,1)
            self.assertEqual(nav.go_to.call_args.args,(13.85,20.125))

    def test_changed_map_or_bad_stage(self):
        for bad in (pose(15.5,20.125,'two'), pose(15.5,19.8),
                    NS(valid=False),pose(19,20.125)):
            nav=nav_at(pose(),bad)
            with self.assertRaisesRegex(RuntimeError,'staging_pose'):
                m.approach_entrance(nav,door,context)
            self.assertEqual(nav.go_to.call_count,1)

    def test_failed_first_leg(self):
        nav=nav_at(pose())
        nav.go_to.return_value=NS(succeeded=False,reason="OBSTACLE_DID_NOT_CLEAR")
        self.assertFalse(m.approach_entrance(nav,door,context).succeeded)
        self.assertEqual(nav.go_to.call_count,1)

    def test_over_budget(self):
        nav=nav_at(pose(),pose(15.5,20.125))
        with patch.object(m.time,'monotonic',side_effect=[0.,0.,1.,121.]):
            with self.assertRaises(TimeoutError):
                m.approach_entrance(nav,door,context)
        self.assertEqual(nav.go_to.call_count,1)


if __name__=="__main__":
    unittest.main()
