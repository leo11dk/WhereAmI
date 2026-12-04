"""Exercise SLAM adapter frame conversion and reset fencing without ROS."""

import ast
from copy import deepcopy
import json
import math
from pathlib import Path
from types import SimpleNamespace
import unittest

import numpy as np

from haic_navigation.configuration import online_localization_source
from haic_navigation.geometry import matrix_pose, se2_matrix
from haic_navigation.recovery import RecoveryGate
from haic_navigation.ros_helpers import anchored_map_message
from haic_navigation.slam_core import SlamEpoch

path = Path(__file__).resolve().parents[1] / 'haic_navigation/slam_bridge_node.py'
tree = ast.parse(path.read_text())
scope = dict(Node=object, deepcopy=deepcopy, json=json, math=math,
             matrix_pose=matrix_pose, se2_matrix=se2_matrix,
             online_localization_source=online_localization_source,
             String=lambda **kw: SimpleNamespace(**kw),
             anchored_map_message=anchored_map_message)
definition = next(n for n in tree.body if isinstance(n, ast.ClassDef))
exec(compile(ast.Module(body=[definition], type_ignores=[]), str(path), 'exec'), scope)


class SlamBridgeTests(unittest.TestCase):
    def node(self):
        node = object.__new__(scope['SlamBridge'])
        node.corrector = None
        node._publish_anchor = lambda: None
        node.get_clock = lambda: SimpleNamespace(now=lambda: SimpleNamespace(to_msg=lambda: None))
        return node

    def test_converted_grid_origin_and_tf_use_the_same_anchor(self):
        node = self.node()
        node.odometry_ready = lambda: True
        node.pending_scan = None
        node.anchor = se2_matrix([16.0, 11.0, 0.2])
        node.pending_map = SimpleNamespace(
            header=SimpleNamespace(frame_id='slam_map'),
            info=SimpleNamespace(origin=SimpleNamespace(
                position=SimpleNamespace(x=-2.0, y=-3.0),
                orientation=SimpleNamespace(z=0.0, w=1.0))),
        )
        published = []
        node.map_pub = SimpleNamespace(publish=published.append)
        node.process()
        result = published[0]
        expected = matrix_pose(node.anchor @ se2_matrix([-2, -3, 0]))
        self.assertEqual(result.header.frame_id, 'map')
        np.testing.assert_allclose(
            [result.info.origin.position.x, result.info.origin.position.y,
             2 * math.atan2(result.info.origin.orientation.z,
                            result.info.origin.orientation.w)], expected)
        self.assertIsNone(node.pending_map)

    def test_unknown_initial_pose_does_not_anchor_at_spawn(self):
        node = self.node()
        node.odometry_ready = lambda: True
        node.pending_scan = None
        node.pending_map = object()
        node.anchor = None
        node.recovery = RecoveryGate(auto_start=True)
        node.odometry = dict(ready=True, epoch='a:1',
                             epoch_start_sim_sec=0.0, epoch_reason='TRACKING_LOST')
        node.process()
        self.assertIsNone(node.anchor)

    def test_respawn_revokes_readiness_without_reusing_graph(self):
        node = self.node()
        node.session = SlamEpoch()
        node.session.observe('a:0')
        node.pending_scan = node.pending_map = object()
        node.on_respawn(None)
        node.reason = 'SLAM_MAPPING_ACTIVE'
        node.map_id = 'one-slam-graph'
        node.forwarded_stamp = 3.0
        node.matches = 5
        node.match_stamp = 3.0
        results = []
        node.status_pub = node.alignment_pub = SimpleNamespace(publish=results.append)
        node.publish_status()
        payload = json.loads(results[0].data)
        self.assertFalse(payload['ready'])
        self.assertEqual(payload['state'], 'SLAM_RESTART_REQUIRED_AFTER_ODOMETRY_RESET')
        self.assertIsNone(node.pending_scan)
        self.assertIsNone(node.pending_map)


if __name__ == '__main__':
    unittest.main()
