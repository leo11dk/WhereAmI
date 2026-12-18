import json
import unittest
from unittest.mock import patch

from custom.planner import planner


class HaltInstructions(unittest.TestCase):
    def test_no_request_for_skipped_or_cancelled_actions(self):
        cases = [
            "Skip the blue cone and do nothing.",
            "SKIP the orange cone.",
            "Cancel the walk to the green cone.",
            "Omit the blue cone.",
            "Stay put by the orange cone.",
            "Remain still in front of the green cone.",
            "Cross the cliff course. Skip the blue cone.",
        ]
        with patch.object(planner, "chat", side_effect=AssertionError("unexpected GPU request")):
            for text in cases:
                with self.subTest(text=text), self.assertRaisesRegex(ValueError, "does not authorize"):
                    planner.plan(text)

    def test_cone_stop_is_an_action(self):
        for color in ("green", "blue", "orange"):
            reply = json.dumps({"steps": [{"mission": 2, "color": color}]})
            with self.subTest(color=color), patch.object(planner, "_request_plan", return_value=reply):
                self.assertEqual(planner.plan(f"Stop in front of the {color} cone."), [(2, {"color": color})])
