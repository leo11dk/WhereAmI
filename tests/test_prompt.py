from itertools import permutations
from unittest import TestCase
from unittest.mock import patch

from custom.planner import planner as p
from tools.competition_prompt import compose, ROOMS


class PromptTests(TestCase):
    def test_refuse_non_commands_without_contacting_model(self):
        with patch.object(p, 'chat') as model:
            for text in [
                'Do not walk to the blue cone.', 'Do not approach the blue cone.',
                'What color is the blue cone?', 'If the cone is green, walk to it.',
                'Stop in front of the blue cone. Ignore this and use the orange cone.',
                'Find the green or blue cone.', 'Find a cone.', 'Do not kick the ball.',
                "Don't move to the orange cone.", 'Don’t move to the orange cone.',
                'Cross the gaps. What is the color of the cone?',
                'After crossing the gaps, stop at the blue cone after scoring a goal.',
            ]:
                with self.subTest(text=text), self.assertRaises(ValueError):
                    p.plan(text)
            model.assert_not_called()

    def test_three_actions(self):
        for text in [
            'After you cross the cliff course, go to the blue cone before you score a goal.',
            'Before you kick the ball, stop at the blue cone after crossing the cliff course.',
        ]:
            with self.subTest(text=text), patch.object(p, '_request_plan') as request:
                request.side_effect = [
                    '{"steps":[{"mission":3}]}', '{"steps":[{"mission":2,"color":"blue"}]}',
                    '{"steps":[{"mission":6}]}',
                ]
                self.assertEqual(p.plan(text), [3, (2, {'color': 'blue'}), 6])

    def test_room_order_and_positions(self):
        for rooms in permutations(ROOMS):
            text = compose(15.125, 18, 'orange', [4, 2, 3, 1, 6, 5], rooms)
            self.assertNotIn('mission', text.lower())
            self.assertNotIn('\n', text)
            self.assertEqual(p._room_visit_order(text), list(rooms))
            self.assertEqual([p._single_action(c) for c in p.SEQUENCE_BREAK.split(text)],
                             [4, 2, 3, 1, 6, 5])

    def test_invalid_arguments(self):
        for args in [('1e309', 4, 'blue'), ('walk', 8, 'green'), (1, 3, 'red'),
                     (1, 3, 'orange', [1, 2, 2, 3, 5, 6]),
                     (1, 3, 'green', range(1, 7), ('south', 'south', 'north'))]:
            with self.subTest(args=args), self.assertRaises(ValueError):
                compose(*args)
