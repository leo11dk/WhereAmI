"""Compose an English instruction for a dry run. This file never starts a robot."""
from decimal import Decimal
from itertools import permutations
import argparse
import re

COLORS = ("green", "blue", "orange")
ROOMS = ("north", "middle", "south")


def coordinate(value):
    s = str(value).strip()
    if len(s) > 32 or not re.fullmatch(r'[+-]?(?:\d+(?:\.\d+)?|\.\d+)', s, re.ASCII):
        raise ValueError('Use the published coordinates as decimal numbers.')
    return format(Decimal(s), 'f')


def compose(x, y, color, order=(1, 2, 3, 4, 5, 6), rooms=None):
    order = tuple(order)
    if sorted(order) != list(range(1, 7)):
        raise ValueError('Include each of the six actions once for a full run.')
    if color not in COLORS:
        raise ValueError('The official target must be green, blue or orange.')
    delivery = 'Identify the rooms and deliver the pencil to the classroom.'
    if rooms:
        if tuple(rooms) not in permutations(ROOMS):
            raise ValueError('Give the three different room positions in visit order.')
        delivery = (f'Inspect the rooms in this order, {rooms[0]}, {rooms[1]}, and {rooms[2]}, '
                    'and deliver the pencil to the classroom.')
    phrases = {
        1: f'Walk to the point ({coordinate(x)}, {coordinate(y)}).',
        2: f'Stop in front of the {color} cone.',
        3: 'Cross the cliff course.',
        4: delivery,
        5: 'Use the Panda arm to place the wooden pencil into its holder.',
        6: 'Kick the soccer ball into the goal.',
    }
    return ' '.join(phrases[i] for i in order)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('x')
    parser.add_argument('y')
    parser.add_argument('color', choices=COLORS)
    parser.add_argument('--order', nargs=6, type=int, default=range(1, 7))
    parser.add_argument('--rooms', nargs=3, choices=ROOMS)
    args = parser.parse_args()
    print(compose(args.x, args.y, args.color, args.order, args.rooms))
