"""Published reference geometry stays immutable and separate from room meaning."""

from dataclasses import FrozenInstanceError
import unittest

from haic_navigation.public_map import (
    LANDMARKS, REGION_BOUNDS, LandmarkId, Region, RoomType,
    get_entrance, get_landmark,
)


class PublicMapTests(unittest.TestCase):
    def test_south_door_is_not_the_room_center(self):
        entrance = get_entrance(Region.SOUTH_ROOM)
        center = get_landmark(LandmarkId.SOUTH_ROOM_CENTER)
        self.assertAlmostEqual(entrance.y - center.y, 0.09)
        self.assertEqual(entrance.x, REGION_BOUNDS[Region.SOUTH_ROOM][0])
        self.assertEqual(entrance.frame, 'world')

    def test_reference_points_cannot_be_changed_by_one_consumer(self):
        target = get_entrance(Region.NORTH_ROOM)
        with self.assertRaises(FrozenInstanceError):
            target.x = 100
        with self.assertRaises(TypeError):
            LANDMARKS[target.id] = target
        with self.assertRaises(TypeError):
            REGION_BOUNDS[Region.NORTH_ROOM] = (0, 1, 0, 1)

    def test_semantic_room_types_do_not_pin_a_randomized_room_slot(self):
        for kind in RoomType:
            with self.subTest(kind=kind), self.assertRaises(ValueError):
                get_entrance(kind)
        with self.assertRaises(ValueError):
            get_entrance(Region.CORRIDOR)
        with self.assertRaises(ValueError):
            get_landmark('misspelled_door')


if __name__ == '__main__':
    unittest.main()
