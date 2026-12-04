import unittest
from custom.common.landmark_routes import plan_coordinate_route, plan_landmark_route, start_region
from custom.common.landmarks import LandmarkId, Region, LANDMARKS, DOOR_GEOMETRY, get_landmark


class LandmarkRouteTests(unittest.TestCase):
    def test_cross_region_coordinate_goal_uses_door_waypoints(self):
        route = plan_coordinate_route((16.0, 12.0), (20.0, 10.0))
        self.assertEqual([w.stage for w in route], [
            'corridor_arrival', 'destination_corridor_approach',
            'enter_destination', 'coordinate_goal',
        ])
        self.assertEqual(route[0].xy, (15.5, 10.5))
        self.assertEqual(route[1].xy, (17.15, 10.5))
        self.assertEqual(route[2].xy, (18.85, 10.5))
        self.assertEqual(route[3].xy, (20.0, 10.0))
        self.assertEqual(route[-1].expected_region, Region.MIDDLE_ROOM.value)

    def test_same_region_coordinate_goal_stays_direct(self):
        route = plan_coordinate_route((16.0, 11.0), (16.0, 12.0))
        self.assertEqual(len(route), 1)
        self.assertEqual(route[0].stage, 'coordinate_goal')

    def test_cones_in_one_room_never_leave_the_room(self):
        for target in [LandmarkId.LEFT_CONE_CENTER, LandmarkId.MIDDLE_CONE_CENTER,
                       LandmarkId.RIGHT_CONE_CENTER]:
            route = plan_landmark_route((14.0, 23.7), target)
            self.assertEqual([w.stage for w in route], ['landmark'])
            self.assertEqual(route[-1].expected_region, Region.CONE_ROOM.value)

    def test_cross_room_exit_corridor_and_entry_are_explicit(self):
        route = plan_landmark_route((20.5, 10.5), LandmarkId.NORTH_ROOM_CENTER)
        self.assertEqual([w.stage for w in route], ['exit_room_approach',
            'exit_to_corridor', 'corridor_departure', 'corridor_arrival',
            'destination_corridor_approach', 'enter_destination', 'landmark'])
        self.assertEqual(route[0].xy, (18.85, 10.5))
        self.assertEqual(route[1].xy, (17.15, 10.5))
        self.assertEqual(route[2].xy, (15.5, 10.5))
        self.assertEqual(route[3].xy, (15.5, 17.5))
        self.assertEqual(route[4].xy, (17.15, 17.5))
        self.assertEqual(route[5].xy, (18.85, 17.5))

    def test_room_to_corridor_does_not_reenter_a_room(self):
        route = plan_landmark_route((20.5, 10.5), LandmarkId.SPAWN)
        self.assertEqual([w.stage for w in route],
                         ['exit_room_approach', 'exit_to_corridor', 'corridor_departure', 'landmark'])

    def test_corridor_to_entrance_stops_at_the_named_threshold(self):
        route = plan_landmark_route((16, 11), LandmarkId.SOUTH_ROOM_ENTRANCE)
        self.assertEqual([w.stage for w in route], ['corridor_arrival', 'destination_corridor_approach', 'landmark'])
        self.assertEqual(route[-1].xy, (18.0, 3.59))

    def test_same_room_entrance_is_approached_from_inside(self):
        route = plan_landmark_route((20, 17), LandmarkId.NORTH_ROOM_ENTRANCE)
        self.assertEqual([w.stage for w in route], ['destination_room_approach', 'landmark'])
        self.assertTrue(all(w.xy[0] >= 18 for w in route))

    def test_side_of_threshold_and_unknown_walls(self):
        self.assertEqual(start_region(18.05, 10.5), 'middle_room')
        self.assertEqual(start_region(18, 10.5), 'corridor')
        with self.assertRaisesRegex(ValueError, 'UNKNOWN_START_REGION'):
            start_region(18, 13)

    def test_cliff_exit_uses_nearest_real_opening(self):
        route = plan_landmark_route((12, 12), LandmarkId.SPAWN)
        self.assertEqual(route[0].xy, (12.15, 11.375))
        self.assertEqual(route[1].xy, (13.85, 11.375))

    def test_cone_reference_is_not_used_as_an_occupied_standing_target(self):
        cone = get_landmark(LandmarkId.LEFT_CONE_CENTER)
        self.assertEqual(cone.xy, (14.0, 24.8))
        self.assertEqual(cone.navigation_xy, (14.0, 23.95))
        route = plan_landmark_route((15.5, 23.95), cone.id)
        self.assertEqual(route[-1].xy, cone.navigation_xy)
        self.assertEqual(len(route), 1)

    def test_all_interior_landmarks_have_their_declared_region(self):
        entrances = {d.landmark for d in DOOR_GEOMETRY}
        for target in LANDMARKS.values():
            if target.id not in entrances:
                self.assertEqual(start_region(*target.navigation_xy), target.region.value)
                route = plan_landmark_route(target.navigation_xy, target.id)
                self.assertEqual(len(route), 1)

    def test_same_room_cone_transfer_is_not_affected_by_corridor_spine(self):
        source = get_landmark(LandmarkId.LEFT_CONE_CENTER)
        target = get_landmark(LandmarkId.RIGHT_CONE_CENTER)
        route = plan_landmark_route(source.navigation_xy, target.id)
        self.assertEqual([w.stage for w in route], ['landmark'])
        self.assertEqual(route[0].xy, (17.0, 23.95))

    def test_cone_entry_corridor_spine_stays_outside_the_door(self):
        route = plan_landmark_route((16, 11), LandmarkId.LEFT_CONE_CENTER)
        outside = [w for w in route if w.expected_region == 'corridor']
        self.assertTrue(all(w.xy[1] <= 20.15 for w in outside))
        self.assertTrue(all(a.xy != b.xy for a, b in zip(route, route[1:])))

    def test_corridor_start_near_wall_first_clears_to_center(self):
        route = plan_landmark_route((17.5, 11), LandmarkId.NORTH_ROOM_CENTER)
        self.assertEqual(route[0].stage, 'corridor_departure')
        self.assertEqual(route[0].xy, (15.5, 11))
        centered = plan_landmark_route((16, 11), LandmarkId.NORTH_ROOM_CENTER)
        self.assertEqual(centered[0].stage, 'corridor_arrival')
