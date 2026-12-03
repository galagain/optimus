"""Driving of the Patrol after 2 Dec 2026: smooth steering and speed, and moving objects
that stop the robot only where it is going (exploration/car.py, exploration/explore.py)."""
import unittest
from types import SimpleNamespace

import numpy as np

from exploration import car
from exploration.car_planner import FORWARD, REVERSE
from exploration.explore import (BLOCKED_MOVING_S, BLOCKED_STATIC_S, DYNAMIC_CLASS,
                                 GIVEWAY_CONFIRM_S, GIVEWAY_HOLD_S, Explorer,
                                 blocked_memory_s, moving_in_the_way)
from tests.test_car import drive_along, middle, open_ground, route_between

STATIC_CLASS = 2
PERSON_GAP_M = 2.0          # a person this far from the middle of the robot
ROBOT_POSE = (0.0, 0.0, 0.0)
FLEET = [(0.0, 0.0)]


def person_at(x, y):
    return dict(x=x, y=y, moving=True, size=[0.5, 0.5, 1.7])


def curvatures_along(route, start):
    """Curvature of every command while the simulated car drives `route` from `start`
    (rear axle pose); None for a stop, after which the next leg may steer the other way."""
    centre_x, centre_y = middle(start)
    _, commands = drive_along(route, (centre_x, centre_y, start[2]))
    curvatures = []
    for linear, angular, status in commands:
        if status != 'driving':
            curvatures.append(None)
            continue
        curvatures.append(angular / linear)
    return curvatures


class SmoothSteeringTest(unittest.TestCase):
    def test_the_steering_never_jumps(self):
        """A route that turns left then right: the planner's arcs alternate straight
        lines and full lock, the commands change by CURVATURE_RATE per second at most."""
        cost = open_ground(20.0, 20.0)
        route = route_between(cost, (2.0, 5.0, 0.0), (12.0, 9.0))
        self.assertIsNotNone(route)
        curvatures = curvatures_along(route, (2.0, 5.0, 0.0))
        largest_step = car.CURVATURE_RATE * car.DRIVE_PERIOD_S + 1e-9
        steps = 0
        for before, after in zip(curvatures, curvatures[1:]):
            if before is None or after is None:
                continue
            self.assertLessEqual(abs(after - before), largest_step)
            steps += 1
        self.assertGreater(steps, 50)

    def test_a_planned_slowdown_is_gentle(self):
        self.assertAlmostEqual(car.ramp(0.40, 0.20, 0.05, 0.08), 0.32)
        self.assertAlmostEqual(car.ramp(-0.25, -0.15, 0.05, 0.08), -0.17)
        self.assertAlmostEqual(car.ramp(0.40, 0.20, 0.05), 0.20)   # a stop stays immediate


class MovingObjectsTest(unittest.TestCase):
    def test_a_person_ahead_makes_the_robot_wait(self):
        ahead = [person_at(PERSON_GAP_M, 0.3)]
        self.assertTrue(moving_in_the_way(ahead, ROBOT_POSE, FORWARD, FLEET))

    def test_a_person_behind_does_not(self):
        behind = [person_at(-PERSON_GAP_M, 0.3)]
        self.assertFalse(moving_in_the_way(behind, ROBOT_POSE, FORWARD, FLEET))

    def test_backwards_behind_is_ahead(self):
        behind = [person_at(-PERSON_GAP_M, 0.3)]
        self.assertTrue(moving_in_the_way(behind, ROBOT_POSE, REVERSE, FLEET))

    def test_a_person_well_to_the_side_does_not(self):
        beside = [person_at(1.0, 2.0)]
        self.assertFalse(moving_in_the_way(beside, ROBOT_POSE, FORWARD, FLEET))

    def test_a_low_moving_object_does_not_when_people_only_count(self):
        """A still box whose outline shifts as the robot drives by is flagged moving: 0.4 m
        high, it is no person (giveway_min_height_m 0.9 on the Patrol)."""
        box = person_at(PERSON_GAP_M, 0.3)
        box['size'] = [0.5, 0.5, 0.4]
        person = person_at(PERSON_GAP_M, 0.3)
        self.assertFalse(moving_in_the_way([box], ROBOT_POSE, FORWARD, FLEET, 0.9))
        self.assertTrue(moving_in_the_way([box], ROBOT_POSE, FORWARD, FLEET))
        self.assertTrue(moving_in_the_way([person], ROBOT_POSE, FORWARD, FLEET, 0.9))

    def test_people_are_forgotten_sooner_than_boxes(self):
        people = np.array([[2.0, 0.0, 0.8, DYNAMIC_CLASS]] * 5, dtype=np.float32)
        box = np.array([[2.0, 0.0, 0.4, STATIC_CLASS]] * 5, dtype=np.float32)
        self.assertEqual(blocked_memory_s(people), BLOCKED_MOVING_S)
        self.assertEqual(blocked_memory_s(box), BLOCKED_STATIC_S)
        self.assertLess(BLOCKED_MOVING_S, BLOCKED_STATIC_S)


def give_way(task, in_the_way, now):
    """Explorer.give_way reads and writes the task only."""
    return Explorer.give_way(None, task, in_the_way, now)


class GiveWayTest(unittest.TestCase):
    def setUp(self):
        self.task = SimpleNamespace(way_blocked_since=None, giveway_until=0.0)

    def test_a_flicker_does_not_stop_the_robot(self):
        """As on the real robot: a still object flagged moving one look in two."""
        self.assertFalse(give_way(self.task, True, 10.0))
        self.assertFalse(give_way(self.task, False, 10.1))
        self.assertFalse(give_way(self.task, True, 10.2))
        self.assertFalse(give_way(self.task, False, 10.3))

    def test_an_object_that_stays_stops_it_until_it_has_gone(self):
        confirmed = 10.0 + GIVEWAY_CONFIRM_S
        self.assertFalse(give_way(self.task, True, 10.0))
        self.assertTrue(give_way(self.task, True, confirmed))
        self.assertTrue(give_way(self.task, False, confirmed + 0.1))
        self.assertFalse(give_way(self.task, False, confirmed + GIVEWAY_HOLD_S + 0.01))


if __name__ == '__main__':
    unittest.main()
