"""How closely a car-like robot follows its routes when its steering takes time, and what
the follower does at rest (exploration/car.py, 3 Dec 2026).

The demo's car (sources/demo_source.py, car_motion) steers at once: every follower looks
good on it. The car below turns its wheels at a limited rate, reaches its speed with a lag,
and the follower reads its pose late, as on the real Patrol."""
import math
import unittest
from collections import deque

import numpy as np

from exploration import car
from exploration.car_planner import FORWARD, REVERSE, arc_end
from tests.test_car import (AXLE_TO_CENTRE_M, CELL, CONTROL_PERIOD_S, REVERSE_SPEED_MPS, SPEED_MPS,
                            TURN_RADIUS_M, open_ground, route_between)

WHEELBASE_M = 0.65               # AgileX Hunter 2.0
FULL_LOCK_RADIUS_M = 1.35        # measured on the Patrol
STEER_RATE_RADPS = 0.6           # full lock in 0.75 s (the real rate is not measured)
SPEED_LAG_S = 0.25               # the speed follows its command with this time constant
POSE_LATENCY_S = 0.15            # age of the pose the follower reads
SIM_STEPS = 10                   # simulation steps per command


class SlowSteeringCar:
    """Bicycle model on the rear axle, as the Patrol's driver applies a command: on the
    move, the yaw rate asked for becomes a steering angle; at rest (linear = 0), `angular`
    is the steering angle itself (patched hunter_base, standstill_steering_angle)."""

    def __init__(self, axle_x, axle_y, yaw, steer_rate=STEER_RATE_RADPS):
        self.x, self.y, self.yaw = axle_x, axle_y, yaw
        self.steer_rate = steer_rate
        self.speed = 0.0
        self.steer = 0.0
        self.full_lock = math.atan(WHEELBASE_M / FULL_LOCK_RADIUS_M)
        late = int(round(POSE_LATENCY_S / CONTROL_PERIOD_S)) + 1
        self.poses = deque([self.middle()], maxlen=late)

    def middle(self):
        x = self.x + AXLE_TO_CENTRE_M * math.cos(self.yaw)
        y = self.y + AXLE_TO_CENTRE_M * math.sin(self.yaw)
        return x, y, self.yaw

    def seen(self):
        """The pose of the middle of the robot as the follower gets it: late."""
        return self.poses[0]

    def step(self, linear, angular):
        if linear != 0.0:
            curvature = angular / linear
            curvature = max(-1.0 / FULL_LOCK_RADIUS_M, min(1.0 / FULL_LOCK_RADIUS_M, curvature))
            wanted = math.atan(WHEELBASE_M * curvature)
        else:
            wanted = max(-self.full_lock, min(self.full_lock, angular))
        dt = CONTROL_PERIOD_S / SIM_STEPS
        for _ in range(SIM_STEPS):
            turn = max(-self.steer_rate * dt, min(self.steer_rate * dt, wanted - self.steer))
            self.steer += turn
            self.speed += (linear - self.speed) * dt / SPEED_LAG_S
            self.x += self.speed * math.cos(self.yaw) * dt
            self.y += self.speed * math.sin(self.yaw) * dt
            self.yaw += self.speed * math.tan(self.steer) / WHEELBASE_M * dt
        self.poses.append(self.middle())


def distance_to_route(route, x, y):
    """Distance from (x, y) to the route, taken as the line through its poses."""
    least = math.inf
    for before, after in zip(route, route[1:]):
        dx = after[0] - before[0]
        dy = after[1] - before[1]
        length_2 = dx * dx + dy * dy
        along = 0.0
        if length_2 > 1e-12:
            along = ((x - before[0]) * dx + (y - before[1]) * dy) / length_2
        along = max(0.0, min(1.0, along))
        gap = math.hypot(x - before[0] - along * dx, y - before[1] - along * dy)
        least = min(least, gap)
    return least


def drive(route, steer_at_rest=True, speed_mps=SPEED_MPS, steer_rate=STEER_RATE_RADPS):
    """The slow-steering car along `route`, driven as the explorer does (speed ramps
    included). Returns (largest distance of the rear axle to the route, commands)."""
    start = route[0]
    robot = SlowSteeringCar(start[0], start[1], start[2], steer_rate)
    follower = car.Follower(route, FULL_LOCK_RADIUS_M, AXLE_TO_CENTRE_M, wheelbase_m=WHEELBASE_M,
                            steer_at_rest=steer_at_rest)
    sent = 0.0
    worst = 0.0
    commands = []
    for _ in range(4000):
        linear, angular, state = follower.follow(*robot.seen(), speed_mps, REVERSE_SPEED_MPS)
        commands.append((linear, angular, state))
        if state == 'arrived' or state == 'off_route':
            break
        if linear != 0.0:
            ramped = car.ramp(sent, linear, 0.05, 0.08)
            angular = angular * ramped / linear
            sent = ramped
        else:
            sent = 0.0
        robot.step(sent, angular)
        worst = max(worst, distance_to_route(route, robot.x, robot.y))
    return worst, commands


def lane_and_square():
    """A lane 1 m wide that ends on a wall, an open square at its western end (test_car)."""
    cost = np.zeros((40, 120), dtype=np.float32)
    cost[18:22, 4:100] = 1
    cost[4:36, 4:24] = 1
    return cost


def arc_route(curvatures_and_gears, step_m=0.25):
    """A route made by hand: one arc of `step_m` per (curvature, gear), from the origin."""
    pose = (0.0, 0.0, 0.0)
    route = [(0.0, 0.0, 0.0, 0)]
    for curvature, gear in curvatures_and_gears:
        pose = arc_end(*pose, curvature, gear * step_m)
        route.append((*pose, gear))
    return route


class TrackingTests(unittest.TestCase):
    def test_a_turn_is_followed_within_centimetres(self):
        cost = open_ground(30, 30)
        route = route_between(cost, (15.0, 15.0, 0.0), (8.0, 22.0))
        worst, commands = drive(route)
        self.assertEqual(commands[-1][2], 'arrived')
        self.assertLess(worst, 0.04)

    def test_backing_out_of_a_dead_end_too(self):
        route = route_between(lane_and_square(), (20.0, 5.0, 0.0), (3.0, 7.0))
        worst, commands = drive(route)
        self.assertEqual(commands[-1][2], 'arrived')
        self.assertLess(worst, 0.05)

    def test_twice_the_speed_stays_close(self):
        cost = open_ground(30, 30)
        route = route_between(cost, (15.0, 15.0, 0.0), (8.0, 22.0))
        worst, commands = drive(route, speed_mps=0.8)
        self.assertEqual(commands[-1][2], 'arrived')
        self.assertLess(worst, 0.05)

    def test_a_route_does_not_wiggle(self):
        """One turn towards the goal, one out of it: the steering does not go back and
        forth between straight and full lock as the routes of before 3 Dec 2026 did."""
        cost = open_ground(30, 30)
        route = route_between(cost, (15.0, 15.0, 0.0), (8.0, 22.0))
        follower = car.Follower(route, FULL_LOCK_RADIUS_M, AXLE_TO_CENTRE_M)
        curvatures = [arc.curvature for arc in follower.arcs]
        moved = sum(abs(after - before) for before, after in zip(curvatures, curvatures[1:]))
        # into the turn and out of it is 2 locks; the route of before moved 7 on this way
        self.assertLessEqual(moved, 3.0 / TURN_RADIUS_M)


class RestTests(unittest.TestCase):
    """A three-point turn: forwards at full left lock, backwards at full right lock,
    forwards at full left lock again, a metre each."""
    lock = 1.0 / TURN_RADIUS_M
    route = arc_route([(lock, FORWARD)] * 4 + [(-lock, REVERSE)] * 4 + [(lock, FORWARD)] * 4)
    SLOW_STEERING_RADPS = 0.4      # full lock in more than a second

    def commands(self, steer_at_rest):
        _, commands = drive(self.route, steer_at_rest=steer_at_rest)
        self.assertEqual(commands[-1][2], 'arrived')
        return commands

    def stops(self, commands):
        """The runs of commands sent at rest before each leg: [[(linear, angular), ...], ...]."""
        runs = []
        previous = None
        for linear, angular, state in commands:
            if state == 'turnaround':
                if previous != 'turnaround':
                    runs.append([])
                runs[-1].append((linear, angular))
            previous = state
        return runs

    def test_the_wheels_are_set_at_rest_before_each_leg(self):
        first, second, third = self.stops(self.commands(steer_at_rest=True))
        angle = math.atan(WHEELBASE_M * self.lock)
        for linear, angular in first:
            self.assertEqual(linear, 0.0)
            self.assertAlmostEqual(angular, angle, delta=0.02)
        for linear, angular in second:
            self.assertEqual(linear, 0.0)
            self.assertLess(angular, -angle + 0.15)       # the other lock, corrections included
        for linear, angular in third:
            self.assertEqual(linear, 0.0)
            self.assertGreater(angular, angle - 0.15)
        # the time to turn them: from straight before the first leg, from lock to lock after
        self.assertGreaterEqual(len(first) * CONTROL_PERIOD_S, angle / car.REST_STEER_RATE)
        self.assertGreaterEqual(len(second) * CONTROL_PERIOD_S, 2 * angle / car.REST_STEER_RATE - 0.3)

    def test_a_driver_that_cannot_steer_at_rest_is_sent_no_angle(self):
        commands = self.commands(steer_at_rest=False)
        self.assertEqual(commands[0][2], 'driving')        # no wait before the first leg
        stops = self.stops(commands)
        self.assertEqual(len(stops), 2)
        for stop in stops:
            self.assertEqual(set(stop), {(0.0, 0.0)})
            self.assertAlmostEqual(len(stop) * CONTROL_PERIOD_S, car.GEAR_CHANGE_STOP_S)

    def test_setting_the_wheels_at_rest_keeps_a_slow_steering_on_short_legs(self):
        """Wheels that need a second to reach the lock: set at rest, the car stays within
        2 cm of the three legs; set on the move, it is 10 cm off."""
        with_rest, _ = drive(self.route, steer_at_rest=True, steer_rate=self.SLOW_STEERING_RADPS)
        without, _ = drive(self.route, steer_at_rest=False, steer_rate=self.SLOW_STEERING_RADPS)
        self.assertLess(with_rest, 0.04)
        self.assertGreater(without, 2 * with_rest)

    def test_a_route_given_on_the_move_is_driven_without_a_stop(self):
        route = arc_route([(self.lock, FORWARD)] * 8)
        follower = car.Follower(route, FULL_LOCK_RADIUS_M, AXLE_TO_CENTRE_M, wheelbase_m=WHEELBASE_M,
                                steer_at_rest=True, moving=(0.3, 0.2))
        linear, angular, state = follower.follow(AXLE_TO_CENTRE_M, 0.0, 0.0, SPEED_MPS, REVERSE_SPEED_MPS)
        self.assertEqual(state, 'driving')
        # from the curvature it was steering, at the rate a driver turns a wheel
        self.assertAlmostEqual(angular / linear, 0.2 + car.CURVATURE_RATE * car.DRIVE_PERIOD_S)


if __name__ == '__main__':
    unittest.main()
