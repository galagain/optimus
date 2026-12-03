"""Driving a car-like robot (Ackermann steering) along a route of car_planner.py.

The explorer's own driving turns the robot on the spot when the path is not ahead. A
car-like robot cannot: without speed its wheels turn and the robot does not move.

A route is a chain of short arcs that the robot can drive, each with its gear. The robot
follows it arc by arc:

- the curvature to steer is the route's own, read a little ahead of the robot (PREVIEW_M,
  plus PREVIEW_S of travel: the time the pose and the steering take to follow). Until
  3 Dec 2026 it was averaged over a metre, for routes that alternated straight lines and
  full lock: the robot cut every corner, by 9 cm on average and 15 at worst on the
  simulated Patrol (41 routes, steering limited to 0.6 rad/s, pose 0.15 s late);
- two corrections are added: one for the distance of the rear axle to the side of the
  route, one for the difference between the robot's heading and the route's. Aiming at a
  point ahead (pure pursuit) is not enough here: in a three-point turn the legs are a
  metre long and the heading at their end is what matters;
- on the move the command is (speed, speed x curvature), and its curvature changes by
  CURVATURE_RATE per second at most, as a driver turns a wheel;
- where the route changes direction the robot stops, then sets off in the other gear. A
  robot whose driver steers at rest (`steer_at_rest`: the Patrol's patched hunter_base
  reads the yaw rate of a command without speed as a steering angle) turns its wheels for
  the next leg during that stop, and before the first leg of a route it starts from rest.
  With a slow steering (0.4 rad/s), setting off before the wheels had turned put the
  simulated robot up to 37 cm off its route; wheels set at rest, 6 cm;
- the speed looks ahead: it drops before the sharpest turn of the next LOOK_S seconds, not
  in it, and before the stop that ends a leg it follows what STOP_DECELERATION_MPS2 allows.

`Follower` holds what must be remembered from one command to the next; `follow` is called
by the explorer's driving loop (exploration/explore.py), ten times a second.
"""
import math

from exploration.car_planner import REVERSE, arc_end

ARRIVAL_M = 0.08             # the end of a leg is reached within this distance along it:
                             # tight, a short leg of a three-point turn must be driven whole
OFF_ROUTE_M = 1.0            # farther than this from its route, the robot asks for a new one
OFF_HEADING_RAD = 1.0        # the same for a heading this far from the route's
PROGRESS_WINDOW_M = 4.0      # length of route looked at ahead of the last arc reached
# Corrections added to the curvature of the route. With HEADING_GAIN = 2 x sqrt(SIDE_GAIN)
# a side error fades over about 2 m of travel without overshoot. Twice these gains gained
# 3 mm and made the steering work 1.5 times more (pose noise of 1 cm).
SIDE_GAIN = 1.0              # 1/m of curvature per metre beside the route
HEADING_GAIN = 2.0           # 1/m of curvature per radian of heading error
PREVIEW_M = 0.1              # the route's curvature is read over this distance ahead...
PREVIEW_S = 0.4              # ... plus this much travel: 0.2 s lost 28 cm at 0.8 m/s with a
                             # slow steering (0.4 rad/s), 0.6 s cut the corners by 5 mm more
LOOK_S = 1.0                 # the speed is set for the sharpest turn this far ahead
TURN_SLOWDOWN = 0.4          # share of the speed given up at full lock
STOP_DECELERATION_MPS2 = 0.3  # the speed before the stop of a leg allows stopping at this rate
MIN_SPEED_MPS = 0.15         # below this the chassis may not move at all
CURVATURE_RATE = 2.0         # 1/m per second: full lock to the other side in 0.75 s
DRIVE_PERIOD_S = 0.1         # time between two commands of the explorer's driving loop
GEAR_CHANGE_STOP_S = 0.5     # stopped at least this long between two gears
REST_STEER_RATE = 0.5        # rad/s: the wheels are given this rate to turn at rest (the
                             # Hunter's real one is not measured; slower than expected)
REST_STEER_SETTLE_S = 0.2    # ... plus this
REST_STEER_LEAST_RAD = 0.03  # a smaller change is not worth a stop


def wrap(angle):
    """The same angle between -pi and pi."""
    return (angle + math.pi) % (2 * math.pi) - math.pi


def rear_axle(x, y, yaw, axle_to_centre_m):
    """Centre of the rear axle for a pose of the middle of the robot."""
    axle_x = x - axle_to_centre_m * math.cos(yaw)
    axle_y = y - axle_to_centre_m * math.sin(yaw)
    return axle_x, axle_y


def ramp(previous, wanted, step, drop_step=math.inf):
    """The speed to send, given the one sent before: it may grow by `step` at most per
    command, and drop by `drop_step` at most (at once by default). Asked to go the other
    way, the robot stops first."""
    if wanted * previous < 0:
        return 0.0
    if abs(wanted) <= abs(previous):
        slowest = max(abs(wanted), abs(previous) - drop_step)
        sign_of = wanted
        if wanted == 0.0:
            sign_of = previous
        return math.copysign(slowest, sign_of)
    limited = abs(previous) + step
    limited = max(limited, MIN_SPEED_MPS)
    limited = min(limited, abs(wanted))
    return math.copysign(limited, wanted)


class Arc:
    """One arc of a route, from pose `before` to pose `after`."""

    def __init__(self, before, after):
        self.x, self.y, self.yaw = before[0], before[1], before[2]
        self.gear = after[3]
        self.end = after
        chord = math.hypot(after[0] - before[0], after[1] - before[1])
        turn = wrap(after[2] - before[2])
        half_turn = abs(turn) / 2
        self.length = chord
        if half_turn > 1e-6:
            self.length = chord * half_turn / math.sin(half_turn)
        self.curvature = 0.0
        if self.length > 1e-9:
            self.curvature = turn / (self.gear * self.length)

    def abreast(self, x, y):
        """Where the arc is abreast of (x, y): (metres covered along it, (x, y, yaw) there)."""
        dx = x - self.x
        dy = y - self.y
        # distance already covered along the arc, in its direction of travel
        covered = self.gear * (dx * math.cos(self.yaw) + dy * math.sin(self.yaw))
        covered = max(0.0, min(self.length, covered))
        return covered, arc_end(self.x, self.y, self.yaw, self.curvature, self.gear * covered)


class Follower:
    """Follows one route. route: [(x, y, yaw, gear), ...] from car_planner.plan_route, rear
    axle poses. `full_lock_radius_m` is the tightest arc the chassis can drive: the
    corrections may use it, the route itself keeps a margin.

    wheelbase_m, steer_at_rest: for a robot whose driver takes (0, steering angle) at rest;
    the wheels are then set for each leg before the robot sets off on it.
    moving: (speed, curvature) of the command the robot is executing when it is given this
    route; None when it is stopped."""

    def __init__(self, route, full_lock_radius_m, axle_to_centre_m, wheelbase_m=None,
                 steer_at_rest=False, moving=None):
        self.route = route
        self.max_curvature = 1.0 / full_lock_radius_m
        self.axle_to_centre_m = axle_to_centre_m
        self.wheelbase_m = wheelbase_m
        self.steer_at_rest = bool(steer_at_rest) and wheelbase_m is not None
        self.arcs = [Arc(before, after) for before, after in zip(route, route[1:])]
        self.leg_last = self.legs()
        self.reached = 0          # index of the arc the robot is on (and of the pose it starts at)
        self.covered = 0.0        # metres the robot has covered along that arc (set by `follow`)
        self.curvature = None     # curvature of the last command; None: none sent on this leg
        self.speed = 0.0          # speed of the last command, without its sign
        self.wheels = 0.0         # steering angle the wheels were last asked for (a halt: straight)
        self.rest_left = None     # commands left to wait at rest before the leg; None: not set yet
        self.arrived = False      # True once the robot has driven the route to its end
        if moving is not None and moving[0] != 0.0:
            self.speed = abs(moving[0])
            self.curvature = max(-self.max_curvature, min(self.max_curvature, moving[1]))

    def legs(self):
        """For each arc, the index of the last arc driven in the same gear without a stop."""
        last_of = [0] * len(self.arcs)
        last = len(self.arcs) - 1
        for index in range(len(self.arcs) - 1, -1, -1):
            if index < len(self.arcs) - 1 and self.arcs[index].gear != self.arcs[index + 1].gear:
                last = index
            last_of[index] = last
        return last_of

    def gear_after(self, index):
        """Gear of the arc that leaves pose `index`."""
        return self.arcs[min(index, len(self.arcs) - 1)].gear

    def remaining_poses(self):
        """Route poses still ahead of the robot, the closest one included."""
        return self.route[self.reached:]

    def advance(self, axle_x, axle_y):
        """Move `reached` to the arc of the current leg the rear axle is closest to; returns
        (distance to it, metres covered along it, (x, y, yaw) of the route there)."""
        last = self.leg_last[self.reached]
        best_gap = math.inf
        best = None
        looked_m = 0.0
        for index in range(self.reached, last + 1):
            covered, place = self.arcs[index].abreast(axle_x, axle_y)
            gap = math.hypot(place[0] - axle_x, place[1] - axle_y)
            if gap < best_gap - 1e-9:
                best_gap = gap
                best = (index, covered, place)
            looked_m += self.arcs[index].length
            if looked_m > PROGRESS_WINDOW_M:
                break
        self.reached = best[0]
        return best_gap, best[1], best[2]

    def curvature_ahead(self, covered, distance):
        """Mean curvature of the route over `distance` metres from the robot's place, within
        its leg (past its end: as its last arc)."""
        index = self.reached
        last = self.leg_last[index]
        total = 0.0
        left = distance
        at = covered
        while left > 1e-9:
            arc = self.arcs[index]
            piece = min(left, arc.length - at)
            total += arc.curvature * piece
            left -= piece
            if index == last:
                total += arc.curvature * left
                break
            index += 1
            at = 0.0
        return total / distance

    def sharpest_ahead(self, covered, distance):
        """Largest curvature (unsigned) of the route over `distance` metres ahead, in its leg."""
        index = self.reached
        last = self.leg_last[index]
        sharpest = abs(self.arcs[index].curvature)
        seen_m = self.arcs[index].length - covered
        while seen_m < distance and index < last:
            index += 1
            sharpest = max(sharpest, abs(self.arcs[index].curvature))
            seen_m += self.arcs[index].length
        return sharpest

    def to_leg_end(self, covered):
        """Metres of route left before the stop that ends the leg."""
        last = self.leg_last[self.reached]
        total = -covered
        for index in range(self.reached, last + 1):
            total += self.arcs[index].length
        return total

    def poses_ahead(self, x, y, yaw, distance, spacing_m):
        """Where the middle of the robot goes over the next `distance` metres when it drives
        the shape of its leg from the pose (x, y, yaw) it has now: [(x, y, yaw), ...], one
        every `spacing_m`. From its own pose, not from the route: what matters to the live
        checks is where the body really goes. The poses end with the leg, where it stops."""
        axle_x, axle_y = rear_axle(x, y, yaw, self.axle_to_centre_m)
        index = min(self.reached, len(self.arcs) - 1)
        last = self.leg_last[index]
        at = self.covered
        left = distance
        poses = []
        while left > 1e-9:
            arc = self.arcs[index]
            piece = min(spacing_m, left, arc.length - at)
            if piece > 1e-9:
                axle_x, axle_y, yaw = arc_end(axle_x, axle_y, yaw, arc.curvature, arc.gear * piece)
                middle_x = axle_x + self.axle_to_centre_m * math.cos(yaw)
                middle_y = axle_y + self.axle_to_centre_m * math.sin(yaw)
                poses.append((middle_x, middle_y, yaw))
                left -= piece
                at += piece
            if arc.length - at <= 1e-9:
                if index == last:
                    break
                index += 1
                at = 0.0
        return poses

    def steering(self, axle_x, axle_y, yaw, covered, place, gear):
        """Curvature to drive, or None when the robot's heading is too far from its route's.
        Positive = the yaw grows (turn to the left), in either gear."""
        dx = axle_x - place[0]
        dy = axle_y - place[1]
        side_error = -dx * math.sin(place[2]) + dy * math.cos(place[2])   # left of the route > 0
        heading_error = wrap(yaw - place[2])
        if abs(heading_error) > OFF_HEADING_RAD:
            return None
        # Backwards, a heading error moves the robot to the other side: its sign flips.
        correction = -SIDE_GAIN * side_error - gear * HEADING_GAIN * heading_error
        ahead_m = PREVIEW_M + self.speed * PREVIEW_S
        wanted = self.curvature_ahead(covered, ahead_m) + correction
        return max(-self.max_curvature, min(self.max_curvature, wanted))

    def limit_rate(self, wanted, dt):
        """The curvature to steer now: at most CURVATURE_RATE x dt from the last one. The
        first command of a leg is sent as asked: the robot sets off from rest."""
        if self.curvature is None:
            self.curvature = wanted
            return wanted
        step = CURVATURE_RATE * dt
        lowest = self.curvature - step
        highest = self.curvature + step
        self.curvature = max(lowest, min(highest, wanted))
        return self.curvature

    def leg_speed(self, cruise_mps, curvature, covered):
        """Speed along the leg: slower for the sharpest turn of the next LOOK_S seconds, and
        before the stop that ends the leg."""
        look_m = max(0.3, cruise_mps * LOOK_S)
        sharpest = max(abs(curvature), self.sharpest_ahead(covered, look_m))
        turn_share = min(1.0, sharpest / self.max_curvature)
        speed = cruise_mps * (1.0 - TURN_SLOWDOWN * turn_share)
        to_end = max(0.0, self.to_leg_end(covered))
        before_stop = math.sqrt(MIN_SPEED_MPS ** 2 + 2 * STOP_DECELERATION_MPS2 * to_end)
        speed = min(speed, before_stop)
        return max(speed, MIN_SPEED_MPS)

    def rest(self, wanted, gear_change, dt):
        """Commands still to spend stopped before the leg whose first curvature is `wanted`:
        the stop of a gear change, and the time the wheels need to turn at rest."""
        if self.rest_left is None:
            seconds = 0.0
            if gear_change:
                seconds = GEAR_CHANGE_STOP_S
            if self.steer_at_rest:
                swing = abs(math.atan(self.wheelbase_m * wanted) - self.wheels)
                if swing > REST_STEER_LEAST_RAD:
                    seconds = max(seconds, swing / REST_STEER_RATE + REST_STEER_SETTLE_S)
            self.rest_left = int(math.ceil(seconds / dt - 1e-9))
        return self.rest_left

    def follow(self, x, y, yaw, speed_mps, reverse_speed_mps, dt=DRIVE_PERIOD_S):
        """Command for the pose (x, y, yaw) of the middle of the robot, `dt` seconds after
        the previous one.

        Returns (linear m/s, angular, state); state is 'driving' (angular: rad/s),
        'turnaround' (stopped before a leg; angular: the steering angle to hold meanwhile,
        rad, for a driver that steers at rest, else 0), 'arrived' or 'off_route'.
        """
        axle_x, axle_y = rear_axle(x, y, yaw, self.axle_to_centre_m)
        gap, covered, place = self.advance(axle_x, axle_y)
        self.covered = covered
        if gap > OFF_ROUTE_M:
            return 0.0, 0.0, 'off_route'
        arc = self.arcs[self.reached]
        gear = arc.gear
        last = self.leg_last[self.reached]
        if self.reached == last:
            end = arc.end
            to_go = gear * ((end[0] - axle_x) * math.cos(end[2]) + (end[1] - axle_y) * math.sin(end[2]))
            if to_go < ARRIVAL_M:
                self.speed = 0.0
                if last == len(self.arcs) - 1:
                    self.arrived = True
                    return 0.0, 0.0, 'arrived'
                self.reached = last + 1      # the next leg starts here, in the other gear
                self.curvature = None        # the wheels are set for it while the robot is stopped
                self.rest_left = None
                return self.follow(x, y, yaw, speed_mps, reverse_speed_mps, dt)
        wanted = self.steering(axle_x, axle_y, yaw, covered, place, gear)
        if wanted is None:
            return 0.0, 0.0, 'off_route'
        if self.curvature is None:
            if self.rest(wanted, self.reached > 0, dt) > 0:
                self.rest_left -= 1
                angle = 0.0
                if self.steer_at_rest:
                    angle = math.atan(self.wheelbase_m * wanted)
                return 0.0, angle, 'turnaround'
        curvature = self.limit_rate(wanted, dt)
        if self.wheelbase_m is not None:
            self.wheels = math.atan(self.wheelbase_m * curvature)
        cruise_mps = speed_mps
        if gear == REVERSE:
            cruise_mps = reverse_speed_mps
        self.speed = self.leg_speed(cruise_mps, curvature, covered)
        # the yaw rate of an arc is speed x curvature, with the sign of the speed
        return gear * self.speed, gear * self.speed * curvature, 'driving'
