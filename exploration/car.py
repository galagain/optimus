"""Driving a car-like robot (Ackermann steering) along a route of car_planner.py.

The explorer's own driving turns the robot on the spot when the path is not ahead. A
car-like robot cannot, and the Patrol's chassis driver reads a yaw rate without speed as a
steering angle at rest: the wheels would turn and the robot would never move.

A route is a chain of short arcs that the robot can drive, each with its gear. The robot
follows it arc by arc:

- the arcs just ahead give the curvature to steer (what the planner meant), averaged
  over PREVIEW_ARCS: the route alternates straight lines and full lock every 0.5 m, and
  steering each arc as it came jerked the Patrol's wheels and speed (2 Dec 2026);
- two corrections are added: one for the distance of the rear axle to the side of the
  route, one for the difference between the robot's heading and the route's. Aiming at a
  point ahead (pure pursuit) is not enough here: in a three-point turn the legs are a
  metre long and the heading at their end is what matters;
- the command is always (speed, speed x curvature), never a turn at rest, and its
  curvature changes by CURVATURE_RATE per second at most, as a driver turns a wheel;
- where the route changes direction the robot stops, then sets off in the other gear.

`Follower` holds what must be remembered from one command to the next; `follow` is called
by the explorer's driving loop (exploration/explore.py), ten times a second.
"""
import math

from exploration.car_planner import REVERSE, STEP_M, arc_end

ARRIVAL_M = 0.08             # the end of a leg is reached within this distance along it:
                             # tight, a short leg of a three-point turn must be driven whole
OFF_ROUTE_M = 1.0            # farther than this from its route, the robot asks for a new one
OFF_HEADING_RAD = 1.0        # the same for a heading this far from the route's
PROGRESS_WINDOW = 8          # route poses looked at ahead of the last one reached (4 m)
# Corrections added to the curvature of the route. With HEADING_GAIN = 2 x sqrt(SIDE_GAIN)
# a side error fades over about 2 m of travel without overshoot.
SIDE_GAIN = 1.0              # 1/m of curvature per metre beside the route
HEADING_GAIN = 2.0           # 1/m of curvature per radian of heading error
SLOWDOWN_M = 1.5             # the speed drops over this distance before a stop
SLOWDOWN_FLOOR = 0.4         # share of the speed kept at the stop itself
TURN_SLOWDOWN = 0.4          # share of the speed given up at full lock
MIN_SPEED_MPS = 0.15         # below this the chassis may not move at all
PREVIEW_ARCS = 2             # arcs of the route averaged into the curvature to steer (1 m)
CURVATURE_RATE = 2.0         # 1/m per second: full lock to the other side in 0.75 s
DRIVE_PERIOD_S = 0.1         # time between two commands of the explorer's driving loop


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


class Follower:
    """Follows one route. route: [(x, y, yaw, gear), ...] from car_planner.plan_route,
    rear axle poses STEP_M apart. `full_lock_radius_m` is the tightest arc the chassis
    can drive: the corrections may use it, the route itself keeps a margin."""

    def __init__(self, route, full_lock_radius_m, axle_to_centre_m):
        self.route = route
        self.max_curvature = 1.0 / full_lock_radius_m
        self.axle_to_centre_m = axle_to_centre_m
        self.reached = 0          # index of the route pose that starts the arc the robot is on
        self.curvature = None     # curvature of the last command; None: none sent on this leg
        self.arrived = False      # True once the robot has driven the route to its end

    def gear_after(self, index):
        """Gear of the arc that leaves pose `index`."""
        following = min(index + 1, len(self.route) - 1)
        return self.route[following][3]

    def leg_end(self, index):
        """Index of the last pose reached in the same gear as the arc leaving `index`."""
        gear = self.gear_after(index)
        end = min(index + 1, len(self.route) - 1)
        while end + 1 < len(self.route) and self.route[end + 1][3] == gear:
            end += 1
        return end

    def advance(self, axle_x, axle_y):
        """Move `reached` to the closest pose of the current leg, its last pose excepted
        (no arc of this leg starts there); returns the distance of that pose."""
        last = min(self.leg_end(self.reached) - 1, self.reached + PROGRESS_WINDOW)
        best_index = self.reached
        best_gap = math.inf
        for index in range(self.reached, last + 1):
            pose = self.route[index]
            gap = math.hypot(pose[0] - axle_x, pose[1] - axle_y)
            if gap < best_gap:
                best_gap = gap
                best_index = index
        self.reached = best_index
        return best_gap

    def remaining_poses(self):
        """Route poses still ahead of the robot, the closest one included."""
        return self.route[self.reached:]

    def left_to_drive(self, axle_x, axle_y, end, gear):
        """Distance still to cover along the leg to reach its last pose, index `end`;
        negative once the robot has gone past it. Only meaningful on the last arc."""
        end_x, end_y, end_yaw, _ = self.route[end]
        dx = end_x - axle_x
        dy = end_y - axle_y
        return gear * (dx * math.cos(end_yaw) + dy * math.sin(end_yaw))

    def preview_curvature(self):
        """Mean curvature of the PREVIEW_ARCS arcs from `reached` on, within its leg."""
        end = self.leg_end(self.reached)
        last = min(self.reached + PREVIEW_ARCS, end)
        total = 0.0
        arcs = 0
        for index in range(self.reached, last):
            start = self.route[index]
            following = self.route[index + 1]
            gear = following[3]
            total += wrap(following[2] - start[2]) / (gear * STEP_M)
            arcs += 1
        return total / arcs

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

    def reference(self, axle_x, axle_y):
        """The place of the route abreast of the rear axle, on the arc leaving `reached`:
        (x, y, yaw, curvature of the arc, gear)."""
        start = self.route[self.reached]
        following = self.route[self.reached + 1]
        gear = following[3]
        curvature = wrap(following[2] - start[2]) / (gear * STEP_M)
        dx = axle_x - start[0]
        dy = axle_y - start[1]
        # distance already covered along the arc, in its direction of travel
        covered = gear * (dx * math.cos(start[2]) + dy * math.sin(start[2]))
        covered = max(0.0, min(STEP_M, covered))
        x, y, yaw = arc_end(start[0], start[1], start[2], curvature, gear * covered)
        return x, y, yaw, curvature, gear

    def steering(self, axle_x, axle_y, yaw):
        """Curvature to drive, or None when the robot is too far from its route.
        Positive = the yaw grows (turn to the left), in either gear."""
        ref_x, ref_y, ref_yaw, _, gear = self.reference(axle_x, axle_y)
        dx = axle_x - ref_x
        dy = axle_y - ref_y
        side_error = -dx * math.sin(ref_yaw) + dy * math.cos(ref_yaw)   # left of the route > 0
        heading_error = wrap(yaw - ref_yaw)
        if abs(side_error) > OFF_ROUTE_M or abs(heading_error) > OFF_HEADING_RAD:
            return None
        # Backwards, a heading error moves the robot to the other side: its sign flips.
        correction = -SIDE_GAIN * side_error - gear * HEADING_GAIN * heading_error
        wanted = self.preview_curvature() + correction
        return max(-self.max_curvature, min(self.max_curvature, wanted))

    def leg_speed(self, cruise_mps, curvature, to_end):
        """Speed along the leg: slower at full lock and before the stop that ends it."""
        turn_share = abs(curvature) / self.max_curvature
        speed = cruise_mps * (1.0 - TURN_SLOWDOWN * turn_share)
        speed *= min(1.0, SLOWDOWN_FLOOR + to_end / SLOWDOWN_M)
        return max(speed, MIN_SPEED_MPS)

    def follow(self, x, y, yaw, speed_mps, reverse_speed_mps, dt=DRIVE_PERIOD_S):
        """Command for the pose (x, y, yaw) of the middle of the robot, `dt` seconds after
        the previous one.

        Returns (linear m/s, angular rad/s, state); state is 'driving', 'turnaround' (a
        stop before the other gear), 'arrived' or 'off_route'.
        """
        axle_x, axle_y = rear_axle(x, y, yaw, self.axle_to_centre_m)
        gap = self.advance(axle_x, axle_y)
        if gap > OFF_ROUTE_M:
            return 0.0, 0.0, 'off_route'
        end = self.leg_end(self.reached)
        gear = self.gear_after(self.reached)
        on_last_arc = self.reached >= end - 1
        if on_last_arc and self.left_to_drive(axle_x, axle_y, end, gear) < ARRIVAL_M:
            if end == len(self.route) - 1:
                self.arrived = True
                return 0.0, 0.0, 'arrived'
            self.reached = end       # the next leg starts here, in the other gear
            self.curvature = None    # the wheels are set for it while the robot is stopped
            return 0.0, 0.0, 'turnaround'
        wanted = self.steering(axle_x, axle_y, yaw)
        if wanted is None:
            return 0.0, 0.0, 'off_route'
        curvature = self.limit_rate(wanted, dt)
        end_pose = self.route[end]
        to_end = math.hypot(end_pose[0] - axle_x, end_pose[1] - axle_y)
        cruise_mps = speed_mps
        if gear == REVERSE:
            cruise_mps = reverse_speed_mps
        speed = self.leg_speed(cruise_mps, curvature, to_end)
        # the yaw rate of an arc is speed x curvature, with the sign of the speed
        return gear * speed, gear * speed * curvature, 'driving'
