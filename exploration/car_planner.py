"""Paths that a car-like robot can drive: a Hybrid A* search over the explorer's cost map.

The explorer's own search (Dijkstra over the grid, native.cpp) gives the shortest way for
a robot that turns on the spot. The Patrol (AgileX Hunter 2.0, Ackermann steering) cannot:
the centre of its rear axle moves along arcs of radius `turn_radius_m` at least. This
search keeps the heading in the state. From a pose (x, y, heading) the robot may drive one
short arc, forward or backward, straight, at full lock or half-way to it, to either side.

The grid search stays the guide: the distance of every cell to the goal, obstacles
included, is the heuristic. The car search therefore follows the grid path where the car
can, and only spends time where it has to manoeuvre.

Poses are those of the centre of the rear axle, the point the steering geometry is written
for. The body is a row of circles along the robot's axis, `body_offsets_m` ahead of the
axle: a pose is allowed when the centre of every circle is on a cell with a cost (cost 0 =
closer to an obstacle than a circle's radius plus the safety distance, or unknown). One
circle around the middle is the explorer's own model; a long robot covered that way needs
0.9 m to each side (the Patrol), and cannot enter an aisle it would fit in. Smaller
circles follow its shape.

The search itself is native (perception/native.cpp, car_route), since 3 Dec 2026. In Python
it expanded a pose in about 100 µs and a hard route of the hall took 1.8 s on a laptop;
natively 2.6 µs. That speed is spent on routes a car can follow as they are: arcs of 0.25 m
instead of 0.5 m, five curvatures instead of three, and a cost on every change of steering.
41 trial routes (aisles of 1 m, a dead end, a slalom, the real map of the hall): 0.45 s
instead of 7.5 s, the worst 85 ms instead of 1.8 s. The routes of before alternated
straight lines and full lock every half metre; the follower had to average them, and cut
the corners by 9 cm on average, 15 at worst (simulated Patrol); with these routes and
car.py's follower, 1.6 and 6 cm.
"""
import math

from perception.native_backend import car_route

STEP_M = 0.25                # length of one arc
CHECKS_PER_STEP = 2          # poses checked along one arc (every 0.125 m: the Patrol's cell)
HEADING_BINS = 64            # headings that count as the same pose: 5.6 degrees apart
CURVATURES_PER_SIDE = 2      # steering positions on each side of straight: half and full lock
REVERSE_COST = 3.5           # a metre backwards costs as much as this many metres forwards
                             # (at 2.5 the robot backed up 4.5 m to a goal 5 m behind it on
                             # open ground instead of driving a loop; the lidar sees nothing
                             # within 0.8 m of the rear bumper)
TURN_COST = 1.15             # a metre at full lock costs this many straight ones
GEAR_CHANGE_COST_M = 3.0     # stopping to change direction is worth this many metres
STEER_COST_M = 1.0           # turning the wheels from straight to full lock on the move is
                             # worth this many metres: a route does not wiggle for nothing
GUIDE_WEIGHT = 1.3           # the distance left counts this much more than the distance done:
                             # 2.7 times fewer poses expanded for routes 0.7 % longer; at
                             # 1.0, 3 hard routes of 41 were not found within MAX_EXPANSIONS
MAX_EXPANSIONS = 60000       # poses expanded before the search gives up (0.2 s on a laptop)
FORWARD = 1
REVERSE = -1


def arc_end(x, y, yaw, curvature, distance):
    """Pose after `distance` metres (negative = backwards) along an arc of `curvature`."""
    if abs(curvature) < 1e-9:
        new_x = x + distance * math.cos(yaw)
        new_y = y + distance * math.sin(yaw)
        return new_x, new_y, yaw
    new_yaw = yaw + distance * curvature
    new_x = x + (math.sin(new_yaw) - math.sin(yaw)) / curvature
    new_y = y - (math.cos(new_yaw) - math.cos(yaw)) / curvature
    return new_x, new_y, new_yaw


class CarMap:
    """The explorer's cost map, read at positions in metres.

    cost: 2D array, row = y, column = x; 0 where the middle of the robot may not be.
    to_goal: same shape, cost-weighted distance in cells from each cell to the goal
    (the native Dijkstra search started at the goal), infinite where no way exists.
    """

    def __init__(self, cost, to_goal, cell, x0, y0):
        self.cost = cost
        self.to_goal = to_goal
        self.cell = cell
        self.x0 = x0
        self.y0 = y0
        self.rows = cost.shape[0]
        self.columns = cost.shape[1]

    def index(self, x, y):
        row = int(math.floor(y / self.cell)) - self.y0
        column = int(math.floor(x / self.cell)) - self.x0
        return row, column

    def inside(self, row, column):
        return 0 <= row < self.rows and 0 <= column < self.columns

    def cost_at(self, x, y):
        """Cost of the cell under (x, y); 0 when the robot's middle may not be there."""
        row, column = self.index(x, y)
        if not self.inside(row, column):
            return 0.0
        return float(self.cost[row, column])

    def metres_to_goal(self, x, y):
        row, column = self.index(x, y)
        if not self.inside(row, column):
            return math.inf
        return float(self.to_goal[row, column]) * self.cell


def body_cost(car_map, x, y, yaw, body_offsets_m):
    """Cost of standing with the rear axle at (x, y, yaw): the highest cost under the
    centres of the body's circles, or None when one of them is on a cell without a cost."""
    highest = 0.0
    for offset in body_offsets_m:
        circle_x = x + offset * math.cos(yaw)
        circle_y = y + offset * math.sin(yaw)
        cell_cost = car_map.cost_at(circle_x, circle_y)
        if cell_cost <= 0.0:
            return None
        highest = max(highest, cell_cost)
    return highest


def plan_route(start, goal, car_map, turn_radius_m, axle_to_centre_m, goal_tolerance_m=0.5,
               body_offsets_m=None, start_curvature=0.0, report=None):
    """A drivable way from `start` to `goal`, or None when the search finds none.

    start: (x, y, yaw) of the centre of the rear axle. goal: (x, y) that the middle of the
    robot must come within `goal_tolerance_m` of, with any heading.
    body_offsets_m: where the circles that cover the body are centred, in metres ahead of
    the rear axle; by default one circle, at the middle of the robot.
    start_curvature: what the robot is steering as it is asked (1/m, left > 0), 0 at rest:
    the route starts from it instead of jerking the wheels.
    report: a dict that receives 'expanded', the number of poses the search expanded.
    Returns [(x, y, yaw, gear), ...], rear axle poses every STEP_M metres from the start;
    gear is FORWARD or REVERSE, the way the pose is reached (0 for the start itself).
    """
    if body_offsets_m is None:
        body_offsets_m = (axle_to_centre_m,)
    settings = (STEP_M, CHECKS_PER_STEP, HEADING_BINS, CURVATURES_PER_SIDE, 1.0 / turn_radius_m,
                axle_to_centre_m, REVERSE_COST, TURN_COST, GEAR_CHANGE_COST_M, STEER_COST_M,
                MAX_EXPANSIONS, GUIDE_WEIGHT)
    route, expanded = car_route(car_map.cost, car_map.to_goal, car_map.cell, car_map.x0, car_map.y0,
                                (start[0], start[1], start[2], start_curvature),
                                (goal[0], goal[1], goal_tolerance_m), body_offsets_m, settings)
    if report is not None:
        report['expanded'] = expanded
    return route
