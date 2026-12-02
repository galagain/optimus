"""Paths that a car-like robot can drive: a Hybrid A* search over the explorer's cost map.

The explorer's own search (Dijkstra over the grid, native.cpp) gives the shortest way for
a robot that turns on the spot. The Patrol (AgileX Hunter 2.0, Ackermann steering) cannot:
the centre of its rear axle moves along arcs of radius `turn_radius_m` at least. This
search keeps the heading in the state. From a pose (x, y, heading) the robot may drive one
short arc, forward or backward, straight or at full lock to either side.

The grid search stays the guide: the distance of every cell to the goal, obstacles
included, is the heuristic. The car search therefore follows the grid path where the car
can, and only spends time where it has to manoeuvre.

Poses are those of the centre of the rear axle, the point the steering geometry is written
for. The body is a row of circles along the robot's axis, `body_offsets_m` ahead of the
axle: a pose is allowed when the centre of every circle is on a cell with a cost (cost 0 =
closer to an obstacle than a circle's radius plus the safety distance, or unknown). One
circle around the middle is the explorer's own model; a long robot covered that way needs
0.9 m to each side (the Patrol), and cannot enter an aisle it would fit in. Three smaller
circles follow its shape.
"""
import heapq
import math

STEP_M = 0.5                 # length of one arc; longer than the diagonal of a 0.25 m cell
CHECKS_PER_STEP = 2          # poses checked along one arc (every 0.25 m)
HEADING_BINS = 32            # headings that count as the same pose: 11.25 degrees apart
REVERSE_COST = 2.5           # a metre backwards costs as much as this many metres forwards
TURN_COST = 1.15             # a metre at full lock costs this many straight ones
GEAR_CHANGE_COST_M = 3.0     # stopping to change direction is worth this many metres
MAX_EXPANSIONS = 15000       # poses expanded before the search gives up (about 1 s on an Orin)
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


class Node:
    """One pose reached by the search."""

    def __init__(self, x, y, yaw, gear, travelled, parent):
        self.x = x
        self.y = y
        self.yaw = yaw
        self.gear = gear              # FORWARD or REVERSE: how this pose was reached
        self.travelled = travelled    # cost from the start, in weighted metres
        self.parent = parent          # key of the pose before, None at the start


class RouteSearch:
    """One search from a pose to a goal. `plan_route` below is the way in."""

    def __init__(self, car_map, goal, turn_radius_m, axle_to_centre_m, goal_tolerance_m,
                 body_offsets_m):
        self.map = car_map
        self.goal = goal
        self.max_curvature = 1.0 / turn_radius_m
        self.axle_to_centre_m = axle_to_centre_m
        self.goal_tolerance_m = goal_tolerance_m
        self.body_offsets_m = body_offsets_m
        self.nodes = {}
        self.closed = set()
        self.heap = []
        self.pushed = 0

    def centre(self, x, y, yaw):
        """Middle of the robot for a pose of its rear axle."""
        centre_x = x + self.axle_to_centre_m * math.cos(yaw)
        centre_y = y + self.axle_to_centre_m * math.sin(yaw)
        return centre_x, centre_y

    def key(self, x, y, yaw):
        row, column = self.map.index(x, y)
        turn = yaw % (2 * math.pi)
        heading_bin = int(turn / (2 * math.pi) * HEADING_BINS) % HEADING_BINS
        return row, column, heading_bin

    def reached(self, node):
        centre_x, centre_y = self.centre(node.x, node.y, node.yaw)
        gap = math.hypot(centre_x - self.goal[0], centre_y - self.goal[1])
        return gap <= self.goal_tolerance_m

    def arc_cost(self, node, curvature, gear):
        """Mean cell cost along one arc from `node`, or None when the arc is not allowed."""
        total = 0.0
        for check in range(1, CHECKS_PER_STEP + 1):
            distance = gear * STEP_M * check / CHECKS_PER_STEP
            x, y, yaw = arc_end(node.x, node.y, node.yaw, curvature, distance)
            cell_cost = body_cost(self.map, x, y, yaw, self.body_offsets_m)
            if cell_cost is None:
                return None
            total += cell_cost
        return total / CHECKS_PER_STEP

    def step_cost(self, node, curvature, gear, cell_cost):
        """Cost of one arc, in weighted metres."""
        cost = STEP_M * cell_cost
        if gear == REVERSE:
            cost *= REVERSE_COST
        if curvature != 0.0:
            cost *= TURN_COST
        if node.gear != 0 and node.gear != gear:
            cost += GEAR_CHANGE_COST_M
        return cost

    def push(self, key, node):
        centre_x, centre_y = self.centre(node.x, node.y, node.yaw)
        remaining = self.map.metres_to_goal(centre_x, centre_y)
        if math.isinf(remaining):
            return
        self.nodes[key] = node
        self.pushed += 1
        # `pushed` breaks ties: the heap never has to compare two keys
        heapq.heappush(self.heap, (node.travelled + remaining, self.pushed, key))

    def expand(self, key, node):
        for gear in (FORWARD, REVERSE):
            for curvature in (0.0, self.max_curvature, -self.max_curvature):
                cell_cost = self.arc_cost(node, curvature, gear)
                if cell_cost is None:
                    continue
                x, y, yaw = arc_end(node.x, node.y, node.yaw, curvature, gear * STEP_M)
                child_key = self.key(x, y, yaw)
                if child_key in self.closed:
                    continue
                travelled = node.travelled + self.step_cost(node, curvature, gear, cell_cost)
                known = self.nodes.get(child_key)
                if known is not None and known.travelled <= travelled:
                    continue
                self.push(child_key, Node(x, y, yaw, gear, travelled, key))

    def route_to(self, key):
        """Poses from the start to `key`: [(x, y, yaw, gear), ...]."""
        poses = []
        while key is not None:
            node = self.nodes[key]
            poses.append((node.x, node.y, node.yaw, node.gear))
            key = node.parent
        poses.reverse()
        return poses

    def run(self, start):
        start_x, start_y, start_yaw = start
        start_key = self.key(start_x, start_y, start_yaw)
        self.push(start_key, Node(start_x, start_y, start_yaw, 0, 0.0, None))
        expansions = 0
        while self.heap and expansions < MAX_EXPANSIONS:
            _, _, key = heapq.heappop(self.heap)
            if key in self.closed:
                continue
            self.closed.add(key)
            node = self.nodes[key]
            if self.reached(node):
                return self.route_to(key)
            self.expand(key, node)
            expansions += 1
        return None


def plan_route(start, goal, car_map, turn_radius_m, axle_to_centre_m, goal_tolerance_m=0.5,
               body_offsets_m=None):
    """A drivable way from `start` to `goal`, or None when the search finds none.

    start: (x, y, yaw) of the centre of the rear axle. goal: (x, y) that the middle of the
    robot must come within `goal_tolerance_m` of, with any heading.
    body_offsets_m: where the circles that cover the body are centred, in metres ahead of
    the rear axle; by default one circle, at the middle of the robot.
    Returns [(x, y, yaw, gear), ...], rear axle poses every STEP_M metres from the start;
    gear is FORWARD or REVERSE, the way the pose is reached (0 for the start itself).
    """
    if body_offsets_m is None:
        body_offsets_m = (axle_to_centre_m,)
    search = RouteSearch(car_map, goal, turn_radius_m, axle_to_centre_m, goal_tolerance_m,
                         body_offsets_m)
    return search.run(start)
