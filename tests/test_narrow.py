"""Narrow ways (pass_radius_m, exploration/explore.py): a robot that is longer than wide
drives straight through gaps where it has no room to turn, and never turns there.

A Scout 2.0 is 0.93 m by 0.70 m. Kept 0.65 m from everything (the circle it sweeps when it
turns on the spot, plus its margin) it found no way along the aisles of a hall, 1.0 to
1.3 m wide between the chairs (3 Dec 2026)."""
import math
import threading
import time
import unittest

import numpy as np

from exploration import explore
from exploration.explore import (FRONTIER, NARROW_COST, body_key, command_clear, footprint,
                                 keep_out_m, local_view, pass_out_m, pivot_clear, robot_body,
                                 trail_radius_m)
from perception.native_backend import COLUMN_FIELDS, SLICE_AGE_FIELD, SLICE_EDGES_M, SLICE_STAY_FIELD, dijkstra

CELL = 0.125
DT = 0.1
WALL_SLICE = SLICE_EDGES_M.index(0.35)      # 0.35 to 0.50 m above the ground: in every body's way
SCOUT = dict(robot_radius_m=0.6, pass_radius_m=0.45, safety_m=0.05, width_m=0.70, length_m=0.93,
             max_step_m=0.10, height_m=0.8, max_slope_deg=20.0)
HALF_LENGTH_M, HALF_WIDTH_M = 0.93/2, 0.70/2
DOOR_HALF_M = 0.5                           # the door between the two rooms: 1.0 m between its posts


def columns(half_x_m, half_y_m, standing, known=None):
    """Rows of SpatialCache.columns: flat ground seen over a rectangle (where `known`
    says so), with `standing(x, y)` on it."""
    ix, iy = np.meshgrid(np.arange(int(-half_x_m/CELL), int(half_x_m/CELL)),
                         np.arange(int(-half_y_m/CELL), int(half_y_m/CELL)))
    ix, iy = ix.ravel(), iy.ravel()
    x, y = (ix+0.5)*CELL, (iy+0.5)*CELL
    if known is not None:
        keep = known(x, y)
        ix, iy, x, y = ix[keep], iy[keep], x[keep], y[keep]
    rows = np.zeros((len(ix), COLUMN_FIELDS), dtype=np.float32)
    rows[:, 0], rows[:, 1], rows[:, 3] = ix, iy, 5.0
    rows[:, 5] = np.nan
    rows[:, 8] = rows[:, SLICE_AGE_FIELD] = np.inf
    chosen = standing(x, y)
    rows[chosen, SLICE_STAY_FIELD] = 1 << WALL_SLICE
    rows[chosen, 4] = 8.0
    return rows


def two_rooms(x, y):
    """A wall along x = 0, 0.25 m thick, with a door of 1.0 m in its middle."""
    return (np.abs(x) < 0.125) & (np.abs(y) > DOOR_HALF_M)


def dead_end(x, y):
    """An aisle 1.0 m wide and 3 m long along +x from an open room, closed at its far end."""
    sides = (x > 0) & (x < 3.0) & (np.abs(y) > 0.5) & (np.abs(y) < 0.75)
    end = (x >= 3.0) & (x < 3.25) & (np.abs(y) < 0.75)
    return sides | end


def body(**keys):
    return robot_body(dict(SCOUT, **keys), dict(explore.DEFAULTS))


def the_map(rows, body, pose, trail=()):
    """(shared map, the robot's view of it) as the planner builds them every cycle."""
    config = dict(explore.DEFAULTS)
    robots = [dict(id='scout', pose=pose, trail=list(trail), radius_m=trail_radius_m(body))]
    grid = explore.build_map([rows], CELL, robots, config, origin=(0.0, 0.0), bodies=[body])
    return grid, local_view(grid, None, pose, config, body)


def touches(view_solid, grid, x, y, yaw):
    """True when a cell where something stands and the rectangle of the chassis overlap
    (two rectangles apart have one of their four side directions between them)."""
    ii, jj = np.nonzero(view_solid)
    dx, dy = (jj+grid.x0+.5)*CELL-x, (ii+grid.y0+.5)*CELL-y
    c, s, half = abs(math.cos(yaw)), abs(math.sin(yaw)), CELL/2
    along, across = dx*math.cos(yaw)+dy*math.sin(yaw), -dx*math.sin(yaw)+dy*math.cos(yaw)
    apart = (np.abs(along) > HALF_LENGTH_M+half*(c+s)) | (np.abs(across) > HALF_WIDTH_M+half*(c+s)) \
        | (np.abs(dx) > half+HALF_LENGTH_M*c+HALF_WIDTH_M*s) | (np.abs(dy) > half+HALF_LENGTH_M*s+HALF_WIDTH_M*c)
    return bool((~apart).any())


class Robot:
    """Stands in for a worker and its source: a unicycle that obeys its commands."""

    def __init__(self, x, y, yaw, **keys):
        self.config = {**dict(id="scout"), **SCOUT, **keys}
        self.source, self.cache = self, self
        self.x, self.y, self.yaw, self.clock = x, y, yaw, 0.0
        self.state_lock = threading.Lock()
        self.scan_bytes, self.sent, self.objects, self.poses = b'', [], [], []

    pose = property(lambda self: (self.x, self.y, 0.0, self.yaw))
    completed_at = property(lambda self: time.monotonic())
    scan_stamp = property(lambda self: self.clock)

    def latest_pose(self):
        return (self.x, self.y, 0.0, self.yaw, self.clock, 0.0)

    def ground_at(self, points, radius):
        return np.zeros(len(points))

    def command(self, linear, angular):
        self.sent.append((linear, angular))
        self.yaw += angular*DT
        self.x += linear*math.cos(self.yaw)*DT
        self.y += linear*math.sin(self.yaw)*DT
        self.clock += DT
        self.poses.append((self.x, self.y, self.yaw))


def drive_to(robot, rows, goal, seconds=120.0):
    """The robot driven to `goal` (x, y) by Explorer.drive, the map and its way planned
    again every second from where it stands, as Explorer.plan does. Returns (arrived,
    explorer, last shared map)."""
    config = dict(explore.DEFAULTS, speed_mps=0.3, turn_rps=0.5)
    explorer = explore.Explorer.__new__(explore.Explorer)
    explorer.config, explorer.active, explorer.grid, explorer.blocked = config, True, None, []
    explorer.workers = {'scout': robot}
    task = explore.Task(robot, config)
    explorer.tasks = {'scout': task}
    explorer.lock, explorer.wake = threading.Lock(), threading.Event()
    trail, grid = [], None
    for tick in range(int(seconds/DT)):
        if tick % 10 == 0:
            trail.append([robot.x, robot.y, 0.0])
            now = time.monotonic()
            explorer.blocked = [b for b in explorer.blocked if b[3] > now]
            config_now = dict(config)
            robots = [dict(id='scout', pose=robot.pose, trail=trail, radius_m=trail_radius_m(task.body))]
            grid = explore.build_map([rows], CELL, robots, config_now, origin=(0.0, 0.0),
                                     blocked=[b[:3] for b in explorer.blocked], bodies=[task.body])
            view = local_view(grid, None, robot.pose, config_now, task.body)
            start = explore.nearest_free(view.cost, grid.index(robot.x, robot.y), int(1.5/CELL))
            dist, parent = dijkstra(view.cost, start)
            cell = explore.reachable_near(dist, grid, *goal)
            path, length = explore.route(grid, dict(parent=parent, cost=view.cost), cell, robot.pose)
            task.view = view
            task.kind = 'goto'
            task.set_plan('moving', (*grid.world(*cell), 0.0), path, length)
        explorer.drive(task, DT)
        if math.hypot(robot.x-goal[0], robot.y-goal[1]) < 0.5 and task.command == (0.0, 0.0):
            return True, explorer, grid
    return False, explorer, grid


class BodyTests(unittest.TestCase):
    def test_two_distances_for_a_body_with_a_pass_radius(self):
        scout = body()
        self.assertAlmostEqual(keep_out_m(scout), 0.65)
        self.assertAlmostEqual(pass_out_m(scout), 0.50)
        self.assertEqual(footprint(scout), (HALF_LENGTH_M, HALF_WIDTH_M))
        self.assertAlmostEqual(trail_radius_m(scout), 0.35)

    def test_one_distance_without(self):
        plain = body(pass_radius_m=None)
        self.assertIsNone(pass_out_m(plain))
        self.assertIsNone(footprint(plain))
        self.assertAlmostEqual(trail_radius_m(plain), 0.6)

    def test_a_car_keeps_its_circles(self):
        car = body(body_radius_m=0.4)
        self.assertIsNone(pass_out_m(car))

    def test_the_scout_of_bodies_json_has_both(self):
        import json
        from bodies import BODIES_FILE, with_body
        entry = with_body(dict(id='s', body='scout_2'), json.loads(BODIES_FILE.read_text()))
        scout = robot_body(entry, dict(explore.DEFAULTS))
        self.assertLess(pass_out_m(scout), keep_out_m(scout))
        self.assertGreater(pass_out_m(scout), scout['width_m']/2+CELL/2)   # its side clear of a cell's edge
        self.assertEqual(footprint(scout), (0.93/2, 0.70/2))


class MapTests(unittest.TestCase):
    def setUp(self):
        self.rows = columns(5.0, 3.0, two_rooms)
        self.pose = (-2.5, -1.5, 0.0, 0.0)

    def test_the_door_is_a_way_through_for_the_scout_only(self):
        scout, plain = body(), body(pass_radius_m=None)
        for robot, passes in ((scout, True), (plain, False)):
            grid, view = the_map(self.rows, robot, self.pose)
            door = grid.index(0.0, 0.0)
            self.assertEqual(bool(view.cost[door] > 0), passes)
            dist, _ = dijkstra(view.cost, grid.index(*self.pose[:2]))
            self.assertEqual(bool(np.isfinite(dist[grid.index(2.5, 1.0)])), passes)

    def test_the_door_is_narrow_and_costs_more_than_the_rooms(self):
        grid, view = the_map(self.rows, body(), self.pose)
        door, room = grid.index(0.0, 0.0), grid.index(-2.5, 0.0)
        self.assertFalse(view.wide[door])
        self.assertTrue(view.wide[room])
        self.assertGreaterEqual(view.cost[door], NARROW_COST)
        self.assertLess(view.cost[room], NARROW_COST)

    def test_nothing_changes_for_a_body_without_a_pass_radius(self):
        grid, view = the_map(self.rows, body(pass_radius_m=None), self.pose)
        self.assertTrue((view.wide == (view.cost > 0)).all())
        self.assertLess(view.cost.max(), NARROW_COST)

    def test_the_way_round_is_taken_when_there_is_one(self):
        """A second door, 2 m wide, 2 m farther: the route goes through it, not through
        the narrow one in front of the robot."""
        def two_doors(x, y):
            return (np.abs(x) < 0.125) & (np.abs(y) > DOOR_HALF_M) & ~((y > 1.5) & (y < 3.5))
        rows = columns(5.0, 5.0, two_doors)
        grid, view = the_map(rows, body(), (-2.5, 0.0, 0.0, 0.0))
        dist, parent = dijkstra(view.cost, grid.index(-2.5, 0.0))
        path, _ = explore.route(grid, dict(parent=parent, cost=view.cost), grid.index(2.5, 0.0), (-2.5, 0.0, 0.0, 0.0))
        crossing = min(path, key=lambda point: abs(point[0]))
        self.assertGreater(crossing[1], 1.5)

    def test_a_corner_is_not_cut_through_the_narrow_band(self):
        """Round the end of a wall: the route stays where the robot can turn."""
        def wall(x, y):
            return (np.abs(x) < 0.125) & (y < 0.0)
        rows = columns(4.0, 4.0, wall)
        start = (-2.0, -2.0, 0.0, 0.0)
        grid, view = the_map(rows, body(), start)
        dist, parent = dijkstra(view.cost, grid.index(*start[:2]))
        path, _ = explore.route(grid, dict(parent=parent, cost=view.cost), grid.index(2.0, -2.0), start)
        for before, after in zip(path, path[1:]):
            for share in np.linspace(0, 1, 30):
                x, y = before[0]+(after[0]-before[0])*share, before[1]+(after[1]-before[1])*share
                cell = grid.index(x, y)
                self.assertTrue(view.wide[cell] or math.hypot(x-start[0], y-start[1]) < 1.0, (x, y))

    def test_no_frontier_in_a_dead_end_too_narrow_to_turn_in(self):
        """An aisle that ends on unknown ground: nothing to explore for a robot that
        could not turn round in it, a frontier at the edge of the room it can turn in."""
        def aisle_walls(x, y):
            return (x > 0) & (np.abs(y) > 0.5) & (np.abs(y) < 0.75)

        def seen(x, y):
            return (x < 0) | ((x < 3.0) & (np.abs(y) < 0.75))
        rows = columns(8.0, 4.0, aisle_walls, known=seen)
        config = dict(explore.DEFAULTS)
        scout = body()
        robots = [dict(id='scout', pose=(-3.0, 0.0, 0.0, 0.0), trail=[], radius_m=trail_radius_m(scout))]
        grid = explore.build_map([rows], CELL, robots, config, origin=(0.0, 0.0), bodies=[scout])
        view = grid.views[body_key(scout)]
        end = grid.index(2.9, 0.0)
        self.assertGreater(view.cost[end], 0)                 # it may drive there...
        ii, jj = np.nonzero(view.cls == FRONTIER)
        xs = (jj+grid.x0+.5)*CELL
        self.assertFalse(((xs > 0.2) & (np.abs((ii+grid.y0+.5)*CELL) < 0.5)).any())   # ...but is not sent there

    def test_the_wall_beside_the_way_driven_stays_on_the_map(self):
        """Where the robot drove, the map is cleared over its width, not over the circle
        of its diagonal: the posts of the door it went through are still there."""
        trail = [[x, 0.0, 0.0] for x in np.arange(-2.0, 2.01, 0.25)]
        grid, view = the_map(self.rows, body(), (2.0, 0.0, 0.0, 0.0), trail)
        post = grid.index(0.0, DOOR_HALF_M+CELL/2)
        self.assertTrue(view.lethal[post])
        plain_grid, plain = the_map(self.rows, body(pass_radius_m=None), (2.0, 0.0, 0.0, 0.0), trail)
        self.assertFalse(plain.lethal[post])


class FootprintTests(unittest.TestCase):
    def setUp(self):
        self.scout = body()
        self.size = footprint(self.scout)
        self.grid, self.view = the_map(columns(5.0, 3.0, two_rooms), self.scout, (-2.5, -1.5, 0.0, 0.0))

    def test_straight_through_the_door_is_clear(self):
        self.assertTrue(command_clear(self.view, (-0.6, 0.0, 0.0), 0.3, 0.0, self.size))

    def test_into_a_post_is_not(self):
        self.assertFalse(command_clear(self.view, (-0.75, DOOR_HALF_M+0.1, 0.0), 0.3, 0.0, self.size))

    def test_no_turn_on_the_spot_in_the_door(self):
        self.assertFalse(pivot_clear(self.view, (0.0, 0.0, 0.0), math.pi/2, self.size))
        self.assertFalse(command_clear(self.view, (0.0, 0.0, 0.0), 0.0, 0.5, self.size, horizon_s=3.0))

    def test_a_turn_on_the_spot_in_the_room(self):
        self.assertTrue(pivot_clear(self.view, (-2.5, 0.0, 0.0), math.pi, self.size))

    def test_a_small_turn_in_the_door_has_room(self):
        """0.15 m each side: the corners swing out by 5 cm for 0.1 rad."""
        self.assertTrue(pivot_clear(self.view, (0.0, 0.0, 0.0), 0.1, self.size))

    def test_what_already_lies_under_the_robot_does_not_hold_it(self):
        """Standing against a post (a map that shifted, something that arrived): it may
        still drive away from it, not farther into it."""
        against = (-0.5, DOOR_HALF_M+0.1, 0.0)
        self.assertTrue(touches(self.view.solid, self.grid, *against))
        self.assertTrue(command_clear(self.view, against, -0.2, 0.0, self.size))
        self.assertFalse(command_clear(self.view, against, 0.3, 0.0, self.size))

    def test_the_robot_s_own_place_is_cleared_on_the_plan_but_not_for_its_rectangle(self):
        """In the door, the posts are within the disc the plan clears around the robot;
        the map its rectangle is checked against still has them."""
        grid, view = the_map(columns(5.0, 3.0, two_rooms), self.scout, (0.0, 0.0, 0.0, 0.0))
        post = grid.index(0.0, DOOR_HALF_M+CELL/2)
        self.assertFalse(view.lethal[post])
        self.assertTrue(view.solid[post])


class DriveTests(unittest.TestCase):
    def test_through_the_door_without_touching_it(self):
        robot = Robot(-2.5, -1.5, 0.0)
        rows = columns(5.0, 3.0, two_rooms)
        arrived, explorer, grid = drive_to(robot, rows, (2.5, 1.0))
        self.assertTrue(arrived, (robot.x, robot.y))
        solid = grid.views[body_key(explorer.tasks['scout'].body)].solid
        for x, y, yaw in robot.poses:
            self.assertFalse(touches(solid, grid, x, y, yaw), (x, y, yaw))
        crossed = [(x, y, yaw) for x, y, yaw in robot.poses if abs(x) < 0.3]
        self.assertTrue(crossed)
        for x, y, yaw in crossed:
            self.assertLess(abs(y), 0.12)                    # in the middle of the door
            self.assertLess(abs(math.sin(yaw)), 0.2)         # and in line with it

    def test_slower_and_never_turning_on_the_spot_in_the_door(self):
        robot = Robot(-2.5, -1.5, 0.0)
        drive_to(robot, columns(5.0, 3.0, two_rooms), (2.5, 1.0))
        for (x, y, yaw), (linear, angular) in zip(robot.poses, robot.sent):
            if abs(x) < 0.3:
                self.assertLessEqual(linear, explore.NARROW_SPEED_MPS+1e-9)
                self.assertTrue(linear > 0 or abs(angular) < 1e-9 or abs(math.sin(yaw)) < 0.2)
                self.assertLessEqual(abs(angular), explore.NARROW_TURN_RPS+1e-9)

    def test_without_a_pass_radius_it_stays_in_its_room(self):
        robot = Robot(-2.5, -1.5, 0.0, pass_radius_m=None)
        arrived, _, _ = drive_to(robot, columns(5.0, 3.0, two_rooms), (2.5, 1.0), seconds=40.0)
        self.assertFalse(arrived)
        self.assertLess(max(x for x, _, _ in robot.poses), -0.6)

    def test_backs_out_of_an_aisle_it_cannot_turn_in(self):
        """Standing 2 m into a dead end, facing its end, sent back to the room: it drives
        backwards until it has room, then turns; its chassis never touches the sides."""
        robot = Robot(2.0, 0.0, 0.0)
        rows = columns(6.0, 3.0, dead_end)
        arrived, explorer, grid = drive_to(robot, rows, (-3.0, 0.0))
        self.assertTrue(arrived, (robot.x, robot.y))
        solid = grid.views[body_key(explorer.tasks['scout'].body)].solid
        for x, y, yaw in robot.poses:
            self.assertFalse(touches(solid, grid, x, y, yaw), (x, y, yaw))
        inside = [(pose, sent) for pose, sent in zip(robot.poses, robot.sent) if pose[0] > 0.8]
        self.assertTrue(any(linear < 0 for _, (linear, _) in inside))
        for (x, y, yaw), _ in inside:
            self.assertLess(abs(math.sin(yaw)), 0.25)        # still in line with the aisle

    def test_a_way_with_no_room_for_the_body_is_marked_and_left(self):
        """The view the driver was given shows a door; a post has since been found in
        it (the map of the next plan has it): the command that would push the chassis
        onto it is refused, and the place is marked after 3 s."""
        def blocked_door(x, y):
            return two_rooms(x, y) | ((np.abs(x) < 0.125) & (np.abs(y - 0.3) < 0.1))
        scout = body()
        config = dict(explore.DEFAULTS, speed_mps=0.3, turn_rps=0.5)
        robot = Robot(-1.2, 0.0, 0.0)
        explorer = explore.Explorer.__new__(explore.Explorer)
        explorer.config, explorer.active, explorer.grid, explorer.blocked = config, True, None, []
        explorer.workers = {'scout': robot}
        task = explore.Task(robot, config)
        explorer.tasks = {'scout': task}
        explorer.lock, explorer.wake = threading.Lock(), threading.Event()
        _, task.view = the_map(columns(5.0, 3.0, blocked_door), scout, robot.pose)
        task.kind = 'goto'
        task.set_plan('moving', (2.5, 0.0, 0.0), [[-1.2, 0.0, 0.0], [0.0, 0.0, 0.0], [2.5, 0.0, 0.0]], 3.7)
        for _ in range(200):
            explorer.drive(task, DT)
            robot.clock += 0 if robot.sent and robot.sent[-1] != (0.0, 0.0) else DT   # time goes on while it waits
        self.assertLess(robot.x, -0.5)
        self.assertTrue(explorer.blocked)
        self.assertEqual(task.public()['status'], 'blocked')


if __name__ == '__main__':
    unittest.main()
