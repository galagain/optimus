"""Traversability map, frontiers, task allocation, path search, orders by hand and obstacle fading."""
import math
import struct
import threading
import unittest
import numpy as np
from exploration import explore
from exploration.explore import FREE, MARGIN, OBSTACLE, STEEP, FRONTIER
from perception.native_backend import SpatialCache, dijkstra

CELL = 0.25


def columns(size=10.0, height=lambda x, y: 0*x, walls=()):
    """A square of observed ground, with obstacle columns where `walls` says so."""
    index = np.arange(int(-size/CELL), int(size/CELL))
    ix, iy = (a.ravel() for a in np.meshgrid(index, index))
    x, y = (ix+.5)*CELL, (iy+.5)*CELL
    rows = np.column_stack((ix, iy, height(x, y), np.full(len(ix), 5.0), np.zeros(len(ix)), np.full(len(ix), np.nan)))
    for wall in walls:
        rows[wall(x, y), 4] = 8
    return rows.astype(np.float32)


def robot(x, y):
    return dict(pose=(x, y, 0.0, 0.0), trail=[])


class SearchTests(unittest.TestCase):
    def test_path_goes_around_a_wall_without_cutting_its_corner(self):
        cost = np.ones((20, 20), dtype=np.float32)
        cost[10, :15] = 0
        dist, parent = dijkstra(cost, (5, 5))
        self.assertTrue(math.isinf(dist[10, 5]))
        self.assertGreater(dist[15, 5], 20)            # 10 cells straight, far more around
        cells = explore.trace(parent, cost, (15, 5))
        self.assertEqual((cells[0], cells[-1]), ((5, 5), (15, 5)))
        self.assertTrue(all(cost[c] > 0 for c in cells))
        for a, b in zip(cells, cells[1:]):
            self.assertTrue(explore.line_free(cost, a, b))
        block = np.ones((3, 3), dtype=np.float32)
        block[0, 1] = block[1, 0] = 0                   # the diagonal squeezes between two blocked cells
        self.assertTrue(math.isinf(dijkstra(block, (0, 0))[0][1, 1]))

    def test_expensive_cells_are_avoided(self):
        cost = np.ones((5, 30), dtype=np.float32)
        cost[2, 5:25] = 9
        cells = explore.trace(dijkstra(cost, (2, 0))[1], cost, (2, 29))
        self.assertTrue(any(c[0] != 2 for c in cells))


class MapTests(unittest.TestCase):
    config = dict(explore.DEFAULTS)

    def test_classes(self):
        wall = lambda x, y: (np.abs(x-4) < .2) & (np.abs(y) < 3)
        grid = explore.build_map([columns(walls=[wall])], CELL, [robot(0, 0)], self.config)
        at = lambda x, y: grid.cls[grid.index(x, y)]
        self.assertEqual(at(0, 0), FREE)
        self.assertEqual(at(4, 0), OBSTACLE)
        self.assertEqual(at(3.5, 0), MARGIN)             # inside the robot radius of the wall
        self.assertEqual(at(2.0, 0), FREE)
        self.assertEqual(at(12, 0), 0)                   # never observed
        self.assertEqual(grid.cost[grid.index(4, 0)], 0)
        self.assertGreater(grid.cost[grid.index(3.0, 0)], grid.cost[grid.index(0, 0)])   # near the wall costs more
        self.assertAlmostEqual(grid.explored_m2, 400, delta=20)

    def test_frontier_surrounds_the_known_area_and_is_cut_into_zones(self):
        grid = explore.build_map([columns()], CELL, [robot(0, 0)], self.config)
        self.assertEqual(grid.cls[grid.index(9.8, 0)], FRONTIER)
        self.assertEqual(grid.cls[grid.index(0, -9.9)], FRONTIER)
        self.assertGreaterEqual(len(grid.zones), 12)     # 80 m of frontier, zones of about 4 m
        self.assertTrue(all(zone['gain'] > 3 for zone in grid.zones))

    def test_enclosed_area_has_no_frontier(self):
        box = lambda x, y: np.maximum(np.abs(x), np.abs(y)) > 9.2
        grid = explore.build_map([columns(walls=[box])], CELL, [robot(0, 0)], self.config)
        self.assertEqual(grid.zones, [])

    def test_steep_ground_is_not_traversable(self):
        ramp = lambda x, y: np.where(x > 2, (x-2)*math.tan(math.radians(35)), 0)
        grid = explore.build_map([columns(height=ramp)], CELL, [robot(0, 0)], self.config)
        self.assertEqual(grid.cls[grid.index(6, 0)], STEEP)
        self.assertEqual(grid.cls[grid.index(-3, 0)], FREE)
        gentle = lambda x, y: np.where(x > 2, (x-2)*math.tan(math.radians(12)), 0)
        grid = explore.build_map([columns(height=gentle)], CELL, [robot(0, 0)], self.config)
        self.assertEqual(grid.cls[grid.index(6, 0)], FREE)

    def test_blind_disc_under_the_robot_is_assumed_free(self):
        rows = columns()
        hole = np.hypot((rows[:, 0]+.5)*CELL, (rows[:, 1]+.5)*CELL) < 2.2
        grid = explore.build_map([rows[~hole]], CELL, [robot(0, 0)], self.config)
        self.assertEqual(grid.cls[grid.index(0, 0)], FREE)
        self.assertFalse(np.isnan(grid.terrain[grid.index(0, 0)]))

    def test_two_robots_share_the_frontier(self):
        grid = explore.build_map([columns()], CELL, [robot(-6, 0), robot(6, 0)], self.config)
        searches = []
        for x in (-6, 6):
            dist, parent = dijkstra(grid.cost, grid.index(x, 0))
            searches.append(dict(dist=dist, parent=parent, goal=None))
        chosen = explore.assign(searches, grid.zones, grid, self.config)
        self.assertEqual(set(chosen), {0, 1})
        west, east = (grid.world(*chosen[r][1]) for r in (0, 1))
        self.assertLess(west[0], -6)
        self.assertGreater(east[0], 6)
        self.assertNotEqual(chosen[0][0], chosen[1][0])


class Stand:
    """Stands in for a robot's worker and its source: a pose and a clock."""

    def __init__(self, name, x, y):
        self.config, self.source, self.clock = dict(id=name), self, 0.0
        self.pose = (x, y, 0.0, 0.0)

    def latest_pose(self):
        return (*self.pose, self.clock, 0.0)


class OrderTests(unittest.TestCase):
    """A robot sent to a point by hand. The planner alone: no thread, no robot."""
    config = dict(explore.DEFAULTS)

    def setUp(self):
        wall = lambda x, y: (np.abs(x-4) < .2) & (np.abs(y) < 3)
        self.robot = Stand('a', 0.0, 0.0)
        self.grid = explore.build_map([columns(walls=[wall])], CELL, [robot(0, 0)], self.config)
        self.task = explore.Task(self.robot, self.config)
        fleet = self.fleet = explore.Explorer.__new__(explore.Explorer)
        fleet.config, fleet.tasks, fleet.grid, fleet.active = self.config, {'a': self.task}, self.grid, False
        fleet.lock, fleet.wake = threading.Lock(), threading.Event()

    def plan(self):
        """One planning cycle for the robot, from where it stands."""
        dist, parent = dijkstra(self.grid.cost, self.grid.index(*self.robot.pose[:2]))
        search = dict(dist=dist, parent=parent, cost=self.grid.cost)
        self.fleet.pursue(self.task, search, self.task.manual, self.grid, self.robot.pose, now=0.0)
        return self.task.public()

    def test_robot_goes_round_the_wall_to_the_point_and_stays_there(self):
        self.assertTrue(self.fleet.goto('a', 7.0, 0.0))                   # behind the wall
        self.assertTrue(self.fleet.wake.is_set())                         # planned at once, not a second later
        state = self.plan()
        self.assertEqual((state['status'], state['kind'], state['manual'][:2]), ('moving', 'goto', [7.0, 0.0]))
        self.assertLess(math.dist(state['path'][-1][:2], (7.0, 0.0)), 0.2)
        self.assertGreater(state['remaining'], 10.0)                      # 7 m straight through the wall, more around it
        cells = [self.grid.index(x, y) for x, y, _ in state['path']]
        for a, b in zip(cells, cells[1:]):
            self.assertTrue(explore.line_free(self.grid.cost, a, b))
        # Not there yet when a zone would count as looked at: a point is where the robot must stand.
        self.robot.pose = (6.3, 0.1, 0.0, 0.0)
        self.assertEqual(self.plan()['status'], 'moving')
        self.robot.pose = (6.7, 0.1, 0.0, 0.0)
        state = self.plan()
        self.assertEqual((state['status'], state['path'], state['manual'][:2]), ('reached', [], [7.0, 0.0]))
        self.robot.pose = (0.0, 0.0, 0.0, 0.0)                            # wherever it is afterwards, it has arrived
        self.assertEqual(self.plan()['status'], 'reached')

    def test_point_that_cannot_be_reached_is_approached(self):
        self.fleet.goto('a', 14.0, 0.0)                                   # 4 m beyond what is mapped
        state = self.plan()
        self.assertEqual(state['status'], 'moving')
        goal = state['goal'][:2]
        self.assertAlmostEqual(goal[0], 9.9, delta=0.3)                   # the edge of the known ground, straight ahead
        self.assertAlmostEqual(goal[1], 0.0, delta=0.3)
        # The goal does not hop to a cell that is barely closer on the next map…
        dist, _ = dijkstra(self.grid.cost, self.grid.index(0, 0))
        other = explore.reachable_near(dist, self.grid, 14.0, 1.0)
        self.assertNotEqual(self.grid.world(*other), tuple(self.task.manual['goal']))
        self.assertEqual(self.grid.world(*explore.reachable_near(dist, self.grid, 14.0, 1.0, self.task.manual['goal'])),
                         tuple(self.task.manual['goal']))
        # …and once there, the robot is as close as it can get.
        self.robot.pose = (goal[0]-0.2, goal[1], 0.0, 0.0)
        self.assertEqual(self.plan()['status'], 'nearest')

    def test_robot_that_makes_no_progress_gives_up(self):
        self.fleet.goto('a', 7.0, 0.0)
        self.assertEqual(self.plan()['status'], 'moving')
        self.robot.clock = self.config['patience_s']-1
        self.assertEqual(self.plan()['status'], 'moving')
        self.robot.clock = self.config['patience_s']+1
        state = self.plan()
        self.assertEqual((state['status'], state['path']), ('unreachable', []))

    def test_order_stands_until_taken_back(self):
        fleet, task = self.fleet, self.task
        self.assertFalse(fleet.goto('nobody', 1.0, 1.0))                  # not a robot this program drives
        self.assertFalse(fleet.goto('a', float('nan'), 1.0))
        self.assertIsNone(task.manual)
        fleet.goto('a', 7.0, 0.0)
        first = task.manual
        fleet.goto('a', -5.0, 2.0)                                        # another point replaces the first
        self.assertIsNot(task.manual, first)
        self.assertEqual(task.public()['manual'][:2], [-5.0, 2.0])
        self.assertTrue(fleet.release('a'))
        self.assertIsNone(task.manual)
        for take_back in (fleet.start, fleet.stop):                       # the whole fleet explores, or stops
            fleet.goto('a', 7.0, 0.0)
            take_back()
            self.assertIsNone(task.manual)
        self.assertEqual((fleet.active, task.status), (False, 'paused'))


class ObstacleTests(unittest.TestCase):
    """Obstacle evidence of the elevation columns (native)."""

    def setUp(self):
        self.cache = SpatialCache(dict(history_max_scans=30, history_seconds=1e6))
        self.origin = np.array([0.0, 0.0, 0.9])
        ring = np.linspace(0, 2*np.pi, 720, endpoint=False)
        # Ground rings from 2.4 m outwards: nothing is seen closer (blind disc).
        self.floor = np.vstack([np.column_stack((r*np.cos(ring), r*np.sin(ring), np.zeros(len(ring))))
                                for r in np.arange(2.4, 9, 0.2)])

    def tearDown(self):
        self.cache.close()

    def feed(self, extra, stamp):
        points = np.vstack((self.floor, extra)) if len(extra) else self.floor
        ground = np.r_[np.ones(len(self.floor), dtype=bool), np.zeros(len(extra), dtype=bool)]
        self.cache.update(points, points-self.origin, ground, np.eye(3), self.origin, stamp)

    def score(self, x, y):
        rows = self.cache.columns()
        hit = (rows[:, 0] == math.floor(x/CELL)) & (rows[:, 1] == math.floor(y/CELL))
        return float(rows[hit, 4].max()) if hit.any() else 0.0

    def body(self, x, y):
        return np.array([[x+dx, y, z] for dx in (-.05, .05) for z in np.arange(.3, 1.2, .1)])

    def test_post_stays_and_passer_by_fades_even_inside_the_blind_disc(self):
        for index in range(4):
            self.feed(np.vstack((self.body(5.1, 0.1), self.body(1.1, 0.1))), index*.1)
        self.assertGreaterEqual(self.score(5.1, 0.1), 3)
        self.assertGreaterEqual(self.score(1.1, 0.1), 3)     # someone standing 1 m away
        for index in range(4, 12):
            self.feed(self.body(5.1, 0.1), index*.1)          # they left; the post is still there
        self.assertGreaterEqual(self.score(5.1, 0.1), 3)
        self.assertEqual(self.score(1.1, 0.1), 0)

    def test_overhang_is_not_an_obstacle(self):
        canopy = np.array([[4.1+dx, 0.1, z] for dx in (-.05, .05) for z in np.arange(2.0, 3.0, .1)])
        for index in range(5):
            self.feed(canopy, index*.1)
        self.assertEqual(self.score(4.1, 0.1), 0)


class CommandTests(unittest.TestCase):
    def test_twist_is_cdr_little_endian(self):
        payload = b'\x00\x01\x00\x00'+struct.pack('<6d', 0.5, 0, 0, 0, 0, -0.3)
        self.assertEqual(len(payload), 52)
        self.assertEqual(struct.unpack_from('<d', payload, 4)[0], 0.5)       # linear.x
        self.assertEqual(struct.unpack_from('<d', payload, 44)[0], -0.3)     # angular.z


if __name__ == '__main__':
    unittest.main()
