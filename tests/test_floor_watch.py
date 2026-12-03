"""Where the floor is missing (perception/floor_watch.py) and what the map does with it."""
import math
import unittest
import numpy as np
from exploration import explore
from exploration.explore import FREE, FRONTIER, STEEP
from perception.floor_watch import CLEAR_SCANS, CONFIRM_SCANS, FloorWatch

SENSOR_M = 0.74
RINGS = np.radians(np.arange(-15, 16, 2))            # a VLP-16
AZIMUTHS = np.linspace(-np.pi, np.pi, 1800, endpoint=False)
EDGE_X = 4.0                                         # the floor ends there, 2 m wide
PIT_M = 2.0


def in_pit(x, y):
    return (x > EDGE_X) & (x < EDGE_X+5.0) & (np.abs(y) < 1.0)


def scan(sensor_x, pit=True):
    """(points, ground mask, sensor) of one turn of a lidar at (sensor_x, 0) over a flat
    floor at z = 0, with a pit of PIT_M beyond EDGE_X when `pit`."""
    elevation, azimuth = np.meshgrid(RINGS, AZIMUTHS, indexing='ij')
    ux = (np.cos(elevation)*np.cos(azimuth)).ravel()
    uy = (np.cos(elevation)*np.sin(azimuth)).ravel()
    uz = np.sin(elevation).ravel()
    down = uz < 0
    ux, uy, uz = ux[down], uy[down], uz[down]
    reach = SENSOR_M/-uz
    x, y = sensor_x+ux*reach, uy*reach
    if pit:
        deeper = in_pit(x, y)
        reach = np.where(deeper, (SENSOR_M+PIT_M)/-uz, reach)
    points = np.column_stack((sensor_x+ux*reach, uy*reach, SENSOR_M+uz*reach))
    points = points[reach < 30.0]
    return points, points[:, 2] > -0.05, np.array([sensor_x, 0.0, SENSOR_M])


def approach(watch, x_from, x_to, step=0.04, pit=True):
    stamp = 0.0
    for sensor_x in np.arange(x_from, x_to+1e-9, step):
        points, ground, origin = scan(float(sensor_x), pit)
        watch.update(points, ground, origin, 0.0, stamp)
        stamp += 0.1
    return stamp


class FloorWatchTests(unittest.TestCase):
    def watch(self):
        return FloorWatch(0.125, 3.0)

    def test_flat_floor_gives_no_drop(self):
        watch = self.watch()
        approach(watch, -2.0, 0.0, pit=False)
        self.assertEqual(len(watch.drops()), 0)

    def test_pit_is_found_before_the_robot_reaches_it(self):
        watch = self.watch()
        approach(watch, -3.0, 1.0)                       # 0.4 m/s, to 3 m before the edge
        drops = watch.drops()
        self.assertGreater(len(drops), 20)
        self.assertTrue(in_pit(drops[:, 0], drops[:, 1]).all())       # nowhere on the floor
        self.assertLess(drops[:, 0].min(), EDGE_X+0.25)               # right from its edge
        approach(watch, 1.0, 2.5)                        # closer: nothing new out of the pit
        drops = watch.drops()
        self.assertTrue(in_pit(drops[:, 0], drops[:, 1]).all())

    def test_one_odd_scan_is_not_a_drop(self):
        watch = self.watch()
        points, ground, origin = scan(0.5)
        for look in range(CONFIRM_SCANS-1):
            watch.update(points, ground, origin, 0.0, 0.1*look)
        self.assertEqual(len(watch.drops()), 0)
        watch.update(points, ground, origin, 0.0, 1.0)
        self.assertGreater(len(watch.drops()), 0)

    def test_floor_seen_again_takes_the_drop_away(self):
        watch = self.watch()
        points, ground, origin = scan(0.5)
        for look in range(CONFIRM_SCANS):
            watch.update(points, ground, origin, 0.0, 0.1*look)
        self.assertGreater(len(watch.drops()), 0)
        points, ground, origin = scan(0.5, pit=False)    # a board laid over it: the same rays find floor
        for look in range(CLEAR_SCANS-1):
            watch.update(points, ground, origin, 0.0, 1.0+0.1*look)
        self.assertGreater(len(watch.drops()), 0)
        watch.update(points, ground, origin, 0.0, 2.0)
        self.assertEqual(len(watch.drops()), 0)

    def test_gentle_fall_of_the_floor_is_not_a_drop(self):
        # a floor that falls by 2 degrees ahead of the robot: under the 3 it is allowed
        watch = self.watch()
        points, ground, origin = scan(0.0, pit=False)
        points = points.copy()
        ahead = points[:, 0] > 0
        points[ahead, 2] -= np.tan(np.radians(2.0))*points[ahead, 0]
        for look in range(5):
            watch.update(points, np.ones(len(points), dtype=bool), origin, 0.0, 0.1*look)
        self.assertEqual(len(watch.drops()), 0)

    def test_the_floor_is_there_where_the_robot_stands(self):
        watch = self.watch()
        points, ground, origin = scan(0.5)
        for look in range(CONFIRM_SCANS):
            watch.update(points, ground, origin, 0.0, 0.1*look)
        x, y = watch.drops()[0]
        before = len(watch.drops())
        empty = np.zeros((1, 3)), np.zeros(1, dtype=bool)
        watch.update(empty[0]+[x, y, 0.0], empty[1], np.array([x, y, SENSOR_M]), 0.0, 5.0, stands=(x, y, 0.37))
        self.assertLess(len(watch.drops()), before)
        self.assertGreater(np.hypot(watch.drops()[:, 0]-x, watch.drops()[:, 1]-y).min(), 0.3)

    def test_evidence_follows_a_map_that_is_moved(self):
        watch = self.watch()
        points, ground, origin = scan(0.5)
        for look in range(CONFIRM_SCANS):
            watch.update(points, ground, origin, 0.0, 0.1*look)
        before = watch.drops()
        move = np.eye(4)
        move[:3, 3] = [10.0, -2.0, 0.0]
        watch.moved(move)
        after = watch.drops()
        self.assertEqual(len(after), len(before))
        self.assertAlmostEqual(float(after[:, 0].mean()-before[:, 0].mean()), 10.0, delta=0.1)
        self.assertAlmostEqual(float(after[:, 1].mean()-before[:, 1].mean()), -2.0, delta=0.1)

    def test_only_for_a_robot_that_asks(self):
        self.assertIsNone(FloorWatch.for_robot(dict(sensor_height_m=0.74)))
        self.assertIsNone(FloorWatch.for_robot(dict(drop_max_fall_deg=3.0)))
        watch = FloorWatch.for_robot(dict(sensor_height_m=0.74, drop_max_fall_deg=3.0, elevation_cell_m=0.125))
        self.assertEqual(watch.cell_m, 0.125)


CELL = 0.25


def ground_columns(x_to, size=10.0):
    """Observed ground from -size to `x_to` along x (the lidar saw nothing beyond)."""
    index = np.arange(int(-size/CELL), int(size/CELL))
    ix, iy = (a.ravel() for a in np.meshgrid(index, index))
    rows = np.column_stack((ix, iy, np.zeros(len(ix)), np.full(len(ix), 5.0), np.zeros(len(ix)), np.full(len(ix), np.nan)))
    return rows[(ix+.5)*CELL < x_to].astype(np.float32)


class MapTests(unittest.TestCase):
    config = dict(explore.DEFAULTS)
    robot = dict(pose=(2.0, 0.0, 0.0, 0.0), trail=[])

    def drops(self):
        xs, ys = np.meshgrid(np.arange(4.125, 6.0, CELL), np.arange(-0.875, 1.0, CELL))
        return [np.column_stack((xs.ravel(), ys.ravel()))]

    def test_blind_disc_calls_a_drop_free_without_the_watch(self):
        grid = explore.build_map([ground_columns(4.0)], CELL, [self.robot], self.config)
        self.assertEqual(grid.cls[grid.index(4.4, 0.1)], FREE)        # 2.4 m ahead: taken as ground

    def test_missing_floor_is_no_ground_and_nothing_to_explore(self):
        grid = explore.build_map([ground_columns(4.0)], CELL, [self.robot], self.config, drops=self.drops())
        self.assertEqual(grid.cls[grid.index(4.4, 0.1)], STEEP)
        self.assertEqual(grid.cost[grid.index(4.4, 0.1)], 0)
        # the robot is kept from it as from an obstacle
        keep_out = explore.keep_out_m(explore.robot_body({}, self.config))
        self.assertEqual(grid.cost[grid.index(4.0-keep_out+0.2, 0.1)], 0)
        self.assertEqual(grid.cls[grid.index(4.0-keep_out-0.4, 0.1)], FREE)
        # and its edge is not a frontier
        ii, jj = np.nonzero(grid.cls == FRONTIER)
        xs, ys = (jj+grid.x0+.5)*CELL, (ii+grid.y0+.5)*CELL
        self.assertFalse(((xs > 2.5) & (xs < 6.5) & (np.abs(ys) < 1.0)).any())

    def test_own_view_does_not_put_the_floor_back(self):
        grid = explore.build_map([ground_columns(4.0)], CELL, [self.robot], self.config, drops=self.drops())
        index = np.arange(-24, 24)
        ix, iy = (a.ravel() for a in np.meshgrid(index, index))
        local = np.column_stack((ix, iy, np.zeros(len(ix)), np.full(len(ix), 10.0), np.zeros(len(ix)), np.zeros(len(ix))))
        view = explore.local_view(grid, local.astype(np.float32), (2.0, 0.0, 0.0, 0.0), dict(self.config, local_radius_m=6.0))
        self.assertEqual(view.cls[view.index(4.4, 0.1)], STEEP)
        self.assertEqual(view.cost[view.index(4.4, 0.1)], 0)

    def test_body_on_the_route_over_a_drop(self):
        drops = self.drops()[0]
        straight = [(2.0+0.1*k, 0.0, 0.0) for k in range(1, 11)]          # middle from 2.1 to 3.0 m
        self.assertFalse(explore.on_the_route(drops, straight, 0.55, 0.42))       # its nose ends at 3.55 m
        farther = [(2.0+0.1*k, 0.0, 0.0) for k in range(1, 18)]           # to 3.7 m: nose at 4.25 m
        self.assertTrue(explore.on_the_route(drops, farther, 0.55, 0.42))
        beside = [(4.5, 2.0+0.0*k, 0.0) for k in range(3)]                # driving along it, 1 m aside
        self.assertFalse(explore.on_the_route(drops, beside, 0.55, 0.42))
        turned = [(3.0, 0.0, math.radians(90))]                           # sideways, 1 m before
        self.assertFalse(explore.on_the_route(drops, turned, 0.55, 0.42))


if __name__ == '__main__':
    unittest.main()
