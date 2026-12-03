"""Elevation map, ground prior, low vegetation and moving-object tracking."""
import unittest
import numpy as np
from perception.native_backend import SpatialCache
from perception.objects import Tracker, clusters
from perception.terrain_ground import terrain_ground


def plane(size=6.0, step=0.1, z=0.0):
    grid = np.arange(-size, size, step)
    x, y = np.meshgrid(grid, grid)
    return np.column_stack((x.ravel(), y.ravel(), np.full(x.size, z)))


def person(x, y, height=1.7, step=0.05):
    z = np.arange(0.05, height, step)
    ring = [(dx, dy) for dx in (-.15, 0, .15) for dy in (-.15, 0, .15)]
    return np.array([[x+dx, y+dy, h] for dx, dy in ring for h in z])


class ElevationTests(unittest.TestCase):
    def setUp(self):
        self.cache = SpatialCache(dict(history_max_scans=30, history_seconds=1e6))

    def tearDown(self):
        self.cache.close()

    def feed(self, points, ground, stamp):
        points = np.asarray(points, dtype=np.float64)
        return self.cache.update(points, points.copy(), np.asarray(ground), np.eye(3), np.zeros(3), stamp)

    def test_ground_height_is_fused(self):
        floor = plane(z=-0.9)
        for index in range(6):
            self.feed(floor, np.ones(len(floor), dtype=bool), index*.1)
        rows = self.cache.elevation()
        self.assertGreater(len(rows), 1000)
        np.testing.assert_allclose(rows[:, 2], -0.9, atol=1e-4)
        self.assertTrue(np.isnan(rows[:, 3]).all())   # nothing stands on it
        self.assertAlmostEqual(float(self.cache.ground_at([[2.0, 2.0]])[0]), -0.9, places=4)
        self.assertTrue(np.isnan(self.cache.ground_at([[50.0, 50.0]])[0]))

    def test_prior_corrects_the_ground_of_a_new_scan(self):
        floor = plane(z=-0.9)
        for index in range(6):
            self.feed(floor, np.ones(len(floor), dtype=bool), index*.1)
        # A bush top called ground, a floor point missed, a person's foot.
        scan = np.vstack(([[2.0, 2.0, 0.0]], [[-2.0, -2.0, -0.9]], person(3.0, -3.0)-[0, 0, 0.9]))
        ground = np.zeros(len(scan), dtype=bool)
        ground[0] = True
        labels, metrics = self.feed(scan, ground, 0.7)
        self.assertNotEqual(labels[0], 1)                           # demoted
        self.assertEqual(labels[1], 1)                              # promoted
        self.assertNotIn(1, labels[2:].tolist())                    # the foot belongs to the body
        self.assertEqual(metrics['ground_demoted'], 1)
        self.assertEqual(metrics['ground_promoted'], 1)


    def column(self, x, y):
        rows = self.cache.columns()
        cell = self.cache.elevation_cell
        return rows[(rows[:, 0] == np.floor(x/cell)) & (rows[:, 1] == np.floor(y/cell))]

    def test_passing_roof_called_ground_does_not_raise_the_terrain(self):
        floor = plane()
        for index in range(15):
            self.feed(floor, np.ones(len(floor), dtype=bool), index*.2)
        # For 1.2 s the ground of one place comes back 30 cm too high (the underside of
        # a car, called ground where the LiDAR does not see the real one).
        raised = floor.copy()
        there = (np.abs(raised[:, 0]-3) < 0.5) & (np.abs(raised[:, 1]) < 0.5)
        raised[there, 2] = 0.3
        for index in range(15, 21):
            self.feed(raised, np.ones(len(floor), dtype=bool), index*.2)
        self.assertAlmostEqual(float(self.column(3.05, 0.05)[0, 2]), 0.0, places=3)
        for index in range(21, 25):
            self.feed(floor, np.ones(len(floor), dtype=bool), index*.2)
        self.assertAlmostEqual(float(self.column(3.05, 0.05)[0, 2]), 0.0, places=3)

    def test_real_ground_seen_under_what_was_taken_for_it_wins_at_once(self):
        floor = plane()
        raised = floor.copy()
        there = (np.abs(raised[:, 0]-3) < 0.5) & (np.abs(raised[:, 1]) < 0.5)
        raised[there, 2] = 0.6
        for index in range(15):                 # a new map takes what it sees
            self.feed(raised, np.ones(len(floor), dtype=bool), index*.2)
        self.assertAlmostEqual(float(self.column(3.05, 0.05)[0, 2]), 0.6, places=3)
        for index in range(15, 17):             # two scans that agree on something lower
            self.feed(floor, np.ones(len(floor), dtype=bool), index*.2)
        self.assertAlmostEqual(float(self.column(3.05, 0.05)[0, 2]), 0.0, places=3)

    def test_ground_alone_far_from_the_known_terrain_waits(self):
        floor = plane(size=3.0)
        for index in range(15):
            self.feed(floor, np.ones(len(floor), dtype=bool), index*.2)
        # A patch of "ground" 5 m beyond the known terrain and 0.4 m above it, for 1 s.
        patch = plane(size=0.5, z=0.4)+[8.0, 0.0, 0.0]
        both = np.vstack((floor, patch))
        for index in range(15, 20):
            self.feed(both, np.ones(len(both), dtype=bool), index*.2)
        self.assertTrue(np.isnan(self.column(8.05, 0.05)[0, 2]))
        for index in range(20, 28):             # it is still there 2 s later: it is ground
            self.feed(both, np.ones(len(both), dtype=bool), index*.2)
        self.assertAlmostEqual(float(self.column(8.05, 0.05)[0, 2]), 0.4, places=3)

    def test_local_ground_is_what_the_last_scans_agree_on(self):
        floor = plane()
        for index in range(20):
            self.feed(floor, np.ones(len(floor), dtype=bool), index*.2)
        raised = floor.copy()
        there = (np.abs(raised[:, 0]-3) < 0.5) & (np.abs(raised[:, 1]) < 0.5)
        raised[there, 2] = 0.3
        for index in range(20, 23):
            self.feed(raised, np.ones(len(floor), dtype=bool), index*.2)
        rows = self.cache.local_columns(10)
        cell = self.cache.elevation_cell
        here = rows[(rows[:, 0] == np.floor(3.05/cell)) & (rows[:, 1] == np.floor(0.05/cell))][0]
        self.assertAlmostEqual(float(here[2]), 0.0, places=3)      # the lowest these scans agree on
        self.assertEqual(int(here[3]), 10)                          # scans that saw the ground there
        self.assertEqual(len(self.cache.local_columns(0)), 0)


class VegetationTests(unittest.TestCase):
    def test_grass_is_ground_but_legs_are_not(self):
        rng = np.random.default_rng(1)
        floor = plane(size=12, step=0.12)
        tops = floor[rng.random(len(floor)) < .4].copy()
        tops[:, 2] = rng.uniform(.16, .3, len(tops))
        body = person(4.0, 1.0)
        points = np.vstack((floor, tops, body))
        mask = terrain_ground(points, np.array([0, 0, 0.9]))
        self.assertGreater(mask[len(floor):len(floor)+len(tops)].mean(), .95)
        self.assertEqual(mask[len(floor)+len(tops):].sum(), 0)
        strict = terrain_ground(points, np.array([0, 0, 0.9]), vegetation=0.15)
        self.assertLess(strict[len(floor):len(floor)+len(tops)].mean(), .2)


class TrackerTests(unittest.TestCase):
    def run_scene(self, positions, floor_z=0.0):
        tracker = Tracker()
        floor = plane(size=10, step=0.25, z=floor_z)
        objects = []
        for index, (x, y, z0) in enumerate(positions):
            body = person(x, y)+[0, 0, z0]
            points = np.vstack((floor, body))
            labels = np.r_[np.ones(len(floor), dtype=np.uint8), np.full(len(body), 3, dtype=np.uint8)]
            objects = tracker.step(points, labels, index*.1)
        return objects

    def test_walking_person_is_tracked_with_its_speed(self):
        objects = self.run_scene([(-4+.14*i, 1.0, 0) for i in range(30)])   # 1.4 m/s
        self.assertEqual(len(objects), 1)
        self.assertTrue(objects[0]['moving'])
        self.assertAlmostEqual(objects[0]['speed'], 1.4, delta=.15)
        self.assertAlmostEqual(objects[0]['vy'], 0, delta=.15)

    def test_swaying_cluster_is_not_moving(self):
        objects = self.run_scene([(2+.4*(-1)**i, 1.0, 0) for i in range(30)])
        self.assertFalse(any(o['moving'] for o in objects))

    def test_floating_cluster_is_not_an_object(self):
        objects = self.run_scene([(-4+.14*i, 1.0, 2.5) for i in range(30)])   # a crown, 2.5 m up
        self.assertEqual(objects, [])

    def test_clusters_split_distant_groups(self):
        points = np.vstack((person(0, 0), person(3, 0)))
        self.assertEqual(len(clusters(points)), 2)


if __name__ == '__main__':
    unittest.main()
