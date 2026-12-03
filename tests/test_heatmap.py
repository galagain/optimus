"""Heat map of the ground a lidar measures (viewer/heatmap.py)."""
import base64
import math
import unittest

import numpy as np

from viewer.heatmap import CELL_M, HEIGHT_STEP_M, LEVELS, SCAN_STEP, TOP_M, Heatmap, field
from viewer.stream_worker import RobotWorker


def scan(*xy, z=0.0):
    """Points of one scan: returns at the places `xy`, at height z."""
    return np.array([[x, y, z] for x, y in xy])


def counted(heat, *scans, floor_z=None):
    """Take `scans` in as if each were the one scan in SCAN_STEP that is counted."""
    for points in scans:
        heat.scans = 0
        heat.measure(points, floor_z)


def picture(heat):
    """(levels, heights in metres) of a snapshot as arrays [row j, column i], and the snapshot."""
    answer = heat.snapshot()
    shape = (answer['height'], answer['width'])
    levels = np.frombuffer(base64.b64decode(answer['levels']), dtype=np.uint8).reshape(shape)
    steps = np.frombuffer(base64.b64decode(answer['heights']), dtype=np.uint8).reshape(shape)
    return levels, answer['z0']+steps*answer['z_step_m'], answer


class HeatmapTests(unittest.TestCase):
    def test_every_return_counts_in_its_cell(self):
        heat = Heatmap()
        wall = np.array([[1.3, -0.6, 1.5]])
        counted(heat, np.vstack([scan((0.1, 0.1), (0.2, 0.2), z=0.4), wall]))
        i, j = heat.cells()
        cells = sorted(zip(i.tolist(), j.tolist(), heat.counts.tolist()))
        self.assertEqual(cells, [(0, 0, 2.0), (5, -3, 1.0)])               # the floor and the wall alike

    def test_what_is_far_above_the_floor_is_left_out(self):
        heat = Heatmap()
        ceiling = np.array([[0.1, 0.1, 0.5+TOP_M+0.1], [2.1, 0.1, 6.0]])
        counted(heat, np.vstack([scan((0.1, 0.1), z=0.5), ceiling]), floor_z=0.5)
        self.assertEqual(heat.counts.tolist(), [1.0])
        counted(heat, ceiling)                                             # floor unknown: everything counts
        self.assertEqual(sorted(heat.counts.tolist()), [1.0, 2.0])

    def test_a_cell_is_drawn_at_its_lowest_return(self):
        heat = Heatmap()
        counted(heat, np.array([[0.1, 0.1, 1.2], [0.1, 0.1, 0.3]]), scan((0.1, 0.1), z=0.8), scan((0.1, 0.1), z=0.1))
        self.assertAlmostEqual(float(heat.heights[0]), 0.1, places=5)

    def test_the_counts_add_up_scan_after_scan(self):
        heat = Heatmap()
        counted(heat, scan((0.1, 0.1), (2.1, 0.1)), scan((0.1, 0.1), (-0.1, 0.1)), scan((0.1, 0.1)))
        i, j = heat.cells()
        cells = sorted(zip(i.tolist(), j.tolist(), heat.counts.tolist()))
        self.assertEqual(cells, [(-1, 0, 1.0), (0, 0, 3.0), (8, 0, 1.0)])
        self.assertTrue((np.diff(heat.keys) > 0).all())                    # still sorted: the next scan finds them

    def test_one_scan_in_a_few_is_counted(self):
        heat = Heatmap()
        for _ in range(2*SCAN_STEP):
            heat.measure(scan((0.1, 0.1)))
        self.assertEqual(heat.counts.tolist(), [2.0])

    def test_invalid_points_and_an_empty_scan_are_left_out(self):
        heat = Heatmap()
        counted(heat, np.array([[math.nan, 0.0, 0.0], [0.1, 0.1, 0.0]]), np.zeros((0, 3)))
        self.assertEqual(heat.counts.tolist(), [1.0])
        self.assertIsNone(Heatmap().snapshot())

    def test_the_picture_places_each_cell_and_its_height(self):
        heat = Heatmap()
        counted(heat, scan((-0.1, -7.6), z=0.0), scan((0.6, -7.3), z=0.5))
        levels, heights, answer = picture(heat)
        self.assertEqual((answer['i0'], answer['j0']), (-1, int(math.floor(-7.6/CELL_M))))
        self.assertEqual(levels.shape, (2, 4))
        self.assertEqual(np.count_nonzero(levels), 2)                      # the rest was never touched
        self.assertGreater(levels[0, 0], 0)
        self.assertGreater(levels[1, 3], 0)
        self.assertAlmostEqual(heights[0, 0], 0.0, delta=HEIGHT_STEP_M)
        self.assertAlmostEqual(heights[1, 3], 0.5, delta=HEIGHT_STEP_M)

    def test_the_brightness_follows_the_logarithm_of_the_count(self):
        heat = Heatmap()
        heat.counts = np.array([1.0]*50+[10.0, 100.0]+[1000.0]*50)
        levels = heat.levels().tolist()
        once, ten, hundred, thousand = levels[0], levels[50], levels[51], levels[-1]
        self.assertEqual((once, thousand), (1, LEVELS))                    # the least and the most measured
        self.assertLess(once, ten)
        self.assertLess(ten, hundred)
        # ten times the returns is about the same step of brightness each time
        self.assertAlmostEqual(hundred-ten, thousand-hundred, delta=LEVELS*0.05)

    def test_cells_measured_alike_are_all_bright(self):
        heat = Heatmap()
        counted(heat, scan((0.1, 0.1), (1.1, 0.1)))
        self.assertEqual(heat.levels().tolist(), [LEVELS, LEVELS])


class FieldTests(unittest.TestCase):
    def test_ring_between_the_lowest_beam_and_the_range_of_the_map(self):
        patrol = dict(sensor_height_m=0.74, lowest_ring_deg=-15, cache_radius_m=30)
        self.assertEqual(field(patrol, [1.0, 2.0, 0.84]),
                         dict(x=1.0, y=2.0, z=0.1, inner_m=2.76, outer_m=30))

    def test_unknown_sensor_or_settings(self):
        self.assertIsNone(field(dict(sensor_height_m=0.74), None))
        self.assertEqual(field({}, [1.0, 2.0, 0.5]), dict(x=1.0, y=2.0, z=0.5, inner_m=None, outer_m=None))


class WorkerTests(unittest.TestCase):
    def test_robot_reset_and_reanchor_drop_its_obsolete_cells(self):
        worker = RobotWorker(dict(id='test', name='Test', color='#fff', frame='odom', base_frame='base'), None)
        try:
            self.assertEqual(worker.heat_snapshot(), dict(epoch=0, heat=None, field=None))
            worker.heatmap.measure(scan((0.3, 0.3)))
            worker.sensor = [0.0, 0.0, 0.7]
            answer = worker.heat_snapshot()
            self.assertEqual((answer['heat']['width'], answer['heat']['height']), (1, 1))
            self.assertEqual(answer['field']['z'], 0.7)
            worker.reanchor(np.eye(4), 'test reanchor')
            self.assertEqual(worker.heat_snapshot(), dict(epoch=0, heat=None, field=None))
            worker.heatmap.measure(scan((0.3, 0.3)))
            worker.restart()
            self.assertEqual(worker.heat_snapshot(), dict(epoch=1, heat=None, field=None))
        finally:
            worker.stop()


if __name__ == '__main__':
    unittest.main()
