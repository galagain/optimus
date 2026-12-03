"""Heat map of the ground a lidar measures (viewer/heatmap.py)."""
import math
import time
import unittest

import numpy as np

from viewer.heatmap import CELL_M, HALF_LIFE_S, HORIZON_S, WATCHED_S, Heatmap, field
from viewer.stream_worker import RobotWorker


def scan(*xy, z=0.0):
    """(points, ground mask) of ground returns at the places `xy`, plus one wall return."""
    points = [[x, y, z] for x, y in xy]+[[9.0, 9.0, 1.5]]
    ground = [True]*len(xy)+[False]
    return np.array(points), np.array(ground)


class HeatmapTests(unittest.TestCase):
    def watched(self, now=0.0):
        heat = Heatmap()
        heat.snapshot(now)                 # a page asks: the heat map is kept from now on
        return heat

    def test_only_the_ground_measured_lights_up(self):
        heat = self.watched()
        heat.measure(*scan((0.1, 0.1), (0.2, 0.2), (1.3, -0.6), z=0.4), now=1.0)
        cells = sorted(heat.snapshot(1.0))
        self.assertEqual(cells, [[0, 0, 0.4, 0.0], [5, -3, 0.4, 0.0]])       # the wall return is not ground

    def test_a_measure_ages_and_is_forgotten(self):
        heat = self.watched()
        heat.measure(*scan((0.1, 0.1)), now=0.0)
        self.assertEqual(heat.snapshot(HALF_LIFE_S), [[0, 0, 0.0, float(HALF_LIFE_S)]])
        self.assertEqual(heat.snapshot(HORIZON_S), [])
        self.assertEqual(heat.cells, {})

    def test_measuring_again_makes_a_cell_recent_again(self):
        heat = self.watched()
        heat.measure(*scan((0.1, 0.1), (2.1, 0.1)), now=0.0)
        heat.measure(*scan((0.1, 0.1), z=0.05), now=4.0)
        cells = sorted(heat.snapshot(5.0))
        self.assertEqual(cells, [[0, 0, 0.05, 1.0], [8, 0, 0.0, 5.0]])

    def test_nothing_is_kept_while_nobody_looks(self):
        heat = Heatmap()
        heat.measure(*scan((0.1, 0.1)), now=1.0)
        self.assertEqual(heat.cells, {})
        heat.snapshot(2.0)
        heat.measure(*scan((0.1, 0.1)), now=2.0+WATCHED_S+1.0)        # the page has gone
        self.assertEqual(heat.cells, {})

    def test_invalid_points_and_an_empty_scan_are_left_out(self):
        heat = self.watched()
        heat.measure(np.array([[math.nan, 0.0, 0.0], [0.1, 0.1, 0.0]]), np.array([True, True]), now=0.0)
        heat.measure(np.zeros((0, 3)), np.zeros(0, dtype=bool), now=0.0)
        self.assertEqual(heat.snapshot(0.0), [[0, 0, 0.0, 0.0]])

    def test_negative_cells_keep_their_indices(self):
        heat = self.watched()
        heat.measure(*scan((-0.1, -7.6)), now=0.0)
        self.assertEqual(heat.snapshot(0.0), [[-1, int(math.floor(-7.6/CELL_M)), 0.0, 0.0]])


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
            self.assertEqual(worker.heat_snapshot(), dict(epoch=0, cells=[], field=None))
            worker.heatmap.measure(*scan((0.3, 0.3)), now=time.monotonic())
            worker.sensor = [0.0, 0.0, 0.7]
            answer = worker.heat_snapshot()
            self.assertEqual(len(answer['cells']), 1)
            self.assertEqual(answer['field']['z'], 0.7)
            worker.reanchor(np.eye(4), 'test reanchor')
            self.assertEqual(worker.heat_snapshot(), dict(epoch=0, cells=[], field=None))
            worker.heat_snapshot()
            worker.heatmap.measure(*scan((0.3, 0.3)), now=time.monotonic())
            worker.restart()
            self.assertEqual(worker.heat_snapshot(), dict(epoch=1, cells=[], field=None))
        finally:
            worker.stop()


if __name__ == '__main__':
    unittest.main()
