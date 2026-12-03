import time
import unittest

import numpy as np

from viewer.passages import HALF_LIFE_S, HORIZON_S, Passages
from viewer.stream_worker import RobotWorker


class PassageTests(unittest.TestCase):
    def test_waiting_and_border_noise_do_not_reheat_a_cell(self):
        visits = Passages()
        visits.enter(.49, .1, 1, 0)
        for second in range(1, HALF_LIFE_S + 1):
            visits.enter(.51, .1, 1, second)
        self.assertEqual(visits.snapshot(HALF_LIFE_S), [[0, 0, 1, .5]])
        visits.enter(.48, .1, 1, HORIZON_S)
        self.assertEqual(visits.snapshot(HORIZON_S), [])

    def test_reentry_adds_to_the_decayed_score_at_the_new_ground_height(self):
        visits = Passages()
        visits.enter(-.2, -.3, 0, 0)
        visits.enter(.2, -.3, 0, 10)
        visits.enter(-.2, -.3, .15, HALF_LIFE_S)
        cells = visits.snapshot(HALF_LIFE_S)
        self.assertEqual(cells[-1], [-1, -1, .15, 1.5])
        self.assertEqual(len(cells), 2)

    def test_no_invented_cells_across_a_gap_or_invalid_pose(self):
        visits = Passages()
        visits.enter(0, 0, 0, 0)
        visits.enter(float('nan'), 0, 0, 1)
        visits.enter(7.1, 1.1, 2, 2)
        self.assertEqual([row[:2] for row in visits.snapshot(2)], [[0, 0], [14, 2]])
        visits.enter(-1, 0, 0, HORIZON_S + 3)
        self.assertEqual(len(visits.cells), 1)

    def test_robot_reset_and_reanchor_drop_only_its_obsolete_grid(self):
        worker = RobotWorker(dict(id='test', name='Test', color='#fff', frame='odom', base_frame='base'), None)
        try:
            worker.passages.enter(.25, .25, 0, time.monotonic())
            self.assertEqual(len(worker.passage_snapshot()['cells']), 1)
            worker.reanchor(np.eye(4), 'test reanchor')
            self.assertEqual(worker.passage_snapshot()['cells'], [])
            worker.passages.enter(.25, .25, 0, time.monotonic())
            worker.restart()
            self.assertEqual(worker.passage_snapshot(), dict(epoch=1, cells=[]))
        finally:
            worker.stop()
