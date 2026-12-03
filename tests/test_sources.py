"""What every source hands to a worker: the scan and its cleaning."""
import unittest
import numpy as np
from sources.base import Scan
from viewer.stream_worker import beyond_range


class ScanTests(unittest.TestCase):
    POINTS = np.array([[0, 0, 0], [np.nan, 1, 1], [0.2, 0.1, 0], [0.4, -0.3, 0.1], [0.8, 0, 0], [5, 2, 1]], dtype=np.float32)

    def test_missing_returns_are_dropped(self):
        self.assertEqual(len(Scan(0, 0, 'lidar', self.POINTS, len(self.POINTS)).load()), 4)

    def test_returns_on_the_robot_itself_are_dropped(self):
        kept = beyond_range(Scan(0, 0, 'lidar', lambda: self.POINTS, len(self.POINTS)).load(), 0.7)
        self.assertEqual(kept.tolist(), self.POINTS[4:].astype(np.float64).tolist())


if __name__ == '__main__':
    unittest.main()
