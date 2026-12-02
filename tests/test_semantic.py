"""Semantic requests, image/scan matching and class IDs in the 3D map."""
import threading
import time
import unittest
from unittest.mock import Mock, patch

import numpy as np

from perception.camera import Camera


class SemanticTests(unittest.TestCase):
    def setUp(self):
        self.camera = Camera(Mock(), 'rgb', 'info', lambda *_: (np.eye(3), np.zeros(3)), None)
        self.addCleanup(self.camera.close)
        self.image = np.zeros((4, 8, 3), dtype=np.uint8)
        self.camera.frames.append((10., 'optical', self.image))
        self.camera.info = 'optical', 8, 4, 2., 2., 4., 2.
        self.camera.received_at = time.monotonic()
        # Two returns share a pixel. The last lies to its left.
        self.points = np.array([[0, 0, 2.], [0, 0, 4.], [-1, 0, 1.]])
        mask = np.array([[1, 2], [3, 4]], dtype=np.uint8)
        self.predict = self.enterContext(patch('perception.semantic.predict', return_value=mask))
        self.enterContext(patch('perception.semantic.encode_mask', return_value='png'))

    def paint(self, stamp=10.):
        return self.camera.paint(self.points, self.points + 1, 'lidar', stamp)

    def test_only_a_request_predicts_and_map_keeps_visible_correspondences(self):
        self.camera.preview()
        self.camera.cloud()
        self.paint()
        self.predict.assert_not_called()
        first, _ = self.camera.semantic_result(None)
        self.assertEqual(first['count'], 0)
        self.paint()
        meta, data = self.camera.semantic_result(first['revision'])
        rows = np.frombuffer(data, np.float32).reshape(-1, 4)
        self.assertEqual(sorted(rows.tolist()), [[0., 1., 2., 3.], [1., 1., 3., 4.]])
        self.assertEqual(meta['count'], 2)
        self.predict.assert_called_once()
        self.assertFalse(self.camera.semantic_result(meta['revision'])[1])
        self.camera.frames.append((11., 'optical', self.image.copy()))
        self.paint(11.)
        self.predict.assert_called_once()

    def test_time_calibration_and_reset(self):
        first, _ = self.camera.semantic_result(None)
        self.assertEqual(self.paint(11.), 0)
        self.camera.info = ('other_frame', *self.camera.info[1:])
        self.paint()
        self.assertEqual(self.camera.semantic_result(None)[0]['count'], 0)
        self.camera.clear()
        self.camera.received_at -= 10
        result, data = self.camera.semantic_result(first['revision'])
        self.assertTrue(result['reset'])
        self.assertFalse(data)

    def test_reset_discards_in_flight_prediction(self):
        entered, finish = threading.Event(), threading.Event()
        def paused(_):
            entered.set()
            finish.wait(3)
            return np.zeros((2, 4), dtype=np.uint8)
        self.predict.side_effect = paused
        results = []
        request = threading.Thread(target=lambda: results.append(self.camera.semantic_result(None)))
        request.start()
        self.assertTrue(entered.wait(2))
        self.camera.clear()
        finish.set()
        request.join(3)
        self.assertTrue(results[0][0]['reset'])
