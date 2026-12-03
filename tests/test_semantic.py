"""Semantic requests, image/scan matching and class IDs in the 3D map.

The tests of the model itself are skipped where onnxruntime, OpenCV or the weights are
missing (scripts/fetch_optimus_semantic.sh brings the weights): the others need none.
"""
import base64
import importlib.util
import struct
import threading
import time
import unittest
from unittest.mock import patch
import zlib

import numpy as np

from perception import semantic
from perception.camera import Camera
from perception.semantic_model import MODEL
from viewer.light import SEMANTIC_POINTS_MOST, STEP_M, pack_counts, thin_cloud

MODEL_MISSING = None
if importlib.util.find_spec('onnxruntime') is None:
    MODEL_MISSING = 'onnxruntime is not installed here'
elif importlib.util.find_spec('cv2') is None:
    MODEL_MISSING = 'OpenCV is not installed here'
elif not MODEL.is_file():
    MODEL_MISSING = f'no weights in {MODEL.parent}'


class SemanticTests(unittest.TestCase):
    def setUp(self):
        self.camera = Camera('lidar', (np.eye(3), np.zeros(3)))
        self.addCleanup(self.camera.close)
        self.image = np.zeros((4, 8, 3), dtype=np.uint8)
        self.camera.frames.append((10., 'optical', self.image))
        self.camera.info = 'optical', 8, 4, 2., 2., 4., 2., None
        self.camera.received_at = time.monotonic()
        # Two returns share a pixel. The last lies to its left.
        self.points = np.array([[0, 0, 2.], [0, 0, 4.], [-1, 0, 1.]])
        mask = np.array([[1, 2], [3, 4]], dtype=np.uint8)
        # (upstream uses enterContext, which Python 3.10 does not have)
        predict = patch('perception.semantic.predict', return_value=mask)
        self.predict = predict.start()
        self.addCleanup(predict.stop)
        encode = patch('perception.semantic.encode_mask', return_value='png')
        encode.start()
        self.addCleanup(encode.stop)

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

    def test_a_second_request_does_not_wait_for_the_inference_under_way(self):
        entered, finish = threading.Event(), threading.Event()

        def paused(_):
            entered.set()
            finish.wait(3)
            return np.zeros((2, 4), dtype=np.uint8)

        self.predict.side_effect = paused
        request = threading.Thread(target=self.camera.semantic_result, args=(None,))
        request.start()
        self.assertTrue(entered.wait(2))
        answer, cloud = self.camera.semantic_result(None)
        finish.set()
        request.join(3)
        self.assertEqual(answer, dict(status='Prédiction en cours…'))
        self.assertEqual(cloud, b'')
        self.predict.assert_called_once()

    def test_the_reason_no_point_has_a_class_is_told(self):
        self.camera.semantic_result(None)
        self.camera.paint(self.points, self.points + 1, 'another_lidar', 10.)
        answer, _ = self.camera.semantic_result(None)
        self.assertEqual(answer['count'], 0)
        self.assertIn('another_lidar', answer['status'])
        self.assertEqual(answer['mask'], 'png')          # the mask is shown all the same


class MaskTests(unittest.TestCase):
    def test_the_mask_is_an_indexed_png_with_the_colours_of_the_classes(self):
        mask = np.array([[0, 1, 2], [9, 8, 7]], dtype=np.uint8)
        png = base64.b64decode(semantic.encode_mask(mask))
        self.assertEqual(png[:8], semantic.PNG_SIGNATURE)
        chunks = {}
        offset = 8
        while offset < len(png):
            length, kind = struct.unpack('>I4s', png[offset:offset + 8])
            data = png[offset + 8:offset + 8 + length]
            checksum, = struct.unpack('>I', png[offset + 8 + length:offset + 12 + length])
            self.assertEqual(checksum, zlib.crc32(kind + data))
            chunks[kind] = data
            offset += 12 + length
        self.assertEqual(list(chunks), [b'IHDR', b'PLTE', b'IDAT', b'IEND'])
        width, height, bits, colour_type = struct.unpack('>IIBB', chunks[b'IHDR'][:10])
        self.assertEqual((width, height, bits, colour_type), (3, 2, 8, 3))
        self.assertEqual(chunks[b'PLTE'][3:6], bytes.fromhex('bf885e'))     # class 1, Sol
        lines = np.frombuffer(zlib.decompress(chunks[b'IDAT']), np.uint8).reshape(2, 4)
        self.assertEqual(lines[:, 0].tolist(), [0, 0])                     # no line filter
        np.testing.assert_array_equal(lines[:, 1:], mask)

    @unittest.skipIf(importlib.util.find_spec('cv2') is None, 'OpenCV is not installed here')
    def test_a_decoder_reads_the_mask_in_its_colours(self):
        import cv2
        mask = np.array([[1, 9], [6, 0]], dtype=np.uint8)
        png = base64.b64decode(semantic.encode_mask(mask))
        decoded = cv2.imdecode(np.frombuffer(png, np.uint8), cv2.IMREAD_COLOR)
        self.assertEqual(decoded.shape, (2, 2, 3))
        ground = bytes.fromhex(semantic.CLASSES[1][1][1:])
        self.assertEqual(bytes(decoded[0, 0, ::-1]), ground)               # OpenCV reads BGR


class ClassSetTests(unittest.TestCase):
    """The two groupings of the network's 150 labels (ADE20K training ids)."""
    FLOOR, WALL, PERSON, WINDOW, RAILING, STAIRS, STAIRWAY, STEP = 3, 0, 12, 8, 38, 53, 59, 121

    def setUp(self):
        self.addCleanup(semantic.use_classes, 'outdoor')

    def name_of(self, ade_id):
        return semantic.LEGEND[semantic.LABELS[ade_id]]['name']

    def test_indoors_people_glass_railings_and_stairs_have_their_own_class(self):
        semantic.use_classes('indoor')
        self.assertEqual(self.name_of(self.PERSON), 'Personne')
        self.assertEqual(self.name_of(self.WINDOW), 'Vitre')
        self.assertEqual(self.name_of(self.RAILING), 'Garde-corps')
        self.assertEqual(self.name_of(self.WALL), 'Mur')
        for stairs in (self.STAIRS, self.STAIRWAY, self.STEP):
            self.assertEqual(self.name_of(stairs), 'Escalier')

    def test_outdoors_they_are_what_they_were(self):
        semantic.use_classes('outdoor')
        self.assertEqual(self.name_of(self.PERSON), 'Autre')
        self.assertEqual(self.name_of(self.STAIRS), 'Construction')
        self.assertEqual(len(semantic.CLASSES), 10)

    def test_the_ground_keeps_its_place_and_its_colour_in_both(self):
        for name in ('outdoor', 'indoor'):
            semantic.use_classes(name)
            self.assertEqual(semantic.LABELS[self.FLOOR], 1)
            self.assertEqual(semantic.LEGEND[1], dict(name='Sol', color='#bf885e'))

    def test_a_label_belongs_to_one_class_only(self):
        for name, classes in semantic.CLASS_SETS.items():
            named = [ade_id for _, _, ade_ids in classes for ade_id in ade_ids]
            self.assertEqual(len(named), len(set(named)), name)
            self.assertLess(max(named), semantic.ADE_LABELS, name)

    def test_the_mask_and_the_legend_follow_the_set(self):
        semantic.use_classes('indoor')
        self.assertEqual(len(semantic.LEGEND), len(semantic.INDOOR_CLASSES))
        self.assertEqual(len(semantic.PALETTE), 3*len(semantic.INDOOR_CLASSES))
        mask = semantic.LABELS[np.array([[self.STAIRS, self.PERSON]])]
        png = base64.b64decode(semantic.encode_mask(mask))
        self.assertEqual(png[:8], semantic.PNG_SIGNATURE)

    def test_an_unknown_set_is_refused(self):
        with self.assertRaises(ValueError):
            semantic.use_classes('cave')


class RemoteCloudTests(unittest.TestCase):
    """The semantic cloud as a viewer on the network gets it (viewer/light.py)."""

    def test_the_classes_survive_the_packing_and_the_points_stay_within_a_step(self):
        random = np.random.default_rng(3)
        cloud = np.empty((500, 4), dtype=np.float32)
        cloud[:, :3] = random.uniform(-30.0, 30.0, (500, 3))
        cloud[:, 3] = random.integers(0, len(semantic.CLASSES), 500)
        counts, origin = pack_counts(cloud.tobytes())
        packed = np.frombuffer(counts, dtype='<i2').reshape(-1, 4)
        restored = np.asarray(origin) + packed[:, :3] * STEP_M
        self.assertLess(np.abs(restored - cloud[:, :3]).max(), STEP_M / 2 + 1e-3)
        np.testing.assert_array_equal(packed[:, 3], cloud[:, 3])

    def test_a_large_cloud_is_thinned_and_a_small_one_is_not(self):
        small = np.zeros((1000, 4), dtype=np.float32).tobytes()
        self.assertIs(thin_cloud(small, SEMANTIC_POINTS_MOST), small)
        large = np.zeros((SEMANTIC_POINTS_MOST * 2 + 10, 4), dtype=np.float32)
        large[:, 0] = np.arange(len(large))
        thinned = np.frombuffer(thin_cloud(large.tobytes(), SEMANTIC_POINTS_MOST), np.float32)
        thinned = thinned.reshape(-1, 4)
        self.assertLessEqual(len(thinned), SEMANTIC_POINTS_MOST)
        self.assertGreater(len(thinned), SEMANTIC_POINTS_MOST // 2)
        self.assertEqual(thinned[1, 0], 3.0)             # one row in three


@unittest.skipIf(MODEL_MISSING, MODEL_MISSING)
class ModelTests(unittest.TestCase):
    """The real network, with the onnxruntime and the NumPy of this Python."""

    def test_an_image_of_the_axis_gives_a_mask_of_known_classes(self):
        image = np.zeros((720, 1280, 3), dtype=np.uint8)
        image[:360] = (140, 190, 235)                    # a blue sky over
        image[360:] = (90, 140, 60)                      # green ground
        mask = semantic.predict(image)
        self.assertEqual(mask.shape, (128, 128))         # a quarter of the network's 512
        self.assertEqual(mask.dtype, np.uint8)
        self.assertLess(int(mask.max()), len(semantic.CLASSES))
        png = base64.b64decode(semantic.encode_mask(mask))
        self.assertEqual(png[:8], semantic.PNG_SIGNATURE)

    def test_one_inference_at_a_time(self):
        """Two requests at once (two cameras, or two pages): the second inference starts
        when the first has ended."""
        import onnxruntime
        model = semantic.load_model(onnxruntime)
        running = []
        most = []
        real_run = model.run

        class Watched:
            def get_inputs(self):
                return model.get_inputs()

            def run(self, *arguments):
                running.append(1)
                most.append(len(running))
                result = real_run(*arguments)
                running.pop()
                return result

        image = np.zeros((64, 64, 3), dtype=np.uint8)
        with patch('perception.semantic.load_model', return_value=Watched()):
            threads = [threading.Thread(target=semantic.predict, args=(image,)) for _ in range(3)]
            for thread in threads:
                thread.start()
            for thread in threads:
                thread.join(30)
        self.assertEqual(most, [1, 1, 1])


if __name__ == '__main__':
    unittest.main()
