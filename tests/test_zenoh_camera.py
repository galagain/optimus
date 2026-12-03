"""The camera of a robot over Zenoh (the Isaac simulation): its messages decoded here, and
its pose read from the robot's transform tree, as no calibration file is given."""
import struct
import unittest

import numpy as np

from perception import camera as C
from sources.zenoh_source import Cdr

# LiDAR axes (x forward, y left, z up) to optical axes (z forward, x right, y down).
LIDAR_TO_OPTICAL = np.array([[0.0, -1, 0], [0, 0, -1], [1, 0, 0]])
WIDTH, HEIGHT = 640, 480
FOCAL = 500.0


def cdr_string(text):
    raw = text.encode() + b'\x00'
    return struct.pack('<I', len(raw)) + raw


def pad(data, size):
    """CDR alignment, counted after the 4-byte header."""
    return data + b'\x00' * (-(len(data) - 4) % size)


def header(stamp, frame):
    seconds = int(stamp)
    nanoseconds = int(round((stamp % 1) * 1e9))
    stamp_bytes = struct.pack('<iI', seconds, nanoseconds)
    return pad(b'\x00\x01\x00\x00' + stamp_bytes + cdr_string(frame), 4)


def camera_info(model, coefficients):
    data = header(3.0, 'robot/camera_optical') + struct.pack('<II', 720, 1280)
    data += cdr_string(model)
    data = pad(pad(data, 4) + struct.pack('<I', len(coefficients)), 8)
    data += struct.pack(f'<{len(coefficients)}d', *coefficients)
    data += struct.pack('<9d', 490.7, 0, 640, 0, 490.7, 360, 0, 0, 1)
    return data


class MessageTests(unittest.TestCase):
    def test_image_round_trip_and_bgr(self):
        pixels = np.arange(4 * 6 * 3, dtype=np.uint8).reshape(4, 6, 3)
        for encoding in ('rgb8', 'bgr8'):
            data = header(12.5, 'robot/camera_optical') + struct.pack('<II', 4, 6)
            data += cdr_string(encoding)
            data = pad(data + b'\x00', 4) + struct.pack('<II', 18, pixels.size)
            data += pixels.tobytes()
            stamp, frame, image = C.decode_image(Cdr, data)
            self.assertEqual((stamp, frame, image.shape), (12.5, 'robot/camera_optical', (4, 6, 3)))
            expected = pixels if encoding == 'rgb8' else pixels[:, :, ::-1]
            np.testing.assert_array_equal(image, expected)

    def test_other_encodings_are_ignored(self):
        data = header(1.0, 'c') + struct.pack('<II', 2, 2) + cdr_string('mono8')
        data = pad(data + b'\x00', 4) + struct.pack('<II', 2, 4) + bytes(4)
        self.assertIsNone(C.decode_image(Cdr, data))

    def test_camera_info_without_distortion(self):
        info = C.decode_info(Cdr, camera_info('plumb_bob', [0, 0, 0, 0, 0]))
        expected = ('robot/camera_optical', 1280, 720, 490.7, 490.7, 640.0, 360.0, None)
        self.assertEqual(info, expected)

    def test_camera_info_with_a_plumb_bob_lens(self):
        info = C.decode_info(Cdr, camera_info('plumb_bob', [-0.35, 0.1, 0, 0, 0]))
        self.assertEqual(info[7], (-0.35, 0.1, 0.0, 0.0, 0.0))


class PoseFromTransformsTest(unittest.TestCase):
    def test_the_pose_is_read_once_from_the_transform_tree(self):
        asked = []

        def lookup(target, source, stamp):
            asked.append((target, source))
            return LIDAR_TO_OPTICAL, np.zeros(3)

        camera = C.Camera(lookup=lookup)
        info = ('robot/camera_optical', WIDTH, HEIGHT, FOCAL, FOCAL, WIDTH / 2, HEIGHT / 2, None)
        camera.on_info(info)
        picture = np.zeros((HEIGHT, WIDTH, 3), dtype=np.uint8)
        camera.on_image(10.0, 'robot/camera_optical', picture)
        ahead = np.array([[10.0, 0.0, 0.0], [10.0, 1.0, 0.5]])
        for _ in range(2):
            seen = camera.paint(ahead, ahead, 'robot/lidar', 10.0)
            self.assertEqual(seen, 2)
        self.assertEqual(asked, [('robot/camera_optical', 'robot/lidar')])


if __name__ == '__main__':
    unittest.main()
