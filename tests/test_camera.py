"""Camera: message decoding, pinhole projection, the map painted with the pictures."""
import struct
import unittest
import numpy as np
from perception import camera as C
from sources.zenoh_source import Cdr


def cdr_string(text):
    raw = text.encode()+b'\x00'
    return struct.pack('<I', len(raw))+raw


def pad(data, size):
    """CDR alignment, counted after the 4-byte header."""
    return data+b'\x00'*(-(len(data)-4) % size)


def header(stamp, frame):
    return pad(b'\x00\x01\x00\x00'+struct.pack('<iI', int(stamp), int(round((stamp % 1)*1e9)))+cdr_string(frame), 4)


class MessageTests(unittest.TestCase):
    def test_image_round_trip_and_bgr(self):
        pixels = np.arange(4*6*3, dtype=np.uint8).reshape(4, 6, 3)
        for encoding in ('rgb8', 'bgr8'):
            data = header(12.5, 'robot/camera_optical')+struct.pack('<II', 4, 6)+cdr_string(encoding)
            data = pad(data+b'\x00', 4)+struct.pack('<II', 18, pixels.size)+pixels.tobytes()
            stamp, frame, image = C.decode_image(Cdr, data)
            self.assertEqual((stamp, frame, image.shape), (12.5, 'robot/camera_optical', (4, 6, 3)))
            np.testing.assert_array_equal(image, pixels if encoding == 'rgb8' else pixels[:, :, ::-1])

    def test_other_encodings_are_ignored(self):
        data = header(1.0, 'c')+struct.pack('<II', 2, 2)+cdr_string('mono8')
        data = pad(data+b'\x00', 4)+struct.pack('<II', 2, 4)+bytes(4)
        self.assertIsNone(C.decode_image(Cdr, data))

    def test_camera_info(self):
        data = header(3.0, 'robot/camera_optical')+struct.pack('<II', 720, 1280)+cdr_string('plumb_bob')
        data = pad(pad(data, 4)+struct.pack('<I', 5), 8)+struct.pack('<5d', 0, 0, 0, 0, 0)
        data += struct.pack('<9d', 490.7, 0, 640, 0, 490.7, 360, 0, 0, 1)
        self.assertEqual(C.decode_info(Cdr, data), ('robot/camera_optical', 1280, 720, 490.7, 490.7, 640.0, 360.0))


class ProjectionTests(unittest.TestCase):
    # LiDAR axes (x forward, y left, z up) to optical axes (z forward, x right, y down).
    MOUNT = np.array([[0.0, -1, 0], [0, 0, -1], [1, 0, 0]])
    CAMERA = ((500.0, 500.0, 320.0, 240.0), (640, 480))

    def test_points_land_where_a_pinhole_puts_them(self):
        points = np.array([[10.0, 0, 0],      # straight ahead: the principal point
                           [10.0, 2, 0],      # to the left: left of the picture
                           [10.0, 0, 1],      # above: higher in the picture
                           [-5.0, 0, 0],      # behind the camera
                           [1.0, 5, 0]])      # far outside the field of view
        index, u, v = C.project(points, self.MOUNT, np.zeros(3), *self.CAMERA)
        self.assertEqual(index.tolist(), [0, 1, 2])
        self.assertEqual((u.tolist(), v.tolist()), ([320, 220, 320], [240, 240, 190]))

    def test_translation_of_the_mount_is_applied(self):
        index, u, v = C.project(np.array([[10.0, 0, 0]]), self.MOUNT, np.array([0.5, 0, 0]), *self.CAMERA)
        self.assertEqual((u[0], v[0]), (345, 240))        # camera 0.5 m to the left of the LiDAR


class ColourMapTests(unittest.TestCase):
    def test_one_point_per_voxel_coloured_by_the_nearest_view(self):
        colours = C.ColourMap()
        red, green, blue = ([[255, 0, 0]], [[0, 255, 0]], [[0, 0, 255]])
        colours.add(np.array([[1.01, 2.01, 0.01]]), np.array(red, dtype=np.uint8), np.array([8.0], dtype=np.float32))
        colours.add(np.array([[1.02, 2.02, 0.02]]), np.array(green, dtype=np.uint8), np.array([3.0], dtype=np.float32))
        colours.add(np.array([[1.03, 2.03, 0.03]]), np.array(blue, dtype=np.uint8), np.array([6.0], dtype=np.float32))
        colours.add(np.array([[4.0, 4.0, 0.0]]), np.array(red, dtype=np.uint8), np.array([1.0], dtype=np.float32))
        rows = np.frombuffer(colours.tobytes(), dtype=np.float32).reshape(-1, 4)
        self.assertEqual(len(rows), 2)
        np.testing.assert_allclose(rows[0, :3], [1.01, 2.01, 0.01], atol=1e-6)    # the point first seen stays
        self.assertEqual(rows[0, 3], 255*256)                                     # green: seen from 3 m
        self.assertEqual(rows[1, 3], 255*65536)

    def test_it_grows(self):
        colours = C.ColourMap()
        points = np.column_stack((np.arange(10000)*0.1, np.zeros(10000), np.zeros(10000)))
        colours.add(points, np.full((10000, 3), 7, dtype=np.uint8), np.ones(10000, dtype=np.float32))
        self.assertEqual(colours.count, 10000)
        colours.clear()
        self.assertEqual(colours.tobytes(), b'')


if __name__ == '__main__':
    unittest.main()
