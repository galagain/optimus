"""Camera: projection with the lens model, the Patrol's calibration files, images kept as
JPEG, reception on demand, the map painted with the pictures."""
import os
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np

import project
from perception import camera as C

try:
    import cv2
    OPENCV_MISSING = None
except ImportError as error:
    OPENCV_MISSING = str(error)

try:
    from sensor_msgs.msg import CameraInfo
    from sources.ros_source import camera_calibration
    ROS_MISSING = None
except ImportError as error:
    ROS_MISSING = str(error)

# the calibration files of the robot: ros2_ws/config/calibration, two folders above
CALIBRATION = project.ROOT.parents[1] / 'config' / 'calibration'
CALIBRATION = Path(os.environ.get('PATROL_CALIBRATION_DIR', CALIBRATION))
# Lens of the front Axis camera (config/calibration/axis_81_1280x720.yaml, 23 Nov 2026)
AXIS_LENS = (-0.352525, 0.174730, 0.000414, 0.000128, -0.052747)
AXIS_CAMERA = ((944.464507, 944.647947, 604.862270, 385.654101), (1280, 720))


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

    def test_a_wide_lens_pulls_points_towards_the_centre(self):
        # 0.5 to the right at 1 m: radius² 0.25, so k1 = -0.2 shrinks it by 5 %
        point = np.array([[1.0, -0.5, 0.0]])
        lens = (-0.2, 0.0, 0.0, 0.0, 0.0)
        _, pinhole_u, _ = C.project(point, self.MOUNT, np.zeros(3), *self.CAMERA)
        _, lens_u, lens_v = C.project(point, self.MOUNT, np.zeros(3), *self.CAMERA, lens)
        self.assertEqual(pinhole_u[0], 570)               # 500 × 0.5 + 320
        self.assertEqual((lens_u[0], lens_v[0]), (557, 240))   # 500 × 0.475 + 320

    def test_a_point_beyond_the_fold_of_the_lens_model_is_not_in_the_picture(self):
        """58 degrees off the axis of the Axis camera, whose picture ends at 34: its lens
        polynomial, followed that far, comes back and puts the point at column 1145."""
        point = np.array([[1.0, -1.6, 0.0]])
        folded_x, _ = C.distort(np.array([1.6]), np.array([0.0]), AXIS_LENS)
        folded_column = AXIS_CAMERA[0][0] * folded_x[0] + AXIS_CAMERA[0][2]
        self.assertLess(folded_column, AXIS_CAMERA[1][0])     # the trap this test is about
        index, _, _ = C.project(point, self.MOUNT, np.zeros(3), *AXIS_CAMERA, AXIS_LENS)
        self.assertEqual(len(index), 0)

    def test_the_whole_picture_of_the_axis_is_inside_its_lens_model(self):
        (fx, fy, cx, cy), (width, height) = AXIS_CAMERA
        corner_x = max(cx, width - cx) / fx            # the corner farthest from the axis
        corner_y = max(cy, height - cy) / fy
        # where the lens puts the widest radius it is followed to: beyond that corner
        widest = C.widest_radius2(AXIS_LENS) ** 0.5
        edge_x, _ = C.distort(np.array([widest]), np.array([0.0]), AXIS_LENS)
        self.assertGreater(edge_x[0], np.hypot(corner_x, corner_y))


@unittest.skipUnless((CALIBRATION / 'axis_81_lidar.yaml').is_file(),
                     f'no calibration files in {CALIBRATION}')
class PatrolCalibrationTests(unittest.TestCase):
    """The files the semantic view reads on the robot, as they are in the repository."""

    def test_the_mount_is_a_rigid_pose_from_the_lidar_frame(self):
        frame, rotation, translation = C.load_mount(CALIBRATION / 'axis_81_lidar.yaml')
        self.assertEqual(frame, 'velodyne')
        np.testing.assert_allclose(rotation @ rotation.T, np.eye(3), atol=1e-5)
        self.assertAlmostEqual(float(np.linalg.det(rotation)), 1.0, places=5)
        self.assertLess(float(np.linalg.norm(translation)), 0.3)    # centimetres apart

    def test_the_ground_ahead_of_the_robot_is_in_the_front_picture(self):
        """A point of the ground 5 m ahead of base_link, taken to the LiDAR frame with the
        mounting written in the same file, then into the picture: the front camera sees
        it near its middle column, a little above the middle line (it looks 15 degrees
        down from 0.8 m). Reading the pose the wrong way round would lose the point."""
        import yaml
        text = (CALIBRATION / 'axis_81_lidar.yaml').read_text()
        mounting = yaml.safe_load(text)['base_link_to_camera']['lidar_mounting_used']
        base_to_lidar = np.array(mounting['matrix'])
        ahead = np.array([5.0, 0.0, 0.0])
        in_lidar = base_to_lidar[:3, :3].T @ (ahead - base_to_lidar[:3, 3])
        _, rotation, translation = C.load_mount(CALIBRATION / 'axis_81_lidar.yaml')
        index, u, v = C.project(in_lidar[None], rotation, translation, *AXIS_CAMERA, AXIS_LENS)
        self.assertEqual(index.tolist(), [0])
        self.assertLess(abs(int(u[0]) - 605), 40)
        self.assertTrue(240 < v[0] < 340, v[0])

    def test_the_lens_of_the_tests_is_the_one_of_the_file(self):
        import yaml
        text = (CALIBRATION / 'axis_81_1280x720.yaml').read_text()
        calibration = yaml.safe_load(text)
        self.assertEqual(tuple(calibration['distortion_coefficients']['data']), AXIS_LENS)
        matrix = calibration['camera_matrix']['data']
        self.assertEqual((matrix[0], matrix[4], matrix[2], matrix[5]), AXIS_CAMERA[0])


@unittest.skipIf(ROS_MISSING, f'ROS 2 is not installed here ({ROS_MISSING})')
class CameraInfoTests(unittest.TestCase):
    def message(self, model, coefficients):
        message = CameraInfo()
        message.header.frame_id = 'axis_81_optical_frame'
        message.width, message.height = 1280, 720
        message.distortion_model = model
        message.d = list(coefficients)
        message.k = [944.5, 0.0, 604.9, 0.0, 944.6, 385.7, 0.0, 0.0, 1.0]
        return message

    def test_a_calibrated_camera(self):
        calibration = camera_calibration(self.message('plumb_bob', AXIS_LENS))
        self.assertEqual(calibration[:3], ('axis_81_optical_frame', 1280, 720))
        self.assertEqual(calibration[3:7], (944.5, 944.6, 604.9, 385.7))
        self.assertEqual(calibration[7], AXIS_LENS)

    def test_no_lens_coefficients_is_a_pinhole(self):
        self.assertIsNone(camera_calibration(self.message('plumb_bob', []))[7])
        self.assertIsNone(camera_calibration(self.message('plumb_bob', [0.0] * 5))[7])

    def test_a_camera_without_calibration_or_with_another_lens_model_is_refused(self):
        empty = CameraInfo()                              # all zeros: no calibration file
        self.assertIsNone(camera_calibration(empty))
        fisheye = self.message('equidistant', [0.1, 0.01, 0.0, 0.0])
        self.assertIsNone(camera_calibration(fisheye))
        rational = self.message('rational_polynomial', [0.1] * 8)
        self.assertIsNone(camera_calibration(rational))


class ReceptionTests(unittest.TestCase):
    def setUp(self):
        self.camera = C.Camera('lidar', (np.eye(3), np.zeros(3)))
        self.camera.info = 'optical', 8, 4, 2., 2., 4., 2., None
        self.points = np.array([[0, 0, 2.], [-1, 0, 1.]])

    def test_images_are_wanted_only_for_a_while_after_a_request(self):
        self.assertFalse(self.camera.wanted())
        with patch('perception.camera.time.monotonic', return_value=100.0):
            self.camera.want()
            self.assertTrue(self.camera.wanted())
        with patch('perception.camera.time.monotonic', return_value=100.0 + C.IDLE_S + 1):
            self.assertFalse(self.camera.wanted())

    def test_the_image_delay_shifts_which_image_a_scan_takes(self):
        """Images stamped 10.0 and 10.3; a scan at 10.0. With images stamped 0.3 s after
        they were taken, the scan belongs with the second one."""
        first = np.zeros((4, 8, 3), dtype=np.uint8)
        second = np.full((4, 8, 3), 200, dtype=np.uint8)
        for delay_s, expected in ((0.0, first), (0.3, second)):
            camera = C.Camera('lidar', (np.eye(3), np.zeros(3)), delay_s)
            camera.info = self.camera.info
            camera.on_image(10.0, 'optical', first)
            camera.on_image(10.3, 'optical', second)
            camera.cloud()                                 # the coloured map is asked for
            self.assertEqual(camera.paint(self.points, self.points, 'lidar', 10.0), 2)
            rows = np.frombuffer(camera.cloud()[0], np.float32).reshape(-1, 4)
            grey = float(expected[0, 0, 0])
            self.assertEqual(rows[0, 3], grey * 65536 + grey * 256 + grey)

    def test_a_scan_of_another_frame_or_too_far_in_time_takes_nothing(self):
        self.camera.on_image(10.0, 'optical', np.zeros((4, 8, 3), dtype=np.uint8))
        self.assertEqual(self.camera.paint(self.points, self.points, 'other_lidar', 10.0), 0)
        self.assertIn('other_lidar', self.camera.problem)
        self.assertEqual(self.camera.paint(self.points, self.points, 'lidar', 10.5), 0)
        self.assertIn('500 ms', self.camera.problem)
        self.assertEqual(self.camera.paint(self.points, self.points, 'lidar', 10.0), 2)
        self.assertIsNone(self.camera.problem)

    @unittest.skipIf(OPENCV_MISSING, f'OpenCV is not installed here ({OPENCV_MISSING})')
    def test_a_jpeg_is_decoded_only_for_its_colours(self):
        red = np.zeros((4, 8, 3), dtype=np.uint8)
        red[:, :, 0] = 250
        blue_first = np.ascontiguousarray(red[:, :, ::-1])             # OpenCV writes BGR
        encoded, jpeg = cv2.imencode('.jpg', blue_first)
        self.assertTrue(encoded)
        self.camera.on_image(10.0, 'optical', jpeg.tobytes())
        with patch('perception.camera.pixels', side_effect=C.pixels) as decode:
            self.assertEqual(self.camera.paint(self.points, self.points, 'lidar', 10.0), 2)
            decode.assert_not_called()                     # nobody asked for the colours
            self.camera.cloud()
            self.camera.paint(self.points, self.points, 'lidar', 10.0)
            decode.assert_called_once()
        rows = np.frombuffer(self.camera.cloud()[0], np.float32).reshape(-1, 4)
        red_part = int(rows[0, 3]) // 65536
        green_part = int(rows[0, 3]) // 256 % 256
        self.assertGreater(red_part, 230)                  # red stayed red: RGB, not BGR
        self.assertLess(green_part, 30)
        width, height, _, data = self.camera.preview()
        self.assertEqual((width, height, len(data)), (8, 4, 8 * 4 * 3))

    @unittest.skipIf(OPENCV_MISSING, f'OpenCV is not installed here ({OPENCV_MISSING})')
    def test_an_image_of_another_size_than_the_calibration_colours_nothing(self):
        encoded, jpeg = cv2.imencode('.jpg', np.zeros((6, 6, 3), dtype=np.uint8))
        self.camera.on_image(10.0, 'optical', jpeg.tobytes())
        self.camera.cloud()
        self.assertEqual(self.camera.paint(self.points, self.points, 'lidar', 10.0), 0)
        self.assertIn('6×6', self.camera.problem)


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
