"""The floor a robot stands on (perception/floor.py), and what the worker does with it
(`level_floor`, `below_floor_m`, `max_range_m` in viewer/stream_worker.py).

The numbers are the Scout's in its hall (3 Dec 2026): a 32-beam lidar 0.41 m above a shiny
floor, which it sees from 1 m to 4 m in a sector ahead; an odometry frame that leans by
2.5 degrees and whose height wanders by 5 cm.
"""
import math
import unittest

import numpy as np

from perception.floor import above_floor, floor_plane, level_move
from sources.base import Scan
from viewer.stream_worker import RobotWorker, calculate_ground, within_range

SENSOR_HEIGHT_M = 0.41
BEAMS_DEG = [-22.5+45*k/31 for k in range(32)]
FLOOR_REACH_M = 3.0                  # beyond, the shiny floor sends nothing back
FLOOR_HALF_WIDTH_DEG = 50
WALL_M = 6.0                         # a wall across, ahead of the robot


def turn(roll_deg, pitch_deg, yaw_deg=0.0):
    """Rotation of a body that yaws, then pitches, then rolls."""
    r, p, y = (math.radians(v) for v in (roll_deg, pitch_deg, yaw_deg))
    about_x = np.array([[1, 0, 0], [0, math.cos(r), -math.sin(r)], [0, math.sin(r), math.cos(r)]])
    about_y = np.array([[math.cos(p), 0, math.sin(p)], [0, 1, 0], [-math.sin(p), 0, math.cos(p)]])
    about_z = np.array([[math.cos(y), -math.sin(y), 0], [math.sin(y), math.cos(y), 0], [0, 0, 1]])
    return about_z @ about_y @ about_x


def hall_scan(floor=True):
    """What the lidar returns, in a frame whose z = 0 is the floor and whose origin is
    under the sensor: (floor returns, wall returns, reflections of the wall in the floor)."""
    floor_points, wall, mirrored = [], [], []
    for azimuth_deg in np.arange(-180.0, 180.0, 0.7):
        azimuth = math.radians(azimuth_deg)
        ahead = abs(azimuth_deg) < FLOOR_HALF_WIDTH_DEG
        for beam_deg in BEAMS_DEG:
            slope = math.tan(math.radians(beam_deg))
            reach = -SENSOR_HEIGHT_M/slope if slope < 0 else math.inf
            if reach <= FLOOR_REACH_M:
                if ahead and floor:
                    floor_points.append((reach*math.cos(azimuth), reach*math.sin(azimuth), 0.0))
                continue
            if not ahead:
                continue
            distance = WALL_M/math.cos(azimuth)
            if reach < distance:
                # The beam bounced on the floor and met the wall: seen as deep under the
                # floor as it struck the wall high.
                height = (distance-reach)*-slope
                mirrored.append((distance*math.cos(azimuth), distance*math.sin(azimuth), -height))
            else:
                height = SENSOR_HEIGHT_M+distance*slope
                wall.append((distance*math.cos(azimuth), distance*math.sin(azimuth), height))
    return np.array(floor_points).reshape(-1, 3), np.array(wall), np.array(mirrored)


def as_sensor(points, mount):
    """Points of the floor frame, as a sensor mounted with the rotation `mount` sees them."""
    return (points-np.array([0.0, 0.0, SENSOR_HEIGHT_M])) @ mount


class FloorPlaneTest(unittest.TestCase):
    def setUp(self):
        self.floor, self.wall, self.mirrored = hall_scan()
        self.all = np.vstack((self.floor, self.wall, self.mirrored))

    def test_floor_found_under_a_sensor_that_leans(self):
        mount = turn(0.4, -0.3)
        normal, height = floor_plane(as_sensor(self.all, mount), (0.0, 0.0, 1.0), SENSOR_HEIGHT_M)
        np.testing.assert_allclose(normal, mount.T @ [0.0, 0.0, 1.0], atol=2e-4)
        self.assertAlmostEqual(height, SENSOR_HEIGHT_M, delta=0.002)

    def test_mounting_height_off_by_a_few_centimetres_is_measured(self):
        _, height = floor_plane(as_sensor(self.all, np.eye(3)), (0.0, 0.0, 1.0), SENSOR_HEIGHT_M+0.03)
        self.assertAlmostEqual(height, SENSOR_HEIGHT_M, delta=0.002)

    def test_no_floor_without_floor_returns(self):
        _, wall, mirrored = hall_scan(floor=False)
        self.assertIsNone(floor_plane(as_sensor(np.vstack((wall, mirrored)), np.eye(3)),
                                      (0.0, 0.0, 1.0), SENSOR_HEIGHT_M))

    def test_a_table_top_is_not_the_floor(self):
        """A flat surface 0.3 m under the sensor instead of 0.41 m: not where the floor is."""
        table = self.floor+np.array([0.0, 0.0, 0.11])
        self.assertIsNone(floor_plane(as_sensor(table, np.eye(3)), (0.0, 0.0, 1.0), SENSOR_HEIGHT_M))

    def test_one_line_of_floor_does_not_give_both_tilts(self):
        line = self.floor[np.abs(self.floor[:, 1]) < 0.05]
        line = np.repeat(line, 40, axis=0)
        self.assertIsNone(floor_plane(as_sensor(line, np.eye(3)), (0.0, 0.0, 1.0), SENSOR_HEIGHT_M))


class LevelMoveTest(unittest.TestCase):
    def setUp(self):
        self.floor, self.wall, self.mirrored = hall_scan()
        self.all = np.vstack((self.floor, self.wall, self.mirrored))
        # The odometry: a frame that leans, a sensor it places 0.2 m too high.
        self.rotation = turn(1.2, -2.2, 30.0)
        self.origin = np.array([4.0, -2.0, 0.6])

    def test_scan_laid_flat_on_the_floor(self):
        sensor = as_sensor(self.all, np.eye(3))
        move, tilt_deg, found = level_move(sensor, self.rotation, self.origin, self.rotation, SENSOR_HEIGHT_M)
        self.assertTrue(found)
        self.assertAlmostEqual(tilt_deg, math.degrees(math.acos(self.rotation[2, 2])), delta=0.02)
        placed = (sensor @ self.rotation.T+self.origin) @ move[:3, :3].T+move[:3, 3]
        self.assertLess(np.abs(placed[:len(self.floor), 2]).max(), 0.003)
        sensor_at = move[:3, :3] @ self.origin+move[:3, 3]
        self.assertAlmostEqual(sensor_at[2], SENSOR_HEIGHT_M, delta=0.003)
        np.testing.assert_allclose(sensor_at[:2], self.origin[:2], atol=0.03)      # the robot stays where it is

    def test_heading_kept(self):
        sensor = as_sensor(self.all, np.eye(3))
        move, _, _ = level_move(sensor, self.rotation, self.origin, self.rotation, SENSOR_HEIGHT_M)
        ahead = move[:3, :3] @ self.rotation[:, 0]
        self.assertAlmostEqual(math.degrees(math.atan2(ahead[1], ahead[0])), 30.0, delta=0.1)

    def test_without_floor_the_robot_stands_on_its_wheels(self):
        _, wall, mirrored = hall_scan(floor=False)
        sensor = as_sensor(np.vstack((wall, mirrored)), np.eye(3))
        move, _, found = level_move(sensor, self.rotation, self.origin, self.rotation, SENSOR_HEIGHT_M)
        self.assertFalse(found)
        up = move[:3, :3] @ self.rotation[:, 2]
        np.testing.assert_allclose(up, [0.0, 0.0, 1.0], atol=1e-9)
        self.assertAlmostEqual((move[:3, :3] @ self.origin+move[:3, 3])[2], SENSOR_HEIGHT_M, delta=1e-9)


class AboveFloorTest(unittest.TestCase):
    def test_reflections_dropped_floor_and_walls_kept(self):
        floor, wall, mirrored = hall_scan()
        origin = np.array([0.0, 0.0, SENSOR_HEIGHT_M])
        self.assertTrue(above_floor(floor, origin, 0.0, 0.15, 0.5).all())
        self.assertTrue(above_floor(wall, origin, 0.0, 0.15, 0.5).all())
        deep = mirrored[mirrored[:, 2] < -0.25]
        self.assertGreater(len(deep), 100)
        self.assertFalse(above_floor(deep, origin, 0.0, 0.15, 0.5).any())

    def test_allowance_grows_with_the_range(self):
        origin = np.array([0.0, 0.0, SENSOR_HEIGHT_M])
        points = np.array([[2.0, 0.0, -0.20], [20.0, 0.0, -0.20], [20.0, 0.0, -0.40]])
        np.testing.assert_array_equal(above_floor(points, origin, 0.0, 0.15, 0.5), [False, True, False])


class FarReturnsTest(unittest.TestCase):
    def test_returns_beyond_the_range_of_the_lidar_are_dropped(self):
        sensor = np.array([[3.0, 0.0, 0.0], [0.0, 39.0, 1.0], [-369.4, -158.3, -7.7]])
        np.testing.assert_allclose(within_range(sensor, 40.0), sensor[:2])


class WorkerFloorTest(unittest.TestCase):
    """Scans of the same hall, given by an odometry that leans and wanders."""
    CONFIG = dict(id='scout', name='Scout', color='#fff', frame='odom', base_frame='base',
                  sensor_height_m=SENSOR_HEIGHT_M, level_floor=True, below_floor_m=0.15,
                  max_range_m=40.0, ground_max_rise_deg=0.5, ground_rise_margin_m=0.04,
                  ground_floor_band_m=0.15, consistency=False)

    def setUp(self):
        self.floor, self.wall, self.mirrored = hall_scan()
        self.sensor = as_sensor(np.vstack((self.floor, self.wall, self.mirrored)), np.eye(3))
        self.poses = {}
        self.worker = RobotWorker(dict(self.CONFIG), None, self.lookup)

    def tearDown(self):
        self.worker.stop()

    def lookup(self, target, source, stamp):
        return self.poses[stamp]

    def scan(self, stamp, rotation, origin, sensor=None):
        self.poses[stamp] = (rotation, np.asarray(origin, dtype=np.float64))
        sensor = self.sensor if sensor is None else sensor
        return Scan(stamp, float(stamp), 'lidar', sensor, len(sensor))

    def test_floor_at_height_zero_whatever_the_odometry_says(self):
        for stamp, (roll, pitch, height) in enumerate([(1.2, -2.2, 0.60), (0.4, -2.9, 0.52), (1.9, -1.8, 0.66)]):
            points, sensor, rotation, origin, pose, *_ = self.worker.transform(
                self.scan(stamp, turn(roll, pitch, 30.0), [4.0, -2.0, height]))
            ground, _ = calculate_ground(points, origin, self.worker.config)
            floor = np.arange(len(points)) < len(self.floor)          # the scan lists its floor returns first
            self.assertLess(np.abs(points[floor, 2]).max(), 0.003)
            self.assertGreater((ground & floor).sum(), 0.97*len(self.floor))     # the floor is ground…
            self.assertLess(points[ground, 2].max(), 0.10)                       # …and nothing that stands on it is
            self.assertAlmostEqual(origin[2], SENSOR_HEIGHT_M, delta=0.003)
            self.assertAlmostEqual(pose[2], SENSOR_HEIGHT_M, delta=0.003)        # base and sensor at the same place here
            np.testing.assert_allclose(pose[:2], [4.0, -2.0], atol=0.03)
            self.assertAlmostEqual(math.degrees(pose[3]), 30.0, delta=0.1)

    def test_reflections_and_far_ghosts_never_reach_the_map(self):
        ghost = np.array([[-369.4, -158.3, -7.7]])
        points, sensor, *_ = self.worker.transform(
            self.scan(0, turn(1.2, -2.2), [0.0, 0.0, 0.6], np.vstack((self.sensor, ghost))))
        self.assertEqual(len(points), len(sensor))
        self.assertGreater(points[:, 2].min(), -0.25)
        self.assertLess(np.linalg.norm(sensor, axis=1).max(), 40.0)
        deep = (self.mirrored[:, 2] < -0.25).sum()
        self.assertLessEqual(len(points), len(self.sensor)-deep)

    def test_scan_without_floor_keeps_the_last_level(self):
        rotation = turn(1.2, -2.2)
        self.worker.transform(self.scan(0, rotation, [0.0, 0.0, 0.6]))
        _, wall, mirrored = hall_scan(floor=False)
        blind = as_sensor(wall, np.eye(3))
        # A sensor that leans forward by 3 degrees more for one scan (a bump), and sees no floor.
        points, kept, _, origin, *_ = self.worker.transform(self.scan(1, rotation @ turn(0.0, 3.0), [0.0, 0.0, 0.6], blind))
        self.assertAlmostEqual(origin[2], SENSOR_HEIGHT_M, delta=0.003)
        # The wall is placed by the odometry's change of attitude, on the level found before.
        expected = (kept @ turn(0.0, 3.0).T)[:, 2]+SENSOR_HEIGHT_M
        np.testing.assert_allclose(points[:, 2], expected, atol=0.01)

    def test_pose_between_two_scans_is_on_the_same_level(self):
        rotation = turn(1.2, -2.2, 30.0)
        *_, pose, _, _, _ = self.worker.transform(self.scan(0, rotation, [4.0, -2.0, 0.6]))
        live = self.worker.aligned_pose(rotation, [4.0, -2.0, 0.6])
        np.testing.assert_allclose(live, pose, atol=1e-9)

    def test_new_map_is_levelled_again(self):
        self.worker.transform(self.scan(0, turn(1.2, -2.2), [0.0, 0.0, 0.6]))
        self.assertIsNotNone(self.worker.level)
        self.worker.restart()
        self.worker.reset_cache_if_needed()
        self.assertIsNone(self.worker.level)

    def test_without_the_setting_nothing_changes(self):
        worker = RobotWorker(dict(id='plain', name='Plain', color='#fff', frame='odom', base_frame='base',
                                  consistency=False), None, self.lookup)
        try:
            rotation, origin = turn(1.2, -2.2), np.array([0.0, 0.0, 0.6])
            points, sensor, *_ = worker.transform(self.scan(0, rotation, origin))
            np.testing.assert_allclose(points, self.sensor @ rotation.T+origin, atol=1e-12)
            self.assertIsNone(worker.level)
        finally:
            worker.stop()


if __name__ == '__main__':
    unittest.main()
