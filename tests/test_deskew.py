"""A lidar turn placed point by point (viewer/stream_worker.py, `deskewed`): each point
with the pose the sensor had when it took it, not the pose at the stamp of the scan."""
import math
from types import SimpleNamespace
import unittest

import numpy as np

from sources.base import Scan
from viewer.stream_worker import RobotWorker, deskewed

SWEEP_S = 0.1              # one turn of the VLP-16
SPEED_MPS = 0.4            # the Patrol's exploration speed
YAW_RATE_RPS = 0.3         # turning at full lock at that speed
WALL_X_M = 5.0
POINT_COUNT = 400
REFERENCE_YAW = 0.7        # the sensor's heading at the stamp: any, the result is the same
REFERENCE_ORIGIN = np.array([2.0, 1.0, 0.74])


def yaw_rotation(yaw):
    c = math.cos(yaw)
    s = math.sin(yaw)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def sensor_pose(time_s):
    """(rotation, origin) of the sensor in the map, `time_s` after the stamp: driving
    forward and turning left, at the reference pose at the stamp."""
    yaw = REFERENCE_YAW + YAW_RATE_RPS * time_s
    rotation = yaw_rotation(yaw)
    heading = np.array([math.cos(REFERENCE_YAW), math.sin(REFERENCE_YAW), 0.0])
    origin = REFERENCE_ORIGIN + SPEED_MPS * time_s * heading
    return rotation, origin


def wall_seen_during_a_turn(first_s=-SWEEP_S):
    """A straight wall 5 m ahead of the sensor (in its frame at the stamp), each point
    taken at its own time of a sweep that starts `first_s` after the stamp (-0.1: a
    Velodyne cloud, stamped at the end; 0: an Ouster's, stamped at the start):
    (points in the map, points as the sensor gave them, their times)."""
    reference_rotation, reference_origin = sensor_pose(0.0)
    sideways = np.linspace(-3.0, 3.0, POINT_COUNT)
    in_reference = np.column_stack((np.full(POINT_COUNT, WALL_X_M), sideways,
                                    np.zeros(POINT_COUNT)))
    in_map = in_reference @ reference_rotation.T + reference_origin
    times = np.linspace(first_s, first_s + SWEEP_S, POINT_COUNT)
    measured = np.empty_like(in_map)
    for index, time_s in enumerate(times):
        rotation, origin = sensor_pose(time_s)
        measured[index] = rotation.T @ (in_map[index] - origin)
    return in_map, measured, times


def to_map(sensor):
    rotation, origin = sensor_pose(0.0)
    return sensor @ rotation.T + origin


class DeskewTest(unittest.TestCase):
    def test_a_wall_seen_while_turning_is_straight_again(self):
        in_map, measured, times = wall_seen_during_a_turn()
        raw_error = np.linalg.norm(to_map(measured) - in_map, axis=1).max()
        self.assertGreater(raw_error, 0.10)       # 15 cm at the start of the sweep, 5 m away
        corrected = deskewed(measured, times, sensor_pose(times.min()), sensor_pose(0.0),
                             sensor_pose(0.0))
        error = np.linalg.norm(to_map(corrected) - in_map, axis=1).max()
        self.assertLess(error, 1e-6)

    def test_a_cloud_stamped_at_the_start_of_its_sweep(self):
        """An Ouster's: its points come after the stamp, the last one 0.1 s later."""
        in_map, measured, times = wall_seen_during_a_turn(first_s=0.0)
        last = sensor_pose(times.max())
        corrected = deskewed(measured, times, sensor_pose(0.0), last, sensor_pose(0.0))
        error = np.linalg.norm(to_map(corrected) - in_map, axis=1).max()
        self.assertLess(error, 1e-6)

    def test_the_points_at_the_stamp_do_not_move(self):
        _, measured, times = wall_seen_during_a_turn()
        corrected = deskewed(measured, times, sensor_pose(times.min()), sensor_pose(0.0),
                             sensor_pose(0.0))
        np.testing.assert_allclose(corrected[-1], measured[-1], atol=1e-12)

    def test_a_robot_standing_still_changes_nothing(self):
        _, measured, times = wall_seen_during_a_turn()
        still = sensor_pose(0.0)
        corrected = deskewed(measured, times, still, still, still)
        np.testing.assert_allclose(corrected, measured, atol=1e-12)


def refuse_lookup(target, source, stamp):
    raise AssertionError('no pose should be asked for')


def worker_with(lookup):
    worker = SimpleNamespace(config=dict(frame='odom'), lookup=lookup)
    worker.pose_after = lambda scan, offset_s, reference: RobotWorker.pose_after(
        worker, scan, offset_s, reference)
    return worker


class PosesAskedTest(unittest.TestCase):
    def test_a_velodyne_cloud_needs_no_pose_after_its_stamp(self):
        """Its last points come 1.3 ms after the stamp: the pose at the stamp serves them,
        the scan does not wait 0.1 s for the next pose."""
        asked = []

        def lookup(target, source, stamp):
            asked.append(stamp)
            return sensor_pose(stamp)

        sensor = np.array([[5.0, 0.0, 0.0], [5.0, 1.0, 0.0]])
        times = np.array([-0.0997, 0.0013])
        scan = Scan(0.0, 0.0, 'velodyne', sensor, 2, stamp_after=lambda offset_s: offset_s)
        RobotWorker.deskew(worker_with(lookup), scan, sensor, times, sensor_pose(0.0))
        self.assertEqual(asked, [-0.0997])

    def test_no_sweep_no_pose(self):
        sensor = np.array([[5.0, 0.0, 0.0], [5.0, 1.0, 0.0]])
        times = np.array([0.0, 0.001])
        scan = Scan(0.0, 0.0, 'velodyne', sensor, 2, stamp_after=lambda offset_s: offset_s)
        kept = RobotWorker.deskew(worker_with(refuse_lookup), scan, sensor, times,
                                  sensor_pose(0.0))
        self.assertIs(kept, sensor)


class LoadTest(unittest.TestCase):

    def test_the_times_follow_the_points_that_are_kept(self):
        """A missing return (0, 0, 0) is dropped with its time."""
        rows = np.array([[1.0, 2.0, 3.0, -0.09],
                         [0.0, 0.0, 0.0, -0.05],
                         [4.0, 5.0, 6.0, -0.01]])
        points, times = Scan(0.0, 0.0, 'velodyne', rows, 3).load_timed()
        np.testing.assert_allclose(points, [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
        np.testing.assert_allclose(times, [-0.09, -0.01])

    def test_a_cloud_without_times_gives_none(self):
        points = np.array([[1.0, 2.0, 3.0]])
        _, times = Scan(0.0, 0.0, 'demo', points, 1).load_timed()
        self.assertIsNone(times)


if __name__ == '__main__':
    unittest.main()
