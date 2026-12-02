"""Decoding of the lidar cloud received by ROS (sources/ros_source.py).

Skipped on a computer without ROS 2: the other tests need none.
"""
import unittest

import numpy as np

try:
    from sensor_msgs.msg import PointCloud2, PointField
    from sources.ros_source import cloud_points
    ROS_MISSING = None
except ImportError as error:
    ROS_MISSING = str(error)

# The fields of a Velodyne cloud (velodyne_pointcloud, Humble): 22 bytes a point
VELODYNE_RECORD = np.dtype([
    ('x', '<f4'), ('y', '<f4'), ('z', '<f4'), ('intensity', '<f4'),
    ('ring', '<u2'), ('time', '<f4')])


def velodyne_cloud(records):
    """A PointCloud2 as the Velodyne driver publishes it, from an array of records."""
    message = PointCloud2()
    message.header.frame_id = 'velodyne'
    message.height = 1
    message.width = records.shape[0]
    message.is_bigendian = False
    message.is_dense = True
    message.point_step = VELODYNE_RECORD.itemsize
    message.row_step = message.point_step * message.width
    message.fields = [
        PointField(name='x', offset=0, datatype=PointField.FLOAT32, count=1),
        PointField(name='y', offset=4, datatype=PointField.FLOAT32, count=1),
        PointField(name='z', offset=8, datatype=PointField.FLOAT32, count=1),
        PointField(name='intensity', offset=12, datatype=PointField.FLOAT32, count=1),
        PointField(name='ring', offset=16, datatype=PointField.UINT16, count=1),
        PointField(name='time', offset=18, datatype=PointField.FLOAT32, count=1)]
    message.data = records.tobytes()
    return message


def ouster_cloud(times_ns):
    """A cloud with an Ouster driver's time field: "t", nanoseconds after the stamp."""
    record = np.dtype([('x', '<f4'), ('y', '<f4'), ('z', '<f4'), ('t', '<u4')])
    records = np.zeros(len(times_ns), dtype=record)
    records['x'] = 1.0
    records['t'] = times_ns
    message = PointCloud2()
    message.height = 1
    message.width = len(times_ns)
    message.point_step = record.itemsize
    message.row_step = message.point_step * message.width
    message.fields = [
        PointField(name='x', offset=0, datatype=PointField.FLOAT32, count=1),
        PointField(name='y', offset=4, datatype=PointField.FLOAT32, count=1),
        PointField(name='z', offset=8, datatype=PointField.FLOAT32, count=1),
        PointField(name='t', offset=12, datatype=PointField.UINT32, count=1)]
    message.data = records.tobytes()
    return message


@unittest.skipIf(ROS_MISSING, f'ROS 2 is not installed here ({ROS_MISSING})')
class VelodyneCloudTest(unittest.TestCase):
    def test_fields_of_several_types(self):
        """A float32 cloud with a uint16 ring number, as on the Patrol (2 Dec 2026: the
        first scans of the real lidar were all refused)."""
        records = np.zeros(3, dtype=VELODYNE_RECORD)
        records['x'] = [1.0, 2.0, 3.0]
        records['y'] = [-1.0, 0.5, 0.0]
        records['z'] = [0.25, 0.0, -0.75]
        records['intensity'] = 40.0
        records['ring'] = [0, 7, 15]
        records['time'] = 0.05
        points = cloud_points(velodyne_cloud(records))
        self.assertEqual(points.shape, (3, 3))
        self.assertEqual(points.dtype, np.float64)
        expected = [[1.0, -1.0, 0.25], [2.0, 0.5, 0.0], [3.0, 0.0, -0.75]]
        np.testing.assert_allclose(points, expected)

    def test_the_time_of_each_point_for_the_deskew(self):
        records = np.zeros(2, dtype=VELODYNE_RECORD)
        records['x'] = [1.0, 2.0]
        records['time'] = [-0.0997, 0.0013]     # the real cloud's first and last points
        points = cloud_points(velodyne_cloud(records), 'time')
        self.assertEqual(points.shape, (2, 4))
        np.testing.assert_allclose(points[:, 3], [-0.0997, 0.0013], rtol=1e-6)

    def test_a_time_field_the_cloud_does_not_have(self):
        records = np.zeros(2, dtype=VELODYNE_RECORD)
        points = cloud_points(velodyne_cloud(records), 't')
        self.assertEqual(points.shape, (2, 3))

    def test_the_time_in_nanoseconds_of_an_ouster(self):
        message = ouster_cloud([0, 50_000_000, 99_000_000])
        points = cloud_points(message, 't', 1e-9)
        np.testing.assert_allclose(points[:, 3], [0.0, 0.05, 0.099])

    def test_empty_cloud(self):
        records = np.zeros(0, dtype=VELODYNE_RECORD)
        points = cloud_points(velodyne_cloud(records))
        self.assertEqual(points.shape, (0, 3))


if __name__ == '__main__':
    unittest.main()
