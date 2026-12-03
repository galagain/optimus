"""Two robots of the same name on linked routers (sources/zenoh_source.py): the Scout of
Isaac Sim and the real one both publish scout/tf, scout/odom and tf_static. The simulator
stamps with the time since it started, the real robot with the date: each scan is placed
with the transforms of its own clock only.

Seen on 3 Dec 2026: the simulated Scout stayed on "scout/odom → scout/base_link : pose
trop ancienne" (the real poses, 1.8e9 s, hid every simulated one, 50 s), and the two
static transforms base_link → os_sensor (0.446 m up in the simulation, 0 on the robot)
replaced one another."""
import struct
import time
import unittest

import numpy as np

from sources.base import TransformUnavailable
from sources.zenoh_source import TransformBuffer, ZenohCamera, ZenohSource, wall_clock

DATE = 1_796_300_000.0          # 3 Dec 2026
NO_TURN = np.array([0.0, 0.0, 0.0, 1.0])


def at(x, y=0.0, z=0.0):
    return np.array([x, y, z])


def both_scouts(buffer, real_first):
    """One second of poses of the two Scouts, 10 a second, interleaved; the real one at
    x = 2, the simulated one at x = -5; and their static transforms."""
    for k in range(11):
        pair = [(DATE+k/10, at(2.0)), (50.0+k/10, at(-5.0))]
        for stamp, place in pair if real_first else pair[::-1]:
            buffer.add(stamp, 'scout/odom', 'scout/base_link', place, NO_TURN)
    statics = [(DATE-3600, 'scout/base_link', 'scout/os_sensor', at(0.3, -0.05, 0.0)),
               (0.09, 'scout/base_link', 'scout/os_sensor', at(0.3, -0.05, 0.446)),
               (0.09, 'world', 'scout/odom', at(-43.7, -1.935, 0.018)),
               (DATE-3600, 'world', 'scout/odom', at(0.0))]
    for stamp, parent, child, place in statics if real_first else statics[::-1]:
        buffer.add(stamp, parent, child, place, NO_TURN, static=True)


class TwoClocks(unittest.TestCase):
    def test_which_clock(self):
        self.assertFalse(wall_clock(50.0))
        self.assertFalse(wall_clock(3.0e7))       # a simulation left running for a year
        self.assertTrue(wall_clock(DATE))

    def test_each_scan_gets_the_poses_of_its_own_clock(self):
        for real_first in (True, False):
            buffer = TransformBuffer()
            both_scouts(buffer, real_first)
            _, simulated = buffer.lookup('scout/odom', 'scout/base_link', 50.5)
            _, real = buffer.lookup('scout/odom', 'scout/base_link', DATE+0.5)
            self.assertAlmostEqual(simulated[0], -5.0)
            self.assertAlmostEqual(real[0], 2.0)

    def test_each_scan_gets_the_static_transforms_of_its_own_clock(self):
        for real_first in (True, False):
            buffer = TransformBuffer()
            both_scouts(buffer, real_first)
            _, simulated = buffer.lookup('scout/base_link', 'scout/os_sensor', 50.5)
            _, real = buffer.lookup('scout/base_link', 'scout/os_sensor', DATE+0.5)
            self.assertAlmostEqual(simulated[2], 0.446)
            self.assertAlmostEqual(real[2], 0.0)
            _, simulated = buffer.lookup('world', 'scout/base_link', 50.5)
            _, real = buffer.lookup('world', 'scout/base_link', DATE+0.5)
            self.assertAlmostEqual(simulated[0], -48.7)
            self.assertAlmostEqual(real[0], 2.0)

    def test_a_simulated_scan_is_not_placed_with_real_poses_alone(self):
        buffer = TransformBuffer()
        buffer.add(DATE, 'scout/odom', 'scout/base_link', at(2.0), NO_TURN)
        buffer.add(DATE+1, 'scout/odom', 'scout/base_link', at(2.0), NO_TURN)
        with self.assertRaises(TransformUnavailable):
            buffer.lookup('scout/odom', 'scout/base_link', 50.5)

    def test_a_static_transform_without_a_stamp_belongs_to_both(self):
        buffer = TransformBuffer()
        buffer.add(0.0, 'base_link', 'lidar', at(0.0, 0.0, 0.7), NO_TURN, static=True)
        for stamp in (50.0, DATE):
            self.assertAlmostEqual(buffer.lookup('base_link', 'lidar', stamp)[1][2], 0.7)

    def test_the_newest_pose_of_a_clock(self):
        buffer = TransformBuffer()
        both_scouts(buffer, True)
        self.assertAlmostEqual(buffer.latest('scout/base_link', wall=False), 51.0)
        self.assertAlmostEqual(buffer.latest('scout/base_link', wall=True), DATE+1.0)
        self.assertIsNone(buffer.latest('scout/base_link'))          # which robot? No scan says yet
        alone = TransformBuffer()
        alone.add(DATE, 'odom', 'base_link', at(1.0), NO_TURN)
        self.assertAlmostEqual(alone.latest('base_link'), DATE)

    def test_a_restart_of_the_simulation_forgets_the_poses_not_the_static_transforms(self):
        buffer = TransformBuffer()
        both_scouts(buffer, True)
        buffer.clear_dynamic()
        self.assertIsNone(buffer.latest('scout/base_link', wall=False))
        self.assertAlmostEqual(buffer.lookup('scout/base_link', 'scout/os_sensor', 1.0)[1][2], 0.446)


def transforms_message(stamp, parent, child, x):
    """tf2_msgs/TFMessage of one transform, as the bridge forwards it (CDR, little endian)."""
    def text(value):
        raw = value.encode()+b'\0'
        return struct.pack('<I', len(raw))+raw
    body = struct.pack('<I', 1)+struct.pack('<iI', int(stamp), int((stamp % 1)*1e9))
    body += text(parent)
    body += b'\0'*(-len(body) % 4)+text(child)
    body += b'\0'*(-len(body) % 8)+struct.pack('<7d', x, 0, 0, 0, 0, 0, 1)
    return b'\x00\x01\x00\x00'+body


class Worker:
    def __init__(self):
        self.scans = []

    def receive(self, scan):
        self.scans.append(scan)

    def aligned_pose(self, rotation, position):
        return float(position[0]), float(position[1]), float(position[2]), 0.0


def cloud_message(stamp, frame):
    """sensor_msgs/PointCloud2 of one point (x, y, z float32)."""
    def text(value):
        raw = value.encode()+b'\0'
        return struct.pack('<I', len(raw))+raw
    body = struct.pack('<iI', int(stamp), int((stamp % 1)*1e9))+text(frame)
    body += b'\0'*(-len(body) % 4)+struct.pack('<II', 1, 1)+struct.pack('<I', 3)
    for offset, name in enumerate('xyz'):
        body += b'\0'*(-len(body) % 4)+text(name)
        body += b'\0'*(-len(body) % 4)+struct.pack('<IB', 4*offset, 7)
        body += b'\0'*(-len(body) % 4)+struct.pack('<I', 1)
    body += struct.pack('<?', False)
    body += b'\0'*(-len(body) % 4)+struct.pack('<II', 12, 12)+struct.pack('<I', 12)+struct.pack('<3f', 1, 2, 3)
    body += struct.pack('<?', True)
    return b'\x00\x01\x00\x00'+body


class SourceOfTheSimulatedScout(unittest.TestCase):
    def source(self):
        source = ZenohSource.__new__(ZenohSource)
        source.worker, source.buffer = Worker(), TransformBuffer()
        source.config = dict(frame='scout/odom', base_frame='scout/base_link')
        source.pose_wall = source.last_stamp = source.wall = None
        return source

    def test_its_pose_is_the_simulated_one_whatever_the_real_scout_publishes(self):
        source = self.source()
        source.cloud(cloud_message(50.0, 'scout/base_link'))
        self.assertIs(source.wall, False)
        for k in range(5):
            source.transforms(transforms_message(50.0+k/10, 'scout/odom', 'scout/base_link', -5.0))
            source.transforms(transforms_message(DATE+k/10, 'scout/odom', 'scout/base_link', 2.0))
        pose = source.latest_pose()
        self.assertAlmostEqual(pose[0], -5.0)
        self.assertAlmostEqual(pose[4], 50.4)

    def test_the_real_scout_s_poses_do_not_keep_a_stopped_simulation_fresh(self):
        source = self.source()
        source.cloud(cloud_message(50.0, 'scout/base_link'))
        source.transforms(transforms_message(50.0, 'scout/odom', 'scout/base_link', -5.0))
        source.pose_wall -= 10.0                          # the simulation stopped 10 s ago
        source.transforms(transforms_message(DATE, 'scout/odom', 'scout/base_link', 2.0))
        self.assertGreater(time.monotonic()-source.pose_wall, 9.0)
        self.assertGreater(source.latest_pose()[5], 9.0)

    def test_images_of_the_other_clock_are_left_out(self):
        source = self.source()
        self.assertTrue(source.own_clock(DATE))            # before the first scan: nothing to tell them by
        source.cloud(cloud_message(50.0, 'scout/base_link'))
        self.assertTrue(source.own_clock(51.0))
        self.assertFalse(source.own_clock(DATE))
        self.assertIn('accept', ZenohCamera.__init__.__code__.co_varnames)


if __name__ == '__main__':
    unittest.main()
