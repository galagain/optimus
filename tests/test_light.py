"""The clouds packed for the viewers on the network (viewer/light.py)."""
import unittest

import numpy as np

from viewer.light import STEP_M, pack_cloud, packed_headers, unpack_cloud


def sample_cloud(count):
    """A cloud like a map: points within 30 m of a robot far from the origin, 4 classes."""
    random = np.random.default_rng(7)
    cloud = np.empty((count, 4), dtype=np.float32)
    cloud[:, 0] = 120.0 + random.uniform(-30.0, 30.0, count)
    cloud[:, 1] = -45.0 + random.uniform(-30.0, 30.0, count)
    cloud[:, 2] = random.uniform(-2.0, 5.0, count)
    cloud[:, 3] = random.integers(0, 4, count)
    return cloud


class PackedCloudTest(unittest.TestCase):
    def test_round_trip_within_a_step(self):
        cloud = sample_cloud(5000)
        body, origin = pack_cloud(cloud.tobytes())
        restored = unpack_cloud(body, origin)
        self.assertEqual(restored.shape, cloud.shape)
        worst = np.abs(restored[:, :3] - cloud[:, :3]).max()
        # rounding to a step moves a point by half a step at most (plus float32 rounding)
        self.assertLess(worst, STEP_M / 2 + 1e-3)
        np.testing.assert_array_equal(restored[:, 3], cloud[:, 3])

    def test_smaller_than_the_floats(self):
        cloud = sample_cloud(5000)
        body, _ = pack_cloud(cloud.tobytes())
        self.assertLess(len(body), cloud.nbytes / 2)

    def test_empty_cloud(self):
        body, origin = pack_cloud(b'')
        restored = unpack_cloud(body, origin)
        self.assertEqual(restored.shape, (0, 4))

    def test_far_point_is_clipped_not_wrapped(self):
        """A stray point a kilometre away must not come back on the other side."""
        cloud = sample_cloud(100)
        cloud[0, 0] += 1000.0
        body, origin = pack_cloud(cloud.tobytes())
        restored = unpack_cloud(body, origin)
        self.assertGreater(restored[0, 0], cloud[1:, 0].max())

    def test_headers(self):
        headers = packed_headers((1.5, -2.25, 0.0))
        self.assertEqual(headers['X-Packed'], 'int16')
        self.assertEqual(headers['X-Origin'], '1.50,-2.25,0.00')
        self.assertEqual(float(headers['X-Step']), STEP_M)


if __name__ == '__main__':
    unittest.main()
