"""What the worker knows about how the lidar is mounted on a robot (viewer/stream_worker.py):
the minimum range, the middle of the robot, the height of the ground under the sensor.

The numbers are the Patrol's: a 16-beam lidar 0.74 m above the ground, which sees no floor
closer than 2.8 m and sees the robot's own body.
"""
import math
import unittest

import numpy as np

from perception.terrain_ground import terrain_ground
from viewer.stream_worker import beyond_range, ground_under_sensor, robot_middle

SENSOR_HEIGHT_M = 0.74
BEAMS_DEG = range(-15, 16, 2)        # the 16 beams of a VLP-16
FLOOR_HALF_WIDTH_DEG = 30            # the floor is seen in this sector only: a crowded hall
BODY_RADIUS_M = 0.7                  # the robot's own body, all around the sensor
BODY_HEIGHTS_M = (0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90)


def floor_points():
    """Where the beams that look down meet a flat floor, in a sector ahead."""
    points = []
    for beam_deg in BEAMS_DEG:
        if beam_deg >= 0:
            continue
        distance = SENSOR_HEIGHT_M / math.tan(math.radians(-beam_deg))
        for azimuth_deg in range(-FLOOR_HALF_WIDTH_DEG, FLOOR_HALF_WIDTH_DEG):
            azimuth = math.radians(azimuth_deg + 0.5)
            points.append((distance * math.cos(azimuth), distance * math.sin(azimuth), 0.0))
    return np.array(points)


def body_points():
    """Returns from the robot itself: a ring close to the sensor, above the ground."""
    points = []
    for azimuth_deg in range(360):
        azimuth = math.radians(azimuth_deg + 0.5)
        x = BODY_RADIUS_M * math.cos(azimuth)
        y = BODY_RADIUS_M * math.sin(azimuth)
        for height in BODY_HEIGHTS_M:
            points.append((x, y, height))
    return np.array(points)


class MountingTest(unittest.TestCase):
    def test_minimum_range(self):
        sensor = np.array([[0.3, 0.0, 0.0], [0.0, 0.6, 0.8], [2.0, 0.0, 0.0], [0.0, 0.0, -0.5]])
        kept = beyond_range(sensor, 1.0)
        np.testing.assert_allclose(kept, [[0.0, 0.6, 0.8], [2.0, 0.0, 0.0]])

    def test_middle_of_the_robot_ahead_of_its_base(self):
        """A robot at (1, 2) that looks along +y: its middle is 0.325 m farther along y."""
        quarter_turn = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
        middle = robot_middle(quarter_turn, [1.0, 2.0, 0.0], 0.325)
        np.testing.assert_allclose(middle, [1.0, 2.325, 0.0], atol=1e-12)

    def test_ground_under_sensor(self):
        origin = np.array([4.0, 5.0, 1.24])
        self.assertAlmostEqual(ground_under_sensor(origin, dict(sensor_height_m=0.74)), 0.5)
        self.assertIsNone(ground_under_sensor(origin, {}))


class GroundSeedTest(unittest.TestCase):
    def setUp(self):
        self.floor = floor_points()
        self.body = body_points()
        self.points = np.vstack([self.floor, self.body])
        self.origin = np.array([0.0, 0.0, SENSOR_HEIGHT_M])

    def shares(self, mask):
        """Share of the floor points and of the body points labelled ground."""
        floor_share = mask[:len(self.floor)].mean()
        body_share = mask[len(self.floor):].mean()
        return floor_share, body_share

    def test_guessed_ground_height_follows_the_body(self):
        """The defect seen on the Patrol on 2 Dec 2026: with more returns from what stands
        close than from the floor, the guessed ground is at their height."""
        mask = terrain_ground(self.points, self.origin)
        _, body_share = self.shares(mask)
        self.assertGreater(body_share, 0.5)

    def test_known_ground_height(self):
        mask = terrain_ground(self.points, self.origin, seed=0.0)
        floor_share, body_share = self.shares(mask)
        self.assertGreater(floor_share, 0.95)
        self.assertEqual(body_share, 0.0)


if __name__ == '__main__':
    unittest.main()
