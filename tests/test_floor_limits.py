"""Ground limits of a robot on a man-made floor: `ground_max_rise_deg`, `ground_rise_margin_m`
and `ground_floor_band_m` (perception/terrain_ground.py), with the Patrol's own values.

The scans are those of the Patrol's lidar: a VLP-16 mounted upside down 0.74 m above the
floor (base_link -> velodyne: xyz (0.05, 0, 0.74), rpy (pi, 0, 0.7505)). Each scan is built
in the lidar's own frame, as its driver publishes it, then brought into the robot's frame
the way the worker does (viewer/stream_worker.py, transform).
"""
import json
import math
import unittest
from collections import namedtuple
from pathlib import Path

import numpy as np

from bodies import load_scene
from perception.terrain_ground import terrain_ground
from viewer.stream_worker import calculate_ground

SENSOR_HEIGHT_M = 0.74
SENSOR_FORWARD_M = 0.05              # the lidar is 5 cm ahead of base_link
MOUNT_ROLL_RAD = math.pi             # upside down
MOUNT_YAW_RAD = 0.7505
RAW_BEAMS_DEG = range(-15, 16, 2)    # the 16 beams of a VLP-16, in its own frame
AZIMUTHS_A_TURN = 720                # one ray every 0.5 degree
MAX_RANGE_M = 30.0
MARCH_STEP_M = 0.02                  # a ray is followed by steps of this length
LOWEST_BEAM_DEG = 15.0
FIRST_FLOOR_RING_M = SENSOR_HEIGHT_M / math.tan(math.radians(LOWEST_BEAM_DEG))    # 2.76 m
ON_FLOOR_M = 0.03                    # a return this close to z = 0 is a floor return
RAMP_DEG = 6.0
RAMP_START_M = 4.0                   # ahead of the robot
RAMP_SITE_RISE_DEG = 8.0             # `ground_max_rise_deg` of a site with such ramps

# A box-shaped obstacle standing on the floor, `top_m` high.
Block = namedtuple('Block', 'x_min x_max y_min y_max top_m')


def mount_rotation():
    """Rotation of base_link -> velodyne: a half turn about x (upside down), then the yaw."""
    cos_roll = math.cos(MOUNT_ROLL_RAD)
    sin_roll = math.sin(MOUNT_ROLL_RAD)
    roll = np.array([[1.0, 0.0, 0.0], [0.0, cos_roll, -sin_roll], [0.0, sin_roll, cos_roll]])
    cos_yaw = math.cos(MOUNT_YAW_RAD)
    sin_yaw = math.sin(MOUNT_YAW_RAD)
    yaw = np.array([[cos_yaw, -sin_yaw, 0.0], [sin_yaw, cos_yaw, 0.0], [0.0, 0.0, 1.0]])
    return yaw @ roll


def beam_directions():
    """Unit vector of every beam of one turn, in the lidar's own frame."""
    directions = []
    for beam_deg in RAW_BEAMS_DEG:
        elevation = math.radians(beam_deg)
        for step in range(AZIMUTHS_A_TURN):
            azimuth = 2.0 * math.pi * step / AZIMUTHS_A_TURN
            x = math.cos(elevation) * math.cos(azimuth)
            y = math.cos(elevation) * math.sin(azimuth)
            directions.append((x, y, math.sin(elevation)))
    return np.array(directions)


def surface_height(x, y, blocks, ramp_start_m):
    """Height of the scene under (x, y): a flat floor, a ramp ahead if any, the blocks."""
    height = np.zeros_like(x)
    if ramp_start_m is not None:
        along_ramp = np.maximum(x - ramp_start_m, 0.0)
        height = along_ramp * math.tan(math.radians(RAMP_DEG))
    for block in blocks:
        inside_x = (x >= block.x_min) & (x <= block.x_max)
        inside_y = (y >= block.y_min) & (y <= block.y_max)
        height = np.where(inside_x & inside_y, block.top_m, height)
    return height


def beam_ranges(directions, origin, blocks, ramp_start_m):
    """Distance at which every beam meets the scene, NaN for a beam that meets nothing."""
    ranges = np.full(len(directions), np.nan)
    flying = np.ones(len(directions), dtype=bool)
    steps = int(MAX_RANGE_M / MARCH_STEP_M)
    for step in range(1, steps + 1):
        distance = step * MARCH_STEP_M
        indices = np.flatnonzero(flying)
        position = origin + directions[indices] * distance
        surface = surface_height(position[:, 0], position[:, 1], blocks, ramp_start_m)
        landed = indices[position[:, 2] <= surface]
        ranges[landed] = distance
        flying[landed] = False
    return ranges


def scan_of(blocks=(), ramp_start_m=None):
    """(points in the robot's frame, position of the lidar, the scan in the lidar's frame)."""
    rotation = mount_rotation()
    origin = np.array([SENSOR_FORWARD_M, 0.0, SENSOR_HEIGHT_M])
    raw_directions = beam_directions()
    directions = raw_directions @ rotation.T
    ranges = beam_ranges(directions, origin, blocks, ramp_start_m)
    returned = ~np.isnan(ranges)
    sensor = raw_directions[returned] * ranges[returned, None]
    points = sensor @ rotation.T + origin        # the worker's own line
    return points, origin, sensor


def patrol_settings():
    """The Patrol's entry of robots.patrol.json: the values that run on the robot."""
    path = Path(__file__).parents[1] / 'robots.patrol.json'
    scene = load_scene(path)
    return scene['robots'][0]


def ground_of(points, origin, config):
    mask, _ = calculate_ground(points, origin, config)
    return mask


def above_the_limit(points, origin, config):
    """Which points stand higher over the floor than the settings let the ground rise: the
    margin, plus what the allowed tilt adds at their distance from the lidar."""
    distance = np.hypot(points[:, 0] - origin[0], points[:, 1] - origin[1])
    tilt = math.tan(math.radians(config['ground_max_rise_deg']))
    limit = config['ground_rise_margin_m'] + tilt * distance
    return points[:, 2] > limit


class UpsideDownMountTest(unittest.TestCase):
    def test_the_floor_is_above_an_upside_down_lidar(self):
        """As on the real scans (2 Dec 2026): in the lidar's own frame the floor is at
        z = +0.74 m and is met by its beams of positive elevation; the mount brings it to
        z = 0, with the first floor ring 2.76 m away."""
        points, origin, sensor = scan_of()
        on_floor = np.abs(points[:, 2]) < ON_FLOOR_M
        self.assertEqual(on_floor.sum(), len(points))
        np.testing.assert_allclose(sensor[:, 2], SENSOR_HEIGHT_M, atol=ON_FLOOR_M)
        raw_range = np.linalg.norm(sensor, axis=1)
        raw_elevation = np.arcsin(sensor[:, 2] / raw_range)
        self.assertGreater(raw_elevation.min(), 0.0)
        distance = np.hypot(points[:, 0] - origin[0], points[:, 1] - origin[1])
        self.assertAlmostEqual(distance.min(), FIRST_FLOOR_RING_M, delta=0.05)


class FloorLimitsTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.patrol = patrol_settings()
        # The Patrol as it was before these keys: its mounting height, no limit.
        cls.unlimited = dict(sensor_height_m=SENSOR_HEIGHT_M)

    def test_the_patrol_has_the_three_keys(self):
        self.assertLess(self.patrol['ground_max_rise_deg'], 1.0)
        self.assertGreater(self.patrol['ground_rise_margin_m'], 0.0)
        self.assertGreater(self.patrol['ground_floor_band_m'], 0.0)

    def test_without_the_keys_nothing_changes(self):
        box = Block(1.5, 2.1, -0.4, 0.4, 0.5)
        points, origin, _ = scan_of(blocks=[box])
        expected = terrain_ground(points, origin, seed=0.0)
        mask = ground_of(points, origin, self.unlimited)
        np.testing.assert_array_equal(mask, expected)

    def test_flat_floor(self):
        points, origin, _ = scan_of()
        mask = ground_of(points, origin, self.patrol)
        self.assertEqual(mask.sum(), len(points))

    def test_box_in_the_blind_zone(self):
        """A box 0.5 m high, 1.5 m ahead: closer than the first floor ring, its foot is never
        seen. Without the limit, the return of the lowest beam on it starts a 30 degree hill."""
        box = Block(1.5, 2.1, -0.4, 0.4, 0.5)
        points, origin, _ = scan_of(blocks=[box])
        on_box = points[:, 2] > ON_FLOOR_M
        self.assertGreater(on_box.sum(), 200)
        before = ground_of(points, origin, self.unlimited)
        self.assertGreater(before[on_box].mean(), 0.5)
        mask = ground_of(points, origin, self.patrol)
        self.assertEqual(mask[on_box].sum(), 0)
        self.assertEqual(mask[~on_box].mean(), 1.0)

    def test_low_wall_beyond_the_last_floor_ring(self):
        """A wall 0.6 m high, 16 m ahead: the last floor ring is at 14.1 m, and one beam
        only meets the wall, 0.46 m high. Without the limit that is a gentle hill."""
        wall = Block(16.0, 16.3, -6.0, 6.0, 0.6)
        points, origin, _ = scan_of(blocks=[wall])
        on_wall = points[:, 2] > ON_FLOOR_M
        self.assertGreater(on_wall.sum(), 50)
        before = ground_of(points, origin, self.unlimited)
        self.assertGreater(before[on_wall].mean(), 0.5)
        mask = ground_of(points, origin, self.patrol)
        self.assertEqual(mask[on_wall].sum(), 0)
        self.assertEqual(mask[~on_wall].mean(), 1.0)

    def test_floor_at_the_foot_of_a_wall(self):
        """A floor ring that ends against a wall 3.9 m ahead: its last returns share their
        20 cm column with the wall. They are floor; the wall above them is not."""
        wall = Block(3.9, 4.1, -3.0, 3.0, 2.0)
        points, origin, _ = scan_of(blocks=[wall])
        on_wall = points[:, 2] > ON_FLOOR_M
        at_the_foot = ~on_wall & (points[:, 0] > 3.8) & (np.abs(points[:, 1]) < 3.0)
        self.assertGreater(at_the_foot.sum(), 20)
        before = ground_of(points, origin, self.unlimited)
        self.assertLess(before[at_the_foot].mean(), 0.5)
        mask = ground_of(points, origin, self.patrol)
        self.assertEqual(mask[at_the_foot].mean(), 1.0)
        # The first centimetres of the wall are within the margin: no sensor tells them
        # from the floor. Everything above the limit is the wall.
        wall_proper = above_the_limit(points, origin, self.patrol)
        self.assertGreater(wall_proper.sum(), 1000)
        self.assertEqual(mask[wall_proper].sum(), 0)

    def test_ramp_is_not_ground_with_the_patrol_s_settings(self):
        """The price of the limit: a 6 degree ramp, seen by ten rings, is ground at its foot
        only. With the Patrol's settings a ramp is an obstacle."""
        points, origin, _ = scan_of(ramp_start_m=RAMP_START_M)
        on_ramp = points[:, 2] > ON_FLOOR_M
        well_up_the_ramp = points[:, 2] > 0.3
        self.assertGreater(well_up_the_ramp.sum(), 500)
        mask = ground_of(points, origin, self.patrol)
        self.assertEqual(mask[well_up_the_ramp].sum(), 0)
        # Only the foot of the ramp, where it has not left the margin yet, stays ground.
        beyond_its_foot = above_the_limit(points, origin, self.patrol)
        self.assertEqual(mask[beyond_its_foot].sum(), 0)
        self.assertEqual(mask[~on_ramp].mean(), 1.0)

    def test_ramp_is_ground_where_the_limit_allows_its_slope(self):
        """On a site with ramps `ground_max_rise_deg` is set above their slope (and the
        limit then protects less); without any limit a ramp is followed as before."""
        points, origin, _ = scan_of(ramp_start_m=RAMP_START_M)
        on_ramp = points[:, 2] > ON_FLOOR_M
        ramp_site = dict(self.patrol, ground_max_rise_deg=RAMP_SITE_RISE_DEG)
        mask = ground_of(points, origin, ramp_site)
        self.assertGreater(mask[on_ramp].mean(), 0.95)
        before = ground_of(points, origin, self.unlimited)
        self.assertGreater(before[on_ramp].mean(), 0.95)


if __name__ == '__main__':
    unittest.main()
