"""A fast robot aims farther ahead (exploration `lookahead_s`): at 2.5 m/s the 1.2 m of
`lookahead_m` are half a second of travel. Up to 1.5 m/s nothing changes.

Speeds of the Isaac Sim scene, 3 Dec 2026: the simulated Scout follows 2.5 m/s (it
reared up to 64° at 3.0), the A2 walks at 1.3 m/s whatever it is asked."""
import math
import threading
import time
import unittest

from exploration import explore

# 1.5 m straight ahead, then a turn to the left, a point every half metre.
PATH = [(0.5*k, 0.0, 0.0) for k in range(4)]+[(1.5, 0.5*k, 0.0) for k in range(1, 11)]


class Robot:
    """Stands in for a worker and its source: at the start of its way, a fresh scan."""

    def __init__(self, speed):
        self.config = dict(id='fast', speed_mps=speed)
        self.source, self.cache = self, self
        self.state_lock = threading.Lock()
        self.scan_bytes, self.scan_stamp, self.objects, self.sent = b'', 0.0, [], []
        self.pose = (0.0, 0.0, 0.0, 0.0)

    completed_at = property(lambda self: time.monotonic())

    def latest_pose(self):
        return (0.0, 0.0, 0.0, 0.0, 0.0, 0.0)

    def command(self, linear, angular):
        self.sent.append((linear, angular))


def command(speed, **settings):
    """What the robot is told once up to speed, standing at the start of its way."""
    config = dict(explore.DEFAULTS, turn_rps=2.0, **settings)
    robot = Robot(speed)
    explorer = explore.Explorer.__new__(explore.Explorer)
    explorer.config, explorer.active, explorer.grid, explorer.blocked = config, True, None, []
    explorer.workers = {'fast': robot}
    task = explore.Task(robot, config)
    explorer.tasks = {'fast': task}
    explorer.lock, explorer.wake = threading.Lock(), threading.Event()
    task.set_plan('moving', PATH[-1], PATH, 6.5)
    for _ in range(30):            # the acceleration is gentle: 1.5 m/s more each second
        explorer.drive(task, 0.1)
    return robot.sent[-1]


class Lookahead(unittest.TestCase):
    def test_up_to_1_5_mps_it_aims_1_2_m_ahead_as_before(self):
        for speed in (0.3, 1.2, 1.5):
            linear, angular = command(speed)
            self.assertEqual(angular, 0.0)                 # the corner, 1.5 m ahead: straight on
            self.assertAlmostEqual(linear, speed)

    def test_at_2_5_mps_it_aims_2_m_ahead(self):
        linear, angular = command(2.5)
        # (1.5, 1.5) is the first point 2 m away: 45° to the left.
        self.assertAlmostEqual(angular, 1.6*math.pi/4)
        self.assertAlmostEqual(linear, 2.5*math.cos(math.pi/4)**2)

    def test_the_scene_can_ask_for_more_or_none(self):
        self.assertEqual(command(2.5, lookahead_s=0.0)[1], 0.0)
        self.assertGreater(command(1.5, lookahead_s=1.4)[1], 0.0)


if __name__ == '__main__':
    unittest.main()
