"""What must hold when the viewer dies while it drives a robot, or rebuilds a map.

Seen on 3 Dec 2026, the viewer run by launchd, the simulated Scout at 2.5 m/s: a map was
rebuilt while its robot was driven, the driver read the closed map ("mutex lock failed")
and the viewer went down; launchd ended its whole process group, the dead man's switch
with it, and the Scout ran on at 2.4 m/s on its last command."""
import os
import threading
import time
import unittest

from exploration import explore
from exploration.deadman import Deadman


class Map:
    """A robot's map that must only be read under its lock."""

    def __init__(self):
        self.cache_lock = threading.Lock()
        self.cache = self
        self.read_locked = []

    def ground_at(self, points, radius):
        self.read_locked.append(self.cache_lock.locked())
        return [0.42]


class ReadingTheMap(unittest.TestCase):
    def test_the_ground_under_a_robot_is_read_under_the_lock_of_its_map(self):
        worker = Map()
        self.assertEqual(explore.ground_under(worker, 1.0, 2.0), 0.42)
        self.assertEqual(worker.read_locked, [True])
        self.assertFalse(worker.cache_lock.locked())

    def test_it_waits_for_a_map_being_rebuilt(self):
        worker = Map()
        worker.cache_lock.acquire()                 # the rebuild: closes the map, opens a new one
        done = []
        thread = threading.Thread(target=lambda: done.append(explore.ground_under(worker, 0.0, 0.0)))
        thread.start()
        time.sleep(0.05)
        self.assertEqual(done, [])
        worker.cache_lock.release()
        thread.join(1.0)
        self.assertEqual(done, [0.42])

    def test_no_driver_reads_a_map_without_it(self):
        source = open(explore.__file__).read()
        self.assertEqual(source.count('.cache.ground_at('), 1)      # ground_under itself


class DeadMan(unittest.TestCase):
    def test_it_is_not_in_the_process_group_of_the_viewer(self):
        # Nothing is sent: it only brakes when the viewer dies while driving.
        deadman = Deadman({'["tcp/127.0.0.1:9"]': ['nobody/cmd_vel']})
        try:
            limit = time.monotonic()+10
            while time.monotonic() < limit and os.getpgid(deadman.process.pid) == os.getpgid(0):
                time.sleep(0.05)
            self.assertNotEqual(os.getpgid(deadman.process.pid), os.getpgid(0))
            self.assertEqual(os.getpgid(deadman.process.pid), deadman.process.pid)
        finally:
            deadman.close()
        self.assertFalse(deadman.process.is_alive())


if __name__ == '__main__':
    unittest.main()
