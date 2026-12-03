"""A command key that two robots listen to: the Scout of Isaac Sim and the real one are
both subscribed to scout/cmd_vel, their routers linked. With "cmd_vel_alone" the
simulated robot is not driven while the real one is heard: poses of another clock under
its own keys (sources/zenoh_source.py, withheld).

Seen on 3 Dec 2026 on the real Scout's router: its base driver stopped, nothing dated
comes on scout/odom nor scout/tf (the lidar odometry goes to tf and
scout/rko_lio/odom); running, the driver publishes both."""
import struct
import threading
import time
import unittest

from exploration import explore
from sources.zenoh_source import OWN_POSE_FRESH_S, TWIN_QUIET_S, TransformBuffer, ZenohSource
from tests.test_zenoh_clocks import DATE, Worker, cloud_message, transforms_message


def odometry_message(stamp, x):
    """nav_msgs/Odometry scout/odom → scout/base_link (CDR, little endian)."""
    def text(value):
        raw = value.encode()+b'\0'
        return struct.pack('<I', len(raw))+raw
    body = struct.pack('<iI', int(stamp), int((stamp % 1)*1e9))+text('scout/odom')
    body += b'\0'*(-len(body) % 4)+text('scout/base_link')
    body += b'\0'*(-len(body) % 8)+struct.pack('<7d', x, 0, 0, 0, 0, 0, 1)
    return b'\x00\x01\x00\x00'+body


class Publisher:
    def __init__(self):
        self.sent = []

    def put(self, data):
        values = struct.unpack_from('<6d', data, 4)
        self.sent.append((values[0], values[5]))


def source(alone=True, scan=True, pose=True):
    """The source of the simulated Scout, its first scan and a pose received."""
    made = ZenohSource.__new__(ZenohSource)
    made.worker, made.buffer, made.publisher = Worker(), TransformBuffer(), Publisher()
    made.config = dict(id='sim-scout', frame='scout/odom', base_frame='scout/base_link')
    made.command_key = 'scout/cmd_vel'
    made.pose_wall = made.twin_wall = made.last_stamp = made.wall = None
    made.alone, made.held = alone, False
    if scan:
        made.cloud(cloud_message(50.0, 'scout/os_lidar'))
    if pose:
        made.transforms(transforms_message(50.0, 'scout/odom', 'scout/base_link', -5.0))
    return made


class TheOtherRobot(unittest.TestCase):
    def test_alone_the_simulated_robot_is_driven(self):
        made = source()
        self.assertIsNone(made.withheld())
        made.command(1.5, -0.4)
        self.assertEqual(made.publisher.sent, [(1.5, -0.4)])

    def test_the_real_one_heard_on_its_odometry_only_a_stop_goes_out(self):
        made = source()
        made.odometry(odometry_message(DATE, 2.0))            # the real base driver has started
        self.assertEqual(made.withheld(), 'shared')
        made.command(1.5, -0.4)
        made.command(0.0, 0.8)
        made.command(0.0, 0.0)
        self.assertEqual(made.publisher.sent, [(0.0, 0.0)]*3)

    def test_or_on_its_transforms(self):
        made = source()
        made.transforms(transforms_message(DATE, 'scout/odom', 'scout/base_link', 2.0))
        self.assertEqual(made.withheld(), 'shared')

    def test_its_own_poses_do_not_hold_it(self):
        made = source()
        for k in range(20):
            made.odometry(odometry_message(50.0+k/10, -5.0))
            made.transforms(transforms_message(50.0+k/10, 'scout/odom', 'scout/base_link', -5.0))
        self.assertIsNone(made.withheld())

    def test_it_is_driven_again_once_the_real_one_has_been_quiet_long_enough(self):
        made = source()
        made.odometry(odometry_message(DATE, 2.0))
        heard = made.twin_wall
        made.pose_wall = heard+TWIN_QUIET_S                   # its own poses keep coming
        self.assertEqual(made.withheld(now=heard+TWIN_QUIET_S-0.1), 'shared')
        self.assertIsNone(made.withheld(now=heard+TWIN_QUIET_S+0.1))

    def test_each_pose_of_the_real_one_holds_it_anew(self):
        made = source()
        made.odometry(odometry_message(DATE, 2.0))
        first = made.twin_wall
        time.sleep(0.01)
        made.odometry(odometry_message(DATE+0.02, 2.0))
        self.assertGreater(made.twin_wall, first)

    def test_nothing_is_assumed_before_its_first_scan(self):
        # Its clock is not known yet: a pose cannot be told from the other robot's.
        made = source(scan=False)
        self.assertEqual(made.withheld(), 'unknown')
        made.command(0.7, 0.0)
        self.assertEqual(made.publisher.sent, [(0.0, 0.0)])

    def test_nor_without_its_own_poses(self):
        # They come under the keys the other robot would be heard on: without them,
        # nothing says those keys are received at all.
        made = source(pose=False)
        self.assertEqual(made.withheld(), 'unknown')
        made = source()
        self.assertEqual(made.withheld(now=made.pose_wall+OWN_POSE_FRESH_S+0.1), 'unknown')

    def test_the_real_robot_heard_alone_is_not_its_own_pose(self):
        made = source(pose=False)
        made.odometry(odometry_message(DATE, 2.0))
        self.assertIsNone(made.pose_wall)
        self.assertEqual(made.withheld(), 'unknown')

    def test_a_robot_without_the_option_is_driven_whoever_is_there(self):
        # The real Scout, from its own router: the simulated one following it harms nobody.
        made = source(alone=False)
        made.odometry(odometry_message(DATE, 2.0))
        self.assertIsNone(made.withheld())
        made.command(0.3, 0.1)
        self.assertEqual(made.publisher.sent, [(0.3, 0.1)])

    def test_the_log_says_it_once_each_time_it_changes(self):
        made = source()
        said = []
        made.tell = lambda held: said.append(held) if not said or said[-1] != held else None
        made.withheld()
        made.odometry(odometry_message(DATE, 2.0))
        made.withheld()
        made.withheld()
        made.twin_wall -= TWIN_QUIET_S+1
        made.withheld()
        self.assertEqual(said, [False, True, False])


class Robot:
    """Stands in for a worker and its source: on its way, with a pose and a fresh scan."""

    def __init__(self):
        self.config = dict(id='sim-scout')
        self.source, self.cache = self, self
        self.state_lock = threading.Lock()
        self.scan_bytes, self.scan_stamp, self.objects, self.sent = b'', 0.0, [], []
        self.pose, self.why = (0.0, 0.0, 0.0, 0.0), 'shared'

    completed_at = property(lambda self: time.monotonic())

    def latest_pose(self):
        return (*self.pose, 0.0, 0.0)

    def withheld(self):
        return self.why

    def command(self, linear, angular):
        self.sent.append((linear, angular))


def driven(robot):
    config = dict(explore.DEFAULTS)
    explorer = explore.Explorer.__new__(explore.Explorer)
    explorer.config, explorer.active, explorer.grid, explorer.blocked = config, True, None, []
    explorer.workers = {'sim-scout': robot}
    task = explore.Task(robot, config)
    explorer.tasks = {'sim-scout': task}
    explorer.lock, explorer.wake = threading.Lock(), threading.Event()
    task.set_plan('moving', (5.0, 0.0, 0.0), [(0.0, 0.0, 0.0), (5.0, 0.0, 0.0)], 5.0)
    return explorer, task


class Driving(unittest.TestCase):
    def test_a_robot_whose_commands_are_withheld_stays_where_it_is_and_says_why(self):
        robot = Robot()
        explorer, task = driven(robot)
        for _ in range(5):
            explorer.drive(task, 0.1)
        self.assertEqual(robot.sent, [])                        # it was not moving: nothing to stop
        state = task.public()
        self.assertEqual(state['status'], 'held')
        self.assertEqual(state['text'], explore.TEXT['held'])

    def test_one_that_was_moving_is_stopped(self):
        robot = Robot()
        robot.why = None
        explorer, task = driven(robot)
        explorer.drive(task, 0.1)
        self.assertGreater(robot.sent[-1][0], 0.0)
        robot.why = 'shared'                                    # the real robot's driver has just started
        explorer.drive(task, 0.1)
        self.assertEqual(robot.sent[-1], (0.0, 0.0))
        self.assertEqual(task.public()['status'], 'held')

    def test_it_sets_off_again_once_alone(self):
        robot = Robot()
        explorer, task = driven(robot)
        explorer.drive(task, 0.1)
        robot.why = None
        explorer.drive(task, 0.1)
        self.assertGreater(robot.sent[-1][0], 0.0)
        self.assertEqual(task.public()['status'], 'moving')

    def test_a_source_that_knows_nothing_of_it_is_driven(self):
        robot = Robot()
        robot.withheld = None
        explorer, task = driven(robot)
        explorer.drive(task, 0.1)
        self.assertGreater(robot.sent[-1][0], 0.0)


if __name__ == '__main__':
    unittest.main()
