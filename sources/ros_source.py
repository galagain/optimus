"""Local ROS 2 reception (CycloneDDS) and, for a robot opened to exploration, its commands.

Imported only when a robot uses it. One node for all the ROS robots of the scene:

    <topic>          sensor_msgs/PointCloud2   the lidar scans, in the sensor frame
    tf, tf_static                              pose of the robot at the time of each scan
    <reset_topic>    std_msgs/UInt32           optional: the odometry started again
    <cmd_vel_topic>  geometry_msgs/Twist       out, only with "cmd_vel_topic" in the robot's
                                               configuration; nothing is published while
                                               the exploration does not drive the robot
    <camera.image_topic>  sensor_msgs/CompressedImage   optional ("camera" in the robot's
    <camera.info_topic>   sensor_msgs/CameraInfo        configuration): the colour camera,
                                               received only while somebody watches it

On the Patrol, <cmd_vel_topic> is nav_vel, the "navigation" input of twist_mux: the
gamepad and the phone page come first, and the input is dropped after 0.5 s of silence,
so the robot stops by itself if this program dies (patrol_bringup/config/twist_mux.yaml).

ROBOT_NAME, when set, is the robot's ROS namespace (as in the launch files of the Patrol):
relative topic names and the TF topics then live under /<ROBOT_NAME>.
"""
import os
from pathlib import Path
import threading
import time

import numpy as np
import rclpy
from geometry_msgs.msg import Twist
from rclpy.duration import Duration
from rclpy.node import Node
from rclpy.qos import HistoryPolicy, QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import CameraInfo, CompressedImage, PointCloud2
from sensor_msgs_py import point_cloud2
from std_msgs.msg import UInt32
from tf2_ros import Buffer, TransformException, TransformListener

import project
from perception.camera import PLUMB_BOB_COEFFICIENTS, Camera, load_mount
from sources.base import Scan, TransformUnavailable

NODE_NAME = 'optimus'
TF_HISTORY_S = 60.0        # poses kept, so that a late scan still finds its own
TF_WARMUP_S = 1.0          # transforms received before the first scan is accepted
SCAN_QUEUE_DEPTH = 256     # scans kept by DDS while the worker is busy: none is skipped
POSE_PERIOD_S = 0.1        # the newest pose of each robot is read from TF this often
CAMERA_CHECK_PERIOD_S = 0.5   # how often the demand for the camera's images is looked at
IMAGE_QUEUE_DEPTH = 5      # images kept by DDS: an old image is of no use
NANOSECONDS_TO_S = 1e-9
POINT_TIME_FIELD = 'time'  # per-point time of the Velodyne driver, read with "deskew"
POINT_TIME_UNIT_S = 1.0    # its unit; an Ouster: "t" in nanoseconds (1e-9)
# tf2 always uses the absolute /tf and /tf_static; a robot under a name has its own
TF_REMAPS = ['--ros-args', '-r', '/tf:=tf', '-r', '/tf_static:=tf_static']


def matrix(transform):
    """Rotation matrix and translation vector of a geometry_msgs/Transform."""
    q = transform.rotation
    x, y, z, w = q.x, q.y, q.z, q.w
    rotation = np.array([
        [1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)],
        [2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w)],
        [2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)]])
    t = transform.translation
    return rotation, np.array([t.x, t.y, t.z])


def cloud_points(message, time_field=None, time_unit_s=1.0):
    """x, y, z of every point of a PointCloud2, as an N x 3 float64 array. With a
    `time_field` that the cloud has, N x 4 with the time of each point last, in seconds
    after the stamp of the cloud: the field times `time_unit_s` (the Velodyne driver's
    "time" is in seconds, an Ouster's "t" in nanoseconds: 1e-9)."""
    field_names = ['x', 'y', 'z']
    has_time = any(field.name == time_field for field in message.fields)
    if has_time:
        field_names.append(time_field)
    # read_points gives one record per point. read_points_numpy would be shorter, but it
    # refuses a cloud whose fields are not all of one type, even those it is not asked
    # for: the Velodyne's has float32 coordinates and a uint16 ring number.
    records = point_cloud2.read_points(message, field_names=field_names, skip_nans=False)
    records = records.reshape(-1)
    points = np.empty((records.shape[0], len(field_names)), dtype=np.float64)
    for column, name in enumerate(field_names):
        points[:, column] = records[name]
    if has_time:
        points[:, 3] *= time_unit_s
    return points


def stamp_after(stamp, offset_s):
    """The stamp `offset_s` seconds after `stamp` (negative: before it), on its clock."""
    offset_ns = int(round(offset_s / NANOSECONDS_TO_S))
    return rclpy.time.Time(nanoseconds=stamp.nanoseconds + offset_ns,
                           clock_type=stamp.clock_type)


def calibration_folder():
    """Where the robot's calibration files are: config/calibration of the workspace, two
    folders above tools/optimus in the repository as in the robot image (/opt/patrol),
    unless PATROL_CALIBRATION_DIR names another one (as for cameras.launch.py)."""
    named = os.environ.get('PATROL_CALIBRATION_DIR')
    if named:
        return Path(named)
    return project.ROOT.parents[1] / 'config' / 'calibration'


def camera_calibration(message):
    """(frame, width, height, fx, fy, cx, cy, distortion) of a CameraInfo, or None when
    it holds no calibration we can use: zeros (a camera without a calibration file), or
    a lens model other than plumb_bob. distortion is None for a lens without any."""
    fx = float(message.k[0])
    fy = float(message.k[4])
    cx = float(message.k[2])
    cy = float(message.k[5])
    if fx <= 0.0 or fy <= 0.0:
        return None
    coefficients = [float(value) for value in message.d]
    distortion = None
    if any(coefficients):
        if message.distortion_model != 'plumb_bob':
            return None
        if len(coefficients) != PLUMB_BOB_COEFFICIENTS:
            return None
        distortion = tuple(coefficients)
    return (message.header.frame_id, message.width, message.height, fx, fy, cx, cy, distortion)


class RosCamera:
    """The colour camera of a robot over ROS: its JPEG images and their calibration,
    received only while somebody watches (perception/camera.py).

    settings ("camera" of the robot in robots.json): image_topic, info_topic,
    lidar_calibration (file of the calibration folder with the LiDAR → camera pose) and
    image_delay_s (optional).
    The subscriptions are made and dropped by a timer of the node, in the node's own
    thread: the requests of the site come from other threads."""

    def __init__(self, node, settings):
        self.node = node
        self.image_topic = settings['image_topic']
        self.info_topic = settings['info_topic']
        calibration_file = calibration_folder() / settings['lidar_calibration']
        lidar_frame, rotation, translation = load_mount(calibration_file)
        image_delay_s = settings.get('image_delay_s', 0.0)
        self.camera = Camera(lidar_frame, (rotation, translation), image_delay_s)
        self.subscriptions = []
        self.qos = QoSProfile(depth=IMAGE_QUEUE_DEPTH,
                              reliability=ReliabilityPolicy.BEST_EFFORT,
                              history=HistoryPolicy.KEEP_LAST)
        self.timer = node.create_timer(CAMERA_CHECK_PERIOD_S, self.follow_demand)

    def follow_demand(self):
        wanted = self.camera.wanted()
        subscribed = len(self.subscriptions) > 0
        if wanted and not subscribed:
            self.subscribe()
        if subscribed and not wanted:
            self.unsubscribe()

    def subscribe(self):
        images = self.node.create_subscription(
            CompressedImage, self.image_topic, self.on_image, self.qos)
        calibration = self.node.create_subscription(
            CameraInfo, self.info_topic, self.on_info, self.qos)
        self.subscriptions = [images, calibration]
        self.camera.receiving = True

    def unsubscribe(self):
        for subscription in self.subscriptions:
            self.node.destroy_subscription(subscription)
        self.subscriptions = []
        self.camera.receiving = False
        self.camera.stopped()

    def on_image(self, message):
        stamp = rclpy.time.Time.from_msg(message.header.stamp)
        seconds = stamp.nanoseconds * NANOSECONDS_TO_S
        # Kept as the JPEG it is: the camera module decodes the few images it looks at.
        jpeg = bytes(message.data)
        self.camera.on_image(seconds, message.header.frame_id, jpeg)

    def on_info(self, message):
        calibration = camera_calibration(message)
        self.camera.on_info(calibration)


class RosRobot:
    """One robot received by ROS. Its scans go to its worker; when its configuration has
    a `cmd_vel_topic`, the exploration can drive it through `command`."""

    def __init__(self, node, config, worker):
        self.node = node
        self.config = config
        self.worker = worker
        self.lock = threading.Lock()
        self.pose = None           # (x, y, z, yaw, stamp in s) of the base, common frame
        self.pose_seen_at = 0.0    # monotonic time at which that stamp was first seen
        self.publisher = None
        command_topic = config.get('cmd_vel_topic')
        if command_topic:
            self.publisher = node.create_publisher(Twist, command_topic, 10)
        self.can_command = self.publisher is not None
        self.camera = self.make_camera(node, config)
        self.subscriptions = [
            node.create_subscription(PointCloud2, config['topic'], self.receive, node.qos)]
        if config.get('reset_topic'):
            reset_subscription = node.create_subscription(
                UInt32, config['reset_topic'], self.odometry_reset, 10)
            self.subscriptions.append(reset_subscription)
        self.timer = node.create_timer(POSE_PERIOD_S, self.refresh_pose)

    def make_camera(self, node, config):
        """The robot's colour camera (perception.camera.Camera), or None: no "camera" in
        its configuration, or one that cannot be used. The map does not depend on it."""
        settings = config.get('camera')
        if not settings:
            return None
        try:
            self.camera_feed = RosCamera(node, settings)
        except Exception as error:
            reason = f'{type(error).__name__}: {error}'
            print(f"{config['id']} : caméra indisponible : {reason}", flush=True)
            return None
        return self.camera_feed.camera

    def receive(self, message):
        stamp = rclpy.time.Time.from_msg(message.header.stamp)
        seconds = stamp.nanoseconds * NANOSECONDS_TO_S
        point_count = message.width * message.height

        time_field = None
        if self.config.get('deskew', False):
            time_field = self.config.get('point_time_field', POINT_TIME_FIELD)
        time_unit_s = self.config.get('point_time_unit_s', POINT_TIME_UNIT_S)

        # Decoding is left to the worker: this callback only queues the scan.
        def points():
            return cloud_points(message, time_field, time_unit_s)

        def later(offset_s):
            return stamp_after(stamp, offset_s)

        scan = Scan(stamp, seconds, message.header.frame_id, points, point_count,
                    stamp_after=later)
        self.worker.receive(scan)

    def odometry_reset(self, message):
        self.worker.reset(message.data)

    def refresh_pose(self):
        """Read the newest pose from TF. Done all the time, driving or not: the age that
        `latest_pose` gives is then the real time since the odometry last spoke."""
        frame = self.config['frame']
        base_frame = self.config['base_frame']
        try:
            newest = rclpy.time.Time()
            transform = self.node.buffer.lookup_transform(frame, base_frame, newest)
        except TransformException:
            return
        stamp = rclpy.time.Time.from_msg(transform.header.stamp)
        seconds = stamp.nanoseconds * NANOSECONDS_TO_S
        rotation, position = matrix(transform.transform)
        x, y, z, yaw = self.worker.aligned_pose(rotation, position)
        with self.lock:
            is_new = self.pose is None or self.pose[4] != seconds
            self.pose = (x, y, z, yaw, seconds)
            if is_new:
                self.pose_seen_at = time.monotonic()

    def latest_pose(self):
        """(x, y, z, yaw, stamp, age): the newest pose of the base in the common frame,
        its time on the robot's clock, and the seconds since it arrived. None before the
        first pose."""
        with self.lock:
            pose = self.pose
            seen_at = self.pose_seen_at
        if pose is None:
            return None
        age = time.monotonic() - seen_at
        return (*pose, age)

    def command(self, linear, angular):
        """Velocity of the robot: forward speed in m/s, yaw rate in rad/s."""
        if self.publisher is None:
            raise RuntimeError('Ce robot est en lecture seule (pas de cmd_vel_topic)')
        message = Twist()
        message.linear.x = float(linear)
        message.angular.z = float(angular)
        self.publisher.publish(message)


class RosViewer(Node):
    def __init__(self):
        robot_name = os.environ.get('ROBOT_NAME', '')
        super().__init__(NODE_NAME, namespace=robot_name, cli_args=TF_REMAPS)
        self.buffer = Buffer(cache_time=Duration(seconds=TF_HISTORY_S))
        self.listener = TransformListener(self.buffer, self)
        # Receive transforms before subscribing to scans so their timestamps
        # already fall inside the TF history at startup.
        deadline = time.monotonic() + TF_WARMUP_S
        while time.monotonic() < deadline:
            rclpy.spin_once(self, timeout_sec=0.05)
        self.robots = []
        self.qos = QoSProfile(depth=SCAN_QUEUE_DEPTH,
                              reliability=ReliabilityPolicy.BEST_EFFORT,
                              history=HistoryPolicy.KEEP_LAST)

    def lookup(self, target, source, stamp):
        try:
            transform = self.buffer.lookup_transform(target, source, stamp)
        except TransformException as error:
            raise TransformUnavailable(str(error)) from error
        return matrix(transform.transform)

    def attach(self, config, worker):
        """Start receiving a robot; returns its source (scans in, commands out)."""
        robot = RosRobot(self, config, worker)
        self.robots.append(robot)
        return robot

    def close(self):
        for robot in self.robots:
            if robot.camera is not None:
                robot.camera.close()
        rclpy.shutdown()


def start():
    rclpy.init()
    node = RosViewer()
    threading.Thread(target=rclpy.spin, args=(node,), daemon=True).start()
    return node
