"""Local ROS 2 reception (CycloneDDS). Imported only when a robot uses it."""
import threading
import time
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy
from rclpy.duration import Duration
from sensor_msgs.msg import PointCloud2
from sensor_msgs_py import point_cloud2
from std_msgs.msg import UInt32
from tf2_ros import Buffer, TransformListener, TransformException
from sources.base import Scan, TransformUnavailable


def matrix(transform):
    q = transform.rotation
    x, y, z, w = q.x, q.y, q.z, q.w
    rotation = np.array([
        [1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)],
        [2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w)],
        [2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)]])
    t = transform.translation
    return rotation, np.array([t.x, t.y, t.z])


class RosViewer(Node):
    def __init__(self):
        super().__init__('calvin_lidar_viewer')
        self.buffer = Buffer(cache_time=Duration(seconds=60))
        self.listener = TransformListener(self.buffer, self)
        # Receive transforms before subscribing to scans so their timestamps
        # already fall inside the TF history at startup.
        deadline = time.monotonic()+1.0
        while time.monotonic() < deadline:
            rclpy.spin_once(self, timeout_sec=0.05)
        self.subscriptions_kept = []
        self.qos = QoSProfile(depth=256, reliability=ReliabilityPolicy.BEST_EFFORT,
                              history=HistoryPolicy.KEEP_LAST)

    def lookup(self, target, source, stamp):
        try:
            return matrix(self.buffer.lookup_transform(target, source, stamp).transform)
        except TransformException as error:
            raise TransformUnavailable(str(error)) from error

    def attach(self, config, worker):
        def receive(message):
            stamp = rclpy.time.Time.from_msg(message.header.stamp)
            # Decoding is deferred to the worker: the callback only queues the scan.
            points = lambda: point_cloud2.read_points_numpy(message,
                field_names=['x', 'y', 'z'], skip_nans=False).astype(np.float64)
            worker.receive(Scan(stamp, stamp.nanoseconds*1e-9, message.header.frame_id,
                                points, message.width*message.height))
        self.subscriptions_kept.append(self.create_subscription(
            PointCloud2, config['topic'], receive, self.qos))
        if config.get('reset_topic'):
            self.subscriptions_kept.append(self.create_subscription(
                UInt32, config['reset_topic'], lambda message: worker.reset(message.data), 10))

    def close(self):
        rclpy.shutdown()


def start():
    rclpy.init()
    node = RosViewer()
    threading.Thread(target=rclpy.spin, args=(node,), daemon=True).start()
    return node
