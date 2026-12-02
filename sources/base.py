"""What every source hands to a robot's worker.

A source (ROS 2, Zenoh, demo) delivers `Scan` objects through
`worker.receive(scan)` and answers `lookup(target, source, stamp)` with the
rotation and translation between two frames at the time of a scan, raising
`TransformUnavailable` while that pose is not known yet. A source that can also
drive its robot has `can_command`, `command(linear, angular)` and
`latest_pose()` (see sources/README.md).
"""
import numpy as np


class TransformUnavailable(Exception):
    """The pose at the scan timestamp is not known (yet)."""


class Scan:
    """One LiDAR sweep in its sensor frame. `stamp` is handed back to `lookup`
    unchanged; `time` is the same instant in seconds, for the sliding window.
    `points` may be a callable so that decoding stays off the reception thread."""

    def __init__(self, stamp, seconds, frame, points, raw_count):
        self.stamp, self.time, self.frame = stamp, seconds, frame
        self.points, self.raw_count = points, raw_count

    def load(self):
        points = self.points() if callable(self.points) else self.points
        points = points.reshape(-1, 3)
        # Simulators and some drivers encode a missing return as (0, 0, 0).
        valid = np.isfinite(points).all(axis=1) & ((points*points).sum(axis=1) > 1e-6)
        return np.ascontiguousarray(points[valid], dtype=np.float64)
