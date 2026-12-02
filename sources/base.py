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
    `points` may be a callable so that decoding stays off the reception thread.

    `points` may also be N x 4: the fourth column is the time of each point, in seconds
    after `stamp` (the Velodyne driver stamps a cloud at the end of its sweep, so its
    times run from -0.1 to 0; an Ouster's, at its start: from 0 to 0.1).
    `stamp_after(seconds)` then gives the stamp of an instant that much later, for
    `lookup`: the worker places each point with the pose the sensor had when it took that
    point (viewer/stream_worker.py, deskewed)."""

    def __init__(self, stamp, seconds, frame, points, raw_count, stamp_after=None):
        self.stamp, self.time, self.frame = stamp, seconds, frame
        self.points, self.raw_count = points, raw_count
        self.stamp_after = stamp_after
        self.loaded = None      # decoded once: a scan waiting for its pose is tried again

    def load(self):
        points, _ = self.load_timed()
        return points

    def load_timed(self):
        """(points N x 3, times N), the times None when the source gave none."""
        if self.loaded is not None:
            return self.loaded
        data = self.points() if callable(self.points) else self.points
        data = np.asarray(data)
        times = None
        if data.ndim == 2 and data.shape[1] == 4:
            times = data[:, 3]
            data = data[:, :3]
        points = data.reshape(-1, 3)
        # Simulators and some drivers encode a missing return as (0, 0, 0).
        valid = np.isfinite(points).all(axis=1) & ((points*points).sum(axis=1) > 1e-6)
        points = np.ascontiguousarray(points[valid], dtype=np.float64)
        if times is not None:
            times = np.ascontiguousarray(times[valid], dtype=np.float64)
        self.loaded = (points, times)
        return self.loaded
