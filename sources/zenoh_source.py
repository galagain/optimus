"""Zenoh reception of a remote robot published by zenoh-bridge-ros2dds.

Read-only unless the robot has a `cmd_vel_topic` in robots.json: only then can
the exploration send it velocity commands (geometry_msgs/Twist).

The colour camera is an option, off by default: images are heavy (2.7 MB each,
several per second and per robot) and saturated the link to the simulator. With
`"camera": true` on a robot, it is looked for under `camera_topic` (default
"rgb") and `camera_info_topic` (default "camera_info"), and its images are only
received while somebody watches them (perception/camera.py). Without it nothing is ever
subscribed, and the viewer shows neither camera button nor RGB tab.

The bridge forwards the ROS 2 CDR payloads unchanged, so the few message types
needed here (PointCloud2, TFMessage, Odometry) are decoded directly, without a
local ROS installation. Each robot owns its transform buffer: several robots may
reuse the same frame names (odom, base_link) without mixing their poses.

Two robots of the same name on one network (a simulated Scout and the real one, their
routers linked: both publish scout/tf, scout/odom and tf_static) are told apart by
their clock: the simulator stamps its messages with the time since it started, the
real robot with the date. A transform is only ever used with scans of its own clock
(TransformBuffer, wall_clock).

Their velocity key is the same too (scout/cmd_vel): a command for the simulated robot
would drive the real one. With `"cmd_vel_alone": true` a robot is not driven while the
other one is heard: poses of another clock under its own keys, which the base driver
of the real robot publishes for as long as it runs (ZenohSource.withheld). Nothing is
asked of the routers for this: on 3 Dec 2026, asking the simulator's router several
times a second who listened to the key (its admin space) froze it.
"""
from bisect import bisect_right
import json
import struct
import threading
import time
import numpy as np
import project  # noqa: F401 — vendor/ on the path, for the Zenoh client
from perception.camera import Camera, decode_image, decode_info
from sources.base import Scan, TransformUnavailable

FLOAT32 = 7
# A clock that started with its simulation stays below this for 31 years; one set to the
# date has been past it since 2001.
SIMULATED_BEFORE_S = 1e9
CAMERA_CHECK_PERIOD_S = 2.0   # how often the demand for the camera's images is looked at
TWIN_QUIET_S = 5.0            # a robot of the same name is there this long after its last pose
OWN_POSE_FRESH_S = 2.0        # its own poses must be this recent for its keys to be known to work


class Cdr:
    """Minimal little-endian CDR reader; alignment is relative to the 4-byte header."""

    def __init__(self, data):
        if len(data) < 4 or data[1] != 1:
            raise ValueError('Only little-endian CDR is supported')
        self.data = data
        self.offset = 4

    def align(self, size):
        self.offset = 4 + -(-(self.offset-4) // size) * size

    def read(self, code, size):
        self.align(size)
        value = struct.unpack_from('<'+code, self.data, self.offset)[0]
        self.offset += size
        return value

    def u8(self):
        return self.read('B', 1)

    def u32(self):
        return self.read('I', 4)

    def doubles(self, count):
        self.align(8)
        values = struct.unpack_from(f'<{count}d', self.data, self.offset)
        self.offset += 8*count
        return values

    def string(self):
        length = self.u32()
        value = bytes(self.data[self.offset:self.offset+length-1]).decode()
        self.offset += length
        return value

    def stamp(self):
        seconds = self.read('i', 4)
        return seconds + self.u32()*1e-9

    def header(self):
        stamp = self.stamp()
        return stamp, self.string()


def decode_cloud(data):
    """PointCloud2 -> (stamp, frame, N×3 float64 sensor points, raw point count)."""
    cdr = Cdr(data)
    stamp, frame = cdr.header()
    height, width = cdr.u32(), cdr.u32()
    offsets = {}
    for _ in range(cdr.u32()):
        name = cdr.string()
        offset, datatype, count = cdr.u32(), cdr.u8(), cdr.u32()
        if name in ('x', 'y', 'z'):
            if datatype != FLOAT32 or count != 1:
                raise ValueError('x, y, z must be float32 fields')
            offsets[name] = offset
    if len(offsets) != 3:
        raise ValueError('Point cloud without x, y, z')
    if cdr.u8():
        raise ValueError('Big-endian point data is not supported')
    step, _row = cdr.u32(), cdr.u32()
    length = cdr.u32()
    count = height*width
    if length < count*step or cdr.offset+length > len(data):
        raise ValueError('Truncated point cloud')
    layout = np.dtype(dict(names=['x', 'y', 'z'], formats=['<f4']*3,
        offsets=[offsets[k] for k in 'xyz'], itemsize=step))
    raw = np.frombuffer(data, dtype=layout, count=count, offset=cdr.offset)
    points = np.column_stack((raw['x'], raw['y'], raw['z'])).astype(np.float64)
    return stamp, frame, points, count


def decode_transforms(data):
    cdr = Cdr(data)
    for _ in range(cdr.u32()):
        stamp, parent = cdr.header()
        child = cdr.string()
        values = cdr.doubles(7)
        yield stamp, parent, child, np.array(values[:3]), np.array(values[3:])


def decode_odometry(data):
    cdr = Cdr(data)
    stamp, parent = cdr.header()
    child = cdr.string()
    values = cdr.doubles(7)
    return stamp, parent, child, np.array(values[:3]), np.array(values[3:])


def rotation_matrix(q):
    x, y, z, w = q / np.linalg.norm(q)
    return np.array([
        [1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)],
        [2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w)],
        [2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)]])


def wall_clock(stamp):
    """True for a time read on a clock set to the date, False for one of a simulation
    (seconds since it started)."""
    return stamp >= SIMULATED_BEFORE_S


class Tree:
    """The transforms of one clock."""

    def __init__(self):
        self.static = {}    # child -> (parent, translation, quaternion)
        self.dynamic = {}   # child -> [parent, stamps, translations, quaternions]


class TransformBuffer:
    """Stamped transform tree with interpolation at the scan timestamp.

    One tree per clock (wall_clock): the transforms stamped by a simulator and those
    stamped by a real robot never meet, even under the same frame names on the same
    keys. Mixed, the newest date hid every simulated pose ("pose trop ancienne"), and
    the static transform that arrived last (the height of a lidar, where the odometry
    starts) moved the other robot's cloud. A static transform without a stamp (0)
    belongs to both."""

    def __init__(self, keep_seconds=60.0):
        self.keep = keep_seconds
        self.lock = threading.Lock()
        self.trees = {False: Tree(), True: Tree()}      # by wall_clock(stamp)

    def clear_dynamic(self):
        with self.lock:
            for tree in self.trees.values():
                tree.dynamic.clear()

    def add(self, stamp, parent, child, translation, quaternion, static=False):
        parent, child = parent.lstrip('/'), child.lstrip('/')
        with self.lock:
            if static:
                for tree in self.trees.values() if stamp == 0 else [self.trees[wall_clock(stamp)]]:
                    tree.static[child] = (parent, translation, quaternion)
                return
            dynamic = self.trees[wall_clock(stamp)].dynamic
            entry = dynamic.get(child)
            if entry is None or entry[0] != parent:
                entry = dynamic[child] = [parent, [], [], []]
            stamps = entry[1]
            if stamps and stamp <= stamps[-1]:
                return  # duplicate or out-of-order sample
            stamps.append(stamp)
            entry[2].append(translation)
            entry[3].append(quaternion)
            if stamps[0] < stamp-self.keep:
                cut = bisect_right(stamps, stamp-self.keep)
                del stamps[:cut], entry[2][:cut], entry[3][:cut]

    def latest(self, child, wall=None):
        """Stamp of the newest pose of `child` on the clock `wall` (wall_clock), None if
        it has none. Without `wall` (no scan yet says which clock is the robot's): on
        the only clock that has a pose of it, None when both have."""
        with self.lock:
            found = []
            for tree in self.trees.values() if wall is None else [self.trees[wall]]:
                entry = tree.dynamic.get(child.lstrip('/'))
                if entry and entry[1]:
                    found.append(entry[1][-1])
            return found[0] if len(found) == 1 else None

    def edge(self, child, stamp):
        """(parent, R, t) mapping child coordinates into its parent, or None at a root."""
        tree = self.trees[wall_clock(stamp)]
        if child in tree.dynamic:
            parent, stamps, translations, quaternions = tree.dynamic[child]
            if not stamps or stamp > stamps[-1]:
                raise TransformUnavailable(f'{parent} → {child} : pose attendue à t={stamp:.3f}')
            if stamp < stamps[0]:
                raise TransformUnavailable(f'{parent} → {child} : pose trop ancienne')
            high = bisect_right(stamps, stamp)
            low = high-1
            if high == len(stamps):
                return parent, rotation_matrix(quaternions[low]), translations[low]
            weight = (stamp-stamps[low])/(stamps[high]-stamps[low])
            first, second = quaternions[low], quaternions[high]
            if first @ second < 0:
                second = -second
            # Normalised linear interpolation: the poses are a few ms apart.
            quaternion = first*(1-weight)+second*weight
            translation = translations[low]*(1-weight)+translations[high]*weight
            return parent, rotation_matrix(quaternion), translation
        if child in tree.static:
            parent, translation, quaternion = tree.static[child]
            return parent, rotation_matrix(quaternion), translation
        return None

    def chain(self, frame, stamp):
        """Transform from `frame` to the root of its tree, and every frame on the way."""
        rotation, translation, seen = np.eye(3), np.zeros(3), {frame: (np.eye(3), np.zeros(3))}
        for _ in range(64):
            edge = self.edge(frame, stamp)
            if edge is None:
                return seen
            frame, r, t = edge
            rotation, translation = r @ rotation, r @ translation + t
            seen[frame] = (rotation, translation)
        raise TransformUnavailable('Boucle dans l’arbre des transformations')

    def lookup(self, target, source, stamp):
        """Rotation and translation mapping `source` coordinates into `target`."""
        target, source = target.lstrip('/'), source.lstrip('/')
        with self.lock:
            from_source = self.chain(source, stamp)
            if target in from_source:
                return from_source[target]
            from_target = self.chain(target, stamp)
        for frame, (rs, ts) in from_source.items():
            if frame in from_target:
                rt, tt = from_target[frame]
                return rt.T @ rs, rt.T @ (ts-tt)
        raise TransformUnavailable(f'Aucun lien entre {target} et {source}')


class ZenohCamera:
    """The colour camera of a robot over Zenoh: subscribed to its images and their
    calibration only while somebody watches (`camera.wanted()`), or always with `keep`.
    The images are decoded here; perception/camera.py does the rest."""

    def __init__(self, session, image_key, info_key, camera, keep=False, accept=None):
        self.session = session
        self.keys = (image_key, info_key)
        self.camera = camera
        self.keep = keep
        self.accept = accept        # accept(stamp): False for an image of another robot under the same key
        self.subscribers = []
        self.running = True
        if keep:
            self.check()
        threading.Thread(target=self.watch, daemon=True).start()

    def watch(self):
        while self.running:
            time.sleep(CAMERA_CHECK_PERIOD_S)
            self.check()

    def check(self):
        wanted = self.keep or self.camera.wanted()
        if wanted and not self.subscribers:
            image_key, info_key = self.keys
            self.subscribers = [self.session.declare_subscriber(image_key, self.on_image),
                                self.session.declare_subscriber(info_key, self.on_info)]
            self.camera.receiving = True
        if not wanted and self.subscribers:
            self.stop()

    def stop(self):
        for subscriber in self.subscribers:
            subscriber.undeclare()
        self.subscribers = []
        self.camera.receiving = False
        self.camera.stopped()

    def on_image(self, sample):
        try:
            decoded = decode_image(Cdr, sample.payload.to_bytes())
        except Exception:
            return
        if decoded and (self.accept is None or self.accept(decoded[0])):
            self.camera.on_image(*decoded)

    def on_info(self, sample):
        try:
            self.camera.on_info(decode_info(Cdr, sample.payload.to_bytes()))
        except Exception:
            pass

    def close(self):
        self.running = False


class ZenohSource:
    """Subscribes to one robot's keys and feeds its worker. Publishes nothing,
    except velocity commands when the robot declares a `cmd_vel_topic`."""

    def __init__(self, config, worker):
        import zenoh
        self.worker = worker
        self.config = config
        self.pose_wall = None
        self.twin_wall = None       # when a pose of another clock last came under its own keys
        self.alone = bool(config.get('cmd_vel_alone'))
        self.held = False           # what the log last said about it (tell)
        self.buffer = TransformBuffer()
        self.last_stamp = None
        self.wall = None            # the clock of its scans (wall_clock), None before the first
        settings = zenoh.Config()
        settings.insert_json5('mode', '"client"')
        # One router, or several to try: on a network whose routers are linked, any
        # of them gives the robot, and addresses handed out by DHCP move.
        endpoints = config['endpoint'] if isinstance(config['endpoint'], list) else [config['endpoint']]
        settings.insert_json5('connect/endpoints', json.dumps(endpoints))
        settings.insert_json5('scouting/multicast/enabled', 'false')
        self.session = zenoh.open(settings)
        prefix = config.get('key_prefix', '').strip('/')
        # A topic written with a leading slash ("/tf_static") is shared by the whole
        # fleet: it is not looked up under the robot's own prefix.
        key = lambda name: name.strip('/') if name.startswith('/') or not prefix else f'{prefix}/{name}'
        handlers = [(config.get('topic', 'point_cloud'), self.cloud),
                    (config.get('tf_topic', 'tf'), self.transforms)]
        if config.get('odom_topic', 'odom'):
            handlers.append((config.get('odom_topic', 'odom'), self.odometry))
        if config.get('reset_topic'):
            # std_msgs/UInt32 counting the resets of the odometry: after one, the
            # map drawn so far is no longer in the same frame.
            handlers.append((config['reset_topic'], lambda data: worker.reset(struct.unpack_from('<I', data, 4)[0])))
        self.subscribers = [self.session.declare_subscriber(key(name), self.guard(handler))
                            for name, handler in handlers]
        topic = config.get('cmd_vel_topic')
        self.camera = None
        self.camera_link = None
        if config.get('camera') and config.get('camera_topic', 'rgb'):
            # No calibration file: the camera pose is read from the robot's transform tree.
            self.camera = Camera(lookup=self.buffer.lookup)
            image_key = key(config.get('camera_topic', 'rgb'))
            info_key = key(config.get('camera_info_topic', 'camera_info'))
            keep = bool(config.get('camera_keep', False))
            self.camera_link = ZenohCamera(self.session, image_key, info_key, self.camera, keep, self.own_clock)
        self.command_key = key(topic) if topic else None
        self.publisher = self.session.declare_publisher(self.command_key) if topic else None
        self.can_command = self.publisher is not None
        # /tf_static is latched (transient local): it was published once, before
        # this viewer connected. Only a subscriber asking for the history gets it.
        import zenoh.ext
        self.subscribers.append(zenoh.ext.declare_advanced_subscriber(
            self.session, key(config.get('tf_static_topic', 'tf_static')),
            self.guard(self.static_transforms),
            history=zenoh.ext.HistoryConfig(detect_late_publishers=True),
            subscriber_detection=True))

    def guard(self, handler):
        def callback(sample):
            try:
                handler(sample.payload.to_bytes())
            except Exception as error:  # a malformed sample must not stop the stream
                self.worker.fail('processing_errors', f'Zenoh : {error}')
        return callback

    def cloud(self, data):
        stamp, frame, points, count = decode_cloud(data)
        if self.last_stamp is not None and stamp < self.last_stamp-1.0:
            # Simulated time went backwards: the simulation restarted, so the
            # previous map and poses no longer describe the same world.
            self.buffer.clear_dynamic()
            self.worker.restart()
        self.last_stamp = stamp
        self.wall = wall_clock(stamp)
        self.worker.receive(Scan(stamp, stamp, frame, points, count))

    def own_clock(self, stamp):
        """False for a time read on another clock than the scans': it comes from another
        robot that publishes under the same key."""
        return self.wall is None or wall_clock(stamp) == self.wall

    def heard(self, stamp):
        """A pose came under the robot's own keys: its own, or — read on another clock —
        that of the robot of the same name, whose base driver is therefore running."""
        if self.own_clock(stamp):               # another robot's poses do not keep this one's fresh
            self.pose_wall = time.monotonic()
        else:
            self.twin_wall = time.monotonic()

    def transforms(self, data):
        for sample in decode_transforms(data):
            self.buffer.add(*sample)
            self.heard(sample[0])

    def static_transforms(self, data):
        for sample in decode_transforms(data):
            self.buffer.add(*sample, static=True)

    def odometry(self, data):
        # Same pose as the odom → base TF; keeps the stream usable without /tf.
        sample = decode_odometry(data)
        self.buffer.add(*sample)
        self.heard(sample[0])

    def latest_pose(self):
        """(x, y, z, yaw, stamp, seconds since it arrived) of the base in the common
        frame, from the newest odometry; None before the first one."""
        stamp = self.buffer.latest(self.config['base_frame'], self.wall)
        if stamp is None or self.pose_wall is None:
            return None
        try:
            rotation, position = self.buffer.lookup(self.config['frame'], self.config['base_frame'], stamp)
        except TransformUnavailable:
            return None
        return (*self.worker.aligned_pose(rotation, position), stamp, time.monotonic()-self.pose_wall)

    def withheld(self, now=None):
        """Why no motion is sent to this robot for now, None when it can be driven
        (`"cmd_vel_alone": true`; a robot without it is always driven).
        'shared': the robot of the same name was heard less than TWIN_QUIET_S ago — its
        base driver runs, and listens to the same command key.
        'unknown': nothing says it does not — the clock of this robot is not known before
        its first scan, or its own poses, which come under the keys the other one would
        be heard on, do not arrive."""
        if not self.alone:
            return None
        now = time.monotonic() if now is None else now
        if self.wall is None or self.pose_wall is None or now-self.pose_wall > OWN_POSE_FRESH_S:
            return 'unknown'
        shared = self.twin_wall is not None and now-self.twin_wall < TWIN_QUIET_S
        self.tell(shared)
        return 'shared' if shared else None

    def tell(self, held):
        """One line in the log each time the other robot comes or goes."""
        if held != self.held:
            self.held = held
            name, key = self.config.get('id', ''), self.command_key
            print(f'{name} : commandes retenues — un robot du même nom est en marche, il écoute aussi {key}' if held
                  else f'{name} : commandes ouvertes — plus de robot du même nom en marche', flush=True)

    def command(self, linear, angular):
        """geometry_msgs/Twist: forward speed (m/s) and yaw rate (rad/s, positive to the left).
        While its commands are withheld only a stop goes out: it ends the motion under
        way, and is harmless to whoever else listens."""
        if self.publisher is None:
            raise RuntimeError('Ce robot est en lecture seule')
        if (linear or angular) and self.withheld():
            linear = angular = 0.0
        self.publisher.put(b'\x00\x01\x00\x00'+struct.pack('<6d', linear, 0, 0, 0, 0, angular))

    def lookup(self, target, source, stamp):
        return self.buffer.lookup(target, source, stamp)

    def close(self):
        if self.camera:
            self.camera_link.close()
            self.camera.close()
        self.session.close()
