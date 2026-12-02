"""A robot's colour camera: what it sees, and the map painted with it.

Images are large (a 1280×720 frame is 2.7 MB, several per second), so they are
only received while somebody wants them: `want()` is called by every request
for the picture or for the coloured map, and the subscription is dropped after
`IDLE_S` seconds without any. Nothing is ever published.

Fusion with the map: each LiDAR scan processed while the camera is on is
projected into the image taken closest to it (pinhole model of the robot's
`camera_info`, camera pose from the transform tree). Every point that lands in
the picture takes the colour of its pixel; the map keeps one coloured point per
5 cm voxel, from the nearest view it had of it.
"""
from collections import deque
import threading
import time
import numpy as np

IDLE_S = 15.0        # seconds without a request before the images are no longer received
VOXEL_M = 0.05
MAX_GAP_S = 0.12     # sensor time allowed between a scan and the image that colours it


def decode_image(cdr_class, data):
    """sensor_msgs/Image → (stamp, frame, H×W×3 uint8 view) for rgb8 / bgr8 images, else None."""
    cdr = cdr_class(data)
    stamp, frame = cdr.header()
    height, width = cdr.u32(), cdr.u32()
    encoding = cdr.string()
    cdr.u8()                                  # is_bigendian
    step, size = cdr.u32(), cdr.u32()
    if encoding not in ('rgb8', 'bgr8') or step != 3*width or size != step*height:
        return None
    image = np.frombuffer(data, dtype=np.uint8, count=size, offset=cdr.offset).reshape(height, width, 3)
    return stamp, frame, image[:, :, ::-1] if encoding == 'bgr8' else image


def decode_info(cdr_class, data):
    """sensor_msgs/CameraInfo → (frame, width, height, fx, fy, cx, cy)."""
    cdr = cdr_class(data)
    _, frame = cdr.header()
    height, width = cdr.u32(), cdr.u32()
    cdr.string()                              # distortion model
    cdr.doubles(cdr.u32())                    # distortion coefficients: the simulator has none
    k = cdr.doubles(9)
    return frame, width, height, k[0], k[4], k[2], k[5]


def project(points, rotation, translation, intrinsics, size):
    """Pixels of 3D points seen by a pinhole camera.

    points: N×3 in some frame; rotation, translation: that frame → optical frame
    (z forward, x right, y down). Returns (indices of the points in the picture,
    their integer pixel columns, rows)."""
    fx, fy, cx, cy = intrinsics
    width, height = size
    optical = points @ rotation.T+translation
    ahead = np.flatnonzero(optical[:, 2] > 0.3)
    z = optical[ahead, 2]
    u = np.floor(fx*optical[ahead, 0]/z+cx).astype(np.int64)
    v = np.floor(fy*optical[ahead, 1]/z+cy).astype(np.int64)
    inside = (u >= 0) & (u < width) & (v >= 0) & (v < height)
    return ahead[inside], u[inside], v[inside]


class ColourMap:
    """One coloured point per voxel, from the closest view of it."""

    def __init__(self, voxel=VOXEL_M):
        self.voxel = voxel
        self.clear()

    def clear(self):
        self.index = {}
        self.rows = np.empty((4096, 4), dtype=np.float32)     # x, y, z, packed colour
        self.range = np.empty(4096, dtype=np.float32)
        self.count = 0
        self.version = 0

    def add(self, points, colours, distance):
        """points N×3 (map frame), colours N×3 uint8, distance N (to the camera)."""
        values = (colours[:, 0].astype(np.float32)*65536 + colours[:, 1].astype(np.float32)*256
                  + colours[:, 2].astype(np.float32))
        self.add_values(points, values, distance)

    def add_values(self, points, values, distance):
        """Keep a scalar attribute (packed RGB or a semantic class ID) per voxel."""
        if not len(points):
            return
        cells = np.floor(points/self.voxel).astype(np.int64)
        keys = (cells[:, 0]+(1 << 20) << 42) | (cells[:, 1]+(1 << 20) << 21) | (cells[:, 2]+(1 << 20))
        order = np.lexsort((distance, keys))                   # nearest first inside each voxel
        first = order[np.r_[True, keys[order][1:] != keys[order][:-1]]]
        for key, point, colour, near in zip(keys[first].tolist(), points[first], values[first].tolist(), distance[first].tolist()):
            row = self.index.get(key)
            if row is None:
                if self.count == len(self.rows):
                    self.rows = np.concatenate((self.rows, np.empty_like(self.rows)))
                    self.range = np.concatenate((self.range, np.empty_like(self.range)))
                row = self.index[key] = self.count
                self.count += 1
                self.rows[row, :3] = point
            elif near >= self.range[row]:
                continue
            self.rows[row, 3] = colour
            self.range[row] = near
        self.version += 1

    def tobytes(self):
        return self.rows[:self.count].tobytes()


class Camera:
    """Camera of one robot received over Zenoh. `lookup(target, source, stamp)` is
    the robot's transform tree."""

    def __init__(self, session, image_key, info_key, lookup, cdr_class, keep=False):
        self.session, self.keys, self.lookup, self.cdr = session, (image_key, info_key), lookup, cdr_class
        self.keep = keep                     # always receive, even when nobody watches
        self.lock = threading.Lock()
        self.subscribers = []
        self.wanted_at = None
        self.frames = deque(maxlen=6)        # (stamp, frame name, image), newest last
        self.info = None                     # (frame, width, height, fx, fy, cx, cy)
        self.received_at = None
        self.mount = None                    # (rotation, translation) LiDAR → optical, found once
        self.colours = ColourMap()
        self.semantic = None
        self.semantic_until = 0.0
        self.semantic_pair = None
        self.semantic_request_lock = threading.Lock()
        self.running = True
        threading.Thread(target=self.watch, daemon=True).start()
        if keep:
            self.want()

    # --- Reception on demand ----------------------------------------------
    def want(self):
        """Somebody is looking: receive the images (again) for a while."""
        with self.lock:
            self.wanted_at = time.monotonic()
            if not self.subscribers:
                self.subscribers = [self.session.declare_subscriber(self.keys[0], self.on_image),
                                    self.session.declare_subscriber(self.keys[1], self.on_info)]

    def watch(self):
        while self.running:
            time.sleep(2.0)
            with self.lock:
                idle = self.wanted_at is None or time.monotonic()-self.wanted_at > IDLE_S
                if self.subscribers and idle and not self.keep:
                    for subscriber in self.subscribers:
                        subscriber.undeclare()
                    self.subscribers = []
                    self.frames.clear()

    def on_image(self, sample):
        try:
            decoded = decode_image(self.cdr, sample.payload.to_bytes())
        except Exception:
            return
        if decoded:
            with self.lock:
                if self.frames and decoded[0] < self.frames[-1][0]-1.0:
                    self.frames.clear()          # the simulator's clock started over:
                    self.mount = None            # its robots may have been rebuilt too
                    self.semantic = self.semantic_pair = None
                self.frames.append(decoded)
                self.received_at = time.monotonic()

    def on_info(self, sample):
        try:
            self.info = decode_info(self.cdr, sample.payload.to_bytes())
        except Exception:
            pass

    # --- For the viewer -----------------------------------------------------
    def status(self):
        with self.lock:
            live = self.received_at is not None and time.monotonic()-self.received_at < 3.0
            size = self.frames[-1][2].shape[:2] if self.frames else (0, 0)
            return dict(supported=True, watching=bool(self.subscribers), live=live and bool(self.frames),
                        width=int(size[1]), height=int(size[0]), calibrated=self.info is not None,
                        coloured=self.colours.count, version=self.colours.version)

    def preview(self, width=640):
        """Latest picture, shrunk by a whole factor: (width, height, stamp, RGB bytes) or None."""
        self.want()
        with self.lock:
            if not self.frames:
                return None
            stamp, _, image = self.frames[-1]
        step = max(1, int(np.ceil(image.shape[1]/width)))
        small = np.ascontiguousarray(image[::step, ::step])
        return small.shape[1], small.shape[0], stamp, small.tobytes()

    def cloud(self):
        """Coloured points of the map: N×4 float32 (x, y, z, red×65536+green×256+blue)."""
        self.want()
        with self.lock:
            return self.colours.tobytes(), self.colours.version

    # --- Fusion with the map ------------------------------------------------
    def paint(self, sensor, world, frame, stamp):
        """Colour the points of one scan (`sensor`: in the LiDAR frame `frame`,
        `world`: the same points in the map) with the image closest in time."""
        with self.lock:
            if not self.frames or self.info is None:
                return 0
            matched = min(self.frames, key=lambda item: abs(item[0]-stamp))
            view = self.semantic
            info = self.info
        taken, optical, image = matched
        if abs(taken-stamp) > MAX_GAP_S:
            return 0
        if self.mount is None:
            # LiDAR → camera: fixed on the robot, read once from its transform tree.
            self.mount = self.lookup(optical, frame, stamp)
        info_frame, width, height, fx, fy, cx, cy = info
        if image.shape[1] != width or image.shape[0] != height:
            return 0
        rotation, translation = self.mount
        index, u, v = project(sensor, rotation, np.asarray(translation), (fx, fy, cx, cy), (width, height))
        if not len(index):
            return 0
        distance = np.linalg.norm(sensor[index] @ rotation.T+translation, axis=1).astype(np.float32)
        with self.lock:
            points = world[index]
            self.colours.add(points, image[v, u], distance)
            if (info_frame == optical and view is not None and self.semantic is view
                    and time.monotonic() < self.semantic_until):
                self.semantic_pair = matched, points, u, v, distance
        return len(index)

    def semantic_result(self, since):
        """One inference request from a visible semantic tab; ordinary camera reads never call this."""
        from perception.semantic import SemanticView
        self.want()
        if not self.semantic_request_lock.acquire(blocking=False):
            return dict(status='Prédiction en cours…'), b''
        try:
            with self.lock:
                now = time.monotonic()
                if self.semantic is None:
                    self.semantic = SemanticView()
                view = self.semantic
                pair = self.semantic_pair if now < self.semantic_until else None
                self.semantic_pair = None
                self.semantic_until = now + 4
                if not self.frames or self.received_at is None or now - self.received_at > 3:
                    reset = bool(since) and not str(since).startswith(view.generation + '-')
                    return dict(status='En attente du flux RGB…', reset=reset), b''
                frame = pair[0] if pair is not None else self.frames[-1]
            result = view.render(frame, pair, since)
            with self.lock:
                if self.semantic is not view or not self.running:
                    return dict(status='Carte réinitialisée…', reset=True), b''
            return result
        finally:
            self.semantic_request_lock.release()

    def clear(self):
        with self.lock:
            self.semantic = self.semantic_pair = None
            self.colours.clear()
            self.mount = None

    def close(self):
        self.running = False
