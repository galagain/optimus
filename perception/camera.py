"""A robot's colour camera: what it sees, and the map painted with it.

Images are large (a 1280×720 JPEG of the Patrol is 100 to 200 kB, up to 25 a second), so
they are only received while somebody wants them: `want()` is called by every request for
the picture, for the coloured map or for the semantic view, and the transport
(sources/ros_source.py) drops its subscriptions after `IDLE_S` seconds without any.
Nothing is ever published.

An image stays as the camera sent it (JPEG) until its pixels are needed: decoding one
takes about 10 ms on the Orin, and of the 20 received each second the semantic view
looks at one.

Fusion with the map: each LiDAR scan processed while the camera is on is projected into
the image taken closest to it (the robot's `camera_info`: pinhole and plumb-bob lens
model; camera pose from the robot's LiDAR-camera calibration file). Every point that
lands in the picture takes the colour of its pixel, or its semantic class; the map keeps
one such point per 5 cm voxel, from the nearest view it had of it.

Two transports call `on_image` and `on_info`:
- Zenoh (sources/zenoh_source.py, the Isaac simulation): raw images, decoded here by
  `decode_image`; the camera pose is read once from the robot's transform tree;
- ROS 2 (sources/ros_source.py, the Patrol): JPEG images. Nobody publishes the Patrol's
  camera frames: the pose comes from its LiDAR-camera calibration file (`load_mount`).
"""
from collections import deque
import threading
import time

import numpy as np

IDLE_S = 15.0            # seconds without a request before the images are no longer received
VOXEL_M = 0.05
MAX_GAP_S = 0.12         # sensor time allowed between a scan and the image that colours it
# A scan is processed a few tenths of a second after it was taken (its pose must arrive
# first), and the Axis send up to 25 images a second: 40 images are 1.6 s of them.
FRAMES_KEPT = 40
LIVE_S = 3.0             # a camera whose last image is older than this is not live
SEMANTIC_HOLD_S = 8.0    # after a semantic request, the scans are matched to images this long
MIN_DEPTH_M = 0.3        # points closer than this to the lens are not projected
CLOCK_RESTART_S = 1.0    # an image this much older than the previous one: the clock restarted
# The lens model is followed up to this squared radius (normalised image) at most;
# 9 is 71.6 degrees off the axis, more than any lens this model describes.
MAX_RADIUS2 = 9.0
RADIUS2_STEP = 0.01
PLUMB_BOB_COEFFICIENTS = 5      # k1, k2, p1, p2, k3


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
    """sensor_msgs/CameraInfo → (frame, width, height, fx, fy, cx, cy, distortion), the
    distortion being the five plumb-bob coefficients, or None for a lens without any
    (the simulator's)."""
    cdr = cdr_class(data)
    _, frame = cdr.header()
    height, width = cdr.u32(), cdr.u32()
    model = cdr.string()
    coefficients = cdr.doubles(cdr.u32())
    k = cdr.doubles(9)
    distortion = None
    plumb_bob = model == 'plumb_bob' and len(coefficients) == PLUMB_BOB_COEFFICIENTS
    if plumb_bob and any(value != 0.0 for value in coefficients):
        distortion = tuple(float(value) for value in coefficients)
    return frame, width, height, k[0], k[4], k[2], k[5], distortion


def pixels(image):
    """H×W×3 uint8 RGB pixels of an image: itself when it is already an array, decoded
    when it is the JPEG the camera sent."""
    if isinstance(image, np.ndarray):
        return image
    import cv2      # only where a JPEG is decoded: the demos run without OpenCV
    encoded = np.frombuffer(image, dtype=np.uint8)
    bgr = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
    if bgr is None:
        raise ValueError('image illisible (JPEG attendu)')
    return bgr[:, :, ::-1]


def load_mount(path):
    """LiDAR → camera pose of a calibration file (tools/calibration/
    calibrate_lidar_camera.py): (LiDAR frame name, rotation 3×3, translation 3).
    A point p of the LiDAR frame is at rotation @ p + translation in the optical frame."""
    import yaml
    with open(path) as file:
        calibration = yaml.safe_load(file)
    transform = np.array(calibration['T_camera_lidar']['matrix'], dtype=np.float64)
    if transform.shape != (4, 4):
        raise ValueError(f'{path} : T_camera_lidar.matrix doit être 4×4')
    rotation = transform[:3, :3]
    translation = transform[:3, 3]
    return calibration['lidar_frame'], rotation, translation


def widest_radius2(distortion):
    """Squared radius (normalised image) up to which the lens model keeps the points in
    order. Farther out, a polynomial with a negative k1 (a wide lens, as the Axis) folds
    back, and would put points from outside the field of view inside the picture."""
    k1, k2, _, _, k3 = distortion
    radius2 = np.arange(0.0, MAX_RADIUS2, RADIUS2_STEP)
    # derivative of r·(1 + k1·r² + k2·r⁴ + k3·r⁶) with respect to r
    slope = 1 + radius2*(3*k1 + radius2*(5*k2 + radius2*7*k3))
    folded = np.flatnonzero(slope <= 0)
    if len(folded) == 0:
        return MAX_RADIUS2
    return float(radius2[folded[0]])


def distort(x, y, distortion):
    """Where a plumb-bob lens puts the ideal normalised image point (x, y)."""
    k1, k2, p1, p2, k3 = distortion
    radius2 = x*x + y*y
    radial = 1 + radius2*(k1 + radius2*(k2 + radius2*k3))
    x_lens = x*radial + 2*p1*x*y + p2*(radius2 + 2*x*x)
    y_lens = y*radial + p1*(radius2 + 2*y*y) + 2*p2*x*y
    return x_lens, y_lens


def project(points, rotation, translation, intrinsics, size, distortion=None):
    """Pixels of 3D points seen by a camera.

    points: N×3 in some frame; rotation, translation: that frame → optical frame
    (z forward, x right, y down). distortion: k1, k2, p1, p2, k3 of the lens, or None
    for a pinhole. Returns (indices of the points in the picture, their integer pixel
    columns, rows)."""
    fx, fy, cx, cy = intrinsics
    width, height = size
    optical = points @ rotation.T+translation
    ahead = np.flatnonzero(optical[:, 2] > MIN_DEPTH_M)
    z = optical[ahead, 2]
    x = optical[ahead, 0]/z
    y = optical[ahead, 1]/z
    if distortion is not None:
        in_model = x*x + y*y < widest_radius2(distortion)
        ahead, x, y = ahead[in_model], x[in_model], y[in_model]
        x, y = distort(x, y, distortion)
    u = np.floor(fx*x+cx).astype(np.int64)
    v = np.floor(fy*y+cy).astype(np.int64)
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
    """Camera of one robot. Its transport calls `on_image` and `on_info` while `wanted()`
    is true, and sets `receiving`.

    lidar_frame, mount: the frame of the scans the calibration was made for, and
    (rotation, translation) from that frame to the camera's optical frame.
    Without them, `lookup(target, source, stamp)` (the robot's transform tree) gives the
    mount at the first scan, for the frame of that scan.
    image_delay_s: how long before its time stamp an image was taken. The Patrol stamps
    an image when it arrives on the computer, after the camera's encoder and the video
    relay; 0 until that delay has been measured."""

    def __init__(self, lidar_frame=None, mount=None, image_delay_s=0.0, lookup=None):
        self.lidar_frame = lidar_frame
        self.mount = mount
        self.lookup = lookup
        self.image_delay_s = image_delay_s
        self.lock = threading.Lock()
        self.receiving = False               # the transport is subscribed to the images
        self.wanted_at = None                # last request of any kind (monotonic time)
        self.colours_wanted_at = None        # last request for the coloured map
        self.frames = deque(maxlen=FRAMES_KEPT)   # (stamp, frame name, image), newest last
        self.info = None      # (frame, width, height, fx, fy, cx, cy, distortion or None)
        self.received_at = None
        self.problem = None                  # why the last scan took nothing from the camera
        self.colours = ColourMap()
        self.semantic = None
        self.semantic_until = 0.0
        self.semantic_pair = None
        self.semantic_request_lock = threading.Lock()
        self.running = True

    # --- Reception on demand ----------------------------------------------
    def want(self):
        """Somebody is looking: receive the images (again) for a while."""
        with self.lock:
            self.wanted_at = time.monotonic()

    def wanted(self):
        """True while the transport should receive the images."""
        with self.lock:
            return self.running and self.asked_within(self.wanted_at, IDLE_S)

    def asked_within(self, asked_at, duration_s):
        if asked_at is None:
            return False
        return time.monotonic() - asked_at <= duration_s

    def on_image(self, stamp, frame, image):
        """One image: its time in seconds, the name of its optical frame, and either its
        JPEG bytes or its pixels (H×W×3 uint8 RGB)."""
        with self.lock:
            if self.frames and stamp < self.frames[-1][0] - CLOCK_RESTART_S:
                self.frames.clear()          # the robot's clock started over
                self.semantic = self.semantic_pair = None
                if self.lookup is not None:
                    self.mount = None        # a simulator may have rebuilt its robots too
            self.frames.append((stamp, frame, image))
            self.received_at = time.monotonic()

    def on_info(self, info):
        """The calibration that comes with the images, or None when the camera has none."""
        self.info = info

    def stopped(self):
        """The transport no longer receives: the images kept are of no use any more."""
        with self.lock:
            self.frames.clear()

    # --- For the viewer -----------------------------------------------------
    def status(self):
        with self.lock:
            live = self.asked_within(self.received_at, LIVE_S) and bool(self.frames)
            width, height = (self.info[1], self.info[2]) if self.info else (0, 0)
            return dict(supported=True, watching=self.receiving, live=live,
                        width=int(width), height=int(height), calibrated=self.info is not None,
                        coloured=self.colours.count, version=self.colours.version)

    def preview(self, width=640):
        """Latest picture, shrunk by a whole factor: (width, height, stamp, RGB bytes) or None."""
        self.want()
        with self.lock:
            if not self.frames:
                return None
            stamp, _, image = self.frames[-1]
        image = pixels(image)
        step = max(1, int(np.ceil(image.shape[1]/width)))
        small = np.ascontiguousarray(image[::step, ::step])
        return small.shape[1], small.shape[0], stamp, small.tobytes()

    def cloud(self):
        """Coloured points of the map: N×4 float32 (x, y, z, red×65536+green×256+blue)."""
        self.want()
        with self.lock:
            self.colours_wanted_at = time.monotonic()
            return self.colours.tobytes(), self.colours.version

    # --- Fusion with the map ------------------------------------------------
    def closest_image(self, stamp):
        """The image taken closest to a scan, or None with the reason in `problem`."""
        if not self.frames:
            self.problem = 'Aucune image reçue'
            return None
        if self.info is None:
            self.problem = 'Caméra sans calibration (camera_info)'
            return None
        delay_s = self.image_delay_s
        matched = min(self.frames, key=lambda item: abs(item[0] - delay_s - stamp))
        gap_s = abs(matched[0] - delay_s - stamp)
        if gap_s > MAX_GAP_S:
            self.problem = f'Image la plus proche à {gap_s*1000:.0f} ms du scan'
            return None
        return matched

    def paint(self, sensor, world, frame, stamp):
        """Give the points of one scan (`sensor`: in the LiDAR frame `frame`, `world`: the
        same points in the map) to the image closest in time: their pixels for the
        semantic view, and their colours while the coloured map is asked for.
        Returns the number of points that land in the picture."""
        if self.lidar_frame is not None and frame != self.lidar_frame:
            expected = self.lidar_frame
            self.problem = f'Nuage en « {frame} », calibration faite pour « {expected} »'
            return 0
        with self.lock:
            matched = self.closest_image(stamp)
            view = self.semantic
            info = self.info
            colours_wanted = self.asked_within(self.colours_wanted_at, IDLE_S)
        if matched is None:
            return 0
        if self.mount is None:
            # LiDAR → camera: fixed on the robot, read once from its transform tree.
            optical = matched[1]
            self.mount = self.lookup(optical, frame, stamp)
        index, u, v, distance = self.in_picture(sensor, info)
        if not len(index):
            self.problem = 'Aucun point du scan dans le champ de la caméra'
            return 0
        _, optical, image = matched
        size = (info[1], info[2])
        colours = None
        # A JPEG is only decoded for its colours; pixels already there are checked as well.
        if colours_wanted or isinstance(image, np.ndarray):
            colours = self.colours_at(image, u, v, size)
            if colours is None:
                return 0
        points = world[index]
        with self.lock:
            if colours_wanted:
                self.colours.add(points, colours, distance)
            self.keep_pair(matched, view, info[0] == optical, (points, u, v, distance, size))
        return len(index)

    def in_picture(self, sensor, info):
        """The points of a scan (LiDAR frame) that the camera sees: (their indices, pixel
        columns, pixel rows, distances to the camera in metres)."""
        _, width, height, fx, fy, cx, cy, distortion = info
        rotation, translation = self.mount
        translation = np.asarray(translation)
        index, u, v = project(sensor, rotation, translation, (fx, fy, cx, cy),
                              (width, height), distortion)
        in_camera = sensor[index] @ rotation.T + translation
        distance = np.linalg.norm(in_camera, axis=1).astype(np.float32)
        return index, u, v, distance

    def colours_at(self, image, u, v, size):
        """Colours of the pixels (u, v) of an image, or None when the image is not of the
        size the calibration was made for."""
        image = pixels(image)
        if (image.shape[1], image.shape[0]) != size:
            self.problem = (f'Image {image.shape[1]}×{image.shape[0]}, calibration faite '
                            f'pour {size[0]}×{size[1]}')
            return None
        return image[v, u]

    def keep_pair(self, matched, view, same_frame, projected):
        """Remember the scan just projected for the next semantic request, if one was
        made lately and nothing was reset meanwhile. Called with the lock held."""
        if not same_frame:
            self.problem = 'camera_info et image ne nomment pas le même repère'
            return
        self.problem = None
        if view is None or self.semantic is not view:
            return
        if time.monotonic() >= self.semantic_until:
            return
        self.semantic_pair = (matched, *projected)

    def semantic_result(self, since):
        """One inference request from a visible semantic tab; ordinary camera reads never
        call this. Returns (information for the page, cloud bytes): the cloud is N×4
        float32 (x, y, z, class), empty when the page already has revision `since`."""
        self.want()
        if not self.semantic_request_lock.acquire(blocking=False):
            return dict(status='Prédiction en cours…'), b''
        try:
            return self.semantic_answer(since)
        finally:
            self.semantic_request_lock.release()

    def semantic_answer(self, since):
        from perception.semantic import SemanticView
        with self.lock:
            now = time.monotonic()
            if self.semantic is None:
                self.semantic = SemanticView()
            view = self.semantic
            pair = self.semantic_pair if now < self.semantic_until else None
            self.semantic_pair = None
            self.semantic_until = now + SEMANTIC_HOLD_S
            if not self.frames or not self.asked_within(self.received_at, LIVE_S):
                reset = bool(since) and not str(since).startswith(view.generation + '-')
                return dict(status='En attente des images de la caméra…', reset=reset), b''
            frame = pair[0] if pair is not None else self.frames[-1]
            problem = self.problem
        information, cloud = view.render(frame, pair, since)
        with self.lock:
            if self.semantic is not view or not self.running:
                return dict(status='Carte réinitialisée…', reset=True), b''
        if information['count'] == 0 and problem:
            information['status'] = problem      # why no point has a class yet
        return information, cloud

    def clear(self):
        with self.lock:
            self.semantic = self.semantic_pair = None
            self.colours.clear()
            if self.lookup is not None:
                self.mount = None            # read again from the transform tree

    def close(self):
        self.running = False
