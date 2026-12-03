"""Typed interface to the local C++ angular kernel and spatial vote cache."""
import ctypes
import os
from pathlib import Path
import time
import numpy as np

# Read by libgomp when native.so loads it. By default the OpenMP threads of cache_update
# spin between two scans: 15.5 s of CPU for 4.1 s of work on 200 scans, the same scans in
# the same time with 5.3 s once they sleep instead (3 Dec 2026). On a robot's computer the
# other programs need those cores.
os.environ.setdefault('OMP_WAIT_POLICY', 'PASSIVE')
LIB = ctypes.CDLL(str(Path(__file__).with_name('native.so')))
DOUBLE = np.ctypeslib.ndpointer(dtype=np.float64, flags='C_CONTIGUOUS')
INT64 = np.ctypeslib.ndpointer(dtype=np.int64, flags='C_CONTIGUOUS')
UINT64 = np.ctypeslib.ndpointer(dtype=np.uint64, flags='C_CONTIGUOUS')
UINT8 = np.ctypeslib.ndpointer(dtype=np.uint8, flags='C_CONTIGUOUS')
FLOAT = np.ctypeslib.ndpointer(dtype=np.float32, flags='C_CONTIGUOUS')
# Height slices of the elevation columns, metres above the ground (native.cpp,
# kSliceEdges). In a row of `columns`: SLICE_STAY_FIELD holds the slices (bit k for slice
# k) where something stays, SLICE_LIVE_FIELD those where something stands now, and
# SLICE_AGE_FIELD how long ago the robot last found returns in a slice. In a row of
# `local_columns`: LOCAL_STANDING_FIELD the slices where its last scans found something
# standing, LOCAL_HIT_FIELD those where any of them found returns.
SLICE_EDGES_M = (0.10, 0.20, 0.35, 0.50, 0.70, 1.00, 1.30, 1.80, 2.50)
SLICE_STAY_FIELD, SLICE_LIVE_FIELD, SLICE_AGE_FIELD = 9, 10, 11
COLUMN_FIELDS = 12
LOCAL_STANDING_FIELD, LOCAL_HIT_FIELD = 6, 7
LOCAL_FIELDS = 8
SCORE = 3                # default evidence (0..8) from which a slice counts (obstacle_score)
# The time of the last look at a column is kept in a float32 (native.cpp, Elevation.stamp),
# and it ranks the robots' opinions on that column (exploration/explore.py, fuse_columns).
# The date of a real robot's scan, in seconds, only has steps of 128 s there: two robots
# that look at the same place within two minutes could not be told apart. Dates are
# therefore counted from the start of this program; a simulated clock, which starts near
# zero, stays as it is.
CLOCK_ZERO_S = float(int(time.time()))
DATES_FROM_S = 1e9       # a stamp beyond this is a date (after 9 Sep 2001), not a simulated time


def column_time(seconds):
    """The time of a scan (seconds) on the clock of the map's columns."""
    if seconds >= DATES_FROM_S:
        return seconds-CLOCK_ZERO_S
    return seconds


LIB.angular_votes.argtypes = [DOUBLE, INT64, ctypes.c_int, INT64, ctypes.c_int,
                              ctypes.c_double, UINT8]
LIB.angular_votes.restype = None
LIB.cache_create.argtypes = [ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double,
                             ctypes.c_int, ctypes.c_double, ctypes.c_int, ctypes.c_int,
                             ctypes.c_double, ctypes.c_int, ctypes.c_double]
LIB.cache_create.restype = ctypes.c_void_p
LIB.cache_destroy.argtypes = [ctypes.c_void_p]
LIB.cache_destroy.restype = None
LIB.cache_update.argtypes = [ctypes.c_void_p, DOUBLE, DOUBLE, UINT8, ctypes.c_int,
                             DOUBLE, DOUBLE, ctypes.c_double, UINT8, UINT64]
LIB.cache_update.restype = None
LIB.cache_size.argtypes = [ctypes.c_void_p]
LIB.cache_size.restype = ctypes.c_size_t
LIB.cache_snapshot.argtypes = [ctypes.c_void_p, FLOAT, ctypes.c_size_t, UINT64]
LIB.cache_snapshot.restype = ctypes.c_size_t
LIB.cache_import.argtypes = [ctypes.c_void_p, FLOAT, ctypes.c_size_t]
LIB.cache_import.restype = None
LIB.elevation_size.argtypes = [ctypes.c_void_p]
LIB.elevation_size.restype = ctypes.c_size_t
LIB.elevation_snapshot.argtypes = [ctypes.c_void_p, FLOAT, ctypes.c_size_t]
LIB.elevation_snapshot.restype = ctypes.c_size_t
LIB.elevation_columns.argtypes = [ctypes.c_void_p, ctypes.c_int, FLOAT, ctypes.c_size_t]
LIB.elevation_columns.restype = ctypes.c_size_t
INT32 = np.ctypeslib.ndpointer(dtype=np.int32, flags='C_CONTIGUOUS')
LIB.grid_dijkstra.argtypes = [FLOAT, ctypes.c_int, ctypes.c_int, ctypes.c_int, FLOAT, INT32]
LIB.grid_dijkstra.restype = None
LIB.cache_check.argtypes = [ctypes.c_void_p, DOUBLE, UINT8, ctypes.c_int, UINT64]
LIB.cache_check.restype = None
LIB.elevation_import.argtypes = [ctypes.c_void_p, FLOAT, ctypes.c_size_t]
LIB.elevation_import.restype = None
LIB.elevation_clear.argtypes = [ctypes.c_void_p, np.ctypeslib.ndpointer(dtype=np.int32, flags='C_CONTIGUOUS'),
                                ctypes.c_size_t, ctypes.c_float]
LIB.elevation_clear.restype = None
LIB.elevation_ground.argtypes = [ctypes.c_void_p, DOUBLE, ctypes.c_int, ctypes.c_double, FLOAT]
LIB.elevation_ground.restype = None
LIB.local_size.argtypes = [ctypes.c_void_p]
LIB.local_size.restype = ctypes.c_size_t
LIB.local_columns.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int, FLOAT, ctypes.c_size_t]
LIB.local_columns.restype = ctypes.c_size_t


LIB.grid_edt.argtypes = [UINT8, ctypes.c_int, ctypes.c_int, FLOAT]
LIB.grid_edt.restype = None
LIB.car_route.argtypes = [FLOAT, FLOAT, ctypes.c_int, ctypes.c_int, ctypes.c_double, ctypes.c_int,
                          ctypes.c_int, DOUBLE, DOUBLE, DOUBLE, ctypes.c_int, DOUBLE, FLOAT,
                          ctypes.c_int, ctypes.POINTER(ctypes.c_int)]
LIB.car_route.restype = ctypes.c_int
CAR_ROUTE_POSES_MOST = 4096     # poses of one route at most (1 km of arcs of 0.25 m)


def edt(mask):
    """Euclidean distance (in cells, float32) from each cell to the nearest cell where
    `mask` is False: scipy.ndimage.distance_transform_edt(mask), several times faster
    (native.cpp, grid_edt); inf where `mask` has no False cell at all."""
    mask = np.ascontiguousarray(mask, dtype=np.uint8)
    height, width = mask.shape
    output = np.empty(mask.shape, dtype=np.float32)
    LIB.grid_edt(mask, height, width, output)
    return output


def dijkstra(cost, start):
    """Shortest paths over a 2D cost grid from `start` (row, column).

    cost > 0 multiplies the step length; other values are impassable.
    Returns (distance in cells, parent flat index or -1)."""
    cost = np.ascontiguousarray(cost, dtype=np.float32)
    height, width = cost.shape
    dist = np.empty(cost.shape, dtype=np.float32)
    parent = np.empty(cost.shape, dtype=np.int32)
    LIB.grid_dijkstra(cost, height, width, int(start[0])*width+int(start[1]), dist, parent)
    return dist, parent


def car_route(cost, to_goal, cell, x0, y0, start, goal, offsets, settings):
    """Hybrid A* search of exploration/car_planner.py (native.cpp, car_route).

    cost, to_goal: 2D float32 arrays, row = y; x0, y0: index of their first cell.
    start: (x, y, yaw, curvature being steered) of the rear axle; goal: (x, y, tolerance).
    offsets: centres of the body's circles ahead of the rear axle; settings: the values of
    CarSettings (native.cpp), in order.
    Returns (poses [(x, y, yaw, gear), ...] or None without a route, poses expanded)."""
    cost = np.ascontiguousarray(cost, dtype=np.float32)
    to_goal = np.ascontiguousarray(to_goal, dtype=np.float32)
    offsets = np.ascontiguousarray(offsets, dtype=np.float64)
    route = np.empty((CAR_ROUTE_POSES_MOST, 4), dtype=np.float32)
    expanded = ctypes.c_int(0)
    count = LIB.car_route(cost, to_goal, cost.shape[0], cost.shape[1], float(cell), int(x0), int(y0),
                          np.array(start, dtype=np.float64), np.array(goal, dtype=np.float64),
                          offsets, len(offsets), np.array(settings, dtype=np.float64), route,
                          len(route), ctypes.byref(expanded))
    if count == 0:
        return None, expanded.value
    poses = [(float(x), float(y), float(yaw), int(gear)) for x, y, yaw, gear in route[:count]]
    return poses, expanded.value


def angular_kernel(points, order, starts, sine):
    output = np.empty(len(order), dtype=np.uint8)
    LIB.angular_votes(np.ascontiguousarray(points, dtype=np.float64),
        np.ascontiguousarray(order, dtype=np.int64), len(order),
        np.ascontiguousarray(starts, dtype=np.int64), len(starts), sine, output)
    return output.astype(bool)


class SpatialCache:
    def __init__(self, config):
        self.radius = config.get('cache_radius_m', 30.0)
        self.voxel = config.get('voxel_m', 0.05)
        self.threshold = config.get('dynamic_ratio', 0.25)
        self.prediction_voxel = config.get('prediction_voxel_m', 0.2)
        # Sliding window of the dynamic prediction: the scans of the last
        # `history_seconds`, capped at `history_max_scans` (memory per cell).
        self.history_seconds = float(config.get('history_seconds', 10.0))
        self.window = int(config.get('history_max_scans', 120))
        self.latch = bool(config.get('latch_labels', True))
        # Evidence that keeps alternating (leaves, grass) is not motion.
        self.filter = bool(config.get('motion_filter', True))
        # 2.5D elevation map, also used as the ground prior of the next scans.
        self.elevation_cell = float(config.get('elevation_cell_m', 0.25))
        self.refine = bool(config.get('ground_refine', True))
        # Height a robot needs to pass: lower returns are obstacles, higher ones (a canopy) are not.
        self.clearance = float(config.get('robot_clearance_m', 1.3))
        if not (0 < self.voxel <= self.prediction_voxel <= 1 and 0 < self.radius <= 80):
            raise ValueError('Invalid cache voxel or radius')
        if not (3 <= self.window <= 600 and self.history_seconds > 0):
            raise ValueError('Invalid sliding window')
        if not 0.05 <= self.elevation_cell <= 2:
            raise ValueError('Invalid elevation cell')
        self.scans = 0
        self.handle = LIB.cache_create(self.voxel, self.radius, self.threshold, self.prediction_voxel,
                                       self.window, self.history_seconds, int(self.latch),
                                       int(self.filter), self.elevation_cell, int(self.refine),
                                       self.clearance)

    def alive(self):
        if not self.handle:
            raise RuntimeError('This map has been closed')

    def close(self):
        if self.handle:
            LIB.cache_destroy(self.handle)
            self.handle = None

    def update(self, points, sensor, ground, rotation, origin, stamp=None):
        self.alive()
        started = time.monotonic()
        labels = np.empty(len(points), dtype=np.uint8)
        metrics = np.zeros(12, dtype=np.uint64)
        self.scans += 1
        if stamp is None:  # untimed callers: a nominal 10 Hz sensor
            stamp = self.scans*0.1
        stamp = column_time(float(stamp))
        LIB.cache_update(self.handle, np.ascontiguousarray(points, dtype=np.float64),
            np.ascontiguousarray(sensor, dtype=np.float64),
            np.ascontiguousarray(ground, dtype=np.uint8), len(points),
            np.ascontiguousarray(rotation, dtype=np.float64),
            np.ascontiguousarray(origin, dtype=np.float64), float(stamp), labels, metrics)
        return labels, dict(map_points=int(metrics[0]), evaluated_points=int(metrics[1]),
            active_tiles=int(metrics[2]), frame=int(metrics[3]), total_tiles=int(metrics[4]), prediction_cells=int(metrics[5]),
            window_scans=int(metrics[6]), window_s=round(int(metrics[7])/1000, 2),
            ground_promoted=int(metrics[8]), ground_demoted=int(metrics[9]),
            elevation_cells=int(metrics[10]),
            cache_ms=round((time.monotonic()-started)*1000, 2))

    def check(self, points, ground):
        """How much a scan contradicts the established map, before it is inserted:
        (ground points in well-known columns, those off the fused ground by more
        than 25 cm, body-height returns there, those where nothing ever stood)."""
        self.alive()
        counts = np.zeros(4, dtype=np.uint64)
        LIB.cache_check(self.handle, np.ascontiguousarray(points, dtype=np.float64),
                        np.ascontiguousarray(ground, dtype=np.uint8), len(points), counts)
        return [int(value) for value in counts]

    def import_columns(self, rows):
        """Elevation columns from a moved map: the rows of `columns`, x and y in metres."""
        self.alive()
        rows = np.asarray(rows, dtype=np.float32)
        if rows.ndim != 2 or rows.shape[1] not in (9, COLUMN_FIELDS):
            raise ValueError(f'Elevation columns have 9 or {COLUMN_FIELDS} values')
        if rows.shape[1] == 9:       # a map without slices
            full = np.zeros((len(rows), COLUMN_FIELDS), dtype=np.float32)
            full[:, :9] = rows
            full[:, SLICE_AGE_FIELD] = np.inf
            rows = full
        LIB.elevation_import(self.handle, np.ascontiguousarray(rows), len(rows))

    def clear_columns(self, cells, stamp):
        """Columns (N×2 integer x, y) that another robot saw clear at `stamp`."""
        self.alive()
        cells = np.ascontiguousarray(cells, dtype=np.int32)
        if len(cells):
            LIB.elevation_clear(self.handle, cells, len(cells), float(stamp))

    def restore(self, data):
        self.alive()
        data = np.ascontiguousarray(data, dtype=np.float32)
        LIB.cache_import(self.handle, data, len(data))

    def snapshot(self):
        self.alive()
        # Only the single owner worker mutates this cache; snapshot requests are
        # serialized with updates by a Python lock in RobotWorker.
        capacity = LIB.cache_size(self.handle)
        output = np.empty((capacity, 4), dtype=np.float32)
        counts = np.zeros(4, dtype=np.uint64)
        size = LIB.cache_snapshot(self.handle, output, capacity, counts)
        return output[:size], counts.tolist()

    def ground_at(self, xy, radius=1.0):
        """Fused terrain height around each (x, y), NaN where no ground is known yet."""
        self.alive()
        xy = np.ascontiguousarray(np.asarray(xy, dtype=np.float64).reshape(-1, 2))
        output = np.full(len(xy), np.nan, dtype=np.float32)
        if len(xy):
            LIB.elevation_ground(self.handle, xy, len(xy), radius, output)
        return output

    def local_columns(self, scans, score=SCORE):
        """N×LOCAL_FIELDS float32, what the last `scans` scans alone say of the columns
        within 16 m of the sensor (native.cpp, local_columns): column x index, y index,
        ground height (NaN when these scans did not see the ground there), scans that saw
        it, obstacle evidence (0..8), scans that found something standing there, then the
        slices where two of them or more found something standing (evidence of at least
        `score`) and those where any found returns. Nothing of what the map has piled up
        before these scans is in it."""
        self.alive()
        capacity = LIB.local_size(self.handle)
        output = np.empty((capacity, LOCAL_FIELDS), dtype=np.float32)
        size = LIB.local_columns(self.handle, int(scans), int(score), output, capacity)
        return output[:size]

    def columns(self, score=SCORE):
        """N×COLUMN_FIELDS float32 for the traversability map every robot shares: column
        x index, y index, ground height (NaN unknown), ground observations, evidence (0..8)
        that something stays in the way, top, sensor time of the last look at the column,
        evidence (0..8) that something stands there now, whatever it is, how many seconds
        ago this robot last found something there (inf: never), then the same by height
        slice: the slices (bit k for slice k of SLICE_EDGES_M) whose evidence that
        something stays reaches `score`, those whose evidence that something stands there
        now does, and how many seconds ago it last found returns in a slice."""
        self.alive()
        capacity = LIB.elevation_size(self.handle)
        output = np.empty((capacity, COLUMN_FIELDS), dtype=np.float32)
        size = LIB.elevation_columns(self.handle, int(score), output, capacity)
        return output[:size]

    def elevation(self):
        """N×4 float32: column x index, y index, ground height, top of static objects
        (NaN when unknown). Multiply the indices by `elevation_cell` for metres."""
        self.alive()
        capacity = LIB.elevation_size(self.handle)
        output = np.empty((capacity, 4), dtype=np.float32)
        size = LIB.elevation_snapshot(self.handle, output, capacity)
        return output[:size]
