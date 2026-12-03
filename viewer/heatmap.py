"""Heat map of what one robot's lidar touches, seen from above, in its map frame.

Each cell counts the returns the lidar got from it since the map began (the floor, and
whatever stands on it up to TOP_M: walls, people, objects), and the page paints the
counts like a map of where people run: nearly black where the lidar hardly touched
anything, then red, orange and white where it touched most, on a logarithmic scale. The
bright lanes are where the robot drove and looked, the bright lines are walls. What
stays dark inside the theoretical field of its lidar on the floor (`field`) is ground it
does not measure: something in the way, a floor that sends nothing back, or no floor.

Only the floor was counted at first: a parked Patrol then lit a few arcs, where its
lowest rings fall, while its lidar touched walls all around (3 Dec 2026).

One scan in SCAN_STEP is counted: the picture is the same and a scan of the Patrol
touches a few thousand cells, ten times a second.
"""
import base64
import math

import numpy as np

CELL_M = 0.25
SCAN_STEP = 5              # one scan in five is counted (two a second from a 10 Hz lidar)
DIM_SHARE = 5.0            # the cells below this percentile of the counts are the darkest
BRIGHT_SHARE = 99.5        # those above this one are at full brightness
LEVELS = 255               # brightness levels sent to the page; 0 is "never touched"
HEIGHT_STEP_M = 0.05       # heights are sent in steps of 5 cm above the lowest cell (255 steps)
TOP_M = 2.5                # returns higher than this above the floor are left out (ceilings, signs)
OFFSET = 1 << 20           # cell indices are packed in one integer (cells within +-250 km)


class Heatmap:
    def __init__(self):
        self.keys = np.empty(0, dtype=np.int64)         # packed (i, j) of the cells touched, sorted
        self.counts = np.empty(0, dtype=np.float64)     # returns counted in each
        self.heights = np.empty(0, dtype=np.float32)    # height of the lowest one
        self.scans = 0

    def measure(self, points, floor_z=None):
        """Take in the returns of one scan (one scan in SCAN_STEP is counted).
        points: N×3 in the map frame; floor_z: height of the floor under the robot, to
        leave out what is more than TOP_M above it (None: everything counts)."""
        self.scans += 1
        if (self.scans - 1) % SCAN_STEP:
            return
        points = np.asarray(points)
        points = points[np.isfinite(points).all(axis=1)]
        if floor_z is not None:
            points = points[points[:, 2] <= floor_z + TOP_M]
        if len(points) == 0:
            return
        index = np.floor(points[:, :2] / CELL_M).astype(np.int64) + OFFSET
        keys = index[:, 0] * (2 * OFFSET) + index[:, 1]
        order = np.argsort(keys, kind='stable')
        packed, first, found = np.unique(keys[order], return_index=True, return_counts=True)
        lowest = np.minimum.reduceat(points[order, 2], first).astype(np.float32)
        place = np.searchsorted(self.keys, packed)
        known = place < len(self.keys)
        known[known] = self.keys[place[known]] == packed[known]
        self.counts[place[known]] += found[known]
        self.heights[place[known]] = np.minimum(self.heights[place[known]], lowest[known])
        if known.all():
            return
        new = ~known                       # `place` is where each new cell goes in the sorted arrays
        self.keys = np.insert(self.keys, place[new], packed[new])
        self.counts = np.insert(self.counts, place[new], found[new])
        self.heights = np.insert(self.heights, place[new], lowest[new])

    def cells(self):
        """(x index, y index) of the cells touched, as two arrays."""
        return self.keys // (2 * OFFSET) - OFFSET, self.keys % (2 * OFFSET) - OFFSET

    def levels(self):
        """Brightness 1..LEVELS of each cell touched: the logarithm of its count, from
        the DIM_SHARE percentile of the counts (1) to the BRIGHT_SHARE one (LEVELS).
        Without the logarithm the few cells where the rings of a parked lidar fall
        would be the only ones lit; between two percentiles the whole range of colours
        is used whether the map is a minute or an hour old."""
        dim, full = np.log1p(np.percentile(self.counts, (DIM_SHARE, BRIGHT_SHARE)))
        if full - dim < 1e-6:
            return np.full(len(self.counts), LEVELS, dtype=np.uint8)
        share = np.clip((np.log1p(self.counts) - dim) / (full - dim), 0.0, 1.0)
        return (1 + np.round(share * (LEVELS - 1))).astype(np.uint8)

    def snapshot(self):
        """The heat map as a picture of the cells touched, or None before any scan:
        dict(i0, j0, width, height, z0, z_step_m, levels, heights). Cell (i0+a, j0+b) is
        byte b*width+a of `levels` (0 never touched, else 1..LEVELS) and of `heights`
        (the lowest return, in steps of z_step_m above z0); both are base64. A picture, not a list of cells:
        a hall is tens of thousands of cells, and most of a picture is zeros that gzip
        removes."""
        if len(self.keys) == 0:
            return None
        i, j = self.cells()
        i0, j0 = int(i.min()), int(j.min())
        width, height = int(i.max()) - i0 + 1, int(j.max()) - j0 + 1
        z0 = float(self.heights.min())
        levels = np.zeros((height, width), dtype=np.uint8)
        levels[j - j0, i - i0] = self.levels()
        steps = np.zeros((height, width), dtype=np.uint8)
        steps[j - j0, i - i0] = np.clip(np.round((self.heights - z0) / HEIGHT_STEP_M), 0, 255)
        return dict(i0=i0, j0=j0, width=width, height=height, z0=round(z0, 2), z_step_m=HEIGHT_STEP_M,
                    levels=base64.b64encode(levels.tobytes()).decode(),
                    heights=base64.b64encode(steps.tobytes()).decode())


def field(config, sensor):
    """Where the lidar of a robot could measure the ground, on a flat floor without
    anything in the way: a ring around its sensor, as dict(x, y, z, inner_m, outer_m),
    or None while the sensor's place is unknown. z is the height of the floor.
    inner_m: where its lowest ring reaches the floor (`sensor_height_m` and
    `lowest_ring_deg` of the robot; None without them). outer_m: its `cache_radius_m`,
    the map does not keep anything farther."""
    if sensor is None:
        return None
    x, y, z = (float(value) for value in sensor)
    height_m = config.get('sensor_height_m')
    ring_deg = config.get('lowest_ring_deg')
    inner_m = None
    if height_m is not None and ring_deg is not None and ring_deg < 0:
        inner_m = round(height_m / math.tan(math.radians(-ring_deg)), 2)
    if height_m is not None:
        z -= height_m
    return dict(x=round(x, 2), y=round(y, 2), z=round(z, 2), inner_m=inner_m,
                outer_m=config.get('cache_radius_m'))
