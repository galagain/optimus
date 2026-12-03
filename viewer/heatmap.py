"""Heat map of what one robot's lidar measures on the ground, in its map frame.

Each cell of ground counts the returns the lidar got from it since the map began, and
the page paints the counts like a map of where people run: nearly black where the lidar
hardly measured, then red, orange and white where it measured most, on a logarithmic
scale. The bright lanes are where the robot drove and looked. What stays dark inside the
theoretical field of its lidar (`field`) is ground it does not measure: something in the
way, a floor that sends nothing back, or no floor at all.

One scan in SCAN_STEP is counted: the picture is the same and a scan of the Patrol
touches a thousand cells, ten times a second.
"""
import base64
import math

import numpy as np

CELL_M = 0.25
SCAN_STEP = 5              # one scan in five is counted (two a second from a 10 Hz lidar)
DIM_SHARE = 5.0            # the cells below this percentile of the counts are the darkest
BRIGHT_SHARE = 99.5        # those above this one are at full brightness
LEVELS = 255               # brightness levels sent to the page; 0 is "never measured"
HEIGHT_STEP_M = 0.05       # heights are sent in steps of 5 cm above the lowest cell (255 steps)
OFFSET = 1 << 20           # cell indices are packed in one integer (cells within +-250 km)


class Heatmap:
    def __init__(self):
        self.keys = np.empty(0, dtype=np.int64)         # packed (i, j) of the cells measured, sorted
        self.counts = np.empty(0, dtype=np.float64)     # ground returns counted in each
        self.heights = np.empty(0, dtype=np.float32)    # height of the last one
        self.scans = 0

    def measure(self, points, ground):
        """Take in the ground returns of one scan (one scan in SCAN_STEP is counted).
        points: N×3 in the map frame; ground: their ground mask."""
        self.scans += 1
        if (self.scans - 1) % SCAN_STEP:
            return
        floor = np.asarray(points)[np.asarray(ground, dtype=bool)]
        floor = floor[np.isfinite(floor).all(axis=1)]
        if len(floor) == 0:
            return
        index = np.floor(floor[:, :2] / CELL_M).astype(np.int64) + OFFSET
        packed, first, found = np.unique(index[:, 0] * (2 * OFFSET) + index[:, 1],
                                         return_index=True, return_counts=True)
        heights = floor[first, 2].astype(np.float32)
        place = np.searchsorted(self.keys, packed)
        known = place < len(self.keys)
        known[known] = self.keys[place[known]] == packed[known]
        self.counts[place[known]] += found[known]
        self.heights[place[known]] = heights[known]
        if known.all():
            return
        new = ~known                       # `place` is where each new cell goes in the sorted arrays
        self.keys = np.insert(self.keys, place[new], packed[new])
        self.counts = np.insert(self.counts, place[new], found[new])
        self.heights = np.insert(self.heights, place[new], heights[new])

    def cells(self):
        """(x index, y index) of the cells measured, as two arrays."""
        return self.keys // (2 * OFFSET) - OFFSET, self.keys % (2 * OFFSET) - OFFSET

    def levels(self):
        """Brightness 1..LEVELS of each cell measured: the logarithm of its count, from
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
        """The heat map as a picture of the cells measured, or None before any measure:
        dict(i0, j0, width, height, z0, z_step_m, levels, heights). Cell (i0+a, j0+b) is
        byte b*width+a of `levels` (0 never measured, else 1..LEVELS) and of `heights`
        (steps of z_step_m above z0); both are base64. A picture, not a list of cells:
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
