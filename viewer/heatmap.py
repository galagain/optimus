"""Heat map of what one robot's lidar measures on the ground, in its map frame.

Each cell of ground a scan has just measured lights up, and its brightness halves every
HALF_LIFE_S seconds: the page shows where the robot really sees the ground now, against
where its lidar could in theory (`field`). The difference is what hides the ground from
it: something in the way, a floor that sends nothing back, or no floor at all.

The cells are kept only while a page asks for them (WATCHED_S): a scan of the Patrol
touches a thousand cells, ten times a second.
"""
import math

import numpy as np

CELL_M = 0.25
HALF_LIFE_S = 3            # the brightness of a measure halves in that time
HORIZON_S = 5 * HALF_LIFE_S    # after that (3 % left) a measure is forgotten
WATCHED_S = 5.0            # a page asked for the heat map this recently: it is kept up to date
OFFSET = 1 << 20           # cell indices are packed in one integer (cells within +-250 km)


class Heatmap:
    def __init__(self):
        self.cells = {}                 # packed (i, j) -> (time of the last measure, height)
        self.asked = -math.inf          # when a page last asked (same clock as `now`)

    def measure(self, points, ground, now):
        """Take in the ground returns of one scan. points: N×3 in the map frame;
        ground: their ground mask; now: seconds on a clock that never steps back."""
        if now - self.asked > WATCHED_S:
            self.cells = {}             # nobody looks: nothing to keep
            return
        floor = np.asarray(points)[np.asarray(ground, dtype=bool)]
        floor = floor[np.isfinite(floor).all(axis=1)]
        if len(floor) == 0:
            return
        index = np.floor(floor[:, :2] / CELL_M).astype(np.int64) + OFFSET
        packed, first = np.unique(index[:, 0] * (2 * OFFSET) + index[:, 1], return_index=True)
        heights = floor[first, 2]
        for key, height in zip(packed.tolist(), heights.tolist()):
            self.cells[key] = (now, height)

    def snapshot(self, now):
        """[[x index, y index, height, seconds since the last measure], ...] of the cells
        measured within HORIZON_S; asking keeps the heat map up to date for WATCHED_S."""
        self.asked = now
        recent = {}
        rows = []
        for key, (stamp, height) in self.cells.items():
            age = now - stamp
            if age >= HORIZON_S:
                continue
            recent[key] = (stamp, height)
            i, j = key // (2 * OFFSET) - OFFSET, key % (2 * OFFSET) - OFFSET
            rows.append([i, j, round(height, 2), round(age, 1)])
        self.cells = recent
        return rows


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
