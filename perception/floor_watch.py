"""Where the floor is missing: stairs going down, the edge of a platform, a pit.

A lidar gets no return from a void. Mounted low, it does not see steps going down either:
the lowest ring of the Patrol's VLP-16 dives at 15 degrees, a staircase at 30, so its rays
pass over every step and land far below, or beyond. Such a return is still a measurement:
on its way the ray went through the plane of the floor, and there was no floor where it
did. That place is kept here as evidence of a drop, and the explorer keeps the robots
away from it (exploration/explore.py, `drops`).

Only for a robot whose floor is level (`drop_max_fall_deg` in its entry of the scene): the
floor is taken as the plane under the robot (`sensor_height_m` under its sensor), allowed
to fall by that angle. Where the ground may really descend more, outdoors, the key is
left out and nothing is watched. What it cannot see: a drop closer than the first place
the lowest ring reaches the floor (2.8 m for the Patrol) when the robot starts, and rays
that give no return at all.
"""
import math

import numpy as np

DROP_MARGIN_M = 0.20         # a return this far under the floor went through it, not along it
DROP_REACH_M = 6.5           # rays that meet the floor farther are too flat to tell a drop from
#                              the mirror image a shiny floor gives (7 degrees at 6 m for the Patrol)
RAYS_LEAST = 3               # rays of one scan through a cell for that scan to count
FLOOR_RETURNS_LEAST = 2      # ground returns of one scan in a cell for the floor to be seen there
CONFIRM_SCANS = 3            # scans that found the floor missing, none seeing it in between
CLEAR_SCANS = 3              # scans that saw the floor there, none finding it missing in between
FORGET_S = 30.0              # a cell never confirmed and not looked at for that long is dropped
OFFSET = 1 << 20             # cell indices are packed in one integer (cells within +-130 km)


class FloorWatch:
    """Evidence of missing floor, by cell of `cell_m`, from the scans of one robot.

    Each cell holds [scans that found the floor missing in a row, scans that saw the
    floor in a row, confirmed, stamp of the last look]. `drops()` gives the confirmed
    ones; it may be read from another thread while `update` runs."""

    def __init__(self, cell_m, max_fall_deg, margin_m=DROP_MARGIN_M):
        self.cell_m = cell_m
        self.fall = math.tan(math.radians(max_fall_deg))
        self.margin_m = margin_m
        self.cells = {}
        self.confirmed = np.empty((0, 2))        # replaced as a whole: safe to read meanwhile

    @classmethod
    def for_robot(cls, config):
        """The watch of a robot, or None when its entry does not ask for one
        (`drop_max_fall_deg`) or does not say how high its sensor is (`sensor_height_m`)."""
        if config.get('drop_max_fall_deg') is None or config.get('sensor_height_m') is None:
            return None
        return cls(config.get('elevation_cell_m', 0.25), config['drop_max_fall_deg'],
                   config.get('drop_margin_m', DROP_MARGIN_M))

    def keys(self, xy, least):
        """Cells that hold at least `least` of the points `xy`, as a set of (column, row)."""
        if len(xy) == 0:
            return set()
        indices = np.floor(xy/self.cell_m).astype(np.int64)+OFFSET
        # both indices in one integer: sorting numbers is several times faster than rows
        packed, counts = np.unique(indices[:, 0]*(2*OFFSET)+indices[:, 1], return_counts=True)
        packed = packed[counts >= least]
        columns = (packed//(2*OFFSET)-OFFSET).tolist()
        rows = (packed % (2*OFFSET)-OFFSET).tolist()
        return set(zip(columns, rows))

    def looks(self, points, ground, origin, floor_z):
        """(cells where rays went through the floor, cells where the floor was seen) in one
        scan. points: N×3 in the map frame; ground: its ground mask; origin: the sensor."""
        points = np.asarray(points, dtype=np.float64)
        offset = points[:, :2]-origin[:2]
        flat = np.hypot(offset[:, 0], offset[:, 1])
        allowed = self.margin_m+self.fall*flat           # how far under the plane the floor may be
        under = points[:, 2] < floor_z-allowed
        # where each of those rays met the plane of the floor, between the sensor and its return
        height = float(origin[2])-floor_z
        share = height/(float(origin[2])-points[under, 2])
        crossing = origin[:2]+offset[under]*share[:, None]
        in_reach = flat[under]*share <= DROP_REACH_M
        missing = self.keys(crossing[in_reach], RAYS_LEAST)
        on_floor = np.asarray(ground, dtype=bool) & (np.abs(points[:, 2]-floor_z) <= allowed)
        seen = self.keys(points[on_floor, :2], FLOOR_RETURNS_LEAST)
        return missing, seen

    def update(self, points, ground, origin, floor_z, stamp, stands=None):
        """Take one scan in. floor_z: height of the floor under the robot (map frame).
        stands: (x, y, radius) of the ground the robot covers: the floor is there."""
        if len(points) == 0 or float(origin[2])-floor_z <= 0.05:
            return
        missing, seen = self.looks(points, ground, origin, floor_z)
        changed = False
        if stands is not None and self.cells:
            changed = self.stood(*stands)
        for key in missing:
            entry = self.cells.get(key)
            if entry is None:
                entry = self.cells[key] = [0, 0, False, stamp]
            if key in seen:
                continue             # both in one scan: the edge of the drop runs through the cell
            entry[0] += 1
            entry[1] = 0
            entry[3] = stamp
            if not entry[2] and entry[0] >= CONFIRM_SCANS:
                entry[2] = changed = True
        for key in seen & self.cells.keys():
            if key in missing:
                continue
            entry = self.cells[key]
            entry[0] = 0
            entry[1] += 1
            entry[3] = stamp
            if entry[1] >= CLEAR_SCANS:
                changed |= entry[2]
                del self.cells[key]
        stale = [key for key, entry in self.cells.items() if not entry[2] and abs(stamp-entry[3]) > FORGET_S]
        for key in stale:
            del self.cells[key]
        if changed:
            self.publish()

    def stood(self, x, y, radius_m):
        """The robot stands at (x, y): the floor is there, `radius_m` around. True when
        that took a confirmed cell away (a robot driven by hand over a false alarm)."""
        reach = int(math.ceil(radius_m/self.cell_m))
        column, row = int(math.floor(x/self.cell_m)), int(math.floor(y/self.cell_m))
        taken = False
        for i in range(column-reach, column+reach+1):
            for j in range(row-reach, row+reach+1):
                entry = self.cells.pop((i, j), None)
                if entry is not None and entry[2]:
                    taken = True
        return taken

    def publish(self):
        keys = [key for key, entry in self.cells.items() if entry[2]]
        centres = (np.array(keys, dtype=np.float64).reshape(-1, 2)+0.5)*self.cell_m
        self.confirmed = centres

    def drops(self):
        """Centres (x, y) of the cells where the floor is missing, N×2."""
        return self.confirmed

    def moved(self, move):
        """The map was moved as a whole by `move` (4×4): the evidence goes with it."""
        cells = {}
        for (column, row), entry in self.cells.items():
            centre = np.array([(column+0.5)*self.cell_m, (row+0.5)*self.cell_m, 0.0])
            x, y = (move[:3, :3] @ centre+move[:3, 3])[:2]
            key = (int(math.floor(x/self.cell_m)), int(math.floor(y/self.cell_m)))
            if key not in cells or entry[2]:
                cells[key] = entry
        self.cells = cells
        self.publish()
