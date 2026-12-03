"""Keeps the maps coherent: every scan is checked against the map before it joins it.

Odometry gives each robot its pose; nothing guarantees that it stays in the
same frame. A simulator reset, an odometry restart or slow drift make the new
scans land beside the old ones: double walls, ground at two heights, obstacles
everywhere. Two guards:

1. `Monitor`, one per robot, before each insertion:
   - vertical test (native `cache_check`): scan ground against fused ground;
   - pose jump: the robot cannot have moved that far between two scans;
   - every `every` scans, a full check against an older snapshot of the map.
   On any doubt the scan is *registered* on the reference map (`register`): if it
   locks with the same offset on three scans in a row, the robot's frame is
   corrected and the map kept; if it does not lock although the place is known,
   the scan is held back, and the robot's map rebuilt when that lasts. Nothing
   is inserted while an offset awaits confirmation.
2. `compare`, between robots (called by the explorer every few seconds): the
   obstacle maps of two robots are registered on each other; a confirmed offset
   moves the younger map onto the older one.

`register` is a 2D correlation of obstacle cells over rotations (FFT), then a
point-to-point refinement: translation to a few centimetres, rotation to a
fraction of a degree, with the share of matching cells as confidence.
"""
import math
import numpy as np
import project  # noqa: F401 — vendor/ on the path, for SciPy
from scipy import ndimage
from scipy.spatial import cKDTree

OBSTACLE_SCORE = 3     # evidence from which a column is an obstacle (as in exploration/explore.py)
KNOWN_WEIGHT = 6       # ground observations from which a column is well known


def motion(yaw=0.0, x=0.0, y=0.0, z=0.0):
    """4×4 rigid transform: rotation about the vertical, then translation."""
    c, s = math.cos(yaw), math.sin(yaw)
    return np.array([[c, -s, 0, x], [s, c, 0, y], [0, 0, 1, z], [0, 0, 0, 1.0]])


def about(yaw, centre, shift=(0.0, 0.0), z=0.0):
    """Rotation about `centre` (x, y), then a shift."""
    turn = motion(yaw)
    offset = np.array([centre[0], centre[1], 0.0])
    turn[:3, 3] = offset-turn[:3, :3] @ offset+np.array([shift[0], shift[1], z])
    return turn


def describe(move):
    """(shift in metres, rotation in degrees, vertical shift) of a rigid transform at the origin."""
    return (float(np.hypot(move[0, 3], move[1, 3])), math.degrees(math.atan2(move[1, 0], move[0, 0])),
            float(move[2, 3]))


def cells_of(columns):
    """Obstacle cells and known cells (integer x, y) of an elevation column table."""
    index = columns[:, :2].astype(np.int32)
    # What stands there, whether the map has decided that it stays (column 4) or not yet
    # (column 7): a scan is compared with everything the robot has seen around it.
    score = columns[:, 4] if columns.shape[1] < 8 else np.maximum(columns[:, 4], columns[:, 7])
    obstacle = score >= OBSTACLE_SCORE
    known = obstacle | (columns[:, 3] >= KNOWN_WEIGHT)
    return index[obstacle], index[known]


def register(obstacles, known, query, centre, cell=0.25, reach_m=40.0, max_shift_m=3.0,
             max_yaw_deg=12.0):
    """Best rigid motion bringing `query` points (N×2, metres) onto the obstacle cells.

    obstacles, known: integer cells of the reference map. The search rotates about
    `centre` (the robot) and stays within the given shift and rotation.
    Returns dict(yaw, dx, dy, centre, match, identity, known, count) or None without
    data; the motion is a rotation of `yaw` about `centre`, then the shift (dx, dy);
    match / identity are the shares of query cells that land on a reference
    obstacle (within one cell) after the motion / without it; known is the share
    of query cells lying where the reference has information at all."""
    half = int(math.ceil(reach_m/cell))
    size = 2*half
    cx, cy = int(math.floor(centre[0]/cell)), int(math.floor(centre[1]/cell))

    def raster(cells):
        grid = np.zeros((size, size), dtype=bool)
        i, j = cells[:, 1]-cy+half, cells[:, 0]-cx+half
        ok = (i >= 0) & (i < size) & (j >= 0) & (j < size)
        grid[i[ok], j[ok]] = True
        return grid

    reference = raster(obstacles)
    if reference.sum() < 40 or len(query) < 40:
        return None
    tolerant = ndimage.binary_dilation(reference, structure=np.ones((3, 3), dtype=bool))
    informed = ndimage.binary_dilation(raster(known), structure=np.ones((9, 9), dtype=bool))
    spectrum = np.fft.rfft2(tolerant.astype(np.float32))
    # The rasters are anchored on a cell corner next to the centre: rotate about it.
    anchor = np.array([cx*cell, cy*cell])
    local = np.asarray(query, dtype=np.float64)-anchor
    reach = int(round(max_shift_m/cell))
    window = np.r_[0:reach+1, size-reach:size]            # shifts 0..reach, then -reach..-1
    shifts = np.r_[0:reach+1, -reach:0]

    def attempt(yaw):
        c, s = math.cos(yaw), math.sin(yaw)
        turned = local @ np.array([[c, s], [-s, c]])
        index = np.floor(turned/cell).astype(np.int64)+half
        ok = (index >= 0).all(axis=1) & (index < size).all(axis=1)
        grid = np.zeros((size, size), dtype=np.float32)
        grid[index[ok, 1], index[ok, 0]] = 1
        count = float(grid.sum())
        if count < 40:
            return None
        product = np.fft.irfft2(spectrum*np.conj(np.fft.rfft2(grid)), s=(size, size))
        block = product[np.ix_(window, window)]
        # Prefer the smallest motion among near-equal peaks.
        penalty = 0.002*count*(np.abs(shifts)[:, None]+np.abs(shifts)[None, :])/max(reach, 1)
        i, j = np.unravel_index(int(np.argmax(block-penalty)), block.shape)
        return float(block[i, j])/count, int(shifts[i]), int(shifts[j]), count, grid

    still = attempt(0.0)
    if still is None:
        return None
    count, grid = still[3], still[4] > 0
    identity = float((tolerant & grid).sum())/count
    informed_share = float((informed & grid).sum())/count
    best = (still[0]+1e-6, 0.0, still[1], still[2])
    for degrees in np.arange(-max_yaw_deg, max_yaw_deg+1e-9, 1.5):
        result = attempt(math.radians(degrees)) if abs(degrees) > 1e-9 else None
        if result and result[0]-0.0005*abs(degrees) > best[0]:
            best = (result[0]-0.0005*abs(degrees), math.radians(degrees), result[1], result[2])
    yaw, dy, dx = best[1], best[2]*cell, best[3]*cell

    # Refinement, cells against cells: the scan is rasterised like the map before
    # the two are compared, so that the grid does not pull the result to one side
    # (points lie on the faces of the obstacles, cell centres inside them).
    ii, jj = np.nonzero(reference)
    centres = np.column_stack(((jj-half+.5)*cell, (ii-half+.5)*cell))
    tree = cKDTree(centres)
    fine_yaw, fine = yaw, np.array([dx, dy])
    for step in range(6):
        c, s = math.cos(fine_yaw), math.sin(fine_yaw)
        turn = np.array([[c, -s], [s, c]])
        moved = local @ turn.T+fine
        source = (np.unique(np.floor(moved/cell).astype(np.int64), axis=0)+0.5)*cell
        gap, nearest = tree.query(source, k=1)
        keep = gap < 0.45
        if keep.sum() < 30:
            break
        a, b = source[keep].mean(axis=0), centres[nearest[keep]].mean(axis=0)
        u, _, vt = np.linalg.svd((source[keep]-a).T @ (centres[nearest[keep]]-b))
        extra = vt.T @ u.T
        if np.linalg.det(extra) < 0:
            vt[1] *= -1
            extra = vt.T @ u.T
        fine_yaw += math.atan2(extra[1, 0], extra[0, 0])
        fine = extra @ fine+(b-extra @ a)
    # The refinement may only polish the correlation peak, not leave it.
    if abs(fine_yaw-yaw) < math.radians(2.0) and np.abs(fine-[dx, dy]).max() < 1.5*cell:
        yaw, dx, dy = fine_yaw, float(fine[0]), float(fine[1])
    return dict(yaw=yaw, dx=dx, dy=dy, centre=(float(anchor[0]), float(anchor[1])), match=best[0],
                identity=identity, known=informed_share, count=int(count))


# The check registers each scan on a raster of 80 m with this cell, whatever the cell of
# the map: its tolerances are counted in cells (one cell to land on an obstacle, 1 m of
# known ground) and were tuned at 0.25 m. On the map of 0.125 m of the Patrol it took 4
# times longer (0.2 s on a laptop, every 20 scans), and the map, the planner with it,
# waited all that time (3 Dec 2026).
CHECK_CELL_M = 0.25


def regrid(cells, cell, target=CHECK_CELL_M):
    """Integer cells (x, y) of size `cell` as cells of size `target`, each one once."""
    if abs(cell-target) < 1e-9:
        return cells
    centres = (cells+0.5)*cell
    coarse = np.floor(centres/target).astype(np.int32)
    return np.unique(coarse, axis=0)


def body_points(points, ground, sensor_z):
    """Returns of a scan at the height of obstacles: not ground, not canopy."""
    keep = ~np.asarray(ground, dtype=bool) & (points[:, 2] > sensor_z-1.3) & (points[:, 2] < sensor_z+0.6)
    return points[keep, :2]


class Monitor:
    """One robot's scans against its own map. `review` is called before each insertion."""

    def __init__(self, config=None):
        config = config or {}
        self.every = int(config.get('check_every_scans', 20))
        self.warmup = int(config.get('check_warmup_scans', 15))
        self.patience = int(config.get('check_patience_scans', 20))
        self.confirm = int(config.get('check_confirm_scans', 3))
        self.reset()

    def reset(self):
        self.reference = None      # (obstacle cells, known cells) of a map the robot agreed with
        self.count = self.since = self.held = 0
        self.last = None           # (stamp, x, y) of the last accepted scan
        self.pending = None        # (offset found, scans in a row that found it), awaiting confirmation

    def snapshot(self, cache):
        obstacles, known = cells_of(cache.columns())
        cell = cache.elevation_cell
        self.reference = regrid(obstacles, cell), regrid(known, cell)
        self.since = 0

    def review(self, cache, points, ground, pose, stamp):
        """→ (verdict, move, text). verdict: 'accept', 'correct' (apply the 4×4 `move`
        to this scan and to the robot's frame), 'hold' (do not insert) or 'reset'."""
        self.count += 1
        jump = False
        if self.last is not None:
            elapsed = max(0.0, stamp-self.last[0])
            jump = math.hypot(pose[0]-self.last[1], pose[1]-self.last[2]) > 1.5+3.0*elapsed
        if self.reference is None:
            if self.count >= self.warmup:
                self.snapshot(cache)
            self.last = (stamp, pose[0], pose[1])
            return 'accept', None, ''
        known_ground, off_ground, _, _ = cache.check(points, ground)
        vertical = known_ground >= 300 and off_ground > 0.3*known_ground
        due = self.since >= self.every
        self.since += 1
        if not (jump or vertical or due or self.held or self.pending):
            self.last = (stamp, pose[0], pose[1])
            return 'accept', None, ''

        query = body_points(points, ground, pose[2]+0.5)
        found = register(*self.reference, query, pose[:2], CHECK_CELL_M)
        judged = found is not None and found['count'] >= 120 and found['known'] >= 0.4
        locked = judged and found['match'] >= 0.6
        small = locked and math.hypot(found['dx'], found['dy']) < 0.2 and abs(found['yaw']) < math.radians(1.0)
        move = text = None
        if locked and small:
            if vertical:
                # In place but at the wrong height: the vertical origin has moved.
                lift = self.lift(cache, points, ground)
                if lift is not None:
                    move, text = motion(z=lift), f'hauteur recalée de {lift:+.2f} m'
            if move is None:
                self.pending = None
                return self.accept(cache, pose, stamp, None, due, '')
        elif locked and found['match']-found['identity'] >= 0.15:
            move = about(found['yaw'], found['centre'], (found['dx'], found['dy']))
            lift = self.lift(cache, points @ move[:3, :3].T+move[:3, 3], ground) if vertical else None
            if lift is not None:
                move = motion(z=lift) @ move
            shift, turn, _ = describe(about(found['yaw'], (0, 0), (found['dx'], found['dy'])))
            text = f'repère recalé de {shift:.2f} m, {turn:+.1f}°'
        if move is not None:
            # One scan proves nothing: a jolt tilts the ground of a single sweep, and
            # among trees that all look alike a scan can lock a few metres away. A
            # real change of frame gives the same answer scan after scan; until it
            # has, nothing is inserted.
            same = self.pending is not None and np.abs(self.pending[0]-move)[:3, 3].max() < 0.3 \
                and abs(self.pending[0][1, 0]-move[1, 0]) < 0.02
            self.pending = (move, self.pending[1]+1 if same else 1)
            if self.pending[1] < self.confirm:
                self.held += 1
                return 'hold', None, 'écart avec la carte — confirmation en cours'
            self.pending = None
            return self.accept(cache, (move @ [pose[0], pose[1], pose[2], 1])[:3], stamp, move, False, text)
        self.pending = None
        if vertical or (jump and judged) or (self.held and judged):
            # The map knows this place and the scan does not fit it: keep it out.
            self.held += 1
            if self.held >= self.patience:
                self.reset()
                return 'reset', None, 'carte incohérente — reconstruite'
            return 'hold', None, 'scan incohérent avec la carte — vérification'
        # Nothing to compare with (new ground): take the scan as it is.
        return self.accept(cache, pose, stamp, None, due, '')

    def accept(self, cache, pose, stamp, move, refresh, text):
        self.held = 0
        self.last = (stamp, pose[0], pose[1])
        if move is not None:
            self.since = 0        # the next snapshot waits for scans in the corrected frame
        elif refresh:
            self.snapshot(cache)
        return ('accept' if move is None else 'correct'), move, text

    @staticmethod
    def lift(cache, points, ground):
        """Vertical shift bringing the scan's ground onto the map's, None if unclear."""
        floor = points[np.asarray(ground, dtype=bool)]
        if len(floor) > 4000:
            floor = floor[::len(floor)//4000+1]
        terrain = cache.ground_at(floor[:, :2], 0.2)
        gap = (terrain-floor[:, 2])[np.isfinite(terrain)]
        if len(gap) < 200:
            return None
        lift = float(np.median(gap))
        return lift if abs(lift) > 0.05 and np.percentile(np.abs(gap-lift), 75) < 0.15 else None


def compare(reference, other, centre, cell=0.25):
    """Map of `other` against the map of `reference` (elevation column tables).

    → dict(state, move, match, identity, shift_m, yaw_deg, lift_m): state is 'ok',
    'offset' (move = 4×4 bringing `other` onto `reference`) or 'unknown' when the
    two maps share too little to tell."""
    obstacles, known = cells_of(reference)
    theirs, _ = cells_of(other)
    result = dict(state='unknown', move=None, match=0.0, identity=0.0, shift_m=0.0, yaw_deg=0.0, lift_m=0.0)
    if len(theirs) < 120 or len(obstacles) < 120:
        return result
    query = (theirs+0.5)*cell
    found = register(obstacles, known, query, centre, cell)
    if found is None or found['count'] < 120 or found['known'] < 0.4 or found['match'] < 0.5:
        return result
    move = about(found['yaw'], found['centre'], (found['dx'], found['dy']))
    small = math.hypot(found['dx'], found['dy']) < 0.2 and abs(found['yaw']) < math.radians(1.0)
    # Height of the shared ground, once the maps are superposed.
    ground = {(int(r[0]), int(r[1])): r[2] for r in reference[reference[:, 3] >= KNOWN_WEIGHT]}
    seen = other[other[:, 3] >= KNOWN_WEIGHT]
    spots = (seen[:, :2]+0.5)*cell
    if not small:
        spots = spots @ move[:2, :2].T+move[:2, 3]
    keys = np.floor(spots/cell).astype(np.int64)
    gaps = np.array([ground[key]-z for key, z in zip(map(tuple, keys.tolist()), seen[:, 2].tolist()) if key in ground])
    lift = float(np.median(gaps)) if len(gaps) >= 200 else 0.0
    lift = lift if abs(lift) > 0.10 else 0.0
    result.update(match=found['match'], identity=found['identity'], lift_m=lift)
    if small and not lift:
        result['state'] = 'ok'
        return result
    if not small and found['match']-found['identity'] < 0.12:
        return result           # an offset no better than staying put: not convincing
    move = motion(z=lift) @ (motion() if small else move)
    shift, turn, _ = describe(about(found['yaw'], (0, 0), (found['dx'], found['dy']))) if not small else (0.0, 0.0, 0.0)
    result.update(state='offset', move=move, shift_m=shift, yaw_deg=turn)
    return result
