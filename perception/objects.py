"""Moving objects: dynamic points of each scan grouped into objects, then tracked.

The cache labels points; this module turns them into objects with an identity,
a box, a velocity and a path:

1. clustering: the dynamic points (label 3) of the live scan fall into 2D cells;
   connected cells (8-neighbourhood) form one object. Too few points, too flat or
   too large a footprint: not an object;
2. tracking: constant-velocity Kalman filter per object, greedy association by
   distance inside a gate that grows with the time since the last update;
3. grounded: a person, a bicycle or a car stands on the terrain. A cluster whose
   base floats more than `max_clearance_m` above the ground of this scan (a tree
   crown, a branch) is not an object;
4. confirmation: a track is shown after `confirm` consecutive-ish hits, and only
   called *moving* once it has been followed for `min_age_s` and travelled
   `min_travel_m` from where it was first seen, along a steady direction. Foliage and noise rarely survive both: their clusters flicker and stay put.
"""
import itertools
import math
import numpy as np

CELL_M = 0.35


def clusters(points, cell=CELL_M, min_points=6, min_height=0.25, max_extent=9.0, max_height=3.0):
    """Connected groups of 2D cells. Returns [(indices, centre, size, top)]."""
    if len(points) < min_points:
        return []
    keys = np.floor(points[:, :2]/cell).astype(np.int64)
    cells, inverse = np.unique(keys, axis=0, return_inverse=True)
    inverse = inverse.ravel()
    index = {tuple(key): i for i, key in enumerate(cells.tolist())}
    parent = list(range(len(cells)))

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i, (x, y) in enumerate(cells.tolist()):
        for dx, dy in ((1, -1), (1, 0), (1, 1), (0, 1)):
            j = index.get((x+dx, y+dy))
            if j is not None:
                a, b = root(i), root(j)
                if a != b:
                    parent[a] = b
    group = np.array([root(i) for i in range(len(cells))])[inverse]
    found = []
    for label in np.unique(group):
        members = np.flatnonzero(group == label)
        if len(members) < min_points:
            continue
        chunk = points[members]
        low, high = chunk.min(axis=0), chunk.max(axis=0)
        size = high-low
        if not min_height <= size[2] <= max_height or max(size[0], size[1]) > max_extent:
            continue
        centre = np.array([(low[0]+high[0])/2, (low[1]+high[1])/2, low[2]])
        found.append((members, centre, size, float(high[2])))
    return found


def ground_level(points, cell=1.0):
    """Lowest ground return of each 1 m column of the scan: {(i, j): z}."""
    if not len(points):
        return {}
    keys = np.floor(points[:, :2]/cell).astype(np.int64)
    order = np.lexsort((points[:, 2], keys[:, 1], keys[:, 0]))
    keys, heights = keys[order], points[order, 2]
    first = np.r_[True, (keys[1:] != keys[:-1]).any(axis=1)]
    return dict(zip(map(tuple, keys[first].tolist()), heights[first].tolist()))


def clearance(level, centre, size, cell=1.0, reach=1):
    """Height of the cluster base above the nearest known ground, None if unknown."""
    x0, y0 = int(np.floor((centre[0]-size[0]/2)/cell))-reach, int(np.floor((centre[1]-size[1]/2)/cell))-reach
    x1, y1 = int(np.floor((centre[0]+size[0]/2)/cell))+reach, int(np.floor((centre[1]+size[1]/2)/cell))+reach
    heights = [level[(i, j)] for i in range(x0, x1+1) for j in range(y0, y1+1) if (i, j) in level]
    return None if not heights else float(centre[2]-np.median(heights))


class Track:
    ids = itertools.count(1)

    def __init__(self, centre, size, stamp):
        self.id = next(Track.ids)
        self.state = np.array([centre[0], centre[1], 0.0, 0.0])
        self.cov = np.diag([0.3, 0.3, 4.0, 4.0])
        self.z = float(centre[2])
        self.size = np.asarray(size, dtype=float)
        self.first = centre[:2].copy()
        self.travel = 0.0
        self.hits, self.misses = 1, 0
        self.born = self.stamp = stamp
        self.path = [[round(float(centre[0]), 2), round(float(centre[1]), 2), round(self.z, 2)]]
        self.recent = [(stamp, float(centre[0]), float(centre[1]))]   # last seconds, for straightness

    def straightness(self, seconds=2.0):
        """Net displacement over path length, and that displacement, in the last seconds."""
        if len(self.recent) < 3:
            return 0.0, 0.0
        xy = np.array([r[1:] for r in self.recent])
        length = float(np.hypot(*np.diff(xy, axis=0).T).sum())
        net = float(np.hypot(*(xy[-1]-xy[0])))
        return (net/length if length > 1e-6 else 0.0), net

    def predict(self, stamp, accel=2.0):
        dt = max(0.0, stamp-self.stamp)
        f = np.eye(4)
        f[0, 2] = f[1, 3] = dt
        q = accel**2*np.array([[dt**4/4, 0, dt**3/2, 0], [0, dt**4/4, 0, dt**3/2],
                               [dt**3/2, 0, dt**2, 0], [0, dt**3/2, 0, dt**2]])
        return f @ self.state, f @ self.cov @ f.T + q

    def update(self, centre, size, stamp, noise=0.15):
        state, cov = self.predict(stamp)
        h = np.zeros((2, 4))
        h[0, 0] = h[1, 1] = 1
        s = h @ cov @ h.T + np.eye(2)*noise**2
        gain = cov @ h.T @ np.linalg.inv(s)
        self.state = state + gain @ (centre[:2]-h @ state)
        self.cov = (np.eye(4)-gain @ h) @ cov
        self.z = 0.7*self.z+0.3*float(centre[2])
        self.size = 0.7*self.size+0.3*np.asarray(size)
        self.travel = max(self.travel, float(np.hypot(*(self.state[:2]-self.first))))
        self.hits += 1
        self.misses = 0
        self.stamp = stamp
        self.recent.append((stamp, float(self.state[0]), float(self.state[1])))
        self.recent = [r for r in self.recent if r[0] >= stamp-2.0]
        point = [round(float(self.state[0]), 2), round(float(self.state[1]), 2), round(self.z, 2)]
        if math.dist(point[:2], self.path[-1][:2]) > 0.2:
            self.path.append(point)
            del self.path[:-60]


class Tracker:
    def __init__(self, config=None):
        config = config or {}
        self.confirm = int(config.get('track_confirm', 3))
        self.min_travel = float(config.get('track_min_travel_m', 0.6))
        self.max_age = float(config.get('track_max_age_s', 1.2))
        self.gate = float(config.get('track_gate_m', 1.2))
        self.max_clearance = float(config.get('track_max_clearance_m', 0.7))
        self.max_height = float(config.get('track_max_height_m', 3.0))
        self.min_age = float(config.get('track_min_age_s', 0.8))
        self.tracks = []

    def reset(self):
        self.tracks = []

    def step(self, points, labels, stamp, ground_at=None, sensor=None):
        """Update the tracks with one scan; returns the confirmed objects.

        `ground_at(xy, radius)` gives the fused terrain height (elevation map);
        without it, the ground returns of this scan are used. `sensor` (x, y):
        what lies within a metre of it is the robot's own body, not an object."""
        dynamic = labels == 3
        candidates = clusters(points[dynamic], max_height=self.max_height)
        if sensor is not None:
            candidates = [c for c in candidates if math.hypot(c[1][0]-sensor[0], c[1][1]-sensor[1]) > 1.0]
        found = []
        if candidates:
            level = ground_level(points[labels == 1])
            fused = [ground_at(c[1][:2], 1.0+0.5*max(c[2][0], c[2][1]))[0] if ground_at else np.nan
                     for c in candidates]
            for cluster, terrain in zip(candidates, fused):
                gap = None if np.isnan(terrain) else float(cluster[1][2]-terrain)
                if gap is None:
                    gap = clearance(level, cluster[1], cluster[2])
                # Unknown ground: keep only what stands low, like a person next to the robot.
                if gap is not None and gap <= self.max_clearance:
                    found.append(cluster)
        predicted = [track.predict(stamp)[0] for track in self.tracks]
        pairs = []
        for t, state in enumerate(predicted):
            reach = self.gate+0.5*max(0.0, stamp-self.tracks[t].stamp)*3
            for c, (_, centre, _, _) in enumerate(found):
                distance = math.hypot(centre[0]-state[0], centre[1]-state[1])
                if distance < reach:
                    pairs.append((distance, t, c))
        used_t, used_c = set(), set()
        for _, t, c in sorted(pairs):
            if t in used_t or c in used_c:
                continue
            used_t.add(t)
            used_c.add(c)
            _, centre, size, _ = found[c]
            self.tracks[t].update(centre, size, stamp)
        for t, track in enumerate(self.tracks):
            if t not in used_t:
                track.misses += 1
        for c, (_, centre, size, _) in enumerate(found):
            if c not in used_c:
                self.tracks.append(Track(centre, size, stamp))
        self.tracks = [t for t in self.tracks if stamp-t.stamp <= self.max_age and t.stamp <= stamp+1]
        return self.objects(stamp)

    def objects(self, stamp):
        result = []
        for track in self.tracks:
            if track.hits < self.confirm or track.misses > 1:
                continue
            vx, vy = (float(v) for v in track.state[2:])
            speed = math.hypot(vx, vy)
            straight, net = track.straightness()
            # Something that goes somewhere: it has travelled, still moves, and
            # does so in a steady direction (foliage swings back and forth).
            # Sustained: a centroid that jumps for a few scans (labels still settling
            # at start-up, a partly hidden pole) is not a moving object.
            moving = (stamp-track.born >= self.min_age and track.travel >= self.min_travel
                      and speed > 0.25 and straight > 0.6 and net > 0.3)
            result.append(dict(id=track.id, x=round(float(track.state[0]), 2),
                y=round(float(track.state[1]), 2), z=round(track.z, 2),
                size=[round(float(v), 2) for v in track.size],
                vx=round(vx, 2), vy=round(vy, 2), speed=round(speed, 2),
                heading=round(math.atan2(vy, vx), 3), moving=moving,
                age=round(stamp-track.born, 1), path=track.path))
        return result
