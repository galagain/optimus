"""Small LiDAR simulator with exact labels, to measure ground and motion detection.

A scene is a terrain height function, static boxes and cylinders, porous foliage
spheres (a ray is stopped with some probability, like leaves) and boxes moving on
the terrain. Rays follow a 32-beam spinning sensor comparable to the robots'.
Labels: 0 ground (terrain and grass), 1 static object, 2 foliage, 3 moving object.
"""
import math
import numpy as np

GROUND, STATIC, FOLIAGE, MOVING = 0, 1, 2, 3
MAX_RANGE = 40.0


class Scene:
    def __init__(self, terrain, seed=0, grass=0.0, grass_share=0.0, slope=None, cull=False):
        self.terrain = terrain            # (x, y) arrays -> z
        self.grass, self.grass_share = grass, grass_share
        self.slope = slope                # steepest gradient of the terrain, if known: rays stride over clear air
        self.cull = cull                  # large scene: each object is only tried against the rays that face it
        self.index = None
        self.boxes, self.cylinders, self.spheres, self.movers, self.patrols = [], [], [], [], []
        self.rng = np.random.default_rng(seed)

    def box(self, x, y, sx, sy, height):
        self.boxes.append((x, y, sx/2, sy/2, height))
        return self

    def tree(self, x, y, trunk=0.18, height=3.0, crown=1.6, density=0.45):
        self.cylinders.append((x, y, trunk, height))
        self.spheres.append((x, y, height+crown*0.6, crown, density))
        return self

    def pole(self, x, y, radius=0.08, height=4.0):
        self.cylinders.append((x, y, radius, height))
        return self

    def mover(self, x, y, vx, vy, sx, sy, height):
        self.movers.append((x, y, vx, vy, sx/2, sy/2, height))
        return self

    def patrol(self, points, speed, length, width, height, role=None, name=None):
        self.patrols.append(Patrol(points, speed, length, width, height, role=role, name=name))
        return self

    def near(self, origin, reach):
        """The boxes, cylinders and spheres within `reach` of a sensor at `origin`."""
        sizes = (len(self.boxes), len(self.cylinders), len(self.spheres))
        if self.index is None or self.index[0] != sizes:
            boxes = np.array([(x, y, math.hypot(hx, hy)) for x, y, hx, hy, _ in self.boxes]).reshape(-1, 3)
            cylinders = np.array([(x, y, radius) for x, y, radius, _ in self.cylinders]).reshape(-1, 3)
            spheres = np.array([(x, y, radius) for x, y, _, radius, _ in self.spheres]).reshape(-1, 3)
            self.index = (sizes, boxes, cylinders, spheres)
        return tuple([items[k] for k in np.flatnonzero(np.hypot(table[:, 0]-origin[0], table[:, 1]-origin[1])
                                                       < reach+table[:, 2])]
                     for items, table in zip((self.boxes, self.cylinders, self.spheres), self.index[1:]))

    def ground_z(self, x, y):
        return self.terrain(np.asarray(x, dtype=float), np.asarray(y, dtype=float))


class Patrol:
    """Something that walks or drives round a closed path, turning with it, for ever.

    points: corners of the circuit, each rounded by an arc of `radius` so that
    the heading changes smoothly without the path leaving its lane. `s` is the distance travelled along the path, advanced by whoever
    runs the world (demo_source.py); `pose()` gives (x, y, heading) there."""

    def __init__(self, points, speed, length, width, height, radius=None, role=None, name=None):
        self.role, self.name = role, name       # who it is, for the scenes that tell people apart
        corners = np.asarray(points, dtype=float)
        edges = np.hypot(*(np.roll(corners, -1, axis=0)-corners).T)
        radius = min(3.0, 0.3*float(edges.min())) if radius is None else radius
        path = []
        for k, corner in enumerate(corners):
            # Fillet: leave the edge `reach` before the corner, turn on an arc, join the next edge.
            back, ahead = corners[k-1]-corner, corners[(k+1) % len(corners)]-corner
            back, ahead = back/np.hypot(*back), ahead/np.hypot(*ahead)
            half = math.acos(float(np.clip(back @ ahead, -1, 1)))/2
            reach = radius/math.tan(half)
            bisector = (back+ahead)/np.hypot(*(back+ahead))
            centre = corner+bisector*radius/math.sin(half)
            start, end = corner+back*reach-centre, corner+ahead*reach-centre
            sweep = math.atan2(start[0]*end[1]-start[1]*end[0], start @ end)
            for step in np.linspace(0, 1, max(3, int(abs(sweep)*radius/0.4)+2)):
                c, s_ = math.cos(sweep*step), math.sin(sweep*step)
                path.append(centre+np.array([c*start[0]-s_*start[1], s_*start[0]+c*start[1]]))
        path = np.array(path)
        self.path = path
        steps = np.hypot(*(np.roll(path, -1, axis=0)-path).T)
        self.along = np.concatenate(([0.0], np.cumsum(steps)))
        self.total = float(self.along[-1])
        self.speed, self.half, self.height = speed, (length/2, width/2), height
        self.s, self.velocity = 0.0, 0.0

    def pose(self, s=None):
        s = (self.s if s is None else s) % self.total
        k = int(np.searchsorted(self.along, s, side='right'))-1
        a, b = self.path[k], self.path[(k+1) % len(self.path)]
        t = (s-self.along[k])/max(self.along[k+1]-self.along[k], 1e-9)
        ahead = self.path[(k+2) % len(self.path)]
        heading = math.atan2(*((1-t)*(b-a)+t*(ahead-b))[::-1])      # turns along the segment
        return float(a[0]+t*(b[0]-a[0])), float(a[1]+t*(b[1]-a[1])), heading


def path_distance(path, x, y):
    """Distance from (x, y) to a closed path given by its points."""
    a, b = path, np.roll(path, -1, axis=0)
    edge, to = b-a, np.array([x, y])-a
    t = np.clip((to*edge).sum(axis=1)/np.maximum((edge*edge).sum(axis=1), 1e-12), 0, 1)
    return float(np.hypot(*(to-t[:, None]*edge).T).min())


def oriented_hits(origin, direction, x, y, heading, half, low, high):
    """Entry distance of each ray into a box turned by `heading` about the vertical."""
    c, s = math.cos(heading), math.sin(heading)
    turn = np.array([[c, s, 0], [-s, c, 0], [0, 0, 1]])        # world -> box
    return box_hits(turn @ (origin-np.array([x, y, 0.0])), direction @ turn.T,
                    np.array([-half[0], -half[1], low]), np.array([half[0], half[1], high]))


def box_hits(origin, direction, low, high):
    """Slab test: entry distance of each ray into an axis-aligned box, inf if missed."""
    with np.errstate(divide='ignore', invalid='ignore'):
        first = (low-origin)/direction
        second = (high-origin)/direction
    near, far = np.minimum(first, second).max(axis=1), np.maximum(first, second).min(axis=1)
    return np.where((near <= far) & (far > 0) & (near > 0), near, np.inf)


def circle_hits(origin, direction, cx, cy, radius):
    """Entry and exit distances along each ray through a vertical cylinder of infinite height."""
    ox, oy = origin[0]-cx, origin[1]-cy
    a = direction[:, 0]**2+direction[:, 1]**2
    b = 2*(ox*direction[:, 0]+oy*direction[:, 1])
    c = ox*ox+oy*oy-radius*radius
    disc = b*b-4*a*c
    ok = (disc > 0) & (a > 1e-12)
    root = np.sqrt(np.where(ok, disc, 0))
    with np.errstate(divide='ignore', invalid='ignore'):
        near, far = (-b-root)/(2*a), (-b+root)/(2*a)
    return np.where(ok, near, np.inf), np.where(ok, far, -np.inf)


def cast(scene, origin, rotation, time, beams=32, columns=720, noise=0.02, dropout=0.09, bodies=()):
    """One sweep. Returns sensor-frame points and their labels.

    bodies: turned boxes present at this instant (patrols, other robots), each
    (x, y, heading, (half length, half width), height above the ground, label)."""
    elevation = np.radians(np.linspace(-22, 22, beams))
    azimuth = np.linspace(-np.pi, np.pi, columns, endpoint=False)
    az, el = np.meshgrid(azimuth, elevation)
    local = np.column_stack((np.cos(el.ravel())*np.cos(az.ravel()),
                             np.cos(el.ravel())*np.sin(az.ravel()), np.sin(el.ravel())))
    direction = local @ rotation.T
    count = len(direction)
    rng = scene.rng
    best = np.full(count, np.inf)
    label = np.full(count, -1)
    boxes, cylinders, spheres = scene.boxes, scene.cylinders, scene.spheres
    if scene.cull:
        # A forest holds hundreds of trunks: keep those in range, and try each one
        # against the few rays that point its way instead of the whole sweep.
        boxes, cylinders, spheres = scene.near(origin, MAX_RANGE)
        bearing = np.arctan2(direction[:, 1], direction[:, 0])
        order = np.argsort(bearing)
        bearing = bearing[order]

    def facing(x, y, radius):
        """(ray indices or None for all, their directions) that may meet a vertical
        cylinder of `radius` around (x, y)."""
        distance = math.hypot(x-origin[0], y-origin[1])
        if not scene.cull or distance <= radius*1.05:
            return None, direction
        half = math.asin(radius/distance)+0.01
        low = (math.atan2(y-origin[1], x-origin[0])-half+math.pi) % (2*math.pi)-math.pi
        first, high = np.searchsorted(bearing, low), low+2*half
        if high <= math.pi:
            rays = order[first:np.searchsorted(bearing, high, side='right')]
        else:
            rays = np.concatenate((order[first:], order[:np.searchsorted(bearing, high-2*math.pi, side='right')]))
        return rays, direction[rays]

    def take(distance, value, rays=None):
        if rays is None:
            closer = distance < best
            best[closer] = distance[closer]
            label[closer] = value
        else:
            closer = distance < best[rays]
            best[rays[closer]] = distance[closer]
            label[rays[closer]] = value

    for x, y, hx, hy, height in boxes:
        rays, toward = facing(x, y, math.hypot(hx, hy))
        base = float(scene.ground_z(x, y))
        take(box_hits(origin, toward, np.array([x-hx, y-hy, base-1]), np.array([x+hx, y+hy, base+height])), STATIC, rays)
    for x, y, vx, vy, hx, hy, height in scene.movers:
        cx, cy = x+vx*time, y+vy*time
        base = float(scene.ground_z(cx, cy))
        take(box_hits(origin, direction, np.array([cx-hx, cy-hy, base]), np.array([cx+hx, cy+hy, base+height])), MOVING)
    for x, y, heading, half, height, kind in bodies:
        rays, toward = facing(x, y, math.hypot(*half))
        base = float(scene.ground_z(x, y))
        take(oriented_hits(origin, toward, x, y, heading, half, base, base+height), kind, rays)
    for x, y, radius, height in cylinders:
        rays, toward = facing(x, y, radius)
        near, _ = circle_hits(origin, toward, x, y, radius)
        base = float(scene.ground_z(x, y))
        z = origin[2]+np.where(np.isfinite(near), near, 0)*toward[:, 2]
        take(np.where((near > 0) & (z > base-1) & (z < base+height), near, np.inf), STATIC, rays)
    for x, y, z, radius, density in spheres:
        rays, toward = facing(x, y, radius)
        centre = np.array([x, y, float(scene.ground_z(x, y))+z])
        offset = origin-centre
        b = 2*(toward @ offset)
        disc = b*b-4*(offset @ offset-radius*radius)
        ok = disc > 0
        root = np.sqrt(np.where(ok, disc, 0))
        near, far = (-b-root)/2, (-b+root)/2
        # A leaf stops the ray somewhere inside the crown; long chords are denser.
        stopped = ok & (near > 0) & (rng.random(len(toward)) < density*np.clip((far-near)/radius, 0, 1))
        take(np.where(stopped, near+rng.random(len(toward))*(far-near), np.inf), FOLIAGE, rays)

    # Terrain: march along the rays still in the air, then bisect the first crossing.
    grass = np.where(rng.random(count) < scene.grass_share, rng.random(count)*scene.grass, 0.0)
    limit = np.minimum(best, MAX_RANGE)
    step = 0.2
    ground = np.full(count, np.inf)
    rays = np.arange(count)
    heading, reach, blade, previous = direction, limit, grass, np.zeros(count)
    if scene.slope is not None:
        clear = np.full(count, origin[2]-float(scene.ground_z(origin[0], origin[1])))-blade   # height above the grass
    for index in range(1, 40*int(MAX_RANGE/step)):
        if scene.slope is None:
            distance = np.minimum(index*step, reach)
        else:
            # A ray this high above a terrain no steeper than `slope` cannot land sooner.
            distance = np.minimum(previous+np.maximum(step, 0.9*clear/(np.abs(heading[:, 2])+scene.slope)), reach)
        point = origin+distance[:, None]*heading
        height = point[:, 2]-scene.ground_z(point[:, 0], point[:, 1])-blade
        below = height < 0
        if below.any() and scene.slope is not None:
            # The crossing lies within one short step: the terrain is straight over it.
            ground[rays[below]] = previous[below]+(distance[below]-previous[below])*clear[below]/(clear[below]-height[below])
        elif below.any():
            low, high = previous[below], distance[below]
            for _ in range(7):
                middle = (low+high)/2
                p = origin+middle[:, None]*heading[below]
                under = p[:, 2] < scene.ground_z(p[:, 0], p[:, 1])+blade[below]
                high = np.where(under, middle, high)
                low = np.where(under, low, middle)
            ground[rays[below]] = high
        keep = ~below & (distance < reach)
        if not keep.all():
            rays, heading, reach, blade, distance, height = (a[keep] for a in (rays, heading, reach, blade, distance, height))
        previous, clear = distance, height
        if not len(rays) or (scene.slope is None and index >= int(MAX_RANGE/step)):
            break
    take(ground, GROUND)

    keep = np.isfinite(best) & (best < MAX_RANGE) & (best > 0.3) & (rng.random(count) > dropout)
    ranges = best[keep]+rng.normal(0, noise, keep.sum())
    return local[keep]*ranges[:, None], label[keep]


def yaw_matrix(yaw, roll=0.0, pitch=0.0):
    cy, sy, cr, sr, cp, sp = math.cos(yaw), math.sin(yaw), math.cos(roll), math.sin(roll), math.cos(pitch), math.sin(pitch)
    return (np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]])
            @ np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]])
            @ np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]]))


def record(scene, scans=80, rate=10.0, speed=0.0, sensor_height=0.9, tilt=0.0):
    """Sequence of (stamp, sensor points, rotation, origin, labels) along +x."""
    frames = []
    for index in range(scans):
        time = index/rate
        x, y = speed*time, 0.0
        origin = np.array([x, y, float(scene.ground_z(x, y))+sensor_height])
        rotation = yaw_matrix(0.2, roll=tilt, pitch=-tilt)
        sensor, labels = cast(scene, origin, rotation, time)
        frames.append((time, sensor, rotation, origin, labels))
    return frames


def scenes():
    """Three situations: flat street, sloped park, hilly forest (robot moving)."""
    rng = np.random.default_rng(7)

    street = Scene(lambda x, y: np.zeros_like(x), seed=1)
    street.box(0, 9, 60, 0.4, 3).box(0, -9, 60, 0.4, 3)
    for x in (-14, -8, 9, 15):
        street.box(x, 6.5, 4.2, 1.8, 1.5)
    for x in (-12, 0, 12):
        street.pole(x, -7)
    street.mover(-10, 3, 1.4, 0, 0.5, 0.5, 1.75).mover(12, -4, -1.3, 0.2, 0.5, 0.5, 1.75)
    street.mover(-25, -2, 6.0, 0, 4.2, 1.8, 1.5)

    park = Scene(lambda x, y: math.tan(math.radians(12))*x, seed=2, grass=0.25, grass_share=0.5)
    for _ in range(18):
        x, y = rng.uniform(-18, 18, 2)
        if math.hypot(x, y) > 3:
            park.tree(x, y)
    park.box(-6, 10, 8, 0.4, 1.2)
    park.mover(-8, 2.5, 1.4, 0, 0.5, 0.5, 1.75).mover(6, -3, -1.0, 0.6, 0.5, 0.5, 1.75)

    forest = Scene(lambda x, y: 1.0*np.sin(2*np.pi*x/26)*np.cos(2*np.pi*y/26), seed=3,
                   grass=0.3, grass_share=0.6)
    for _ in range(40):
        x, y = rng.uniform(-22, 26, 2)
        if abs(y) > 2.0:
            forest.tree(x, y, crown=rng.uniform(1.2, 2.0))
    forest.mover(10, 1.2, -1.4, 0, 0.5, 0.5, 1.75).mover(-6, -6, 1.0, 1.0, 0.5, 0.5, 1.75)

    return {'rue plate': record(street), 'parc en pente': record(park, tilt=0.05),
            'forêt vallonnée': record(forest, speed=0.5, tilt=0.04)}
