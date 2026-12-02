"""Synthetic robot, to try the viewer without a LiDAR: `"source": "demo"` in robots.json.

A 32-beam sensor in a synthetic world (synthetic_lidar.py). Nothing is published:
scans go straight to the robot's worker. Two worlds, chosen by `"scene"` on the
robots: "campus" (default), a 90 × 60 m district with six buildings, streets, a
roundabout, a ring road, four pedestrians and two cars; "yard", the small
closed yard of the first demo, kept for the tests.

All the demo robots share one `World`: the pedestrians and the car go round
closed circuits without ever jumping, stop when a robot stands in their way and
set off again; each robot's LiDAR sees them, and the other robots.

With `"drive": true` the robot obeys velocity commands (unicycle model, stopped
by walls and trunks), so that the exploration can be tried end to end:
`"start": [x, y, heading in degrees]` places it. Otherwise it follows a fixed
back-and-forth path.
"""
import math
import threading
import time
import numpy as np
from sources.base import Scan
from sources import synthetic_lidar as L

PERIOD = 40.0     # of the fixed back-and-forth path of a robot that is not driven
BODY = 0.45       # collision radius of the simulated robot
ROBOT = ((0.45, 0.32), 0.5)   # half length, half width and height of a robot body, as others see it


def yard():
    """64 × 22 m closed yard: two inner walls, two pedestrians, one car."""
    terrain = lambda x, y: 0.7*np.sin(np.asarray(x)/9.0)*np.cos(np.asarray(y)/11.0) + 0.035*np.asarray(x)
    yard = L.Scene(terrain, seed=4, grass=0.12, grass_share=0.25)
    yard.box(0, 11, 64, 0.5, 4).box(0, -11, 64, 0.5, 3.5)       # long walls
    yard.box(-32, 0, 0.5, 22, 3).box(32, 0, 0.5, 22, 3)         # ends: the yard is closed
    yard.box(-12, 4.5, 0.4, 9, 2.5).box(14, -5, 0.4, 8, 2.5)    # inner walls to go around
    for x in (-24, -10, 6, 20):
        yard.box(x, 13.5, 6, 4, 6)
    for x in (-18, -4, 12, 26):
        yard.tree(x, 8)
    for x in (-15, 0, 15):
        yard.pole(x, -8.5)
    for x in (-22, 4, 22):
        yard.box(x, -6.8, 4.2, 1.8, 1.5)             # parked cars
    # Circuits that stay clear of every wall, trunk and parked car.
    yard.patrol([(-28, -3), (-16, -3), (-16, 2.5), (-28, 2.5)], 1.3, 0.5, 0.5, 1.75)   # pedestrian, west
    yard.patrol([(28, 5.5), (18, 5.5), (18, 0.5), (28, 0.5)], 1.1, 0.5, 0.5, 1.7)      # pedestrian, east
    yard.patrol([(-9, -4), (10, -4), (10, 5), (-9, 5)], 3.0, 4.2, 1.8, 1.5)            # car, round the middle
    yard.patrols[1].s, yard.patrols[2].s = 9.0, 20.0
    return yard


def campus():
    """90 × 60 m district: an avenue with a roundabout between two rows of three
    buildings, four cross streets, a ring road along the outer wall."""
    terrain = lambda x, y: 0.9*np.sin(np.asarray(x)/14.0)*np.cos(np.asarray(y)/12.0) + 0.02*np.asarray(x)
    town = L.Scene(terrain, seed=5, grass=0.12, grass_share=0.2)
    town.box(0, 30, 90.5, 0.5, 3.5).box(0, -30, 90.5, 0.5, 3.5)      # outer wall
    town.box(-45, 0, 0.5, 60, 3.5).box(45, 0, 0.5, 60, 3.5)
    # Buildings: north row, then south row. Streets of 10 m between them.
    town.box(-27, 15, 18, 12, 6).box(1, 15, 18, 10, 7).box(28, 15, 16, 14, 5)
    town.box(-31, -15, 14, 12, 5).box(-4, -15, 20, 10, 7).box(25, -15, 18, 14, 6)
    town.cylinders.append((0.0, 0.0, 2.0, 1.1))                       # roundabout
    for x, y in ((-28, 6.3), (14, 6.3), (30, 6.3), (-30, -6.3), (-10, -6.3), (20, -6.3)):
        town.box(x, y, 4.2, 1.8, 1.5)                                 # parked cars along the avenue
    for x, y in ((-38, 5.5), (-20, 5.5), (22, 5.5), (37.5, 5.5), (-38, -5.5), (-20, -5.5), (8, -5.5), (37.5, -5.5),
                 (-38, 23.5), (38, 24), (-38.5, -23.5), (37, -23.5), (-13, 28.3), (15, 28.3), (-19, -28.3), (11, -28.3)):
        town.tree(x, y)
    for x in (-34, -12, 12, 34):
        town.pole(x, 7.6).pole(x, -7.6)
    # Everything that moves keeps to its own circuit, clear of walls, trunks and parked cars.
    town.patrol([(-34, -3.6), (34, -3.6), (34, 3.6), (-34, 3.6)], 3.2, 4.2, 1.8, 1.5)    # car on the avenue
    town.patrol([(-41.5, -26), (40.8, -26), (40.8, 26), (-41.5, 26)], 4.0, 4.2, 1.8, 1.5)  # car on the ring road
    town.patrol([(-16, 10.5), (-10, 10.5), (-10, 20.5), (-16, 20.5)], 1.3, 0.5, 0.5, 1.75)  # pedestrians in
    town.patrol([(18, 20.5), (12, 20.5), (12, 9.5), (18, 9.5)], 1.1, 0.5, 0.5, 1.7)         # the cross streets
    town.patrol([(-22, -20.5), (-16, -20.5), (-16, -10), (-22, -10)], 1.2, 0.5, 0.5, 1.8)
    town.patrol([(14, -9.5), (8, -9.5), (8, -21), (14, -21)], 1.4, 0.5, 0.5, 1.65)
    for patrol, offset in zip(town.patrols, (30.0, 90.0, 5.0, 14.0, 22.0, 9.0)):
        patrol.s = offset
    return town


SCENES = dict(campus=campus, yard=yard)


def scene(name='campus'):
    return SCENES[name]()


class World:
    """The one yard all the demo robots live in: who is where, right now."""

    def __init__(self, name='campus'):
        self.name = name
        self.scene = scene(name)
        self.robots = {}          # robot id -> (x, y, heading)
        self.lock = threading.Lock()
        self.running = True
        threading.Thread(target=self.run, daemon=True).start()

    def place(self, robot, x, y, heading):
        with self.lock:
            self.robots[robot] = (x, y, heading)

    def bodies(self, viewer):
        """What a robot's LiDAR can hit besides the fixed scene."""
        with self.lock:
            seen = [(*patrol.pose(), patrol.half, patrol.height, L.MOVING) for patrol in self.scene.patrols]
            seen += [(x, y, heading, *ROBOT, L.STATIC) for robot, (x, y, heading) in self.robots.items()
                     if robot != viewer]
        return seen

    def blocked(self, patrol):
        """A robot stands in the way: just ahead, within the width of the path."""
        x, y, heading = patrol.pose()
        reach, width = 2.0+patrol.half[0]+0.6*patrol.speed, patrol.half[1]+0.9
        for rx, ry, _ in self.robots.values():
            ahead = (rx-x)*math.cos(heading)+(ry-y)*math.sin(heading)
            aside = -(rx-x)*math.sin(heading)+(ry-y)*math.cos(heading)
            if 0 < ahead < reach and abs(aside) < width:
                return True
        return False

    def run(self, dt=0.05):
        while self.running:
            with self.lock:
                for patrol in self.scene.patrols:
                    # Brake hard, set off gently: nobody teleports, nobody drives through a robot.
                    target = 0.0 if self.blocked(patrol) else patrol.speed
                    change = target-patrol.velocity
                    patrol.velocity += max(-4.0*dt, min(1.5*dt, change))
                    patrol.s += patrol.velocity*dt
            time.sleep(dt)


WORLD = None


def world(name='campus'):
    """The world shared by the demo robots; made by the first of them."""
    global WORLD
    if WORLD is None or not WORLD.running:
        WORLD = World(name)
    return WORLD


def shutdown():
    """Stop the world (the viewer is leaving the demo); the next demo starts a new one."""
    global WORLD
    if WORLD is not None:
        WORLD.running = False
        WORLD = None


class DemoSource:
    def __init__(self, config, worker, rate=5.0):
        self.config, self.worker, self.rate = config, worker, rate
        self.world = world(config.get('scene', 'campus'))
        self.scene = self.world.scene
        self.poses = {}
        self.lock = threading.Lock()
        self.running = True
        self.can_command = bool(config.get('drive'))
        x, y, heading = config.get('start', [0.0, 0.0, 0.0])
        self.state = [float(x), float(y), math.radians(heading)]
        self.twist, self.twist_at = (0.0, 0.0), 0.0
        self.started = time.monotonic()
        self.threads = [threading.Thread(target=self.run, daemon=True)]
        if self.can_command:
            self.threads.append(threading.Thread(target=self.integrate, daemon=True))
        for thread in self.threads:
            thread.start()

    # --- Pose -------------------------------------------------------------
    def scripted(self, t):
        x = 16+8*math.sin(2*math.pi*t/PERIOD)       # back and forth on the avenue
        return x, 0.0, 0.0 if math.cos(2*math.pi*t/PERIOD) >= 0 else math.pi

    def pose(self, t):
        if self.can_command:
            with self.lock:
                x, y, heading = self.state
        else:
            x, y, heading = self.scripted(t)
        self.world.place(self.config['id'], x, y, heading)
        origin = np.array([x, y, float(self.scene.ground_z(x, y))+0.9])
        return L.yaw_matrix(heading), origin

    def collides(self, x, y):
        for bx, by, hx, hy, _ in self.scene.boxes:
            if abs(x-bx) < hx+BODY and abs(y-by) < hy+BODY:
                return True
        if any(math.hypot(x-cx, y-cy) < radius+BODY for cx, cy, radius, _ in self.scene.cylinders):
            return True
        # Pedestrians, the car and the other robots are solid too.
        for bx, by, heading, half, _, _ in self.world.bodies(self.config['id']):
            dx, dy = x-bx, y-by
            ahead, aside = dx*math.cos(heading)+dy*math.sin(heading), -dx*math.sin(heading)+dy*math.cos(heading)
            if abs(ahead) < half[0]+BODY and abs(aside) < half[1]+BODY:
                return True
        return False

    def integrate(self, dt=0.05):
        """Unicycle model; a command older than half a second is dropped (watchdog)."""
        while self.running:
            with self.lock:
                linear, angular = self.twist if time.monotonic()-self.twist_at < 0.5 else (0.0, 0.0)
                x, y, heading = self.state
                heading += angular*dt
                nx, ny = x+linear*math.cos(heading)*dt, y+linear*math.sin(heading)*dt
                # Blocked by what it would run into; free to leave if something came onto it.
                if self.collides(nx, ny) and not self.collides(x, y):
                    nx, ny = x, y
                self.state = [nx, ny, heading]
            time.sleep(dt)

    def command(self, linear, angular):
        if not self.can_command:
            raise RuntimeError('Ce robot de démonstration suit un trajet fixe')
        with self.lock:
            self.twist, self.twist_at = (float(linear), float(angular)), time.monotonic()

    def latest_pose(self):
        t = time.monotonic()-self.started
        rotation, origin = self.pose(t)
        return (*self.worker.aligned_pose(rotation, origin), t, 0.0)

    def lookup(self, target, source, stamp):
        with self.lock:
            return self.poses[stamp]

    # --- Scans ------------------------------------------------------------
    def run(self):
        while self.running:
            t = time.monotonic()-self.started
            rotation, origin = self.pose(t)
            sensor, _ = L.cast(self.scene, origin, rotation, t, columns=512,
                               bodies=self.world.bodies(self.config['id']))
            with self.lock:
                self.poses[t] = (rotation, origin)
                for old in [key for key in self.poses if key < t-30]:
                    del self.poses[old]
            self.worker.receive(Scan(t, t, 'demo', sensor, len(sensor)))
            time.sleep(max(0.0, 1/self.rate-(time.monotonic()-self.started-t)))

    def close(self):
        self.running = False
