"""Watch over a post: who walks around it, one of ours or a stranger.

Each robot's tracker follows the moving objects it sees (perception/objects.py),
with its own numbering and only while it sees them. This module turns what the
whole fleet sees into *contacts*, one per person, for the supervisor who stands
at the post:

1. sightings: the tracked objects of every robot, less the robots themselves
   (each is seen moving by the others) and what has not the size of a person.
   A contact is only shown once it has gone somewhere: a LiDAR ring sliding
   along a fallen trunk looks like motion, but stays low and goes nowhere;
2. fusion: a sighting joins the closest contact within a gate; two robots that
   see the same person feed one contact. A contact out of sight stays on the
   map where it was last seen, for `memory_s`, and is picked up again there;
3. identification: the people of the post carry a beacon. A contact that keeps
   close to a beacon is one of ours (`ami`); one that has been watched for
   `identify_s` without any beacon near is not (`ennemi`); until then it is
   unknown (`inconnu`). A LiDAR alone cannot tell them apart: the beacon does;
4. alert: a stranger in sight closer to the post than `alert_m`.

`Contacts` is the logic, without clock nor thread; `Watch` runs it on the
robots of the viewer. Enabled by a `"surveillance"` block in the configuration.
"""
import itertools
import math
import threading
import time
import numpy as np

DEFAULTS = dict(
    post=[0.0, 0.0],         # where the supervisor stands, in the common frame
    radius_m=50.0,           # the area under watch
    alert_m=25.0,            # a stranger closer than this raises the alert…
    alert_hold_s=5.0,        # …which holds this long once he is out of sight
    badge_m=2.0,             # a contact this close to a friendly beacon is that friend
    gate_m=2.0,              # a sighting this close to a contact is that contact
    identify_s=1.5,          # watched this long without a beacon near: not one of ours
    memory_s=20.0,           # a contact out of sight is kept this long, where it was last seen
    still_s=8.0,             # a contact that has not moved for this long is only followed if it moves again
    period_s=0.2,
    max_footprint_m=1.6,     # larger than a person: not a contact
    max_height_m=2.2,
    min_height_m=0.8,        # lower than that when first seen: not a person either
    min_travel_m=1.0,        # a contact is shown once it has gone this far from where it appeared
)
COMPASS = ('N', 'NE', 'E', 'SE', 'S', 'SO', 'O', 'NO')


def bearing(dx, dy):
    """Compass direction of (dx, dy) — x to the east, y to the north — and its angle in degrees."""
    degrees = math.degrees(math.atan2(dx, dy)) % 360
    return COMPASS[int((degrees+22.5)//45) % 8], degrees


class Contact:
    ids = itertools.count(1)

    def __init__(self, x, y, z, now):
        self.id = next(Contact.ids)
        self.x, self.y, self.z = x, y, z
        self.vx = self.vy = 0.0
        self.size = [0.5, 0.5, 1.7]
        self.first = self.last = self.moved = now
        self.start, self.travel = (x, y), 0.0
        self.updates = 0
        self.score = 0.0          # seconds near a beacon, less seconds away from any
        self.kind, self.name = 'inconnu', None
        self.seen_by = []
        self.path = [[round(x, 2), round(y, 2), round(z, 2)]]


class Contacts:
    def __init__(self, config=None):
        self.config = {**DEFAULTS, **(config or {})}
        self.contacts = []

    def update(self, sightings, fleet, badges, now):
        """One round. sightings: [(robot id, tracked object)] from every robot;
        fleet: [(x, y)] of the robots; badges: [(name, x, y)] of the friendly
        beacons heard. Returns the contacts to show, strangers first, closest first."""
        config = self.config
        people = [(robot, item) for robot, item in sightings
                  if max(item['size'][:2]) <= config['max_footprint_m'] and item['size'][2] <= config['max_height_m']
                  and all(math.hypot(item['x']-x, item['y']-y) > 1.5 for x, y in fleet)]
        seen, born = {}, []
        for robot, item in people:
            best = None
            for contact in self.contacts+born:
                lost = now-contact.last
                # Something that stands still where a contact stopped long ago is the scenery.
                if not item['moving'] and now-contact.moved > config['still_s']:
                    continue
                ahead = min(lost, 3.0)
                gap = math.hypot(item['x']-contact.x-contact.vx*ahead, item['y']-contact.y-contact.vy*ahead)
                if gap < config['gate_m']+min(lost, 4.0) and (best is None or gap < best[0]):
                    best = (gap, contact)
            # Somebody new (another robot may see the same person in this very round).
            if best is None and item['moving'] and item['size'][2] >= config['min_height_m']:
                best = (0.0, Contact(item['x'], item['y'], item['z'], now))
                born.append(best[1])
            if best:
                seen.setdefault(best[1].id, []).append((robot, item))
        self.contacts += born

        for contact in self.contacts:
            group = seen.get(contact.id)
            if not group:
                continue
            items = [entry[1] for entry in group]
            step = min(now-contact.last, 0.5) if contact.updates else config['period_s']
            contact.x, contact.y, contact.z = (float(np.mean([item[key] for item in items])) for key in 'xyz')
            contact.vx, contact.vy = (float(np.mean([item[key] for item in items])) for key in ('vx', 'vy'))
            contact.size = [max(item['size'][k] for item in items) for k in range(3)]
            contact.seen_by = sorted({entry[0] for entry in group})
            contact.last = now
            contact.updates += 1
            contact.travel = max(contact.travel, math.hypot(contact.x-contact.start[0], contact.y-contact.start[1]))
            if any(item['moving'] for item in items):
                contact.moved = now
            point = [round(contact.x, 2), round(contact.y, 2), round(contact.z, 2)]
            if math.dist(point[:2], contact.path[-1][:2]) > 0.3:
                contact.path.append(point)
                del contact.path[:-80]
            # Identification: time spent near a beacon against time spent away from all of them.
            near = min(((math.hypot(contact.x-x, contact.y-y), name) for name, x, y in badges), default=None)
            carried = near is not None and near[0] < config['badge_m']
            contact.score = max(-2*config['identify_s'], min(2*config['identify_s'], contact.score+(step if carried else -step)))
            if carried and contact.score >= 0.4:
                contact.kind, contact.name = 'ami', near[1]
            elif contact.score <= -config['identify_s']:
                contact.kind, contact.name = 'ennemi', None

        # A beacon names one person: once that friend is in sight again, the mark left
        # where he was lost is his too, not somebody else's.
        named = {c.name for c in self.contacts if c.kind == 'ami' and c.last == now}
        self.contacts = [c for c in self.contacts if not (c.kind == 'ami' and c.name in named and c.last < now)]
        # Forget what has been out of sight for too long, or was never seen twice.
        self.contacts = [c for c in self.contacts if now-c.last <= (config['memory_s'] if c.updates >= 3 else 1.0)]
        # Two contacts that ended up on the same person: the older one stays.
        for contact in sorted(self.contacts, key=lambda c: c.first):
            if contact in self.contacts and now-contact.last < 0.5:
                self.contacts = [c for c in self.contacts if c is contact or now-c.last >= 0.5
                                 or math.hypot(c.x-contact.x, c.y-contact.y) > 1.0]
        return self.shown(now)

    def shown(self, now):
        config = self.config
        px, py = config['post'][:2]
        result = []
        for contact in self.contacts:
            if contact.updates < 3 or contact.travel < config['min_travel_m']:
                continue
            distance = math.hypot(contact.x-px, contact.y-py)
            compass, degrees = bearing(contact.x-px, contact.y-py)
            lost = now-contact.last
            speed = math.hypot(contact.vx, contact.vy)
            result.append(dict(id=contact.id, kind=contact.kind, name=contact.name,
                x=round(contact.x, 2), y=round(contact.y, 2), z=round(contact.z, 2),
                size=[round(float(v), 2) for v in contact.size],
                vx=round(contact.vx, 2), vy=round(contact.vy, 2), speed=round(speed, 2),
                range_m=round(distance, 1), bearing=compass, bearing_deg=round(degrees),
                seen_by=contact.seen_by, lost_s=round(lost, 1) if lost > 1.0 else 0,
                followed_s=round(now-contact.first, 1), path=contact.path,
                alert=contact.kind == 'ennemi' and distance < config['alert_m'] and lost < config['alert_hold_s']))
        order = dict(ennemi=0, inconnu=1, ami=2)
        return sorted(result, key=lambda c: (order[c['kind']], c['range_m']))


class Watch:
    """The contacts of the robots of the viewer, kept up to date in the background."""

    def __init__(self, workers, config=None):
        self.config = {**DEFAULTS, **(config or {})}
        self.workers = workers
        self.contacts = Contacts(self.config)
        self.lock = threading.Lock()
        self.summary = dict(available=True, post=[*self.config['post'][:2], 0.0], radius_m=self.config['radius_m'],
                            alert_m=self.config['alert_m'], rings={}, contacts=[], alert=False,
                            counts=dict(ami=0, ennemi=0, inconnu=0))
        self.running = True
        # The circles are laid on the terrain, which means waiting for the robots'
        # maps: on their own thread, so that the contacts never wait with them.
        self.threads = [threading.Thread(target=self.run, args=(self.step, self.config['period_s']), daemon=True),
                        threading.Thread(target=self.run, args=(self.survey, 3.0), daemon=True)]
        for thread in self.threads:
            thread.start()

    def run(self, action, period):
        while self.running:
            started = time.monotonic()
            try:
                action(started)
            except Exception as error:      # a robot whose map is being rebuilt: the next round will do
                print(f'surveillance : {error!r}', flush=True)
            end = started+period
            while self.running and time.monotonic() < end:
                time.sleep(min(0.1, max(0.0, end-time.monotonic())))

    def step(self, now):
        sightings, fleet, badges = [], [], {}
        for worker in self.workers.values():
            if not worker.config.get('aligned'):
                continue
            with worker.state_lock:
                pose, objects, completed = worker.pose, list(worker.objects), worker.completed_at
            if pose:
                fleet.append(pose[:2])
            if completed is not None and now-completed < 1.5:        # a silent robot sees nothing
                sightings += [(worker.config['id'], item) for item in objects]
            heard = getattr(getattr(worker, 'source', None), 'badges', None)
            for name, x, y in (heard() if heard else ()):
                badges[name] = (name, x, y)
        contacts = self.contacts.update(sightings, fleet, list(badges.values()), now)
        counts = dict(ami=0, ennemi=0, inconnu=0)
        for contact in contacts:
            counts[contact['kind']] += 1
        with self.lock:
            self.summary = dict(self.summary, contacts=contacts, counts=counts, alert=any(c['alert'] for c in contacts))

    def ground(self, points):
        """Fused terrain height under each (x, y), from whichever robot knows it."""
        heights = np.full(len(points), np.nan, dtype=np.float32)
        for worker in self.workers.values():
            if not worker.config.get('aligned'):
                continue
            with worker.cache_lock:
                found = worker.cache.ground_at(points, 2.0)
            heights = np.where(np.isnan(heights), found, heights)
        return heights

    def survey(self, now):
        """The post and the two circles around it, laid on the terrain known so far."""
        px, py = self.config['post'][:2]
        post = self.ground(np.array([[px, py]]))[0]
        if np.isnan(post):                  # nobody sees the ground under the tent: take it around
            around = self.ground(np.array([[px+4*math.cos(a), py+4*math.sin(a)] for a in np.linspace(0, 6.28, 8)]))
            post = 0.0 if np.isnan(around).all() else float(np.nanmean(around))
        rings = {}
        for name, radius in (('watch', self.config['radius_m']), ('alert', self.config['alert_m'])):
            angles = np.linspace(0, 2*math.pi, 73)
            xy = np.column_stack((px+radius*np.cos(angles), py+radius*np.sin(angles)))
            z = self.ground(xy)
            z = np.where(np.isnan(z), post, z)
            rings[name] = [[round(float(x), 1), round(float(y), 1), round(float(h), 1)] for (x, y), h in zip(xy, z)]
        with self.lock:
            self.summary = dict(self.summary, post=[px, py, round(float(post), 2)], rings=rings)

    def status(self):
        with self.lock:
            return dict(self.summary)

    def close(self):
        self.running = False
        for thread in self.threads:
            thread.join(timeout=5)
