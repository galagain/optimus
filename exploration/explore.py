"""Exploration: shared traversability map, each robot's own view, frontiers, driving.

Two maps, for two questions.

*Where to go* is answered by the map all the robots share and keep (`build_map`). It
only keeps what stays: the ground, and what has been found in the same place for a
couple of seconds (native.cpp). What a robot finds standing somewhere is also on it
while that robot sees it, and `standing_s` longer: a wall from the first look, a car
for the time it is in view. A car, a pedestrian or another robot passing by leaves
nothing behind.

*Where a robot can drive now* is answered by that robot's own view (`local_view`):
within `local_radius_m` of it, what its last `local_scans` scans alone say. Whatever
stands there counts at once, whatever it is, and is forgotten as soon as those scans no
longer see it: nothing piles up. Farther away, and where those scans see nothing (under
the robot, behind a wall), the view is the shared map.

Before 3 Dec 2026 there was one map for both. Every return of everything that had ever
passed was written on it and was only erased when a robot happened to look at the same
place again; after a few minutes of demo the roads were lined with obstacles and slopes
that did not exist, and the robots had nowhere left to go.

Every `period_s` the explorer rebuilds the shared map from the elevation columns of
all the aligned robots (native.cpp), in the common frame:

- a cell is *explored* once its ground has been observed (or a robot drove over
  it); small gaps between LiDAR rings are filled; the blind disc under a robot
  is assumed free;
- it is an *obstacle* when scans keep finding returns in the height band of a
  robot body, *steep* when the smoothed terrain exceeds `max_slope_deg`;
- obstacles are inflated by the robot radius; the rest is *free*, with a cost
  that grows near obstacles and on slopes;
- a *frontier* is a free cell next to a large unknown area. Frontiers are cut
  into zones of a few metres: the tasks.

Each robot gets the zone that is cheapest to reach for what it reveals; a zone
taken by one robot repels the others, so that they spread out. The path comes
from a Dijkstra search over the cost map (native), and a pure-pursuit loop turns
it into velocity commands. A robot stops when its position or its LiDAR goes
silent, when something stands just ahead, or when a moving object comes close.

With `"patrol": true` the robots do not stop once everything is explored: they
make rounds. The area is cut into squares; a robot without a zone goes to the
square nobody has come near for longest, and the others keep away from it.

A robot with `"steering": "ackermann"` (the Patrol) cannot turn on the spot: its path
comes from a search that knows its turning radius and may back up (car_planner.py), and
it is followed in the gear the path asks for (car.py).

A robot can also be sent to a point by hand (`goto`): it leaves the shared tasks,
drives to the reachable cell closest to that point and stays there until it is
told otherwise (another point, `release`, `start` or `stop`).

Nothing moves unless a robot has `"explore": true` in robots.json, its source can
be commanded, and either exploration has been started or the robot has been sent
somewhere by hand (POST /api/explore).
"""
import json
import math
import threading
import time
from types import SimpleNamespace
import numpy as np
import project  # noqa: F401 — vendor/ on the path, for SciPy
from scipy import ndimage
from exploration.deadman import Deadman
from exploration import car
from exploration.car_planner import FORWARD, REVERSE, CarMap, body_cost, plan_route
from exploration.sectors import Sectors
from perception import consistency
from perception.native_backend import (COLUMN_FIELDS, LOCAL_FIELDS, LOCAL_HIT_FIELD,
                                       LOCAL_STANDING_FIELD, SLICE_AGE_FIELD, SLICE_EDGES_M,
                                       SLICE_LIVE_FIELD, SLICE_STAY_FIELD, dijkstra, edt)

UNKNOWN, FREE, MARGIN, OBSTACLE, STEEP, FRONTIER = 0, 1, 2, 3, 4, 5
# Free cells shown apart for a robot with `max_step_m` or `height_m`: something stands
# there, but above its height (it passes under) or below what it rolls over.
UNDER, LOW = 6, 7

DEFAULTS = dict(
    period_s=1.0,            # map and task refresh (wall clock)
    robot_radius_m=0.6,      # circle around the robot body
    safety_m=0.15,           # obstacles are inflated by the radius plus this
    margin_m=1.0,            # farther than that, being close to an obstacle still costs
    max_slope_deg=22.0,
    obstacle_score=3,        # evidence (0..8) from which a column is an obstacle
    min_weight=2,            # ground observations for a cell to count as explored
    gap_fill_m=0.6,          # unknown gaps up to twice this wide are bridged
    blind_radius_m=2.6,      # the LiDAR does not see the ground this close to the robot
    pocket_min_m2=3.0,       # smaller unknown pockets are not worth a visit
    inspect_radius_m=3.0,    # what is still unknown this close to where a robot has been cannot be seen
    standing_s=3.0,          # what a robot found standing this long ago at most is on the shared map; then only what stayed
    local_scans=15,          # a robot's own surroundings are judged on its last scans only: this many…
    local_radius_m=10.0,     # …and this far around it; 0: the shared map alone, as before
    recheck_s=20.0,          # the robots' maps are compared with each other this often
    zone_m=4.0,              # frontiers are cut into zones of about this size
    zone_min_m=1.0,          # shorter pieces of frontier are not zones (4 cells of 0.25 m)
    gain_radius_m=3.0,       # unknown area counted around a zone
    gain_weight=0.35,        # metres of travel one m² of unknown area is worth
    separation_m=6.0,        # two robots' zones repel each other within this distance
    rival_weight=1.0,        # a zone another robot is closer to costs that many times the difference
    sticky_m=6.0,            # a robot keeps its zone unless another is this much better
    goal_tolerance_m=1.0,
    goto_tolerance_m=0.4,    # a robot sent to a point by hand stops this close to it
    patience_s=25.0,         # robot time without getting closer before a zone is given up
    radius_m=60.0,           # nothing is explored farther than this from the origin
    origin=None,             # centre of the area [x, y]; by default where the first robot started
    patrol=False,            # once everything is explored, keep making rounds of the area
    sweep_cell_m=6.0,        # rounds: the area is cut into squares of this size…
    sweep_view_m=12.0,       # …and a square has been looked at when a robot comes this close
    sweep_weight=0.4,        # metres of travel that one second without a look is worth
    sweep_max_s=300.0,       # beyond that, a square does not get any more urgent
    speed_mps=0.8,
    turn_rps=0.8,
    lookahead_m=1.2,
    lookahead_s=0.8,         # ... and at least this long ahead at its speed: 2.4 m at 3 m/s, where
                             # 1.2 m is 0.4 s of travel and the robot swings from side to side
    giveway_min_height_m=0.0,  # moving objects lower than this do not make a robot wait
    sectors=None,            # what is known, what is to identify and what matters most (sectors.py)
    priority_m=25.0,         # metres of travel that one point of importance of a zone is worth
)


# --- Car-like robots ("steering": "ackermann" on the robot) -------------------------
CAR_TURN_RADIUS_M = 1.6          # default turning radius of the routes (rear axle centre)
CAR_AXLE_TO_CENTRE_M = 0.325     # default distance from the rear axle to the robot's middle
CAR_REVERSE_SPEED_MPS = 0.25     # default speed backwards
CAR_ESCAPE_M = 1.5               # a robot standing too close to an obstacle may still leave:
CAR_ESCAPE_COST = 9.0            # cells this near to it are open to its route, at this cost
CAR_ROUTE_GOAL_SHIFT_M = 1.0     # a route is kept while its goal has not moved more than this
ARRIVAL_SLACK_M = 0.15           # a robot sent to a point by hand is there within the
                                 # tolerance plus this
GOTO_RESUME_M = 1.0              # a robot that stopped short of that point sets off again
                                 # once the map opens a cell this much closer to it
CAR_TURNAROUND_CYCLES = 5        # driving cycles stopped before setting off the other way
CAR_STUCK_S = 6.0                # told to move for that long without moving: stuck
CAR_STUCK_TRAVEL_M = 0.25        # "moving" means having covered this distance
CAR_ACCELERATION_MPS2 = 0.5      # 0 to 0.4 m/s in 0.8 s: 1.5 jolted the Patrol (150 kg)
CAR_DECELERATION_MPS2 = 0.8      # planned slowdowns (a turn, the end of a leg); a stop stays
                                 # immediate (halt)
BLOCKED_AFTER_S = 3.0            # something stays in the way that long: its place is marked
BLOCKED_STATIC_S = 120.0         # how long a place found blocked is avoided...
BLOCKED_MOVING_S = 15.0          # ... when only moving objects stood there: people move on
GIVEWAY_REACH_M = 2.5            # a moving object closer than this, ahead, makes a robot wait
GIVEWAY_HALF_WIDTH_M = 1.5       # ... when it is less than this to the side of its way
GIVEWAY_CONFIRM_S = 0.3          # ... and has stayed in its way this long
GIVEWAY_HOLD_S = 1.0             # the robot sets off again once nothing was there this long
OWN_BODY_M = 1.5                 # a "moving object" this close to a robot is that robot itself
DYNAMIC_CLASS = 3                # class of a moving point in a scan (viewer/README.md)
NARROW_COST = 16.0               # a cell of a narrow way (pass_out_m) costs this many open cells...
NARROW_COST_RISE = 8.0           # ... and this many more at its narrowest
# In a narrow way, and from NARROW_AHEAD_M before it, a robot follows its way closely and
# straight: it aims NARROW_LOOKAHEAD_M ahead instead of `lookahead_m`, lines itself up
# within NARROW_ALIGNED_RAD before it advances, and turns on the spot only where its
# rectangle has room on the map (pivot_clear). Without that room it steers while it
# advances, or while it backs when its way lies behind it (Explorer.narrow_command).
# Anywhere else it drives as a robot without narrow ways.
NARROW_AHEAD_M = 2.0
NARROW_RUN_UP_CELLS = 8          # the straight line of a narrow way begins this many cells before it
NARROW_LINE_FAN_RAD = 0.5        # that line: within this angle of the way the search found...
NARROW_LINE_SHIFT_CELLS = 1.5    # ... and this close to its narrowest cell
NARROW_LOOKAHEAD_M = 0.6
NARROW_ALIGNED_RAD = 0.15
NARROW_SPEED_MPS = 0.25
NARROW_REVERSE_MPS = 0.2
NARROW_CREEP_MPS = 0.1           # it moves at least this fast while it steers towards a way to its side
NARROW_TURN_RPS = 0.3            # steering while it advances; a turn on the spot keeps `turn_rps`
NARROW_PIVOT_LEAST_RPS = 0.25    # slower than this, a robot does not turn on the spot at all
NARROW_SIDE_M = 0.03             # the live scan must leave its width plus this clear, each side
# In a narrow way, before each command, the rectangle of the robot is moved along that
# command over the map: FOOTPRINT_HORIZON_S ahead (0.3 m at 0.3 m/s, twice what it needs
# to stop), a pose every FOOTPRINT_STEP_S, a turn on the spot every FOOTPRINT_TURN_STEP_RAD.
FOOTPRINT_HORIZON_S = 1.0
FOOTPRINT_STEP_S = 0.2
FOOTPRINT_TURN_STEP_RAD = 2*math.pi/128     # a whole number of them in a turn: the same headings after ±π
FOOTPRINT_SLACK_M = 0.03         # with half a cell, more than half the diagonal of a cell: all of it counts
BODY_LOW_M = 0.2                 # returns between these heights above the ground are in
BODY_HIGH_M = 1.3                # the way of a robot body
GROUND_CLASS = 1                 # class of a ground point in a scan (viewer/README.md)
STEP_MOST_M = 5.0                # a short move by hand (Explorer.step) goes this far at most...
STEP_MOST_DEG = 360.0            # ... and turns this much at most
STEP_SPEED_MPS = 0.4             # its speed, when the fleet's own is higher
STEP_DONE_M = 0.03               # it is over this close to the distance asked for...
STEP_TURN_DONE_RAD = 0.04        # ... and its turn this close to the angle (about 2°)
STEP_TURN_LEAST_RPS = 0.25       # slower than this, a robot does not turn at all
STEP_PATIENCE_S = 45.0           # wall time after which a move that cannot end is dropped


# --- Robot bodies --------------------------------------------------------------------
# The robots of one fleet differ: a quadruped passes under a table that stops the Patrol,
# the Patrol rolls over a cable that stops a small robot. Each robot reads the shared map
# with its own body: these keys of its entry in robots.json (bodies.json gives them by
# model), else those of "exploration".
BODY_KEYS = ('robot_radius_m', 'body_radius_m', 'safety_m', 'max_slope_deg', 'max_step_m',
             'height_m', 'width_m', 'length_m', 'pass_radius_m')


def robot_body(robot_config, config):
    """The body of one robot (None for a key given nowhere):
    robot_radius_m  circle around the robot;
    body_radius_m   circles covering a car-like robot (its body_circles_m);
    safety_m        kept from obstacles beyond those circles, and beside the live corridor;
    max_slope_deg   steepest slope it climbs;
    max_step_m      it rolls or steps over what stands lower (default: the 0.2 m of the map);
    height_m        it passes under what hangs higher (default: the 1.3 m of the map);
    width_m         its width, for the corridor of the live checks;
    length_m        its length: with its width, the rectangle checked against the map
                    before each command (footprint_clear);
    pass_radius_m   circle it needs to drive straight past something, smaller than
                    robot_radius_m, the circle it needs to turn on the spot (pass_out_m)."""
    return {key: robot_config.get(key, config.get(key)) for key in BODY_KEYS}


def body_key(body):
    """The same key for two robots of the same body: they share one view of the map."""
    return tuple(body[key] for key in BODY_KEYS)


def sized(body):
    """True for a body that gives its own heights: it reads the slices of the columns."""
    return body['max_step_m'] is not None or body['height_m'] is not None


def body_band(body):
    """(low, high): heights above the ground between which something is in its way."""
    low = BODY_LOW_M if body['max_step_m'] is None else body['max_step_m']
    high = BODY_HIGH_M if body['height_m'] is None else body['height_m']
    return low, high


def keep_out_m(body):
    """How far from an obstacle the middle of the robot (or of each circle of a car-like
    robot) must stay."""
    radius = body['robot_radius_m'] if body['body_radius_m'] is None else body['body_radius_m']
    return radius+body['safety_m']


def pass_out_m(body):
    """How far from an obstacle the middle of a robot that drives straight past it must
    stay: its `pass_radius_m` plus its safety distance. None for a robot without
    `pass_radius_m` (it keeps keep_out_m everywhere) and for a car-like one.

    A Scout 2.0 is 0.93 m long and 0.70 m wide: 0.58 m from its middle to a corner, which
    is what it sweeps when it turns on the spot, and 0.35 m to its side, which is all it
    needs to drive along a table. Kept 0.65 m from everything, it found no way through a
    hall whose aisles are 1.2 m wide between the chairs (3 Dec 2026)."""
    if body.get('pass_radius_m') is None or body['body_radius_m'] is not None:
        return None
    return min(body['pass_radius_m']+body['safety_m'], keep_out_m(body))


def trail_radius_m(body):
    """How far around the points of its trail a robot has certainly covered the ground: its
    radius; half its width for a robot with narrow ways (pass_out_m), which drives 0.5 m
    from a wall that its radius would wipe off the map behind it."""
    if pass_out_m(body) is not None and body['width_m'] is not None:
        return body['width_m']/2
    return body['robot_radius_m']


def own_place_m(body):
    """How far around the middle of a robot the map is cleared at every plan: its radius
    and 0.35 m. For a Scout, 0.95 m: about what its LiDAR cannot look at again (nothing
    closer than 0.7 m to the sensor, the ground from 1 m). A robot with narrow ways keeps
    there what stood when it arrived (seen_on_approach)."""
    return body['robot_radius_m']+0.35


def footprint(body):
    """(half length, half width) of the rectangle of a robot with narrow ways, None for
    the others. Without `length_m`: the longest rectangle of that width inside its circle."""
    if pass_out_m(body) is None or body['width_m'] is None:
        return None
    half_width = body['width_m']/2
    if body['length_m'] is not None:
        return body['length_m']/2, half_width
    return math.sqrt(max(body['robot_radius_m']**2-half_width**2, half_width**2)), half_width


def lethal_around(view, x, y, reach):
    """(dx, dy) in metres, from (x, y), of the cells within `reach` that the robot must not
    touch (view.lethal: the very map its way was planned on, so that the check of its
    rectangle never refuses what the plan took for free. A map of its own, with what the
    scans ever found there, was tried on recordings of the real Scout, 3 Dec 2026: where
    people walk, it held marks under the chassis in a quarter of its real moves)."""
    cell = view.cell
    i, j = view.index(x, y)
    r = int(math.ceil(reach/cell))+1
    i0, i1 = max(i-r, 0), min(i+r+1, view.shape[0])
    j0, j1 = max(j-r, 0), min(j+r+1, view.shape[1])
    if i0 >= i1 or j0 >= j1:
        return np.empty(0), np.empty(0)
    ii, jj = np.nonzero(view.lethal[i0:i1, j0:j1])
    return (jj+j0+view.x0+.5)*cell-x, (ii+i0+view.y0+.5)*cell-y


def under_footprint(dx, dy, x, y, yaw, size, margin):
    """Which of the cells (dx, dy: metres from the origin of lethal_around) lie under the
    rectangle `size` of a robot standing at (x, y, yaw) from that origin: those whose
    middle is closer than `margin` to it (footprint_margin_m)."""
    c, s = math.cos(yaw), math.sin(yaw)
    along, across = (dx-x)*c+(dy-y)*s, -(dx-x)*s+(dy-y)*c
    beyond_end, beyond_side = np.maximum(np.abs(along)-size[0], 0), np.maximum(np.abs(across)-size[1], 0)
    return beyond_end**2+beyond_side**2 < margin*margin


def footprint_margin_m(cell):
    """How close to the rectangle of a robot the middle of a cell may be before the cell
    counts as under it: any of the cell may hold what was seen there."""
    return cell/2+FOOTPRINT_SLACK_M


def turn_room_m(body, cell):
    """How far from the middle of the robot the nearest cell where something stands must
    be for it to turn on the spot whatever its heading: its keep-out, and no less than
    what its rectangle sweeps (pivot_clear then holds for any turn)."""
    size = footprint(body)
    if size is None:
        return keep_out_m(body)
    return max(keep_out_m(body), math.hypot(*size)+footprint_margin_m(cell))


def command_clear(view, pose, linear, angular, size, horizon_s=None, turn=None):
    """True when the rectangle of the robot meets nothing new on the map while it obeys
    (linear, angular) for FOOTPRINT_HORIZON_S from `pose` (x, y, yaw). What already lies
    under it does not count: a robot that woke up against something may still leave.
    turn: how far it has to turn at most, in radians; it goes straight after that (its
    turn rate falls with what is left to turn: a second at the rate of now overshoots)."""
    horizon_s = FOOTPRINT_HORIZON_S if horizon_s is None else horizon_s
    x0, y0, yaw = pose
    reach = math.hypot(*size)+abs(linear)*horizon_s+view.cell
    dx, dy = lethal_around(view, x0, y0, reach)
    if not len(dx):
        return True
    margin = footprint_margin_m(view.cell)
    already = under_footprint(dx, dy, 0.0, 0.0, yaw, size, margin)
    steps = max(1, int(math.ceil(horizon_s/FOOTPRINT_STEP_S)))
    dt = horizon_s/steps
    x = y = 0.0
    left = math.inf if turn is None else abs(turn)
    for _ in range(steps):
        turned = math.copysign(min(abs(angular)*dt, left), angular)
        left -= abs(turned)
        yaw += turned
        x += linear*math.cos(yaw)*dt
        y += linear*math.sin(yaw)*dt
        if (under_footprint(dx, dy, x, y, yaw, size, margin) & ~already).any():
            return False
    return True


def pivot_clear(view, pose, turn, size):
    """True when the robot at `pose` (x, y, yaw) can turn by `turn` radians on the spot
    without its rectangle meeting anything new on the map."""
    x0, y0, yaw = pose
    dx, dy = lethal_around(view, x0, y0, math.hypot(*size)+view.cell)
    if not len(dx):
        return True
    margin = footprint_margin_m(view.cell)
    already = under_footprint(dx, dy, 0.0, 0.0, yaw, size, margin)
    # The headings looked at are the same from one call to the next (multiples of the
    # step, and where the turn ends): a turn found clear stays so while it is made.
    step = FOOTPRINT_TURN_STEP_RAD
    low, high = sorted((yaw, yaw+turn))
    headings = [k*step for k in range(int(math.floor(low/step))+1, int(math.ceil(high/step)))]+[yaw+turn]
    for heading in headings:
        if (under_footprint(dx, dy, 0.0, 0.0, heading, size, margin) & ~already).any():
            return False
    return True


def narrow_here(view, points, nearest, x, y, reach):
    """True when something stands closer than `reach` (what the robot needs to turn on the
    spot) to the robot or to its way over the next NARROW_AHEAD_M: it is in a narrow way,
    or about to enter one."""
    def close(px, py):
        dx, dy = lethal_around(view, px, py, reach)
        return bool(len(dx)) and bool((dx*dx+dy*dy < reach*reach).any())
    if close(x, y):
        return True
    # Along the way, a look every cell: its points may lie more than a metre apart.
    left, before = NARROW_AHEAD_M, (x, y)
    for k in range(nearest, len(points)):
        length = math.hypot(points[k][0]-before[0], points[k][1]-before[1])
        steps = max(1, int(math.ceil(min(length, left)/view.cell)))
        for step in range(1, steps+1):
            along = min(length, left)*step/steps
            share = along/length if length > 0 else 1.0
            if close(before[0]+(points[k][0]-before[0])*share, before[1]+(points[k][1]-before[1])*share):
                return True
        left -= length
        if left <= 0:
            break
        before = points[k]
    return False


def point_ahead(points, x, y, ahead):
    """The point of the way `points` (N×2) that lies `ahead` metres along it from where
    the robot stands beside it; its end when the way is shorter. Unlike the first point
    of the way farther than `ahead`, it cuts no corner: a robot that aims at it joins
    each stretch of its way before the next one."""
    best, position, following = None, points[-1], len(points)
    for k in range(len(points)-1):
        stretch = points[k+1]-points[k]
        length2 = float(stretch @ stretch)
        share = 0.0 if length2 == 0 else float(np.clip((np.array([x, y])-points[k]) @ stretch/length2, 0, 1))
        foot = points[k]+share*stretch
        gap = math.hypot(foot[0]-x, foot[1]-y)
        if best is None or gap < best-1e-9:
            best, position, following = gap, foot, k+1
    for k in range(following, len(points)):
        length = math.hypot(*(points[k]-position))
        if length >= ahead:
            return position+(points[k]-position)*(ahead/length) if length > 0 else position
        ahead -= length
        position = points[k]
    return points[-1]


def corridor_half_width_m(body):
    """Half the width of the corridor the live scan must leave clear ahead of the robot:
    half its width plus its safety distance; without `width_m`, its radius less 0.1 m."""
    if body['width_m'] is None:
        return body['robot_radius_m']-0.1
    return body['width_m']/2+body['safety_m']


def slice_bits(body):
    """(in the way, above, below): masks of the height slices (bit k for slice k of
    SLICE_EDGES_M) in the way of `body`, above its height (it passes under) and below what
    it rolls over. A slice partly in its band counts whole: a 0.15 m step reads from 0.10 m."""
    low, high = body_band(body)
    band = above = below = 0
    for k in range(len(SLICE_EDGES_M)-1):
        if SLICE_EDGES_M[k] >= high:
            above |= 1 << k
        elif SLICE_EDGES_M[k+1] <= low:
            below |= 1 << k
        else:
            band |= 1 << k
    return band, above, below


def body_obstacle(score, slices, sliced, body, threshold):
    """Columns in the way of `body`: `slices` (the masks of fuse_columns) in its band. A
    body without `max_step_m` nor `height_m`, and the columns whose robot gave no slices,
    keep the single band of the map (0.2 to 1.3 m above the ground: `score`)."""
    single_band = score >= threshold
    if not sized(body):
        return single_band
    band, _, _ = slice_bits(body)
    return np.where(sliced, (slices & band) != 0, single_band)


def moving_in_the_way(objects, pose, direction, fleet, min_height_m=0.0):
    """True when one of the moving `objects` is close ahead of a robot at `pose` (x, y,
    yaw of its middle), in its direction of travel (FORWARD or REVERSE). One passing
    behind or beside it does not stop it: on 2 Dec 2026 people walking behind the Patrol
    stopped its exploration. `fleet`: (x, y) of every robot; an object close to one of
    them is that robot, seen moving by the LiDAR of the others. `min_height_m`: lower
    objects do not count (`giveway_min_height_m`: while the Patrol drove, 24 of the 200
    "moving" objects were the size of a person, the others still things whose outline
    shifted; what really stands in its way still stops it, by the live corridor)."""
    x, y, yaw = pose
    for item in objects:
        if min_height_m > 0 and item['size'][2] < min_height_m:
            continue
        dx = item['x'] - x
        dy = item['y'] - y
        if math.hypot(dx, dy) >= GIVEWAY_REACH_M:
            continue
        along = (dx * math.cos(yaw) + dy * math.sin(yaw)) * direction
        aside = -dx * math.sin(yaw) + dy * math.cos(yaw)
        if along <= 0.0 or abs(aside) >= GIVEWAY_HALF_WIDTH_M:
            continue
        gaps = [math.hypot(item['x'] - fx, item['y'] - fy) for fx, fy in fleet]
        if min(gaps) <= OWN_BODY_M:
            continue
        return True
    return False


def blocked_memory_s(hits):
    """How long a place found blocked is avoided, given the returns that stood there
    (rows x, y, z, class): people move on, a box does not."""
    static_hits = hits[hits[:, 3] != DYNAMIC_CLASS]
    if len(static_hits) == 0:
        return BLOCKED_MOVING_S
    return BLOCKED_STATIC_S


def returns_in_the_way(cloud, ground_z, pose, direction, start_m, reach_m, half_width_m,
                       band=(BODY_LOW_M, BODY_HIGH_M)):
    """Rows of `cloud` (x, y, z, class) standing where the robot is about to drive.

    pose: (x, y, yaw) of the middle of the robot; direction: FORWARD or REVERSE.
    The corridor goes from `start_m` to `reach_m` from the middle, `half_width_m` to each
    side. Ground points do not count, nor what is outside the `band` of heights above the
    ground that stand in the way of the robot's body (body_band)."""
    x, y, yaw = pose
    # The whole scan is up to 100 000 points, at every driving cycle: the box around the
    # corridor first, the exact test on what is in it.
    box = max(reach_m, half_width_m)
    near = (np.abs(cloud[:, 0]-x) < box) & (np.abs(cloud[:, 1]-y) < box)
    cloud = cloud[near]
    dx = cloud[:, 0] - x
    dy = cloud[:, 1] - y
    along = (dx * math.cos(yaw) + dy * math.sin(yaw)) * direction
    aside = -dx * math.sin(yaw) + dy * math.cos(yaw)
    height = cloud[:, 2] - ground_z
    in_corridor = (along > start_m) & (along < reach_m) & (np.abs(aside) < half_width_m)
    at_body_height = (height > band[0]) & (height < band[1])
    not_ground = cloud[:, 3] != GROUND_CLASS
    return cloud[in_corridor & at_body_height & not_ground]


def car_cost(grid, cost, x, y):
    """Cost map for the route of a car-like robot standing at (x, y): the explorer's, with
    the cells around the robot opened when they are only too close to an obstacle. The
    robot could not leave such a place otherwise (its own cell has no cost)."""
    near = np.zeros(grid.shape, dtype=bool)
    grid.stamp(near, x, y, CAR_ESCAPE_M)
    opened = cost.copy()
    opened[near & (grid.cls == MARGIN)] = CAR_ESCAPE_COST
    return opened


def disc(radius_cells):
    r = int(math.ceil(radius_cells))
    y, x = np.ogrid[-r:r+1, -r:r+1]
    return x*x+y*y <= radius_cells*radius_cells


class Grid:
    """Dense arrays over the bounding box of the known columns; row = y, column = x."""

    def __init__(self, cell, x0, y0, shape):
        self.cell, self.x0, self.y0, self.shape = cell, x0, y0, shape

    def index(self, x, y):
        return int(math.floor(y/self.cell))-self.y0, int(math.floor(x/self.cell))-self.x0

    def inside(self, i, j):
        return 0 <= i < self.shape[0] and 0 <= j < self.shape[1]

    def world(self, i, j):
        return (j+self.x0+.5)*self.cell, (i+self.y0+.5)*self.cell

    def stamp(self, mask, x, y, radius, value=True):
        """Set a disc of `radius` metres around (x, y)."""
        i, j = self.index(x, y)
        r = int(math.ceil(radius/self.cell))
        i0, i1, j0, j1 = max(i-r, 0), min(i+r+1, self.shape[0]), max(j-r, 0), min(j+r+1, self.shape[1])
        if i0 >= i1 or j0 >= j1:
            return
        yy, xx = np.ogrid[i0-i:i1-i, j0-j:j1-j]
        mask[i0:i1, j0:j1][xx*xx+yy*yy <= (radius/self.cell)**2] = value


OFFSET = 1 << 20


def pack(ix, iy):
    """Cells as sortable integers, for the masks that outlive one map."""
    return (np.asarray(ix, dtype=np.int64)+OFFSET)*(2*OFFSET)+np.asarray(iy, dtype=np.int64)+OFFSET


def remembered(keys, grid):
    """Boolean raster of remembered cells over `grid`."""
    mask = np.zeros(grid.shape, dtype=bool)
    if keys is not None and len(keys):
        j, i = keys//(2*OFFSET)-OFFSET-grid.x0, keys % (2*OFFSET)-OFFSET-grid.y0
        ok = (i >= 0) & (i < grid.shape[0]) & (j >= 0) & (j < grid.shape[1])
        mask[i[ok], j[ok]] = True
    return mask


def remember(keys, mask, grid):
    ii, jj = np.nonzero(mask)
    new = pack(jj+grid.x0, ii+grid.y0)
    return new if keys is None else np.union1d(keys, new)


SLOPE_HALF_BASE_M = 0.5         # slopes are measured over 1 m (±0.5 m), on the terrain
                                 # smoothed over 1.25 m: 2 and 5 cells of 0.25 m


def slopes(ground, observed, cell, blind_radius_m):
    """Terrain and its slope from the ground heights known in `observed` cells.
    Returns (terrain: the heights, interpolated where they are missing and NaN far from
    any; slope in degrees over a robot length, 0 where too little ground is known around).
    The lengths are in metres: cells of 0.125 m see the same slopes as cells of 0.25 m."""
    half = max(1, int(round(SLOPE_HALF_BASE_M/cell)))
    smoothing = 2*half+1
    valid = observed.astype(np.float32)
    values = np.where(observed, ground, 0).astype(np.float32)
    terrain = np.where(observed, ground, np.nan).astype(np.float32)
    for size in (smoothing, 2*int(math.ceil(blind_radius_m/cell))+3):
        support = ndimage.uniform_filter(valid, size=size, mode='constant')
        mean = ndimage.uniform_filter(values, size=size, mode='constant')/np.maximum(support, 1e-6)
        fill = np.isnan(terrain) & (support > 1e-4)
        terrain[fill] = mean[fill]
        if size == smoothing:
            smooth = np.where(support > 1e-4, mean, np.nan)
            supported = support > 0.3                  # enough ground around
    smooth = np.where(np.isnan(smooth), terrain, smooth)
    smooth = np.where(np.isnan(smooth), 0, smooth)
    # Slope over a robot length, on the smoothed surface.
    gx = (np.roll(smooth, -half, axis=1)-np.roll(smooth, half, axis=1))/(2*half*cell)
    gy = (np.roll(smooth, -half, axis=0)-np.roll(smooth, half, axis=0))/(2*half*cell)
    slope = np.degrees(np.arctan(np.hypot(gx, gy)))
    slope[~supported] = 0
    return terrain, slope, supported


def traversal(known, lethal, slope, body, config, cell):
    """Where a robot of `body` can be, and at what cost: (passable, free, cost, wide).
    `lethal`: cells a robot must not touch; it is kept away from them by its radius and
    its safety margin (keep_out_m: car-like robots covered by several circles, their
    `body_circles_m`, car_planner.py, by the radius of one of those circles).

    wide: the free cells where the robot has room to turn on the spot. They are all the
    free cells, except for a body with `pass_radius_m`: its free cells also hold the
    narrow ways, closer to the obstacles (pass_out_m), that it can only drive straight
    through. A narrow way costs NARROW_COST to NARROW_COST+NARROW_COST_RISE a cell: taken
    when the way round is long, or when there is none."""
    clearance = edt(~lethal)*cell if lethal.any() else np.full(lethal.shape, 1e3)
    passable = known & ~lethal
    keep_out = keep_out_m(body)
    wide = passable & (clearance >= keep_out)
    near = np.clip(1-(clearance-keep_out)/config['margin_m'], 0, 1)
    steepness = 2*np.clip(slope/body['max_slope_deg'], 0, 1)**2
    cost = (1+8*near**2+steepness).astype(np.float32)
    pass_out = pass_out_m(body)
    free = wide
    if pass_out is not None and pass_out < keep_out:
        free = passable & (clearance >= pass_out)
        tight = np.clip((keep_out-clearance)/(keep_out-pass_out), 0, 1)
        narrow = free & ~wide
        cost[narrow] = (NARROW_COST+NARROW_COST_RISE*tight+steepness)[narrow]
    cost[~free] = 0
    return passable, free, cost, wide


def build_map(columns, cell, robots, config, origin=None, blocked=(), memory=None, given_up=(),
              bodies=None, sectors=None):
    """Traversability map from the robots' elevation columns.

    columns: list of arrays from SpatialCache.columns (x index, y index, ground, weight,
    evidence that something stays there, top, time of the last look, evidence that
    something stands there now, and the same by height slice). Where several robots know
    a column, the obstacle evidence of the one that looked last and has an opinion is
    kept: what a robot saw a minute ago does not stand against what another sees now.
    This map only holds what stays: what stands somewhere for a moment is each robot's
    own business (local_view).
    robots: [{'pose': (x, y, z, yaw) or None, 'trail': [[x, y, z], ...], 'radius_m': its
    robot_radius_m (optional)}].
    blocked: extra (x, y, radius) discs to avoid (bumps).
    memory: dict kept by the caller between two maps ('seen', 'inspected'): a cell
    once known never becomes a frontier again, whatever happens to its evidence.
    given_up: (x, y) of zones that did not open up; their surroundings count as inspected.
    sectors: the areas of the mission (sectors.py): nothing is to be explored in those
    that are known.
    bodies: the robot bodies to plan for (robot_body); by default the one of `config`.
    Each gets its own view in `grid.views` (body_key → cls, cost, free, frontier,
    obstacle, steep); grid.cls, cost, free, obstacle and steep are those of the first
    body, grid.frontier gathers the frontiers of all of them.
    Returns a Grid with cls, ground, cost, slope, zones… or None without data."""
    columns = [c for c in columns if len(c)]
    if not columns:
        return None
    if not bodies:
        bodies = [robot_body({}, config)]
    pad = int(math.ceil((config['blind_radius_m']+2)/cell))
    # The grid covers the ground the robots have seen, `pad` around it, and each robot's
    # own view; not every column. A LiDAR in a hall catches a few walls 70 m away through
    # the glazing: with them the grid of the Patrol was 105 m by 92 m for 50 m by 33 m of
    # ground seen, and a planning cycle took 4 times longer (3 Dec 2026). What stands
    # farther than `pad` from any ground seen is in nobody's way.
    seen = [c[~np.isnan(c[:, 2]) & (c[:, 3] > 0), :2] for c in columns]
    seen = [cells for cells in seen if len(cells)]
    if not seen:
        seen = [c[:, :2] for c in columns]           # no ground yet: everything
    low = np.min([cells.min(axis=0) for cells in seen], axis=0)
    high = np.max([cells.max(axis=0) for cells in seen], axis=0)
    own = int(math.ceil(config['local_radius_m']/cell))
    for robot in robots:
        if robot['pose']:
            point = np.floor(np.array(robot['pose'][:2])/cell)
            low, high = np.minimum(low, point-own), np.maximum(high, point+own)
    x0, y0 = int(low[0])-pad, int(low[1])-pad
    shape = (int(high[1])-y0+pad+1, int(high[0])-x0+pad+1)
    grid = Grid(cell, x0, y0, shape)

    weight, total, score, latest, slices, sliced, stays, stay_slices = fuse_columns(columns, grid, config)
    grid.score, grid.latest = score, latest
    observed = weight > 0
    ground = np.full(shape, np.nan, dtype=np.float32)
    ground[observed] = total[observed]/weight[observed]
    obstacles = {}
    staying = np.zeros(shape, dtype=bool)       # what stays in the way of any of the robots
    for body in bodies:
        obstacles[body_key(body)] = body_obstacle(score, slices, sliced, body, config['obstacle_score'])
        staying |= body_obstacle(stays, stay_slices, sliced, body, config['obstacle_score'])
    # What stands in the way of any of the robots: it is known, not to be explored.
    obstacle = np.zeros(shape, dtype=bool)
    for body_obstacles in obstacles.values():
        obstacle |= body_obstacles

    # Where a robot drove is free ground; a robot is not an obstacle to the map.
    driven = np.zeros(shape, dtype=bool)
    assumed = np.zeros(shape, dtype=bool)
    for robot in robots:
        trail = np.zeros(shape, dtype=bool)
        for x, y, *_ in robot.get('trail') or ():
            i, j = grid.index(x, y)
            if grid.inside(i, j):
                trail[i, j] = True
        radius_m = robot.get('radius_m') or config['robot_radius_m']
        if trail.any():
            driven |= dilate(trail, radius_m/cell)
        if robot['pose']:
            # Its own place: what the map holds this close to a robot is its own body, or
            # the mark of who stood by it, that its LiDAR cannot look at again.
            place = np.zeros(shape, dtype=bool)
            grid.stamp(place, *robot['pose'][:2], robot.get('place_m') or radius_m+0.35)
            if robot.get('approach') and memory is not None:
                place &= ~seen_on_approach(grid, robot['id'], place, staying, memory)
            driven |= place
            grid.stamp(assumed, *robot['pose'][:2], config['blind_radius_m'])
    obstacle &= ~driven
    explored = (weight >= config['min_weight']) | driven
    explored |= assumed & ~obstacle
    filled = close(explored | obstacle, config['gap_fill_m']/cell) & ~obstacle
    known = explored | filled

    # Terrain everywhere it is needed: observed, else interpolated from around.
    terrain, slope, _ = slopes(ground, observed, cell, config['blind_radius_m'])
    bumps = np.zeros(shape, dtype=bool)
    for x, y, radius in blocked:
        grid.stamp(bumps, x, y, radius)
    settled = known | obstacle
    if sectors is not None:
        settled |= sectors.mask(grid)       # the team has been there: nothing to find out
    worth, seen = unknown_worth(grid, robots, settled, memory, given_up, config)
    near_unknown = ndimage.binary_dilation(worth, structure=np.ones((3, 3), dtype=bool))
    if origin is not None:
        ii, jj = np.nonzero(near_unknown)
        xs, ys = (jj+x0+.5)*cell, (ii+y0+.5)*cell
        far = np.hypot(xs-origin[0], ys-origin[1]) > config['radius_m']
        near_unknown[ii[far], jj[far]] = False

    grid.views = {}
    frontier = np.zeros(shape, dtype=bool)
    for body in bodies:
        key = body_key(body)
        if key in grid.views:
            continue
        body_obstacles = obstacles[key] & ~driven
        steep = known & ~body_obstacles & ~driven & (slope > body['max_slope_deg'])
        lethal = body_obstacles | steep | bumps
        passable, free, cost, wide = traversal(known, lethal, slope, body, config, cell)
        # Frontier: free cells touching an unknown area large enough to matter. A robot
        # is sent where it can turn round: a narrow way is a way through, not a place to go.
        body_frontier = wide & near_unknown
        cls = classes(passable, free, steep, body_obstacles, body_frontier)
        if sized(body):
            passable_marks(cls, slices, sliced, body)
        grid.views[key] = SimpleNamespace(cls=cls, cost=cost, free=free, frontier=body_frontier,
                                          obstacle=body_obstacles, steep=steep, wide=wide, lethal=lethal)
        frontier |= body_frontier
    first = grid.views[body_key(bodies[0])]
    grid.known, grid.driven, grid.bumps = known, driven, bumps
    grid.obstacle, grid.steep = first.obstacle, first.steep
    grid.slices, grid.sliced = slices, sliced
    grid.cls, grid.terrain, grid.cost, grid.slope, grid.free = first.cls, terrain, first.cost, slope, first.free
    grid.wide, grid.lethal = first.wide, first.lethal
    grid.frontier, grid.unknown = frontier, worth
    grid.explored_m2 = float(seen.sum()*cell*cell)
    grid.zones = zones(grid, config)
    return grid


def dilate(mask, radius_cells):
    """`mask` grown by a disc of `radius_cells`. A distance transform costs the same
    whatever the radius; binary_dilation with a disc grows with its area, and with cells
    of 0.125 m every radius is twice as many cells."""
    return edt(~mask) <= radius_cells


def close(mask, radius_cells):
    """Morphological closing of `mask` by a disc of `radius_cells` (dilate, then erode),
    with distance transforms (dilate)."""
    grown = dilate(mask, radius_cells)
    if grown.all():
        return grown
    return edt(grown) > radius_cells


def seen_on_approach(grid, robot_id, place, staying, memory):
    """The cells of a robot's own `place` where something already stayed (`staying`) when
    the robot came that close to them. The map is cleared around a robot at every plan;
    for one that drives through narrow ways that would wipe the posts of the door it
    stands in. Those are kept: seen from afar, there when it arrived. What appears in
    its place afterwards is not: someone who came to stand by it, and left unseen (a
    Scout's LiDAR sees neither the ground nor a foot closer than a metre: parked among
    people, its map kept a ring of such marks, 3 Dec 2026). Where it starts, nothing was
    seen on approach.

    Remembered from one plan to the next in memory['approach'][robot_id]: (cells of
    its place, those kept), as (row, column) counted from the origin of the map."""
    store = memory.setdefault('approach', {})
    ii, jj = np.nonzero(place)
    cells = list(zip((ii+grid.y0).tolist(), (jj+grid.x0).tolist()))
    before, kept_before = store.get(robot_id, (None, set()))
    if before is None:
        there = np.zeros(len(cells), dtype=bool)
    else:
        newly = staying[ii, jj]
        there = np.array([(cell in kept_before) if cell in before else bool(new)
                          for cell, new in zip(cells, newly)], dtype=bool)
    store[robot_id] = (set(cells), {cell for cell, keep in zip(cells, there) if keep})
    kept = np.zeros(grid.shape, dtype=bool)
    kept[ii[there], jj[there]] = True
    return kept


def fuse_columns(columns, grid, config):
    """The robots' elevation columns on `grid`: (weight and weighted sum of the ground
    observations, obstacle evidence and time of the robot that looked last and has an
    opinion, its height slices (masks, see body_obstacle), where that robot gave
    slices, and the evidence and the slices of what stays there alone: without what
    only stands there at this moment, someone walking by)."""
    shape = grid.shape
    weight = np.zeros(shape, dtype=np.float32)
    total = np.zeros(shape, dtype=np.float32)
    score = np.zeros(shape, dtype=np.float32)
    latest = np.full(shape, -np.inf, dtype=np.float32)
    slices = np.zeros(shape, dtype=np.int32)
    sliced = np.zeros(shape, dtype=bool)
    stays = np.zeros(shape, dtype=np.float32)
    stay_slices = np.zeros(shape, dtype=np.int32)
    for rows in columns:
        i, j = rows[:, 1].astype(np.int64)-grid.y0, rows[:, 0].astype(np.int64)-grid.x0
        inside = (i >= 0) & (i < shape[0]) & (j >= 0) & (j < shape[1])
        if not inside.all():                 # columns far from any ground seen (build_map)
            rows, i, j = rows[inside], i[inside], j[inside]
        seen = ~np.isnan(rows[:, 2]) & (rows[:, 3] > 0)
        weight[i[seen], j[seen]] += rows[seen, 3]
        total[i[seen], j[seen]] += rows[seen, 3]*rows[seen, 2]
        stamps = rows[:, 6] if rows.shape[1] > 6 else np.zeros(len(rows), dtype=np.float32)
        evidence = rows[:, 4]
        decided = np.ones(len(rows), dtype=bool)
        if rows.shape[1] > 8:
            # What a robot finds standing somewhere at this moment is on the map while
            # it sees it (column 7, found within `standing_s`: column 8), a wall from the
            # first look. Once out of sight, only what has stayed is kept (column 4).
            standing = (rows[:, 7] >= config['obstacle_score']) & (rows[:, 8] <= config['standing_s'])
            evidence = np.where(standing, np.maximum(evidence, rows[:, 7]), evidence)
            # A robot has an opinion on a column when something is there for it, or when
            # it sees that nothing stands there. One that only keeps the memory of
            # something it glimpsed has none: its look, however recent, does not erase
            # what another robot has established.
            decided = (evidence >= config['obstacle_score']) | (rows[:, 7] <= 0)
        newer = decided & (stamps >= latest[i, j])
        score[i[newer], j[newer]] = evidence[newer]
        stays[i[newer], j[newer]] = rows[newer, 4]
        latest[i[newer], j[newer]] = stamps[newer]
        if rows.shape[1] >= COLUMN_FIELDS:
            # The slices by the same rule: what stays, and what stands there now while
            # the robot sees it.
            masks = rows[:, SLICE_STAY_FIELD].astype(np.int32)
            now = rows[:, SLICE_AGE_FIELD] <= config['standing_s']
            masks |= np.where(now, rows[:, SLICE_LIVE_FIELD], 0).astype(np.int32)
            slices[i[newer], j[newer]] = masks[newer]
            stay_slices[i[newer], j[newer]] = rows[newer, SLICE_STAY_FIELD].astype(np.int32)
        sliced[i[newer], j[newer]] = rows.shape[1] >= COLUMN_FIELDS
    return weight, total, score, latest, slices, sliced, stays, stay_slices


def unknown_worth(grid, robots, known, memory, given_up, config):
    """(unknown areas large enough to explore, cells seen so far). `known`: what this map
    knows, obstacles included."""
    shape, cell = grid.shape, grid.cell
    # What has been known once stays known: an obstacle whose evidence fades (foliage
    # is seen through one scan out of two) must not turn back into unexplored ground.
    memory = {} if memory is None else memory
    seen = remembered(memory.get('seen'), grid) | known
    memory['seen'] = remember(memory.get('seen'), known, grid)
    # Unknown cells close to where a robot has been were in full view of its LiDAR:
    # if they are still unknown (under a canopy, behind a trunk), going back will
    # not reveal them. Without this the robots circle around every tree.
    visited = np.zeros(shape, dtype=bool)
    for robot in robots:
        for x, y, *_ in list(robot.get('trail') or ())+([robot['pose']] if robot['pose'] else []):
            i, j = grid.index(x, y)
            if grid.inside(i, j):
                visited[i, j] = True
    inspected = (edt(~visited)*cell <= config['inspect_radius_m']
                 if visited.any() else visited)
    for x, y in given_up:
        grid.stamp(inspected, x, y, config['inspect_radius_m']+0.5)
    memory['inspected'] = remember(memory.get('inspected'), inspected, grid)
    inspected |= remembered(memory['inspected'], grid)

    unknown = ~seen & ~inspected
    labels, count = ndimage.label(unknown)
    sizes = np.bincount(labels.ravel(), minlength=count+1)
    large = sizes*cell*cell >= config['pocket_min_m2']
    large[0] = False
    return large[labels], seen


def classes(passable, free, steep, obstacle, frontier):
    """The class of each cell, for the page (viewer/README.md)."""
    cls = np.zeros(passable.shape, dtype=np.uint8)
    cls[passable] = MARGIN
    cls[free] = FREE
    cls[steep] = STEEP
    cls[obstacle] = OBSTACLE
    cls[frontier] = FRONTIER
    return cls


def passable_marks(cls, slices, sliced, body):
    """Free cells where something stands that `body` passes under (UNDER) or rolls over
    (LOW), marked as such in `cls`."""
    _, above, below = slice_bits(body)
    free = cls == FREE
    cls[free & sliced & ((slices & above) != 0)] = UNDER
    cls[free & sliced & ((slices & below) != 0)] = LOW


def map_rows(grid, cls):
    """The map for the site: one row (x index, y index, terrain, class) per known cell."""
    ii, jj = np.nonzero(cls)
    rows = np.empty((len(ii), 4), dtype=np.float32)
    rows[:, 0] = jj+grid.x0
    rows[:, 1] = ii+grid.y0
    rows[:, 2] = np.nan_to_num(grid.terrain[ii, jj])
    rows[:, 3] = cls[ii, jj]
    return rows


def local_view(grid, rows, pose, config, body=None):
    """The map as one robot drives on it: the shared one (the view of its `body`), with
    what the robot's own last scans say laid over it around the robot. Returns a copy of
    `grid` whose `cost` and `cls` are that robot's.

    rows: from SpatialCache.local_columns (x index, y index, ground, scans that saw it,
    evidence, scans that found something standing, then the same by height slice), in
    the cells of `grid`.
    pose: (x, y, ...) of the robot. Within `local_radius_m` of it:
    - what two of these scans found standing somewhere is an obstacle, whatever it is
      and whatever the shared map says, at once;
    - where two of them saw the ground and none found anything on it, there is nothing:
      an obstacle the shared map has kept there does not exist for this robot;
    - slopes come from the ground these scans saw, where they saw enough of it;
    - elsewhere (under the robot, behind something, a place barely seen) the cell is
      what the shared map remembers.
    A body with its own heights (sized) reads the slices of these scans in its band.
    The shared map still decides what is explored and where the frontiers are."""
    body = body or robot_body({}, config)
    shared = grid.views.get(body_key(body)) if hasattr(grid, 'views') else None
    shared = shared or SimpleNamespace(cls=grid.cls, cost=grid.cost, obstacle=grid.obstacle,
                                       frontier=grid.frontier, wide=getattr(grid, 'wide', None),
                                       lethal=getattr(grid, 'lethal', None))
    view = Grid(grid.cell, grid.x0, grid.y0, grid.shape)
    view.__dict__.update(grid.__dict__)
    view.cls, view.cost, view.wide, view.lethal = shared.cls, shared.cost, shared.wide, shared.lethal
    radius = config['local_radius_m']
    if pose is None or radius <= 0 or rows is None or not len(rows):
        return view
    cell = grid.cell
    keep_out = keep_out_m(body)
    edge = int(math.ceil((keep_out+config['margin_m'])/cell))+3     # what stands just outside still pushes the robot away
    reach = int(math.ceil(radius/cell))
    ci, cj = grid.index(pose[0], pose[1])
    i0, i1 = max(ci-reach-2*edge, 0), min(ci+reach+2*edge+1, grid.shape[0])
    j0, j1 = max(cj-reach-2*edge, 0), min(cj+reach+2*edge+1, grid.shape[1])
    if i0 >= i1 or j0 >= j1:
        return view
    window = (slice(i0, i1), slice(j0, j1))
    shape = (i1-i0, j1-j0)
    yy, xx = np.ogrid[i0-ci:i1-ci, j0-cj:j1-cj]
    gap = xx*xx+yy*yy
    inside = gap <= reach*reach

    i, j = rows[:, 1].astype(np.int64)-grid.y0-i0, rows[:, 0].astype(np.int64)-grid.x0-j0
    ok = (i >= 0) & (i < shape[0]) & (j >= 0) & (j < shape[1])
    rows, i, j = rows[ok], i[ok], j[ok]
    ok = inside[i, j]
    rows, i, j = rows[ok], i[ok], j[ok]
    ground = np.full(shape, np.nan, dtype=np.float32)
    seen = np.zeros(shape, dtype=bool)
    standing = np.zeros(shape, dtype=bool)
    clear = np.zeros(shape, dtype=bool)
    with_ground = ~np.isnan(rows[:, 2])
    ground[i[with_ground], j[with_ground]] = rows[with_ground, 2]
    seen[i[with_ground], j[with_ground]] = True
    by_slices = sized(body) and rows.shape[1] >= LOCAL_FIELDS
    if by_slices:
        band, above, below = slice_bits(body)
        found = rows[:, LOCAL_STANDING_FIELD].astype(np.int32)
        hit = rows[:, LOCAL_HIT_FIELD].astype(np.int32)
        there = (found & band) != 0
        nothing = (hit & band) == 0
    else:
        # One odd scan does not make an obstacle: it takes two that find something there.
        there = (rows[:, 4] >= config['obstacle_score']) & (rows[:, 5] >= 2)
        nothing = rows[:, 5] == 0
    standing[i[there], j[there]] = True
    # Nor does one glimpse of the ground erase a wall: the place is clear when two of
    # these scans saw its ground and none found anything on it. A wall seen at a slant
    # shows its foot at every scan and its face one scan out of three.
    empty = with_ground & (rows[:, 3] >= 2) & nothing
    clear[i[empty], j[empty]] = True

    driven = grid.driven[window]
    obstacle = (standing | (shared.obstacle[window] & ~clear)) & ~driven
    _, slope, supported = slopes(ground, seen, cell, config['blind_radius_m'])
    slope = np.where(supported, slope, grid.slope[window])
    known = grid.known[window] | seen
    steep = known & ~obstacle & ~driven & (slope > body['max_slope_deg'])
    lethal = obstacle | steep | grid.bumps[window]
    passable, free, cost, wide = traversal(known, lethal, slope, body, config, cell)

    # Applied a little beyond the radius: the clearances there take the corrected cells into account.
    patch = gap <= (reach+edge)**2
    cls = classes(passable, free, steep, obstacle, free & shared.frontier[window])
    if by_slices:
        marks = np.zeros(shape, dtype=np.int32)
        marks[i, j] = found
        passable_marks(cls, marks, marks != 0, body)
    view.cost, view.cls = shared.cost.copy(), shared.cls.copy()
    view.cost[window][patch] = cost[patch]
    view.cls[window][patch] = cls[patch]
    if shared.wide is not None and shared.lethal is not None:
        view.wide, view.lethal = shared.wide.copy(), shared.lethal.copy()
        view.wide[window][patch] = wide[patch]
        view.lethal[window][patch] = lethal[patch]
    view.window = (window, patch)
    return view


def zones(grid, config):
    """Frontier cells grouped into connected pieces of about `zone_m`: the tasks."""
    cell = grid.cell
    labels, count = ndimage.label(grid.frontier, structure=np.ones((3, 3), dtype=int))
    if not count:
        return []
    ii, jj = np.nonzero(grid.frontier)
    block = max(1, int(round(config['zone_m']/cell)))
    keys = np.column_stack((labels[ii, jj], (ii+grid.y0)//block, (jj+grid.x0)//block))
    _, inverse = np.unique(keys, axis=0, return_inverse=True)
    inverse = inverse.ravel()
    window = 2*int(round(config['gain_radius_m']/cell))+1
    gain = ndimage.uniform_filter(grid.unknown.astype(np.float32), size=window, mode='constant')*window*window*cell*cell
    result = []
    # The cells of each zone, zone after zone: one sort, instead of a pass over every
    # frontier cell for each zone.
    order = np.argsort(inverse, kind='stable')
    groups = np.split(order, np.flatnonzero(np.diff(inverse[order]))+1)
    least = max(1, int(round(config['zone_min_m']/cell)))
    for members in groups:
        if len(members) < least:
            continue
        zi, zj = ii[members], jj[members]
        ci, cj = zi.mean(), zj.mean()
        middle = int(np.argmin((zi-ci)**2+(zj-cj)**2))
        result.append(dict(cells=(zi, zj), centre=(int(zi[middle]), int(zj[middle])),
                           gain=float(gain[zi[middle], zj[middle]])))
    return result


def line_free(cost, a, b):
    """True when the straight line between two cells only crosses passable cells."""
    steps = int(max(abs(b[0]-a[0]), abs(b[1]-a[1]))*2)+1
    ii = np.round(np.linspace(a[0], b[0], steps+1)).astype(int)
    jj = np.round(np.linspace(a[1], b[1], steps+1)).astype(int)
    return bool((cost[ii, jj] > 0).all())


def narrow_line(cost, through, towards, before, after):
    """(point, unit vector), in cells (row, column), of the straight line a robot drives
    through a narrow way: of those that pass within NARROW_LINE_SHIFT_CELLS of the cell
    `through`, within NARROW_LINE_FAN_RAD of the direction `towards`, the one that keeps
    farthest from the sides, that is, with the lowest cost from `before` cells before
    `through` to `after` cells after it (a closed cell on it rules a line out). None
    when there is none. The search's own way through is a cell wide and bends with the
    grid: no line to drive a 0.9 m chassis along."""
    towards = np.asarray(towards, dtype=np.float64)
    if not towards.any():
        return None
    base = math.atan2(towards[1], towards[0])
    angles = base+np.linspace(-NARROW_LINE_FAN_RAD, NARROW_LINE_FAN_RAD, 49)
    shifts = np.linspace(-NARROW_LINE_SHIFT_CELLS, NARROW_LINE_SHIFT_CELLS, 7)
    steps = np.arange(-before, after+0.25, 0.5)
    along = np.stack((np.cos(angles), np.sin(angles)), axis=-1)             # (angles, 2)
    across = np.stack((-along[:, 1], along[:, 0]), axis=-1)
    points = (np.asarray(through, dtype=np.float64)+shifts[None, :, None, None]*across[:, None, None, :]
              + steps[None, None, :, None]*along[:, None, None, :])       # (angles, shifts, steps, 2)
    where = [points[..., 0], points[..., 1]]
    closed = ndimage.map_coordinates((cost <= 0).astype(np.float32), where, order=0, mode='constant', cval=1.0)
    # Beside a closed cell a line pays as for the narrowest of ways, and more.
    price = ndimage.map_coordinates(np.where(cost > 0, cost, NARROW_COST+2*NARROW_COST_RISE).astype(np.float32),
                                    where, order=1, mode='nearest')
    total = price.sum(axis=-1)
    total[closed.any(axis=-1)] = np.inf
    # Of two lines as good, the one nearest to what was asked.
    total += 1e-3*(np.abs(angles-base)[:, None]+np.abs(shifts)[None, :])
    best = np.unravel_index(int(np.argmin(total)), total.shape)
    if not np.isfinite(total[best]):
        return None
    return np.asarray(through, dtype=np.float64)+shifts[best[1]]*across[best[0]], along[best[0]]


def straight_narrow_ways(cells, cost, run_up):
    """The way `cells` (dense, from the search) cut where it goes through narrow ways:
    [piece, ...], each a list of (row, column), the end of one being the start of the next.
    A narrow way is driven on one straight line along the axis of its gap, begun `run_up`
    cells before it and ended as far after it, where the robot has room to turn: it
    enters lined up, and has left before it turns again. The pieces between them are
    the search's own, to be straightened as usual (trace). Where no such line fits (a
    narrow way that bends, no room before it), the way is left as the search made it."""
    in_narrow = np.array([cost[c] >= NARROW_COST for c in cells])
    pieces, cursor, begin = [], 0, None       # begin: where the piece being built starts, when not at cells[cursor]
    k, last = 0, len(cells)-1
    while k <= last:
        if not in_narrow[k]:
            k += 1
            continue
        a = b = k
        while b < last and in_narrow[b+1:b+4].any():      # a few open cells do not end it
            b += 1+int(np.argmax(in_narrow[b+1:b+4]))
        k = b+1
        narrowest = a+int(np.argmax([cost[c] for c in cells[a:b+1]]))
        towards = np.subtract(cells[min(b+1, last)], cells[max(a-1, 0)])
        reach = [math.dist(cells[narrowest], cells[n]) for n in (a, b)]
        line = narrow_line(cost, cells[narrowest], towards, reach[0], reach[1])
        if line is None:
            continue
        middle, direction = line
        along = [float((np.asarray(c)-middle) @ direction) for c in (cells[a], cells[b])]

        def open_point(offset, step):
            """The first cell on the axis, from `offset` outwards, where the robot can turn."""
            for extra in range(run_up, 3*run_up+1):
                point = middle+(offset+step*extra)*direction
                cell = (int(round(point[0])), int(round(point[1])))
                if not (0 <= cell[0] < cost.shape[0] and 0 <= cell[1] < cost.shape[1]):
                    return None
                if 0 < cost[cell] < NARROW_COST:
                    return cell
            return None
        start = cells[cursor] if begin is None else begin
        inside = a-cursor <= run_up and begin is None      # the robot is in it, or at its mouth
        entry = start if inside else open_point(min(along), -1)
        leave = cells[last] if b == last else open_point(max(along), +1)
        if entry is None or leave is None or not line_free(cost, entry, leave):
            continue
        if not inside:
            # The search's way is followed to the cell from which the run-up is in sight.
            reach = min(range(cursor, a+1), key=lambda n: math.dist(cells[n], entry))
            if not line_free(cost, cells[reach], entry):
                continue
            piece = ([] if begin is None else [begin])+list(cells[cursor:reach+1])+[entry]
            pieces.append(piece)
        pieces.append([entry, leave])
        if b == last:
            return pieces
        join = min(range(b+1, last+1), key=lambda n: math.dist(cells[n], leave))
        if not line_free(cost, leave, cells[join]):
            join = b+1
        cursor, begin, k = join, leave, max(k, join)
    pieces.append(([] if begin is None else [begin])+list(cells[cursor:]))
    return pieces


def trace(parent, cost, goal):
    """Cells from the search start to `goal`, with the needless corners removed."""
    width = cost.shape[1]
    cells, index = [], goal[0]*width+goal[1]
    while index >= 0:
        cells.append((index//width, index % width))
        index = int(parent.flat[index])
        if len(cells) > cost.size:
            return []
    cells.reverse()
    # A corner is not cut through a narrow way (cells of NARROW_COST and more) that the
    # search went round, and a narrow way is one straight line (straight_narrow_ways).
    has_narrow = bool((cost >= NARROW_COST).any())
    open_only = np.where(cost >= NARROW_COST, 0, cost) if has_narrow else cost
    pieces = straight_narrow_ways(cells, cost, NARROW_RUN_UP_CELLS) if has_narrow else [cells]
    path = [cells[0]]
    for piece in pieces:
        if len(piece) == 2 and (cost[piece[0]] >= NARROW_COST or cost[piece[1]] >= NARROW_COST
                                or not line_free(open_only, piece[0], piece[1])):
            path.append(piece[1])          # a narrow way: its line, as it is
            continue
        anchor = 0
        while anchor < len(piece)-1:
            reach = anchor+1
            # Farthest cell in sight, looking at most ~12 cells ahead to keep turns gentle.
            for candidate in range(min(len(piece)-1, anchor+12), anchor+1, -1):
                if line_free(open_only, piece[anchor], piece[candidate]):
                    reach = candidate
                    break
            path.append(piece[reach])
            anchor = reach
    return path


def nearest_free(cost, start, reach):
    """Closest passable cell within `reach` cells of `start` (itself if passable)."""
    if cost[start] > 0:
        return start
    i0, i1 = max(start[0]-reach, 0), min(start[0]+reach+1, cost.shape[0])
    j0, j1 = max(start[1]-reach, 0), min(start[1]+reach+1, cost.shape[1])
    ii, jj = np.nonzero(cost[i0:i1, j0:j1] > 0)
    if not len(ii):
        return None
    best = int(np.argmin((ii+i0-start[0])**2+(jj+j0-start[1])**2))
    return int(ii[best]+i0), int(jj[best]+j0)


def reachable_near(dist, grid, x, y, keep=None):
    """The cell a robot can drive to (finite `dist`) that is closest to (x, y), or None.

    keep: (x, y) of the cell chosen on the previous map. It stays the answer unless
    another one is clearly closer: the map changes with every scan, and a goal that
    hopped from one side of a wall to the other would leave the robot hesitating."""
    ii, jj = np.nonzero(np.isfinite(dist))
    if not len(ii):
        return None
    gap = np.hypot((jj+grid.x0+.5)*grid.cell-x, (ii+grid.y0+.5)*grid.cell-y)
    best = int(np.argmin(gap))
    if keep is not None:
        i, j = grid.index(*keep)
        if grid.inside(i, j) and np.isfinite(dist[i, j]) and math.hypot(keep[0]-x, keep[1]-y) < gap[best]+0.5:
            return i, j
    return int(ii[best]), int(jj[best])


def path_length(path):
    """Length in metres of a path [[x, y, z], ...], measured on the map (x, y)."""
    length = 0.0
    for before, after in zip(path, path[1:]):
        length += math.dist(before[:2], after[:2])
    return length


def route(grid, search, goal, pose):
    """Way from the robot to the cell `goal`: ([[x, y, z], ...], length in metres)."""
    path = [[pose[0], pose[1], pose[2]]]
    for i, j in trace(search['parent'], search['cost'], goal):
        x, y = grid.world(i, j)
        z = float(grid.terrain[i, j]) if not np.isnan(grid.terrain[i, j]) else pose[2]
        path.append([round(x, 2), round(y, 2), round(z, 2)])
    return path, path_length(path)


def assign(robots, zone_list, grid, config):
    """Greedy allocation: {robot index: (zone index, goal cell, travel cost in metres)}.

    robots: [{'dist': distance field or None, 'goal': previous goal (x, y) or None}]."""
    cell = grid.cell
    reachable = {}
    for r, robot in enumerate(robots):
        if robot['dist'] is None:
            continue
        for z, zone in enumerate(zone_list):
            zi, zj = zone['cells']
            reach = robot['dist'][zi, zj]
            ok = np.isfinite(reach)
            if not ok.any():
                continue
            # The reachable cell closest to the middle of the zone…
            ci, cj = zone['centre']
            pick = np.flatnonzero(ok)[int(np.argmin((zi[ok]-ci)**2+(zj[ok]-cj)**2))]
            # …unless the robot is already heading for this zone: it keeps aiming at
            # the same spot. Zones change shape with every scan; a goal that moved
            # each time would leave the robot turning on the spot.
            kept = False
            if robot.get('goal'):
                pi, pj = grid.index(*robot['goal'])
                gap = (zi[ok]-pi)**2+(zj[ok]-pj)**2
                if gap.min()*cell*cell < 1.5**2:
                    pick, kept = np.flatnonzero(ok)[int(np.argmin(gap))], True
            reachable[(r, z)] = ((int(zi[pick]), int(zj[pick])), float(reach[pick])*cell, kept)
    options = {}
    for (r, z), (goal, travel, kept) in reachable.items():
        zone = zone_list[z]
        value = travel-config['gain_weight']*min(zone['gain'], math.pi*config['gain_radius_m']**2)
        # What matters most first (sectors.py): a zone that would reveal important ground
        # is worth a longer way.
        value -= config.get('priority_m', 0.0)*zone.get('priority', 0.0)
        # Leave a zone to the robot that is closer to it: the robots share the ground
        # instead of following each other.
        rivals = [other[1] for (o, oz), other in reachable.items() if oz == z and o != r]
        if rivals:
            value += config['rival_weight']*max(0.0, travel-min(rivals))
        if kept:
            value -= config['sticky_m']
        options[(r, z)] = [value, goal, travel]
    chosen = {}
    while options:
        (r, z), (value, goal, travel) = min(options.items(), key=lambda item: item[1][0])
        chosen[r] = (z, goal, travel)
        gx, gy = grid.world(*goal)
        for key in list(options):
            if key[0] == r or key[1] == z:
                del options[key]
                continue
            ox, oy = grid.world(*options[key][1])
            options[key][0] += 3*max(0.0, config['separation_m']-math.hypot(ox-gx, oy-gy))
    return chosen


TEXT = dict(off='Lecture seule', paused='En pause', waiting='Attend la carte', moving='Explore',
            blocked='Obstacle devant — contourne', giveway='Laisse passer un objet mobile',
            stuck='Coincé — recule', done='Plus rien à explorer ici', nolidar='LiDAR muet — arrêt',
            nomaneuver='Aucune manœuvre possible — autre zone', turnaround='Change de sens',
            offroute='Hors trajet — recalcule',
            nopose='Position perdue — arrêt', arrived='Zone atteinte',
            enclosed='Aucun passage — attend que la voie se dégage',
            reached='Point atteint — attend un ordre', nearest='Au plus près du point demandé',
            unreachable='Point inaccessible — attend un ordre',
            parked='À l’arrêt — attend un ordre', step='Exécute un déplacement',
            held='Commandes retenues — un robot du même nom est en marche')


def ground_under(worker, x, y):
    """Height of the ground under a robot, on its own map (NaN where it has none).
    Under the lock of that map: a map that is rebuilt is closed first, and reading a
    closed one takes the whole viewer down. Seen on 3 Dec 2026: "mutex lock failed",
    the instant a map was rebuilt while its robot was being driven — and the robot of
    the simulator ran on at 2.4 m/s on its last command."""
    with worker.cache_lock:
        return float(worker.cache.ground_at([[x, y]], 3.0)[0])


def yielding(worker):
    """True while this robot is not driven because the robot of the same name is: the
    Scout of the simulator and the real one listen to the same command key
    (sources/zenoh_source.py, withheld)."""
    check = getattr(getattr(worker, 'source', None), 'withheld', None)
    return bool(check) and check() == 'shared'


class Task:
    """One robot's exploration state, shared between the planner and its driver."""

    def __init__(self, worker, config):
        self.worker, self.config = worker, config
        self.id = worker.config['id']
        self.body = robot_body(worker.config, config)   # what the map must know of it
        self.body_key = body_key(self.body)
        self.lock = threading.Lock()
        self.status = 'paused'
        self.goal = None          # (x, y, z)
        self.path = []            # [[x, y, z], ...] from the robot to the goal
        self.remaining = 0.0
        self.arrived = 0          # planning cycles spent at a zone that does not open up
        self.idle = 0             # planning cycles in a row without any zone to go to
        self.best = None          # (closest approach to the goal in metres, robot time it was reached)
        self.kind = 'explore'     # what the goal is: a zone to 'explore', a square of the 'patrol',
                                  # or the point it was told to 'goto'
        self.toward = None        # the key area its zone leads to, by name (sectors.py)
        self.manual = None        # the order given by hand, if any: one dict per order (Explorer.goto)
        self.step = None          # a short move asked for by hand: turn by an angle, then advance (Explorer.step)
        self.command = (0.0, 0.0)
        self.driver_status = None
        self.turning = False
        self.view = None          # the map as this robot drives on it (local_view), for its driver
        self.history = []         # (sim stamp, x, y) for stuck detection
        self.reverse_until = 0.0
        self.blocked_since = None  # sim stamp since which something stands just ahead
        self.silent = 0           # zero commands still to send after a stop
        # Car-like robot (no turn on the spot): its route comes from car_planner.py.
        self.car = worker.config.get('steering') == 'ackermann'
        self.follower = None      # car: the route being followed (car.Follower)
        self.route_goal = None    # car: (x, y) that route leads to
        self.pause = 0            # car: driving cycles left to stay stopped before the other gear
        self.anchor = None        # car: (robot time, x, y, direction) where it last made headway
        self.way_blocked_since = None   # wall time since a moving object stands in its way
        self.giveway_until = 0.0  # wall time until which it waits for a moving object

    def set_plan(self, status, goal=None, path=(), remaining=0.0):
        with self.lock:
            self.status, self.goal, self.path, self.remaining = status, goal, list(path), remaining

    def public(self):
        with self.lock:
            status = self.driver_status if self.status == 'moving' and self.driver_status else self.status
            text = TEXT[status]
            if status == 'moving' and self.remaining:
                text = (f'Va au point · {self.remaining:.0f} m' if self.kind == 'goto'
                        else f'Ronde · point à {self.remaining:.0f} m' if self.kind == 'patrol'
                        else f'Explore · {self.toward} à {self.remaining:.0f} m' if self.toward
                        else f'Explore · zone à {self.remaining:.0f} m')
            order, step = self.manual, self.step
            if step:
                status = self.driver_status or 'step'
                text = TEXT[status] if status != 'step' else step['text']
            return dict(status=status, kind=self.kind, text=text, goal=self.goal, path=self.path,
                        remaining=round(self.remaining, 1), v=round(self.command[0], 2),
                        w=round(self.command[1], 2), manual=order['target'] if order else None,
                        toward=self.toward if status == 'moving' and self.kind == 'explore' and not order else None)


class Explorer:
    def __init__(self, workers, config=None):
        self.config = {**DEFAULTS, **(config or {})}
        self.workers = workers
        self.tasks = {}
        for worker in workers.values():
            source = getattr(worker, 'source', None)
            if worker.config.get('explore') and worker.config.get('aligned') and getattr(source, 'can_command', False):
                self.tasks[worker.config['id']] = Task(worker, self.config)
        self.active = False
        self.origin = None
        self.blocked = []     # (x, y, radius, expiry wall time or None)
        self.given_up = []    # (x, y) of zones that did not open up once reached
        self.memory = {}      # cells seen / inspected so far, kept from one map to the next
        # The areas of the mission, if the scene has any, and the map the team already
        # has of those it knows (asked from the robots' sources at the first plan).
        self.sectors = Sectors(self.config['sectors']) if self.config.get('sectors') else None
        self.prior = None
        self.sweep = None     # rounds: (centres of the squares, wall time each was last looked at)
        self.epochs = None    # the robots' map generations: a rebuilt map voids the memory
        self.checked_at = 0.0
        self.offsets = {}     # robot id -> offset seen at the last comparison, awaiting confirmation
        self.report = []      # last comparison of the maps, for the viewer
        self.generation = 0   # bumped by a reset: a plan computed before it is not published
        self.autostart = bool(self.config.get('autostart'))   # the demo sets off by itself
        self.lock = threading.Lock()
        self.wake = threading.Event()   # an order by hand does not wait for the next planning cycle
        self.map_bytes, self.map_version = b'', 0
        self.body_maps = {}        # body_key -> map rows of that body (publish)
        self.plan_ms = None        # how long the last planning cycle took
        self.plan_cpu_ms = None    # of which computing in its own thread (the rest: waiting)
        self.plan_parts = {}       # wall ms of each step of that cycle (mark)
        self.marks = []
        self.summary = dict(available=bool(self.tasks), active=False, explored_m2=0, zones=[], robots={},
                            cell=0.25, map_version=0)
        self.grid = None           # the shared map of the last plan
        self.shown = None          # the same with each robot's own view around it, as published
        # Robots commanded over Zenoh keep their last command: a separate process
        # stops them if this one dies.
        targets = {}
        for task in self.tasks.values():
            key = getattr(task.worker.source, 'command_key', None)
            if key:
                endpoint = task.worker.config['endpoint']     # one router, or a list of them to try
                targets.setdefault(json.dumps(endpoint if isinstance(endpoint, list) else [endpoint]), []).append(key)
        self.deadman = Deadman(targets)
        self.running = True
        self.threads = [threading.Thread(target=self.plan_loop, daemon=True),
                        threading.Thread(target=self.drive_loop, daemon=True)]
        for thread in self.threads:
            thread.start()

    # --- Control ----------------------------------------------------------
    def start(self):
        """Exploration for the whole fleet: the robots that had been sent somewhere by
        hand come back to it."""
        if not self.tasks:
            return False
        for task in self.tasks.values():
            task.manual = task.step = None
        with self.lock:
            self.active = True
        self.wake.set()
        return True

    def stop(self):
        """Everything stops, the robots sent somewhere by hand too."""
        with self.lock:
            self.active = False
        for task in self.tasks.values():
            task.manual = task.step = None
            task.set_plan('paused')
            task.silent = 15
            task.follower = None      # a car sets off again on a route from where it stands
        return True

    def goto(self, robot, x, y):
        """Send one robot to the point (x, y) of the common frame, by hand, whether the
        fleet is exploring or not. It goes to the cell it can reach that is closest to
        that point (the point itself may lie in a wall, or in what is not mapped yet),
        then stays there. False for a robot this program may not drive."""
        task = self.tasks.get(robot)
        if task is None or not (math.isfinite(x) and math.isfinite(y)):
            return False
        grid, pose, z = self.grid, task.worker.pose, None
        if grid is not None:
            i, j = grid.index(x, y)
            if grid.inside(i, j) and not np.isnan(grid.terrain[i, j]):
                z = float(grid.terrain[i, j])
        if z is None:
            z = pose[2] if pose else 0.0
        # goal: the cell being driven to, as (x, y); best: (closest approach, robot time
        # it was reached); held: why the robot now stays put, once it does.
        task.step = None
        task.manual = dict(point=(x, y), target=[round(x, 2), round(y, 2), round(z, 2)],
                           goal=None, best=None, held=None)
        task.follower = None      # a car drives to the point on a route made for it
        self.wake.set()
        return True

    def park(self, robot):
        """Stop one robot where it stands, whatever the others do: it stays there until
        it is told otherwise (a point, a move, `explore`, `release`, `start`)."""
        task = self.tasks.get(robot)
        if task is None:
            return False
        pose = task.worker.pose
        task.step = None
        task.manual = dict(point=tuple(pose[:2]) if pose else (0.0, 0.0), target=None,
                           goal=None, best=None, held='parked')
        task.follower = None
        task.set_plan('parked')   # now: the driver must not follow the old path until the next plan
        task.silent = 15
        self.wake.set()
        return True

    def explore(self, robot):
        """Exploration for one robot. The others carry on with what they were doing: if
        the fleet was not exploring, they stay where they are (`park`)."""
        task = self.tasks.get(robot)
        if task is None:
            return False
        if not self.active:
            for other in self.tasks.values():
                if other is not task and other.manual is None and other.step is None:
                    self.park(other.id)
        task.manual = task.step = None
        task.arrived, task.best = 0, None
        task.follower = None
        with self.lock:
            self.active = True
        self.wake.set()
        return True

    def step(self, robot, distance_m=0.0, turn_deg=0.0, then=False):
        """A short move by hand, from where the robot stands: turn by `turn_deg` (positive
        to the left), then drive `distance_m` straight (negative: backwards). Measured on
        the robot's own odometry, not planned on the map: the live scan alone stops it in
        front of something. Afterwards the robot stays put, as after `park`. With `then`,
        the move comes after the one under way instead of replacing it. False for a
        robot this program may not drive, for a move out of bounds, and for a turn asked of
        a car-like robot (it cannot turn at rest)."""
        task = self.tasks.get(robot)
        if task is None or not (math.isfinite(distance_m) and math.isfinite(turn_deg)):
            return False
        if abs(distance_m) > STEP_MOST_M or abs(turn_deg) > STEP_MOST_DEG or (task.car and turn_deg):
            return False
        if abs(distance_m) < 0.01 and abs(turn_deg) < 0.5:
            return False
        parts = []
        if abs(turn_deg) >= 0.5:
            parts.append(f"Tourne de {abs(turn_deg):.0f}° à {'gauche' if turn_deg > 0 else 'droite'}")
        if abs(distance_m) >= 0.01:
            parts.append(f"{'Avance' if distance_m > 0 else 'Recule'} de {abs(distance_m):.1f} m".replace('.', ','))
        move = dict(turn=math.radians(turn_deg), distance=float(distance_m), text=' · '.join(parts),
                    turned=0.0, yaw=None, start=None, deadline=None, next=[])
        current = task.step
        if then and current is not None:
            current['next'].append(move)
            return True
        self.park(robot)
        task.step = move
        return True

    def release(self, robot):
        """Take back an order given by hand: the robot explores again with the others,
        or stops if the fleet is not exploring."""
        task = self.tasks.get(robot)
        if task is None:
            return False
        task.step = None
        if task.manual is not None:
            task.manual = None
            task.arrived, task.best = 0, None
            task.follower = None  # a car goes back to the zones on a route of its own
            self.wake.set()
        return True

    def reset(self):
        """Wipe the maps of every robot and all that was remembered about them. An
        exploration under way carries on, from nothing: the robots stop until the
        first scans have drawn a new map."""
        print('cartes réinitialisées à la demande', flush=True)
        for worker in self.workers.values():
            worker.reset_map()
        for task in self.tasks.values():
            task.manual = None       # the point had been picked on a map that is gone
            task.set_plan('waiting' if self.active else 'paused')
            task.arrived, task.best, task.history = 0, None, []
            task.follower = None
        with self.lock:
            self.generation += 1
            self.memory, self.given_up, self.blocked, self.offsets, self.report = {}, [], [], {}, []
            self.origin, self.grid, self.shown, self.epochs, self.sweep = None, None, None, None, None
            self.map_bytes = b''
            self.map_version += 1
            if self.sectors is not None:
                self.sectors.reset()
            self.summary = dict(self.summary, explored_m2=0, zones=[], given_up=[], check=[],
                                map_version=self.map_version,
                                sectors=self.sectors.public() if self.sectors else None)
        return True

    def close(self):
        """Stop the robots for good: several zero commands, then silence."""
        self.active = False
        self.running = False
        self.wake.set()
        # Only the robots this program was driving: one that somebody else commands
        # must not receive a single message from here.
        driven = [task for task in self.tasks.values() if task.silent > 0 or task.command != (0.0, 0.0)]
        for _ in range(5 if driven else 0):
            for task in driven:
                try:
                    task.worker.source.command(0.0, 0.0)
                except Exception:
                    pass
            time.sleep(0.05)
        self.deadman.close()
        for thread in self.threads:        # nothing of this explorer runs once it is closed
            thread.join(timeout=5)

    # --- Planning ---------------------------------------------------------
    def plan_loop(self):
        while self.running:
            started = time.monotonic()
            cpu_started = time.thread_time()
            self.wake.clear()
            try:
                self.plan()
                self.plan_ms = round((time.monotonic()-started)*1000)
                self.plan_cpu_ms = round((time.thread_time()-cpu_started)*1000)
                parts = {}
                for (_, before), (name, after) in zip(self.marks, self.marks[1:]):
                    parts[name] = round((after-before)*1000)
                self.plan_parts = parts
            except Exception as error:   # a planning error must never leave a robot driving
                print(f'exploration : {error!r}', flush=True)
                for task in self.tasks.values():
                    task.set_plan('waiting')
            self.wake.wait(max(0.05, self.config['period_s']-(time.monotonic()-started)))

    def mark(self, name):
        """End of the step `name` of the planning cycle, for plan_parts."""
        self.marks.append((name, time.perf_counter()))

    def plan(self):
        config, generation = self.config, self.generation
        self.marks = [('start', time.perf_counter())]
        aligned = [w for w in self.workers.values() if w.config.get('aligned')]
        columns, robots, cell = [], [], 0.25
        for worker in aligned:
            with worker.cache_lock:
                columns.append(worker.cache.columns(config['obstacle_score']))
                cell = worker.cache.elevation_cell
            body = robot_body(worker.config, config)
            radius_m = trail_radius_m(body)
            with worker.state_lock:
                robots.append(dict(id=worker.config['id'], pose=worker.pose, trail=list(worker.trail),
                                   radius_m=radius_m, place_m=own_place_m(body),
                                   approach=pass_out_m(body) is not None))
        now = time.monotonic()
        self.blocked = [b for b in self.blocked if b[3] is None or b[3] > now]
        if self.origin is None:
            first = next((r['pose'] for r in robots if r['id'] in self.tasks and r['pose']), None)
            self.origin = tuple(config['origin'][:2]) if config['origin'] else first[:2] if first else None
        epochs = tuple(worker.epoch for worker in aligned)
        if epochs != self.epochs:
            # A map was rebuilt from scratch: what was remembered about it is void.
            self.epochs, self.memory, self.given_up, self.offsets = epochs, {}, [], {}
        if now-self.checked_at > config['recheck_s']:
            self.checked_at = now
            if self.recheck(aligned, columns, robots, cell):
                return            # a map has just been moved: plan on the next cycle, with fresh columns
        bodies = {}
        for task in self.tasks.values():
            bodies[task.body_key] = task.body
        self.mark('columns')
        fused = columns
        if self.sectors is not None:
            if self.prior is None:
                self.prior = self.survey(cell)
            if len(self.prior):
                fused = [self.prior]+columns      # first: whatever a robot sees now stands against it
        grid = build_map(fused, cell, robots, config, self.origin, [b[:3] for b in self.blocked],
                         self.memory, self.given_up, list(bodies.values()), self.sectors)
        if grid is None:
            return
        if self.sectors is not None:
            self.sectors.update(grid)
            self.sectors.rate(grid, grid.zones)
        # A robot that still holds obstacle evidence where another has since seen
        # clear ground drops it: its map then shows what stood there as a trace.
        for worker, rows in zip(aligned, columns):
            if len(rows) and rows.shape[1] > 6 and len(aligned) > 1:
                i, j = rows[:, 1].astype(np.int64)-grid.y0, rows[:, 0].astype(np.int64)-grid.x0
                inside = (i >= 0) & (i < grid.shape[0]) & (j >= 0) & (j < grid.shape[1])
                rows, i, j = rows[inside], i[inside], j[inside]
                stale = (rows[:, 4] > 0) & (grid.score[i, j] == 0) & (grid.latest[i, j] > rows[:, 6]+1.0)
                if stale.any():
                    with worker.cache_lock:
                        worker.cache.clear_columns(rows[stale, :2].astype(np.int32), float(grid.latest[i, j][stale].max()))
        self.grid = grid
        self.mark('map')
        if self.autostart and grid.zones:
            self.autostart = False        # once: after that the buttons decide
            with self.lock:               # as `start`, but an order given by hand meanwhile stands
                self.active = bool(self.tasks)
        active = self.active
        tasks = [task for task in self.tasks.values()]
        poses = {r['id']: r['pose'] for r in robots}
        searches = []
        for task in tasks:
            pose = poses.get(task.id)
            entry = dict(task=task, dist=None, parent=None, start=None, goal=task.goal[:2] if task.goal else None,
                         order=task.manual)
            if pose:
                # The robot drives on its own view: the shared map, and around the robot
                # what its last scans alone say (local_view).
                local = None
                if config['local_radius_m'] > 0 and task.worker.config.get('aligned'):
                    with task.worker.cache_lock:
                        local = task.worker.cache.local_columns(config['local_scans'], config['obstacle_score'])
                view = entry['grid'] = local_view(grid, local, pose, config, task.body)
                task.view = view          # its driver checks the robot's rectangle against it
                cost = view.cost
                others = [o for o in tasks if o is not task and poses.get(o.id)]
                if others:
                    cost = cost.copy()
                    keep = np.ones(cost.shape, dtype=bool)
                    for other in others:   # the other robots are in the way where they stand
                        other_pose = poses[other.id]
                        gap_m = task.body['robot_radius_m']+other.body['robot_radius_m']
                        grid.stamp(keep, other_pose[0], other_pose[1], gap_m, False)
                    cost[~keep] = 0
                index = grid.index(pose[0], pose[1])
                start = nearest_free(cost, index, int(1.5/cell)) if grid.inside(*index) else None
                if start is not None:
                    entry['dist'], entry['parent'] = dijkstra(cost, start)
                    entry['start'], entry['cost'] = start, cost
            searches.append(entry)

        self.mark('views')
        # Only the zones a robot can drive to are tasks; islands seen from afar are not.
        fields = [entry['dist'] for entry in searches if entry['dist'] is not None]
        if fields:
            grid.zones = [zone for zone in grid.zones
                          if any(np.isfinite(dist[zone['cells']]).any() for dist in fields)]
        # The robots sent somewhere by hand take no part in the sharing of zones and rounds;
        # nor do those whose commands are withheld: their zones go to the others.
        waiting = {entry['task'].id for entry in searches if yielding(entry['task'].worker)}
        shared = [entry if entry['order'] is None and entry['task'].id not in waiting else dict(entry, dist=None)
                  for entry in searches]
        chosen = assign(shared, grid.zones, grid, config) if active else {}
        rounds = self.rounds(shared, chosen, grid, poses, now) if active and config['patrol'] else {}
        zone_owner = {}
        for r, entry in enumerate(searches):
            task, pose, order = entry['task'], poses.get(entry['task'].id), entry['order']
            if task.manual is not order:
                continue          # told otherwise while this map was being built: the next plan is on its way
            if not active and order is None:
                task.set_plan('paused')
                continue
            if task.id in waiting:
                task.set_plan('held')       # an order given by hand stands: it is taken up once driven again
                continue
            if entry['dist'] is None:
                task.set_plan('waiting')
                continue
            view = entry.get('grid', grid)
            if order is not None:
                self.pursue(task, entry, order, view, pose, now)
                continue
            patrol = r not in chosen and r in rounds
            if r not in chosen and not patrol:
                # Zones remain but none can be reached: the robot is hemmed in for now.
                if grid.zones and int(np.isfinite(entry['dist']).sum())*cell*cell < 30:
                    task.set_plan('enclosed')
                    continue
                # A map that has only just started has no frontier yet: wait before concluding.
                task.idle += 1
                task.set_plan('done' if task.idle >= 4 else 'waiting')
                task.arrived = 0
                continue
            task.idle = 0
            zone, goal, travel = rounds[r] if patrol else chosen[r]
            gx, gy = grid.world(*goal)
            # The robot's own clock: a simulator may run much slower than the wall clock.
            latest = task.worker.source.latest_pose()
            clock = latest[4] if latest else now
            same = task.goal and math.hypot(gx-task.goal[0], gy-task.goal[1]) < 2.0
            distance = math.hypot(gx-pose[0], gy-pose[1])
            if not same or task.best is None or clock < task.best[1]:   # new zone, or the clock restarted
                task.arrived, task.best = 0, (travel, clock)
            else:
                if travel < task.best[0]-0.5:
                    task.best = (travel, clock)
                if distance < config['goal_tolerance_m']+0.3:
                    task.arrived += 1
            # A zone that does not open up once reached, or cannot be approached:
            # give it up so that the robot does not come back to it for ever.
            if task.arrived >= 5 or clock-task.best[1] > config['patience_s']:
                if patrol:
                    self.sweep[1][zone] = now     # cannot get there: leave it for a later round
                else:
                    self.given_up.append((gx, gy))
                task.arrived, task.best = 0, None
                task.set_plan('arrived')
                continue
            if task.car:
                path = self.car_path(task, view, entry['cost'], (gx, gy), goal, latest or pose)
                if path is None:
                    # No manoeuvre leads there: give the place up, as a zone that cannot be approached.
                    if patrol:
                        self.sweep[1][zone] = now
                    else:
                        self.given_up.append((gx, gy))
                    task.arrived, task.best = 0, None
                    task.set_plan('nomaneuver')
                    continue
                length = path_length(path)
            else:
                path, length = route(grid, entry, goal, pose)
            task.kind = 'patrol' if patrol else 'explore'
            task.toward = None if patrol else grid.zones[zone].get('toward')
            task.set_plan('moving', (round(gx, 2), round(gy, 2), path[-1][2]), path, length)
            if not patrol:
                zone_owner[zone] = task.id
        self.mark('decide')
        if generation == self.generation:
            # The page shows what the robots drive on: the map of each body, with around
            # each robot of that body its own view.
            shown = Grid(grid.cell, grid.x0, grid.y0, grid.shape)
            shown.__dict__.update(grid.__dict__)
            shown.body_cls = {}
            for key, body_view in grid.views.items():
                cls = body_view.cls.copy()
                for entry in searches:
                    window = getattr(entry.get('grid'), 'window', None)
                    if window and entry['task'].body_key == key:
                        cls[window[0]][window[1]] = entry['grid'].cls[window[0]][window[1]]
                shown.body_cls[key] = cls
            first_key = next(iter(grid.views))
            shown.cls = shown.body_cls[first_key]
            self.shown = shown
            self.publish(shown, zone_owner, active)
            self.mark('publish')

    # --- Car-like robots: route ---------------------------------------------
    def car_path(self, task, grid, cost, goal, goal_cell, pose):
        """Path of a car-like robot to `goal` (x, y): the route it already follows while
        that one still holds, else a new one. None when no manoeuvre leads there.
        pose: (x, y, z, yaw, ...) of the middle of the robot."""
        x, y, z, yaw = pose[:4]
        opened = car_cost(grid, cost, x, y)
        follower = task.follower
        if follower is None or not self.route_holds(task, follower, goal, opened, grid):
            follower = self.new_route(task, grid, opened, goal, goal_cell, (x, y, yaw))
        if follower is None:
            return None
        path = [[round(x, 2), round(y, 2), round(z, 2)]]
        for route_x, route_y, _, _ in follower.remaining_poses():
            row, column = grid.index(route_x, route_y)
            height = z
            if grid.inside(row, column) and not np.isnan(grid.terrain[row, column]):
                height = float(grid.terrain[row, column])
            path.append([round(route_x, 2), round(route_y, 2), round(height, 2)])
        return path

    def route_holds(self, task, follower, goal, cost, grid):
        """True while the route being followed still leads to the goal over free ground."""
        shift = math.hypot(goal[0] - task.route_goal[0], goal[1] - task.route_goal[1])
        if shift > CAR_ROUTE_GOAL_SHIFT_M:
            return False
        body_offsets = self.body_offsets(task)
        car_map = CarMap(cost, None, grid.cell, grid.x0, grid.y0)
        for route_x, route_y, route_yaw, _ in follower.remaining_poses():
            if body_cost(car_map, route_x, route_y, route_yaw, body_offsets) is None:
                return False
        return True

    def body_offsets(self, task):
        """Centres of the circles that cover a car-like robot, in metres ahead of its rear
        axle (`body_circles_m` of the robot). Without that setting: one circle at the
        middle, or, when the scene keeps obstacles at the smaller `body_radius_m`, three
        (rear axle, middle, front axle), since one such circle would not cover the body."""
        settings = task.worker.config
        circles = settings.get('body_circles_m')
        if circles:
            return tuple(circles)
        axle_to_centre = settings.get('axle_to_centre_m', CAR_AXLE_TO_CENTRE_M)
        if task.body['body_radius_m'] is not None:
            return (0.0, axle_to_centre, 2 * axle_to_centre)
        return (axle_to_centre,)

    def new_route(self, task, grid, cost, goal, goal_cell, pose):
        """Search a route from `pose` (x, y, yaw of the robot's middle) to `goal` and make
        it the one the robot follows. Returns its follower, or None without a route."""
        settings = task.worker.config
        turn_radius = settings.get('turn_radius_m', CAR_TURN_RADIUS_M)
        # the tightest arc of the chassis; the routes keep a margin to it for the corrections
        full_lock_radius = settings.get('full_lock_radius_m', turn_radius)
        axle_to_centre = settings.get('axle_to_centre_m', CAR_AXLE_TO_CENTRE_M)
        x, y, yaw = pose
        # distance of every cell to the goal, obstacles included: the guide of the search
        to_goal, _ = dijkstra(cost, goal_cell)
        car_map = CarMap(cost, to_goal, grid.cell, grid.x0, grid.y0)
        axle_x, axle_y = car.rear_axle(x, y, yaw, axle_to_centre)
        route = plan_route((axle_x, axle_y, yaw), goal, car_map, turn_radius, axle_to_centre,
                           body_offsets_m=self.body_offsets(task))
        task.follower = None
        task.route_goal = None
        if route is None or len(route) < 2:
            return None
        follower = car.Follower(route, full_lock_radius, axle_to_centre)
        task.route_goal = goal
        task.follower = follower
        return follower

    def pursue(self, task, search, order, grid, pose, now):
        """Plan of a robot sent to a point by hand (`goto`): the way to the cell it can
        reach that is closest to that point. Once there, or when it has stopped
        getting closer, it stays where it is until it is told otherwise."""
        config, (x, y) = self.config, order['point']
        if order['held'] != 'reached' and self.closer_cell_open(search, grid, order):
            # The point lay beyond the map when the robot stopped: the map has grown since.
            order['held'] = None
            order['best'] = None
        if order['held']:
            task.set_plan(order['held'])
            return
        goal = reachable_near(search['dist'], grid, x, y, order['goal'])
        gx, gy = grid.world(*goal)
        travel = float(search['dist'][goal])*grid.cell
        latest = task.worker.source.latest_pose()
        clock = latest[4] if latest else now     # the robot's own clock, as for the zones
        if order['goal'] != (gx, gy) or order['best'] is None or clock < order['best'][1]:
            order['goal'], order['best'] = (gx, gy), (travel, clock)   # another cell to aim at: patience starts again
        elif travel < order['best'][0]-0.5:
            order['best'] = (travel, clock)
        if self.at_the_point(task, (gx, gy), pose):
            # As close as the map allows: on the point, or beside what stands on it.
            order['held'] = 'reached' if math.hypot(gx-x, gy-y) < config['goto_tolerance_m']+grid.cell else 'nearest'
        elif clock-order['best'][1] > config['patience_s']:
            order['held'] = 'unreachable'
        if order['held']:
            task.set_plan(order['held'])
            return
        task.kind = 'goto'
        if task.car:
            if task.follower is not None and task.route_goal != (gx, gy):
                # A route to a zone is kept while its goal moves a little. A point given by
                # hand is where the robot must stand: another cell, another route.
                task.follower = None
            path = self.car_path(task, grid, search['cost'], (gx, gy), goal, latest or pose)
            if path is None:
                # No manoeuvre leads there on this map: the next one may open a way, and
                # the patience above ends the wait.
                task.set_plan('nomaneuver')
                return
            length = path_length(path)
        else:
            path, length = route(grid, search, goal, pose)
        task.set_plan('moving', (round(gx, 2), round(gy, 2), path[-1][2]), path, length)

    def closer_cell_open(self, search, grid, order):
        """True when a robot sent to a point by hand stopped short of it (the cell it drove
        to, order['goal']), and the map now has a cell it can reach that is clearly closer
        to the point: the place beyond was not mapped yet when it stopped."""
        if order['held'] is None or order['goal'] is None:
            return False
        x, y = order['point']
        cell = reachable_near(search['dist'], grid, x, y)
        if cell is None:
            return False
        cell_x, cell_y = grid.world(*cell)
        held_x, held_y = order['goal']
        open_gap = math.hypot(cell_x - x, cell_y - y)
        held_gap = math.hypot(held_x - x, held_y - y)
        return open_gap < held_gap - GOTO_RESUME_M

    def at_the_point(self, task, goal, pose):
        """True when a robot sent to a point by hand is on the cell `goal` (x, y) it was
        driving to. A car-like robot is also there once it has driven the whole route that
        ends on that cell: it cannot shuffle sideways to gain the last centimetres."""
        gap = math.hypot(goal[0] - pose[0], goal[1] - pose[1])
        if gap < self.config['goto_tolerance_m'] + ARRIVAL_SLACK_M:
            return True
        follower = task.follower
        if not task.car or follower is None:
            return False
        if not follower.arrived:
            return False
        return task.route_goal == goal

    def rounds(self, searches, chosen, grid, poses, now):
        """Rounds: a robot left without a zone goes where nobody has looked for longest.
        Returns {robot index: (square index, goal cell, travel in metres)}."""
        config, cell = self.config, grid.cell
        if self.origin is None:
            return {}
        if self.sweep is None:
            step, reach = config['sweep_cell_m'], config['radius_m']
            ticks = np.arange(-int(reach//step), int(reach//step)+1)*step
            xs, ys = (a.ravel() for a in np.meshgrid(ticks, ticks))
            inside = np.hypot(xs, ys) <= reach
            self.sweep = (np.column_stack((xs[inside]+self.origin[0], ys[inside]+self.origin[1])),
                          np.full(int(inside.sum()), -np.inf))
        centres, looked = self.sweep
        for pose in poses.values():
            if pose:
                looked[np.hypot(centres[:, 0]-pose[0], centres[:, 1]-pose[1]) < config['sweep_view_m']] = now
        age = np.minimum(now-looked, config['sweep_max_s'])
        i = np.floor(centres[:, 1]/cell).astype(np.int64)-grid.y0
        j = np.floor(centres[:, 0]/cell).astype(np.int64)-grid.x0
        inside = (i >= 0) & (i < grid.shape[0]) & (j >= 0) & (j < grid.shape[1])
        taken = [grid.world(*goal) for _, goal, _ in chosen.values()]
        result = {}
        for r, entry in enumerate(searches):
            if r in chosen or entry['dist'] is None:
                continue
            travel = np.full(len(centres), np.inf)
            travel[inside] = entry['dist'][i[inside], j[inside]]*cell
            value = travel-config['sweep_weight']*age
            value[age < 5.0] = np.inf                       # somebody has just been there
            for x, y in taken:                              # not where another robot is going
                value += 3*np.maximum(0.0, config['sweep_view_m']-np.hypot(centres[:, 0]-x, centres[:, 1]-y))
            task = entry['task']
            if task.kind == 'patrol' and task.goal:         # carry on to the square already aimed at
                value[np.hypot(centres[:, 0]-task.goal[0], centres[:, 1]-task.goal[1]) < 0.5*config['sweep_cell_m']] \
                    -= config['sticky_m']
            square = int(np.argmin(value))
            if not np.isfinite(value[square]):
                continue
            result[r] = (square, (int(i[square]), int(j[square])), float(travel[square]))
            taken.append((centres[square, 0], centres[square, 1]))
        return result

    def recheck(self, workers, columns, robots, cell):
        """Compare each robot's map with the oldest one; move a map whose offset is
        confirmed by two comparisons in a row. True when a map was moved."""
        ready = [k for k, rows in enumerate(columns) if len(rows) > 500 and robots[k]['pose']]
        if len(ready) < 2:
            self.report = []
            return False
        base = max(ready, key=lambda k: workers[k].integrated)
        report, moved = [], False
        for k in ready:
            if k == base:
                continue
            worker = workers[k]
            result = consistency.compare(columns[base], columns[k], robots[k]['pose'][:2], cell)
            entry = dict(robot=worker.config['id'], reference=workers[base].config['id'], state=result['state'],
                         match=round(result['match'], 2), shift_m=round(result['shift_m'], 2),
                         yaw_deg=round(result['yaw_deg'], 1), lift_m=round(result['lift_m'], 2))
            if result['state'] == 'offset':
                previous = self.offsets.get(worker.config['id'])
                self.offsets[worker.config['id']] = result['move']
                if previous is not None and np.abs(previous-result['move'])[:3, 3].max() < 0.2:
                    worker.reanchor(result['move'], f"carte recalée sur {workers[base].config['name']} : "
                                    f"{result['shift_m']:.2f} m, {result['yaw_deg']:+.1f}°, {result['lift_m']:+.2f} m en hauteur")
                    self.offsets.pop(worker.config['id'])
                    self.memory = {}
                    entry['state'], moved = 'moved', True
            else:
                self.offsets.pop(worker.config['id'], None)
            report.append(entry)
        self.report = report
        return moved

    def publish(self, grid, zone_owner, active):
        given_up = list(self.given_up)
        zone_list = []
        for index, zone in enumerate(grid.zones):
            zi, zj = zone['cells']
            x, y = grid.world(*zone['centre'])
            step = max(1, len(zi)//24)
            points = [[round((j+grid.x0+.5)*grid.cell, 2), round((i+grid.y0+.5)*grid.cell, 2),
                       round(float(np.nan_to_num(grid.terrain[i, j])), 2)] for i, j in zip(zi[::step], zj[::step])]
            zone_list.append(dict(x=round(x, 2), y=round(y, 2), gain=round(zone['gain'], 1),
                                  robot=zone_owner.get(index), points=points))
            if 'priority' in zone:
                zone_list[-1].update(priority=round(zone['priority'], 2), toward=zone['toward'])
        # One map for each body: a robot is shown the ground as it can drive it.
        maps = {}
        for key, cls in getattr(grid, 'body_cls', {}).items():
            maps[key] = map_rows(grid, cls).tobytes()
        first_map = map_rows(grid, grid.cls).tobytes()
        with self.lock:
            self.map_bytes = first_map
            self.body_maps = maps
            self.map_version += 1
            self.summary = dict(available=bool(self.tasks), active=active,
                explored_m2=round(grid.explored_m2), zones=zone_list, cell=grid.cell,
                local_radius_m=self.config['local_radius_m'],
                map_version=self.map_version, given_up=[[round(x, 2), round(y, 2)] for x, y in given_up],
                check=list(self.report), sectors=self.sectors.public() if self.sectors else None)

    def status(self):
        with self.lock:
            summary = dict(self.summary)
        summary['robots'] = {task.id: task.public() for task in self.tasks.values()}
        summary['active'] = self.active
        summary['plan_ms'] = self.plan_ms
        summary['plan_cpu_ms'] = self.plan_cpu_ms
        summary['plan_parts'] = self.plan_parts
        summary['sectors'] = self.sectors.public() if self.sectors is not None else None
        # Something of ours may be moving: the fleet explores, or a robot is on its way to a point.
        orders = [task.manual for task in self.tasks.values()]
        summary['driving'] = (self.active or any(order and not order['held'] for order in orders)
                              or any(task.step for task in self.tasks.values()))
        return summary

    def survey(self, cell):
        """The map the team already has of the known areas: columns as a robot's
        (SpatialCache.columns, 9 values), from the first source that can tell
        (`survey`: a demo world knows its own ground). Empty without one: the known
        areas are then only left out of the exploration."""
        for worker in self.workers.values():
            survey = getattr(getattr(worker, 'source', None), 'survey', None)
            if survey is not None:
                return np.asarray(survey(self.sectors.shapes(), cell), dtype=np.float32).reshape(-1, 9)
        return np.zeros((0, 9), dtype=np.float32)

    def importance(self):
        """(importance of the ground still to identify as bytes, version): sectors.py."""
        return self.sectors.raster() if self.sectors is not None else (b'', 0)

    def binary(self, robot=None):
        """(map rows, version): those of the body of `robot`, or of the first body."""
        task = self.tasks.get(robot)
        with self.lock:
            if task is not None and task.body_key in self.body_maps:
                return self.body_maps[task.body_key], self.map_version
            return self.map_bytes, self.map_version

    # --- Driving ----------------------------------------------------------
    def drive_loop(self):
        period = 0.1
        while self.running:
            started = time.monotonic()
            self.deadman.beat(any(task.silent > 0 or task.command != (0.0, 0.0) for task in self.tasks.values()))
            for task in self.tasks.values():
                try:
                    self.drive(task, period)
                except Exception as error:
                    print(f'pilotage {task.id} : {error!r}', flush=True)
                    self.send(task, 0.0, 0.0)
            time.sleep(max(0.01, period-(time.monotonic()-started)))

    def send(self, task, linear, angular):
        task.command = (linear, angular)
        task.worker.source.command(linear, angular)
        if linear or angular:
            task.silent = 15      # zeros to send once it has to stop

    def halt(self, task, status=None):
        """Zero velocity, repeated for a second and a half after the last motion
        (the simulator keeps the last command it received), then silence: a robot
        that this program is not driving is left to whoever else commands it."""
        with task.lock:
            task.driver_status = status
        # A car told to wait has not failed to move. Without this, a wait longer than
        # CAR_STUCK_S (a person passing) read as "stuck" when it set off again: a false
        # obstacle ahead of it for three minutes, and its route dropped.
        task.anchor = None
        if task.silent > 0:
            self.send(task, 0.0, 0.0)
            task.silent -= 1
        else:
            task.command = (0.0, 0.0)

    def drive(self, task, dt):
        config, worker, source = self.config, task.worker, task.worker.source
        with task.lock:
            status, path, kind = task.status, task.path, task.kind
        if task.step:
            return self.drive_step(task, task.step, dt)
        # Driven when the fleet explores, or when this robot has been sent somewhere by hand.
        if not (self.active or task.manual) or status != 'moving' or len(path) < 2:
            return self.halt(task)
        if yielding(worker):
            return self.halt(task, 'held')     # until the next plan says so too
        pose = source.latest_pose()            # (x, y, z, yaw, sim stamp, wall age)
        if pose is None or pose[5] > 2.0:
            return self.halt(task, 'nopose')
        x, y, z, yaw, stamp, _ = pose
        with worker.state_lock:
            scan_age = None if worker.completed_at is None else time.monotonic()-worker.completed_at
            scan, scan_stamp = worker.scan_bytes, worker.scan_stamp
        # No recent scan, in wall time or in the robot's own time: do not drive blind.
        if scan_age is None or scan_age > 6.0 or scan_stamp is None or stamp-scan_stamp > 1.5:
            return self.halt(task, 'nolidar')

        # Something moving close by: wait for it to pass. The robots themselves are
        # not "something" (each is seen moving by the others' LiDAR): they are
        # planned around, and waiting for one another would freeze them all.
        fleet = [(x, y)]
        for other in self.workers.values():
            with other.state_lock:
                if other.pose:
                    fleet.append(other.pose[:2])
        direction = self.travel_direction(task)
        in_the_way = False
        for other in self.workers.values():
            with other.state_lock:
                moving = [o for o in other.objects if o['moving']]
            if moving_in_the_way(moving, (x, y, yaw), direction, fleet, config['giveway_min_height_m']):
                in_the_way = True
        if self.give_way(task, in_the_way, time.monotonic()):
            return self.halt(task, 'giveway')

        if task.car:
            return self.drive_car(task, pose, scan, dt)

        # Pure pursuit: aim at the point of the path one lookahead away.
        points = np.asarray(path)[:, :2]
        gaps = np.hypot(*(points-[x, y]).T)
        nearest = int(np.argmin(gaps[1:]))+1 if len(points) > 2 else 1
        # A robot with narrow ways (pass_out_m) drives them, and the last metre before
        # them, close to its way and straight; its rectangle is checked against the map.
        size = footprint(task.body)
        view = task.view if size else None
        if view is not None and getattr(view, 'lethal', None) is None:
            view = None
        narrow = view is not None and narrow_here(view, points, nearest, x, y, turn_room_m(task.body, view.cell))
        speed = worker.config.get('speed_mps', config['speed_mps'])   # each robot its own, if given
        if narrow:
            target = point_ahead(points, x, y, NARROW_LOOKAHEAD_M)
        else:
            lookahead = max(config['lookahead_m'], config['lookahead_s']*speed)
            target = points[-1]
            for k in range(nearest, len(points)):
                if math.hypot(points[k][0]-x, points[k][1]-y) >= lookahead:
                    target = points[k]
                    break
        remaining = math.hypot(points[-1][0]-x, points[-1][1]-y)
        # A zone only has to be looked at; a point given by hand is where the robot must stand.
        if remaining < (config['goto_tolerance_m'] if kind == 'goto' else config['goal_tolerance_m']*0.6):
            return self.halt(task)
        heading = math.atan2(target[1]-y, target[0]-x)
        error = (heading-yaw+math.pi) % (2*math.pi)-math.pi
        no_room = cramped = False
        if narrow:
            # Checked there with its rectangle; anywhere else it drives as it always did.
            linear, angular, why_not = self.narrow_command(task, view, size, (x, y, yaw), error, remaining, speed)
            no_room, cramped = why_not == 'ahead', why_not == 'cramped'
        else:
            task.turning = abs(error) > (0.5 if task.turning else 0.9)
            angular = float(np.clip(1.6*error, -config['turn_rps'], config['turn_rps']))
            linear = 0.0 if task.turning else speed*math.cos(error)**2*min(1.0, 0.3+remaining/1.5)

        # Stuck: told to advance or to turn, yet nothing happens for several seconds
        # of the robot's own time.
        task.history.append((stamp, x, y, linear, yaw, angular))
        task.history = [h for h in task.history if h[0] >= stamp-8.0]
        if stamp < task.reverse_until:
            with task.lock:
                task.driver_status = 'stuck'
            return self.send(task, -0.25, 0.0)
        span = task.history[-1][0]-task.history[0][0]
        if span > 6.0 and min(h[3] for h in task.history) > 0.2 and \
                math.hypot(x-task.history[0][1], y-task.history[0][2]) < 0.25:
            self.blocked.append((x+0.7*math.cos(yaw), y+0.7*math.sin(yaw), 0.5, time.monotonic()+180))
            task.reverse_until = stamp+2.0
            task.history = []
            return self.send(task, -0.25, 0.0)
        if span > 6.0 and all(h[3] == 0 and abs(h[5]) >= 0.5 for h in task.history):
            turned = np.unwrap([h[4] for h in task.history])
            if abs(turned[-1]-turned[0]) < 0.3:
                # Pivoting against something: mark that side, back off, plan again.
                side = 1.0 if angular > 0 else -1.0
                self.blocked.append((x-0.7*side*math.sin(yaw), y+0.7*side*math.cos(yaw), 0.5,
                                     time.monotonic()+180))
                task.reverse_until = stamp+1.5
                task.history = []
                return self.send(task, -0.25, 0.0)

        # Last line of defence: returns of the live scan standing just ahead (behind, for
        # a robot backing out of a narrow way).
        status, spot = None, None
        if linear and len(scan) >= 16:
            way = 1.0 if linear > 0 else -1.0
            cloud = np.frombuffer(scan, dtype=np.float32).reshape(-1, 4)
            c, s = math.cos(yaw), math.sin(yaw)
            dx, dy = cloud[:, 0]-x, cloud[:, 1]-y
            ahead, side = way*(dx*c+dy*s), -dx*s+dy*c
            base = ground_under(worker, x, y)
            base = z-0.3 if math.isnan(base) else base
            height = cloud[:, 2]-base
            radius = task.body['robot_radius_m']
            # In a narrow way the sides are close by design: its width and a little more.
            half_width = task.body['width_m']/2+NARROW_SIDE_M if narrow else corridor_half_width_m(task.body)
            low, high = body_band(task.body)
            reach = radius+0.3+0.6*abs(linear)
            hit = (cloud[:, 3] != 1) & (ahead > radius-0.1) & (ahead < reach) \
                & (np.abs(side) < half_width) & (height > low) & (height < high)
            if int(hit.sum()) >= 3:
                linear = 0.0
                spot = (float(cloud[hit, 0].mean()), float(cloud[hit, 1].mean()))
        if spot is None and no_room:
            # Lined up with its way, and no room on the map for its body: the way does not fit.
            spot = (x+0.7*math.cos(heading), y+0.7*math.sin(heading))
        if spot is not None:
            status = 'blocked'
            task.blocked_since = task.blocked_since or stamp
            if stamp-task.blocked_since > 3.0:
                # The map did not see it coming: mark the spot so that the next plan avoids it.
                self.blocked.append((spot[0], spot[1], 0.4, time.monotonic()+120))
                task.blocked_since = None
        elif cramped:
            # No room to turn towards its way, nor to move along its own axis: it waits
            # (for who stands by it to step back, for a plan that fits). Nothing is marked:
            # the way itself may be free.
            status = 'blocked'
        elif linear:
            task.blocked_since = None
        with task.lock:
            task.driver_status = status
        # Gentle acceleration, immediate braking.
        previous = task.command[0]
        if linear > 0:
            linear = min(linear, max(previous, 0.0)+1.5*dt)
        elif linear < 0:
            linear = max(linear, min(previous, 0.0)-1.5*dt)
        self.send(task, linear, angular)

    def narrow_command(self, task, view, size, pose, error, remaining, speed):
        """(linear, angular, why not) for a robot in a narrow way, or about to enter one,
        whose way lies `error` radians off its heading. See NARROW_AHEAD_M.

        Lined up, it advances. Else it turns on the spot where its rectangle has the room
        (pivot_clear); where it has not, it advances towards its way, or backs towards it
        when it lies behind (out of an aisle it cannot turn round in), steering as much
        as its rectangle allows on the map (command_clear): little beside a wall, which a
        corner would touch, more as it moves away from it. why not, when it stands still:
        'ahead' (lined up, and its body does not fit where its way goes) or 'cramped'
        (neither a turn nor a move along its own axis fits)."""
        config = self.config
        speed = min(speed, NARROW_SPEED_MPS)*min(1.0, 0.3+remaining/1.5)
        # A turn on the spot once begun goes on to half the tolerance.
        task.turning = abs(error) > (NARROW_ALIGNED_RAD/2 if task.turning else NARROW_ALIGNED_RAD)
        if task.turning and pivot_clear(view, pose, error, size):
            rate = float(np.clip(1.6*error, -config['turn_rps'], config['turn_rps']))
            if abs(rate) < NARROW_PIVOT_LEAST_RPS:
                rate = math.copysign(NARROW_PIVOT_LEAST_RPS, error)
            return 0.0, rate, None
        lined_up = not task.turning
        task.turning = False
        forward = abs(error) <= math.pi/2
        off = error if forward else error % (2*math.pi)-math.pi        # its way, seen from its rear when it backs
        if forward:
            linear = speed if lined_up else max(NARROW_CREEP_MPS, speed*math.cos(off)**2)
        else:
            linear = -max(NARROW_CREEP_MPS, NARROW_REVERSE_MPS*math.cos(off)**2)
        steer = float(np.clip(1.6*off, -NARROW_TURN_RPS, NARROW_TURN_RPS))
        for share in (1.0, 0.5, 0.25, 0.0):
            if command_clear(view, pose, linear, steer*share, size, turn=abs(off)):
                return linear, steer*share, None
        return 0.0, 0.0, 'ahead' if lined_up else 'cramped'

    def drive_step(self, task, step, dt):
        """A short move asked for by hand (`step`): the turn first, then the straight
        line, both measured on the robot's odometry."""
        config, worker, source = self.config, task.worker, task.worker.source
        if step['deadline'] is None:
            step['deadline'] = time.monotonic()+STEP_PATIENCE_S
        if time.monotonic() > step['deadline']:
            task.step = None          # it could not be finished (something in the way, no pose): what came after is dropped
            return self.halt(task)
        if yielding(worker):
            return self.halt(task, 'held')
        pose = source.latest_pose()
        if pose is None or pose[5] > 2.0:
            return self.halt(task, 'nopose')
        x, y, z, yaw, stamp, _ = pose
        if step['yaw'] is not None:
            step['turned'] += (yaw-step['yaw']+math.pi) % (2*math.pi)-math.pi
        step['yaw'] = yaw
        left = step['turn']-step['turned']
        if abs(left) > STEP_TURN_DONE_RAD and step['start'] is None:
            rate = float(np.clip(1.6*left, -config['turn_rps'], config['turn_rps']))
            if abs(rate) < STEP_TURN_LEAST_RPS:
                rate = math.copysign(STEP_TURN_LEAST_RPS, left)
            with task.lock:
                task.driver_status = None
            return self.send(task, 0.0, rate)
        if step['start'] is None:
            step['start'] = (x, y, yaw)      # the straight line starts here, along this heading
        sx, sy, heading = step['start']
        direction = FORWARD if step['distance'] >= 0 else REVERSE
        covered = ((x-sx)*math.cos(heading)+(y-sy)*math.sin(heading))*direction
        left = abs(step['distance'])-covered
        if left < STEP_DONE_M:
            following = step['next']
            if following:             # the next move asked for, from where this one ends
                following[0]['next'] = following[1:]
                task.step = following[0]
                return self.send(task, 0.0, 0.0)
            task.step = None
            if task.manual:
                task.manual['point'] = (x, y)
            task.silent = 15
            return self.halt(task)
        with worker.state_lock:
            scan_age = None if worker.completed_at is None else time.monotonic()-worker.completed_at
            scan, scan_stamp = worker.scan_bytes, worker.scan_stamp
        if scan_age is None or scan_age > 6.0 or scan_stamp is None or stamp-scan_stamp > 1.5:
            return self.halt(task, 'nolidar')
        speed = min(worker.config.get('speed_mps', config['speed_mps']), STEP_SPEED_MPS, 0.1+0.8*left)
        if len(scan) >= 16:
            cloud = np.frombuffer(scan, dtype=np.float32).reshape(-1, 4)
            base = ground_under(worker, x, y)
            base = z-0.3 if math.isnan(base) else base
            radius = task.body['robot_radius_m']
            hits = returns_in_the_way(cloud, base, (x, y, yaw), direction, radius-0.1,
                                      radius+0.3+0.6*speed, corridor_half_width_m(task.body),
                                      body_band(task.body))
            if len(hits) >= 3:
                return self.halt(task, 'blocked')
        with task.lock:
            task.driver_status = None
        previous = abs(task.command[0])
        speed = min(speed, previous+(CAR_ACCELERATION_MPS2 if task.car else 1.5)*dt)
        # Keep the heading of the line: a small correction, none for a car (it steers, and
        # a yaw rate at this speed would be a sharp turn of its wheels).
        drift = (heading-yaw+math.pi) % (2*math.pi)-math.pi
        self.send(task, speed*direction, 0.0 if task.car else float(np.clip(1.5*drift, -0.3, 0.3)))

    # --- Car-like robots: driving -------------------------------------------
    def give_way(self, task, in_the_way, now):
        """True while the robot waits for a moving object in its way. The tracker flags a
        still object as moving now and then (people sitting, a stand: 2 Dec 2026), and the
        Patrol stopped and set off every 0.3 s: an object counts once it has stayed in the
        way GIVEWAY_CONFIRM_S, and the robot sets off GIVEWAY_HOLD_S after it has gone.
        The returns right ahead still stop it at once (car_blocked)."""
        if not in_the_way:
            task.way_blocked_since = None
            return now < task.giveway_until
        if task.way_blocked_since is None:
            task.way_blocked_since = now
        if now - task.way_blocked_since >= GIVEWAY_CONFIRM_S:
            task.giveway_until = now + GIVEWAY_HOLD_S
        return now < task.giveway_until

    def travel_direction(self, task):
        """FORWARD or REVERSE: the gear of the leg a car-like robot is on; the other robots
        always drive forwards."""
        follower = task.follower
        if not task.car or follower is None:
            return FORWARD
        return follower.gear_after(follower.reached)

    def car_halt(self, task, status=None):
        task.anchor = None
        return self.halt(task, status)

    def drive_car(self, task, pose, scan, dt):
        """Driving of a car-like robot: it follows its route (car.py) in the gear the
        route asks for, and never turns at rest. Called by `drive` once the robot is known
        to be fit to move: fresh pose, fresh scan, nothing moving close by."""
        x, y, _, yaw, stamp, _ = pose
        follower = task.follower
        if follower is None:
            return self.car_halt(task)             # the planner has not given a route yet
        if task.pause > 0:
            task.pause -= 1
            return self.car_halt(task, 'turnaround')
        settings = task.worker.config
        reverse_speed = settings.get('reverse_speed_mps', CAR_REVERSE_SPEED_MPS)
        speed = settings.get('speed_mps', self.config['speed_mps'])
        linear, angular, state = follower.follow(x, y, yaw, speed, reverse_speed, dt)
        if state == 'off_route':
            task.follower = None                   # the next plan starts from where the robot is
            return self.car_halt(task, 'offroute')
        if state == 'arrived':
            return self.car_halt(task)
        if state == 'turnaround':
            task.pause = CAR_TURNAROUND_CYCLES
            return self.car_halt(task, 'turnaround')
        direction = FORWARD
        if linear < 0:
            direction = REVERSE
        if self.car_blocked(task, scan, pose, direction, linear):
            return self.car_halt(task, 'blocked')
        if self.car_stuck(task, stamp, x, y, yaw, direction):
            return self.car_halt(task, 'stuck')
        with task.lock:
            task.driver_status = None
        up_step = CAR_ACCELERATION_MPS2 * dt
        down_step = CAR_DECELERATION_MPS2 * dt
        sent = car.ramp(task.command[0], linear, up_step, down_step)
        # the same arc at the speed really sent: the yaw rate follows the speed
        self.send(task, sent, angular * sent / linear)

    def car_blocked(self, task, scan, pose, direction, linear):
        """True when returns of the live scan stand where the robot is about to drive,
        ahead or behind according to its gear. When that lasts, the place is marked: the
        route no longer holds and the next one goes around."""
        if len(scan) < 16:
            return False
        x, y, z, yaw, stamp, _ = pose
        cloud = np.frombuffer(scan, dtype=np.float32).reshape(-1, 4)
        ground_z = ground_under(task.worker, x, y)
        if math.isnan(ground_z):
            ground_z = z - 0.3
        radius = task.body['robot_radius_m']
        reach = radius + 0.3 + 0.6 * abs(linear)
        half_width = corridor_half_width_m(task.body)
        hits = returns_in_the_way(cloud, ground_z, (x, y, yaw), direction,
                                  radius - 0.1, reach, half_width, body_band(task.body))
        if len(hits) < 3:
            task.blocked_since = None
            return False
        if task.blocked_since is None:
            task.blocked_since = stamp
        if stamp - task.blocked_since > BLOCKED_AFTER_S:
            expiry = time.monotonic() + blocked_memory_s(hits)
            self.blocked.append((float(hits[:, 0].mean()), float(hits[:, 1].mean()), 0.4, expiry))
            task.blocked_since = None
        return True

    def car_stuck(self, task, stamp, x, y, yaw, direction):
        """True when the robot has been told to move one way for CAR_STUCK_S seconds of its
        own clock and has not. The place it was heading for is marked and its route
        dropped: the next one starts from here, backwards if that is the way out."""
        anchor = task.anchor
        made_headway = True
        if anchor is not None and anchor[3] == direction and stamp >= anchor[0]:
            made_headway = math.hypot(x - anchor[1], y - anchor[2]) > CAR_STUCK_TRAVEL_M
        if made_headway:
            task.anchor = (stamp, x, y, direction)
            return False
        if stamp - anchor[0] < CAR_STUCK_S:
            return False
        ahead = 0.7 * direction
        expiry = time.monotonic() + 180
        self.blocked.append((x + ahead * math.cos(yaw), y + ahead * math.sin(yaw), 0.5, expiry))
        task.follower = None
        return True
