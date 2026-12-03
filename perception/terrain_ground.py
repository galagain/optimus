"""Ground detection robust to slopes, sparse scans and vegetation.

It keeps the two consistency checks of the internship report (§3.2) — an angular
test along each radial direction, confirmed along each ring — but applies them to
a terrain profile instead of individual points with PCA normals:

1. polar grid around the sensor (sectors × range bins growing with distance);
   the lowest return of each cell is a ground candidate;
2. radial pass: walking outwards, a candidate continues the ground if the slope
   from the last accepted one stays below `max_slope_deg`. The reference is the
   terrain already found, not the horizontal, so a hill is followed.
   Above the sensor a hill is climbed beam after beam: every beam aimed between
   the last ground and the candidate would have met the slope on its way. A
   candidate up there that skips several beams hangs in the air — the underside
   of a tree crown seen from afar — and is not ground;
3. ring pass: a candidate far from the median of its neighbours at the same
   range is dropped (wall base, low branch);
4. every point close enough above the interpolated terrain profile is ground;
5. low vegetation: a point up to `vegetation_m` above the profile is ground too
   (grass tops), unless its 20 cm column also holds a body above that layer
   (legs, wheel, wall base). Grass hit at random heights otherwise flickers
   between ground and not-ground, and ends up voting "dynamic".

The PCA normals of the report need dense neighbourhoods; on a 32-beam scan the
30 nearest neighbours lie on one or two rings and the normal is undefined.

Two optional limits, for a robot that knows its mounting height (`seed`) and drives on a
man-made floor (the Patrol in a hall; off by default, the outdoor scenes follow hills):

6. `max_rise_deg`, `rise_margin_m`: the ground stays within `rise_margin_m` of the plane
   under the robot, plus what a tilt of `max_rise_deg` adds with the distance. Step 2 alone
   cannot tell an object from a hill where the sensor sees no ground: before its first
   floor ring, between two rings, beyond the last one (see within_rise);
7. `floor_band_m`: a point this close to the terrain profile stays ground even when its
   column holds a body. On a floor the "foot of an object" of step 5 is the floor itself.
"""
import math
import numpy as np

FIRST_RANGE = 0.6
GROWTH = 1.07
BINS = 76           # FIRST_RANGE * GROWTH**BINS ≈ 100 m
COLUMN = 0.2
NO_RISE_LIMIT_DEG = 90.0    # `max_rise_deg` from this value on: the ground rises freely


def beam_spacing(sector, elevation, default=math.radians(2.0)):
    """Angle between two neighbouring beams of the sensor, from the scan itself:
    within a narrow sector, returns pile up at the elevations of the beams."""
    order = np.lexsort((elevation, sector))
    step = np.diff(elevation[order])
    step = step[(np.diff(sector[order]) == 0) & (step > math.radians(0.3)) & (step < math.radians(10))]
    return float(np.median(step)) if len(step) >= 50 else default


def within_rise(height, radius, seed, max_rise_deg, rise_margin_m):
    """Which returns lie close enough to the plane under the robot to be ground.

    A lidar mounted `h` above the floor sees no floor closer than where its lowest beam
    lands (the Patrol's: 2.8 m), then one ring a beam, then nothing beyond the last ring
    (14 m). What a beam meets elsewhere stands on the floor: a box under the lowest beam, a
    rack between two rings, a wall far away. A slope test accepts each of them as a hill,
    since one return says nothing about what lies under it. The mounting height does: the
    floor is the plane `seed`, give or take `rise_margin_m` (noise of the sensor, of the
    mounting height) plus the tilt `max_rise_deg` between that plane and the real floor.
    Returns under the plane are refused the same way: a shiny floor mirrors the walls.
    """
    tilt = math.tan(math.radians(max_rise_deg))
    limit = rise_margin_m + tilt*radius
    rise = height - seed
    return np.abs(rise) <= limit


def lowest_allowed(order, cell, allowed):
    """(cells, index of the lowest allowed return of each of them).

    `order` lists the returns cell after cell, lowest first, so the first allowed return
    of a cell is its ground candidate. Dropping the cells whose lowest return is refused
    would not do: under a shiny floor that return is a reflection, and whole sectors would
    be left without any candidate, so without ground.
    """
    candidates = order[allowed[order]]
    cells, first = np.unique(cell[candidates], return_index=True)
    return cells, candidates[first]


def candidate_grid(cells, values, sectors):
    """Polar grid (sectors x range bins) with `values` in `cells` and NaN elsewhere."""
    grid = np.full((sectors, BINS), np.nan)
    grid.flat[cells] = values
    return grid


def nan_median(stack, valid):
    """np.nanmedian(stack, axis=0), `valid` being the count of non-NaN values along that
    axis: NaN sorts last, so the median of the k valid values sits at (k-1)//2 and k//2.
    np.nanmedian goes through masked arrays and one warning per empty cell: half the time
    of the ground of a scan (3 Dec 2026)."""
    ordered = np.sort(stack, axis=0)
    lower = np.take_along_axis(ordered, np.maximum(valid-1, 0)[None]//2, axis=0)[0]
    upper = np.take_along_axis(ordered, (valid//2)[None], axis=0)[0]
    upper = np.where(valid > 0, upper, np.nan)
    return np.where(valid > 0, (lower+upper)/2, np.nan)


def sector_profiles(sector, ring, radius, accepted, low_r, low_z, seed):
    """For every point, the height of its sector's terrain profile at its range (the
    accepted cells of the sector, from the ground under the robot at range 0: what
    np.interp gives sector by sector), and the range of the last accepted cell of its
    sector (NaN without any: then no point of the sector is ground). The cells of a
    sector are in range order, one per ring bin, so the nodes around a point are the
    accepted cells before and after its own bin, or its own on the side of the point.
    One pass for all the points instead of a loop over the 180 sectors (3 Dec 2026)."""
    sectors, bins = accepted.shape
    index = np.arange(bins)
    before = np.maximum.accumulate(np.where(accepted, index, -1), axis=1)            # at or before
    after = np.minimum.accumulate(np.where(accepted, index, bins)[:, ::-1], axis=1)[:, ::-1]
    before_own = np.where(ring > 0, before[sector, np.maximum(ring-1, 0)], -1)    # strictly before
    after_own = np.where(ring < bins-1, after[sector, np.minimum(ring+1, bins-1)], bins)
    own = accepted[sector, ring]
    past = own & (radius >= np.nan_to_num(low_r[sector, ring]))
    left = np.where(own, np.where(past, ring, before_own), before[sector, ring])
    right = np.where(own, np.where(past, after_own, ring), after[sector, ring])
    has_left = left >= 0
    left_r = np.where(has_left, low_r[sector, np.maximum(left, 0)], 0.0)
    left_z = np.where(has_left, low_z[sector, np.maximum(left, 0)], seed)
    has_right = right < bins
    right_r = low_r[sector, np.minimum(right, bins-1)]
    right_z = low_z[sector, np.minimum(right, bins-1)]
    span = np.where(has_right, right_r-left_r, 1.0)
    share = np.where(has_right, (radius-left_r)/span, 0.0)
    profile = np.where(has_right, left_z+share*(np.nan_to_num(right_z)-left_z), left_z)
    last = before[:, bins-1]
    last_r = np.where(last >= 0, low_r[np.arange(sectors), np.maximum(last, 0)], np.nan)
    return profile, last_r[sector]


def terrain_ground(points, origin, max_slope_deg=30.0, tolerance=0.15, sector_deg=2.0,
                   vegetation=0.35, skipped_beams=2.6, seed=None,
                   max_rise_deg=NO_RISE_LIMIT_DEG, rise_margin_m=0.0, floor_band_m=0.0):
    count = len(points)
    mask = np.zeros(count, dtype=bool)
    if count < 50:
        return mask
    relative = points - origin
    radius = np.hypot(relative[:, 0], relative[:, 1])
    height = points[:, 2]
    sectors = int(round(360/sector_deg))
    sector = np.floor(np.mod(np.arctan2(relative[:, 1], relative[:, 0]), 2*np.pi)
                      / (2*np.pi) * sectors).astype(np.int64) % sectors
    ring = np.clip(np.floor(np.log(np.maximum(radius, FIRST_RANGE)/FIRST_RANGE)/math.log(GROWTH)),
                   0, BINS-1).astype(np.int64)
    cell = sector*BINS + ring

    # Lowest return of every cell.
    order = np.lexsort((height, cell))
    cells, first = np.unique(cell[order], return_index=True)
    lowest = order[first]
    low_z = np.full((sectors, BINS), np.nan)
    low_r = np.full((sectors, BINS), np.nan)
    low_z.flat[cells] = height[lowest]
    low_r.flat[cells] = radius[lowest]
    # Elevation of each candidate as the sensor sees it, and how far apart its beams are.
    low_e = np.arctan2(low_z-origin[2], low_r)
    skip = skipped_beams*beam_spacing(sector, np.arctan2(relative[:, 2], radius))

    near = low_r < 5.0
    if near.sum() < 5:
        return mask
    # Height of the ground under the robot. Without `seed`, the median of the lowest
    # returns within 5 m. A sensor mounted high sees no ground that close (the Patrol's:
    # none within 2.8 m), and that median is then the height of whatever stands around the
    # robot: its caller gives `seed` instead, the sensor's height minus its mounting height.
    if seed is None:
        seed = float(np.median(low_z[near]))

    # With a limit on the rise, the candidate of a cell is its lowest return within it.
    limited = max_rise_deg < NO_RISE_LIMIT_DEG
    if limited:
        allowed = within_rise(height, radius, seed, max_rise_deg, rise_margin_m)
        cells, lowest = lowest_allowed(order, cell, allowed)
        low_z = candidate_grid(cells, height[lowest], sectors)
        low_r = candidate_grid(cells, radius[lowest], sectors)
        low_e = np.arctan2(low_z-origin[2], low_r)

    # Radial pass, all sectors at once.
    slope = math.tan(math.radians(max_slope_deg))
    accepted = np.zeros((sectors, BINS), dtype=bool)
    reference_r = np.zeros(sectors)
    reference_z = np.full(sectors, seed)
    reference_e = np.full(sectors, -math.pi/2)        # the ground under the robot
    for index in range(BINS):
        z, r, e = low_z[:, index], low_r[:, index], low_e[:, index]
        valid = ~np.isnan(z)
        gap = np.maximum(np.where(valid, r, 0)-reference_r, 0.3)
        ok = valid & (np.abs(np.where(valid, z, 0)-reference_z) <= slope*gap+0.1)
        # Higher than the sensor, with beams in between that met nothing: hanging in the air.
        ok &= ~((np.where(valid, z, 0) > origin[2]+0.3) & (np.where(valid, e, 0)-reference_e > skip))
        accepted[:, index] = ok
        reference_r = np.where(ok, r, reference_r)
        reference_z = np.where(ok, z, reference_z)
        reference_e = np.where(ok, e, reference_e)

    # Ring pass: agreement with the neighbouring sectors at the same range.
    ground_z = np.where(accepted, low_z, np.nan)
    stack = np.stack([np.roll(ground_z, shift, axis=0) for shift in (-3, -2, -1, 1, 2, 3)])
    neighbours = (~np.isnan(stack)).sum(axis=0)
    median = nan_median(stack, neighbours)
    arc = np.nan_to_num(low_r)*math.radians(sector_deg)*2
    accepted &= ~((neighbours >= 3) & (np.abs(ground_z-median) > 0.2+slope*arc))

    # Classify every point against its sector's terrain profile.
    reach = tolerance+0.004*radius
    profile, last_r = sector_profiles(sector, ring, radius, accepted, low_r, low_z, seed)
    above = height-profile
    # No terrain is assumed far beyond the last ground actually seen.
    inside = (above >= -0.5) & (radius <= last_r+3.0)
    mask[:] = inside & (above <= reach)
    over = np.where(inside, above, np.inf)
    # The foot of an object is not ground: points at ground level are dropped
    # when their 20 cm column also holds returns just above (wall, trunk, legs).
    column = (np.floor(points[:, 0]/COLUMN).astype(np.int64) << 32) ^ (
        np.floor(points[:, 1]/COLUMN).astype(np.int64) & 0xffffffff)
    low = max(vegetation, tolerance+0.2)
    body = (over > low) & (over < low+0.9)
    occupied = np.isin(column, np.unique(column[body])) if body.any() else np.zeros(count, dtype=bool)
    mask |= (over <= vegetation) & ~occupied
    mask &= ~occupied
    if floor_band_m > 0.0:
        # In a hall every floor ring ends against a wall, a rack or a pallet: a quarter of
        # the floor returns of the real scans share a column with an object.
        mask |= np.abs(over) < floor_band_m
    if limited:
        # The profile runs between candidates: its tolerance must not reach past the limit.
        mask &= allowed
    return mask
