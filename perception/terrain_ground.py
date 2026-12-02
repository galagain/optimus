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
"""
import math
import warnings
import numpy as np

FIRST_RANGE = 0.6
GROWTH = 1.07
BINS = 76           # FIRST_RANGE * GROWTH**BINS ≈ 100 m
COLUMN = 0.2


def beam_spacing(sector, elevation, default=math.radians(2.0)):
    """Angle between two neighbouring beams of the sensor, from the scan itself:
    within a narrow sector, returns pile up at the elevations of the beams."""
    order = np.lexsort((elevation, sector))
    step = np.diff(elevation[order])
    step = step[(np.diff(sector[order]) == 0) & (step > math.radians(0.3)) & (step < math.radians(10))]
    return float(np.median(step)) if len(step) >= 50 else default


def terrain_ground(points, origin, max_slope_deg=30.0, tolerance=0.15, sector_deg=2.0,
                   vegetation=0.35, skipped_beams=2.6):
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
    seed = float(np.median(low_z[near]))  # ground under the robot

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
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)  # cells without any neighbour
        median = np.nanmedian(stack, axis=0)
    arc = np.nan_to_num(low_r)*math.radians(sector_deg)*2
    accepted &= ~((neighbours >= 3) & (np.abs(ground_z-median) > 0.2+slope*arc))

    # Classify every point against its sector's terrain profile.
    by_sector = np.argsort(sector, kind='stable')
    bounds = np.searchsorted(sector[by_sector], np.arange(sectors+1))
    reach = tolerance+0.004*radius
    over = np.full(count, np.inf)
    for index in range(sectors):
        members = by_sector[bounds[index]:bounds[index+1]]
        nodes = np.flatnonzero(accepted[index])
        if not len(members) or not len(nodes):
            continue
        node_r = np.concatenate(([0.0], low_r[index, nodes]))
        node_z = np.concatenate(([seed], low_z[index, nodes]))
        r = radius[members]
        above = height[members]-np.interp(r, node_r, node_z)
        # No terrain is assumed far beyond the last ground actually seen.
        inside = (above >= -0.5) & (r <= node_r[-1]+3.0)
        mask[members] = inside & (above <= reach[members])
        over[members] = np.where(inside, above, np.inf)
    # The foot of an object is not ground: points at ground level are dropped
    # when their 20 cm column also holds returns just above (wall, trunk, legs).
    column = (np.floor(points[:, 0]/COLUMN).astype(np.int64) << 32) ^ (
        np.floor(points[:, 1]/COLUMN).astype(np.int64) & 0xffffffff)
    low = max(vegetation, tolerance+0.2)
    body = (over > low) & (over < low+0.9)
    occupied = np.isin(column, np.unique(column[body])) if body.any() else np.zeros(count, dtype=bool)
    mask |= (over <= vegetation) & ~occupied
    mask &= ~occupied
    return mask
