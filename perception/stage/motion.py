"""Report §3.4: spherical depth, visibility cases A–D and weighted votes."""
import numpy as np

WIDTH = 720  # dtheta = 0.5 degrees
HEIGHT = 180  # dphi = 1 degree
DISTANCE_THRESHOLD_M = 0.5


def spherical(points):
    rho = np.linalg.norm(points, axis=1)
    safe = np.maximum(rho, 1e-9)
    theta = np.mod(np.arctan2(points[:, 1], points[:, 0]), 2*np.pi)
    phi = np.arccos(np.clip(points[:, 2] / safe, -1, 1))
    u = np.floor(theta * WIDTH / (2*np.pi)).astype(int) % WIDTH
    v = np.clip(np.floor(phi * HEIGHT / np.pi).astype(int), 0, HEIGHT-1)
    return rho, u, v


def depth_image(sensor_points):
    ranges, u, v = spherical(sensor_points)
    depth = np.full((HEIGHT, WIDTH), np.inf, dtype=np.float32)
    valid = np.isfinite(ranges) & (ranges > 0.1)
    np.minimum.at(depth, (v[valid], u[valid]), ranges[valid])
    return depth


def visibility_votes(world_points, depth, rotation, translation):
    """Return [dynamic weight, static weight] per point; zero means unknown.

    Rotation/translation map the sensor frame into the world. Anti-aliasing
    preserves the nearest depth surface: neighbors farther than 1 m from the
    central pixel's depth are ignored. Missing central pixel => no vote.
    """
    points = (world_points - translation) @ rotation
    rho, u, v = spherical(points)
    central = depth[v, u]
    usable = np.isfinite(central) & (rho > 0.1) & (rho < 80)
    any_static = np.zeros(len(points), dtype=bool)
    any_dynamic = np.zeros(len(points), dtype=bool)
    any_occluded = np.zeros(len(points), dtype=bool)
    for dv in (-1, 0, 1):
        for du in (-1, 0, 1):
            row = v + dv
            inside = (row >= 0) & (row < HEIGHT)
            observed = depth[np.clip(row, 0, HEIGHT-1), (u+du) % WIDTH]
            valid = usable & inside & np.isfinite(observed)
            # Subtract only finite values: avoid inf-inf warnings.
            difference = np.zeros(len(points))
            np.subtract(observed, central, out=difference, where=valid)
            valid &= np.abs(difference) < 1.0
            gap = rho - observed
            any_static |= valid & (np.abs(gap) <= DISTANCE_THRESHOLD_M)
            any_dynamic |= valid & (gap < -DISTANCE_THRESHOLD_M)
            any_occluded |= valid & (gap > DISTANCE_THRESHOLD_M)
    dynamic = any_dynamic & ~any_static & ~any_occluded
    weight = np.clip((80-rho)/70, 0, 1)
    return np.column_stack((weight*dynamic, weight*any_static))
