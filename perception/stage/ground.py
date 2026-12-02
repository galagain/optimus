"""Report §3.2: 30-NN PCA, radial/circular angular majority voting."""
import math
import numpy as np
import project  # noqa: F401 — vendor/ on the path, for SciPy
from scipy.spatial import cKDTree
from perception.native_backend import angular_kernel


def normal_candidates(points, neighbors=30):
    if len(points) < neighbors:
        return np.zeros(len(points), dtype=bool)
    indices = cKDTree(points).query(points, k=neighbors, workers=2)[1]
    local = points[indices]
    centered = local - local.mean(axis=1, keepdims=True)
    covariance = np.einsum('nki,nkj->nij', centered, centered) / neighbors
    values, vectors = np.linalg.eigh(covariance)
    normals = np.abs(vectors[:, :, 0])
    # Reject degenerate neighborhoods with no unique surface normal.
    return (normals[:, 2] > normals[:, 0] + normals[:, 1]) & (values[:, 1] > 1e-8)


def angular_vote(points, order, rng, repetitions=5, angle_deg=5.0):
    """Algorithm 2: signed alpha, strict majority, reference renewal at 1 m.

    Reset the reference for each direction, and count the chosen origin once.
    Coincident points have alpha=0 instead of the undefined 0/0.
    """
    count = len(order)
    if count < 3:
        return np.zeros(count, dtype=bool)
    starts = rng.integers(count, size=repetitions, dtype=np.int64)
    threshold = math.sin(math.radians(angle_deg))
    return angular_kernel(points, order, starts, threshold)


def ground_mask(points, sensor_origin, passes=5, repetitions=5, angle_deg=5.0):
    mask = normal_candidates(points)
    relative = points - sensor_origin
    rho = np.linalg.norm(relative, axis=1)
    theta = np.mod(np.arctan2(relative[:, 1], relative[:, 0]), 2*np.pi)
    sector = np.floor(np.rad2deg(theta)).astype(int)
    rng = np.random.default_rng(42)
    for _ in range(passes):
        candidates = np.flatnonzero(mask)
        if len(candidates) < 30:
            break
        radial = np.zeros(len(points), dtype=bool)
        circular = np.zeros(len(points), dtype=bool)
        for band in np.unique(sector[candidates]):
            group = candidates[sector[candidates] == band]
            order = group[np.argsort(rho[group])]
            radial[order] = angular_vote(points, order, rng, repetitions, angle_deg)
        sorted_range = candidates[np.argsort(rho[candidates])]
        for group in np.array_split(sorted_range, 20):
            order = group[np.argsort(theta[group])]
            circular[order] = angular_vote(points, order, rng, repetitions, angle_deg)
        mask &= radial & circular
    return mask
