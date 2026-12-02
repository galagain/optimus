"""The clouds as a viewer elsewhere on the network receives them: about four times smaller.

Measured on the Patrol's WiFi on 2 Dec 2026: 3 to 7 Mbit/s, which the gamepad's commands
and the cameras share. The map as 32-bit floats (2 MB) took 5.4 s to arrive, so it could
only be renewed every 8 s. Packed here (1.75 MB -> 0.49 MB for that map):

- x, y, z as 16-bit counts of STEP_M around the middle of the cloud, and the class as a
  fourth 16-bit number: 8 bytes a point instead of 16;
- then gzip, which the browser undoes by itself (Content-Encoding).

The page turns the counts back into floats (unpackCloud in web/app.js).

The semantic cloud (x, y, z, class) goes the same way, in the same answer as its mask:
thinned to SEMANTIC_POINTS_MOST points, counted in 16 bits, and the whole answer through
gzip (viewer/server.py).
"""
import gzip
import math

import numpy as np

STEP_M = 0.02            # coordinates are rounded to this: finer than the map's 5 cm
GZIP_LEVEL = 1           # the fastest: higher levels gain little on these numbers
LARGEST_COUNT = 32767    # 16 bits: a point may be 655 m from the middle at STEP_M
FLOAT_ROW = 4            # x, y, z, class
# The semantic cloud is sent whole each time it changes, every few seconds while its tab
# is open: 60 000 points are 0.48 MB before gzip.
SEMANTIC_POINTS_MOST = 60000


def pack_counts(cloud_bytes):
    """float32 rows (x, y, z, class) -> (int16 rows as bytes, origin).

    A point is at origin + counts * STEP_M; origin is (x, y, z) in metres."""
    cloud = np.frombuffer(cloud_bytes, dtype=np.float32).reshape(-1, FLOAT_ROW)
    if len(cloud) == 0:
        return b'', (0.0, 0.0, 0.0)
    middle = cloud[:, :3].mean(axis=0)
    origin = np.round(middle.astype(np.float64), 2)
    counts = np.round((cloud[:, :3] - origin) / STEP_M)
    counts = np.clip(counts, -LARGEST_COUNT, LARGEST_COUNT)
    packed = np.empty((len(cloud), FLOAT_ROW), dtype='<i2')
    packed[:, :3] = counts
    packed[:, 3] = cloud[:, 3]
    return packed.tobytes(), (float(origin[0]), float(origin[1]), float(origin[2]))


def pack_cloud(cloud_bytes):
    """float32 rows (x, y, z, class) -> (gzip of int16 rows, origin)."""
    counts, origin = pack_counts(cloud_bytes)
    body = gzip.compress(counts, compresslevel=GZIP_LEVEL)
    return body, origin


def thin_cloud(cloud_bytes, points_most):
    """One float32 row in n of a cloud, so that at most `points_most` remain."""
    cloud = np.frombuffer(cloud_bytes, dtype=np.float32).reshape(-1, FLOAT_ROW)
    if len(cloud) <= points_most:
        return cloud_bytes
    stride = math.ceil(len(cloud) / points_most)
    return cloud[::stride].tobytes()


def unpack_cloud(body, origin):
    """What the page does with a packed cloud: back to float32 rows (x, y, z, class)."""
    packed = np.frombuffer(gzip.decompress(body), dtype='<i2').reshape(-1, FLOAT_ROW)
    cloud = np.empty(packed.shape, dtype=np.float32)
    cloud[:, :3] = np.asarray(origin) + packed[:, :3] * STEP_M
    cloud[:, 3] = packed[:, 3]
    return cloud


def packed_headers(origin):
    """HTTP headers that tell the page how to read a packed cloud."""
    origin_text = ','.join(f'{value:.2f}' for value in origin)
    return {'X-Packed': 'int16', 'X-Origin': origin_text, 'X-Step': str(STEP_M)}
