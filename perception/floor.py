"""The floor a robot stands on, for a robot that drives on a level man-made floor.

An odometry frame is rarely level, nor steady: the Scout's (rko_lio on an Ouster, 3 Dec
2026) leans by 2.5 degrees, and at rest its height wanders by 5 cm either way and its tilt
by up to 1 degree. Leaning, the hall floor rises by 4 cm a metre in the map: 0.4 m at
10 m, more than the limits that tell the floor from what stands on it
(`ground_max_rise_deg`, perception/terrain_ground.py), and the ground of the map spreads
over metres of height. The scan itself shows the floor around the robot, within a
millimetre from one scan to the next: `level_move` finds it and gives the rigid move that
lays the scan on it, flat and at height 0. The height, roll and pitch of the robot then
come from the floor, its place and heading from the odometry.

On a shiny floor a beam bounces and comes back from a wall or from the ceiling: the return
is placed under the floor, as deep as what it met stands high. `above_floor` drops those
returns. 10 % of the Scout's scan in that hall, some of them under the open floor, where
they were taken for obstacles (no ground known around them) or for ground 2 m lower.
"""
import math
import numpy as np

# The floor is looked for this close to the sensor. Farther, the foot of a wall and the
# shallow reflections around it lie within centimetres of the plane, a few of them with a
# long lever arm: at 8 m they turned the plane by 0.1 degree.
FIT_REACH_M = 5.0
FIT_FIRST_M = 0.10          # first pass: returns this close to the plane under the robot…
FIT_FIRST_RISE = 0.05       # …plus this per metre of range (3 degrees: a frame leans less)
FIT_NEXT_M = (0.04, 0.02)   # next passes: this close to the plane just fitted
FIT_MIN_POINTS = 150        # fewer returns do not make a floor
FIT_MIN_SPREAD_M = 0.5      # they must spread this much along both axes to give both tilts
FIT_MAX_TILT_DEG = 4.0      # a plane leaning more against the robot is not the floor it stands on
FIT_MAX_OFFSET_M = 0.08     # nor one this far from the mounting height


def frame_with_axis(up):
    """3 x 3 rotation whose rows are two axes across `up` and `up` itself: points @ it.T
    gives their coordinates with `up` as the third axis."""
    up = np.asarray(up, dtype=np.float64)
    up = up/np.linalg.norm(up)
    side = np.cross(up, [1.0, 0.0, 0.0]) if abs(up[0]) < 0.9 else np.cross(up, [0.0, 1.0, 0.0])
    side = side/np.linalg.norm(side)
    return np.array([np.cross(side, up), side, up])


def floor_plane(sensor, up, sensor_height_m):
    """The floor under the robot in the sensor frame: (unit normal pointing up, height of
    the sensor above it), fitted on the returns of one scan; None when the scan does not
    show it. `up`: the robot's vertical axis in the sensor frame, the plane the fit
    starts from being `sensor_height_m` under the sensor across that axis."""
    basis = frame_with_axis(up)
    local = np.asarray(sensor, dtype=np.float64) @ basis.T
    reach = np.hypot(local[:, 0], local[:, 1])
    local, reach = local[reach < FIT_REACH_M], reach[reach < FIT_REACH_M]
    slope_x, slope_y, offset = 0.0, 0.0, -sensor_height_m
    close = np.abs(local[:, 2]-offset) < FIT_FIRST_M+FIT_FIRST_RISE*reach
    for next_m in (*FIT_NEXT_M, None):
        chosen = local[close]
        if len(chosen) < FIT_MIN_POINTS:
            return None
        if min(chosen[:, 0].std(), chosen[:, 1].std()) < FIT_MIN_SPREAD_M:
            return None
        design = np.column_stack((chosen[:, 0], chosen[:, 1], np.ones(len(chosen))))
        (slope_x, slope_y, offset), *_ = np.linalg.lstsq(design, chosen[:, 2], rcond=None)
        if next_m is not None:
            height = local[:, 2]-(slope_x*local[:, 0]+slope_y*local[:, 1]+offset)
            close = np.abs(height) < next_m
    normal = np.array([-slope_x, -slope_y, 1.0])
    length = np.linalg.norm(normal)
    tilt_deg = math.degrees(math.acos(1.0/length))
    distance = -offset/length
    if tilt_deg > FIT_MAX_TILT_DEG or abs(distance-sensor_height_m) > FIT_MAX_OFFSET_M:
        return None
    return (normal/length) @ basis, float(distance)


def turn_onto_vertical(normal):
    """The smallest 3 x 3 rotation that brings the unit vector `normal` onto +z."""
    normal = np.asarray(normal, dtype=np.float64)
    axis = np.cross(normal, [0.0, 0.0, 1.0])
    sine, cosine = np.linalg.norm(axis), float(normal[2])
    if sine < 1e-12:
        return np.eye(3)
    axis = axis/sine
    skew = np.array([[0.0, -axis[2], axis[1]], [axis[2], 0.0, -axis[0]], [-axis[1], axis[0], 0.0]])
    return np.eye(3)+sine*skew+(1.0-cosine)*(skew @ skew)


def level_move(sensor, rotation, origin, base_rotation, sensor_height_m):
    """(4 x 4 move that lays the floor under the robot flat, its tilt in degrees before
    the move, True when the floor was found in the scan).

    sensor: the scan in its sensor frame; rotation, origin: the sensor in the map;
    base_rotation: the robot's base in the map. Without a floor in the scan (a wall right
    in front, a robot lifted off the ground) the robot's own vertical axis is taken: it
    stands on its wheels. The move turns about the point of the floor under the sensor,
    which it also brings to height 0: the robot stays where it is, on a floor at z = 0."""
    rotation, origin = np.asarray(rotation, dtype=np.float64), np.asarray(origin, dtype=np.float64)
    up = rotation.T @ np.asarray(base_rotation, dtype=np.float64)[:, 2]
    found = floor_plane(sensor, up, sensor_height_m)
    normal, distance = found if found else (up/np.linalg.norm(up), sensor_height_m)
    normal = rotation @ normal
    turn = turn_onto_vertical(normal)
    foot = origin-distance*normal
    move = np.eye(4)
    move[:3, :3] = turn
    move[:3, 3] = np.array([foot[0], foot[1], 0.0])-turn @ foot
    tilt_deg = math.degrees(math.acos(min(1.0, max(-1.0, float(normal[2])))))
    return move, tilt_deg, found is not None


def above_floor(points, origin, floor_z, below_floor_m, max_rise_deg):
    """Which returns (map frame) are not under the floor: a return lower than
    `below_floor_m` under the plane `floor_z`, plus what a tilt of `max_rise_deg` between
    that plane and the real floor adds with the range, is a reflection in the floor."""
    radius = np.hypot(points[:, 0]-origin[0], points[:, 1]-origin[1])
    limit = below_floor_m+math.tan(math.radians(max_rise_deg))*radius
    return points[:, 2] >= floor_z-limit
