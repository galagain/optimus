"""Plain Python versions of native code, to check the compiled one against."""
import math
import numpy as np


def angular_vote(points, order, rng, repetitions=5, angle_deg=5.0):
    """Algorithm 2 of the report: signed alpha, strict majority, reference renewal at 1 m.

    Reset the reference for each direction, and count the chosen origin once.
    Coincident points have alpha=0 instead of the undefined 0/0.
    """
    count = len(order)
    if count < 3:
        return np.zeros(count, dtype=bool)
    coordinates = points[order].tolist()
    votes = np.zeros(count, dtype=np.int16)
    threshold = math.sin(math.radians(angle_deg))
    for _ in range(repetitions):
        start = int(rng.integers(count))
        votes[start] += 1
        for indices in (range(start + 1, count), range(start - 1, -1, -1)):
            reference = coordinates[start]
            for index in indices:
                point = coordinates[index]
                dx = point[0] - reference[0]
                dy = point[1] - reference[1]
                dz = point[2] - reference[2]
                distance = math.sqrt(dx*dx + dy*dy + dz*dz)
                if distance < 1e-9 or dz / distance < threshold:
                    votes[index] += 1
                    if distance > 1.0:
                        reference = point
    return votes * 2 > repetitions
