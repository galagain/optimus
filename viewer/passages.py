"""Recent visits of one robot to ground cells, in its map frame."""
import math


CELL_M = 0.5
HALF_LIFE_S = 30
HORIZON_S = 8 * HALF_LIFE_S
BORDER_M = 0.05  # tolerate small pose fluctuations across the last cell's edge


class Passages:
    def __init__(self):
        self.last = None
        self.cells = {}  # insertion order is the order of the latest visits

    def enter(self, x, y, z, now):
        if not all(map(math.isfinite, (x, y, z))):
            return
        if self.last is not None:
            i, j = self.last
            if (i * CELL_M - BORDER_M <= x < (i + 1) * CELL_M + BORDER_M and
                    j * CELL_M - BORDER_M <= y < (j + 1) * CELL_M + BORDER_M):
                return
        cell = math.floor(x / CELL_M), math.floor(y / CELL_M)
        self.last = cell
        while self.cells:
            oldest = next(iter(self.cells))
            if now - self.cells[oldest][0] < HORIZON_S:
                break
            del self.cells[oldest]
        previous = self.cells.pop(cell, None)
        score = 1.0
        if previous is not None:
            stamp, _, value = previous
            score += value * 2 ** (-(now - stamp) / HALF_LIFE_S)
        self.cells[cell] = now, z, score

    def snapshot(self, now):
        return [[i, j, round(z, 2), round(value * 2 ** (-(now - stamp) / HALF_LIFE_S), 4)]
                for (i, j), (stamp, z, value) in self.cells.items() if now - stamp < HORIZON_S]
