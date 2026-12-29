"""Places 1,000 people evenly inside a heart. Run to regenerate ui/people.json."""
import json

import numpy as np
from scipy.spatial import cKDTree

PEOPLE = 1000


def outline(steps=720):
    t = np.linspace(0, 2 * np.pi, steps, endpoint=False)
    x = 16 * np.sin(t) ** 3
    y = 13 * np.cos(t) - 5 * np.cos(2 * t) - 2 * np.cos(3 * t) - np.cos(4 * t)
    return np.column_stack([x, y + 2.5]) / 16  # centred, 2 units wide


def level(points, curve):
    """0 at the centre of the heart, 1 on its edge."""
    angle = np.arctan2(curve[:, 1], curve[:, 0])
    order = np.argsort(angle)
    edge = np.interp(
        np.arctan2(points[:, 1], points[:, 0]),
        angle[order], np.hypot(*curve[order].T), period=2 * np.pi,
    )
    return np.hypot(*points.T) / edge


def honeycomb(curve):
    """The 1,000 innermost points of the finest honeycomb grid that fits them."""
    low, high = 0.01, 0.2
    for _ in range(50):
        gap = (low + high) / 2
        rows = np.arange(-1.4, 1.4, gap * 3 ** 0.5 / 2)
        columns = np.arange(-1.4, 1.4, gap)
        grid = np.array([(x + (j % 2) * gap / 2, y) for j, y in enumerate(rows) for x in columns])
        grid = grid[level(grid, curve) <= 0.985]
        if len(grid) >= PEOPLE:
            low, best = gap, grid
        else:
            high = gap
    return best[np.argsort(level(best, curve))][:PEOPLE]


def place_people(iterations=15):
    rng = np.random.default_rng(7)
    curve = outline()
    area = rng.uniform(-1.3, 1.3, (300_000, 2))
    area = area[level(area, curve) <= 1]
    people = honeycomb(curve)
    for _ in range(iterations):  # Lloyd relaxation bends the grid to the outline
        nearest = cKDTree(people).query(area)[1]
        count = np.maximum(np.bincount(nearest, minlength=PEOPLE), 1)
        for axis in (0, 1):
            people[:, axis] = np.bincount(nearest, area[:, axis], PEOPLE) / count
    distance = level(people, curve)
    order = np.argsort(distance)  # people nearest the centre light up first
    return np.column_stack([people, distance])[order]


if __name__ == "__main__":
    data = {
        "people": place_people().round(4).tolist(),  # x, y, level
        "outline": outline(180).round(4).tolist(),
    }
    with open("ui/people.json", "w") as f:
        json.dump(data, f, separators=(",", ":"))
