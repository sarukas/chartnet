"""Makes python/land.json: where on Earth there is land, as a grid of 2 by 2 degrees.

    python3 tools/land.py

It reads the outlines of the countries in python/outlines.json. A cell is
land if one of nine points in it lies inside a country, or if a cell next
to it is: a harbour and a small island still count. The type network uses
the grid as a memory, to tell a latitude and a longitude from two other
columns of decimals: places where people live and measure are on land.
"""
import json
import pathlib

import numpy as np

STEP = 2
ROOT = pathlib.Path(__file__).resolve().parent.parent


def rings(topology):
    """Every ring of every country, as arrays of (longitude, latitude)."""
    (sx, sy), (tx, ty) = topology["transform"]["scale"], topology["transform"]["translate"]
    arcs = []
    for arc in topology["arcs"]:
        points = np.cumsum(np.array(arc, dtype=float), axis=0)
        arcs.append(points * [sx, sy] + [tx, ty])
    out = []
    for g in topology["objects"]["countries"]["geometries"]:
        for polygon in (g.get("arcs", []) if g["type"] == "MultiPolygon" else [g.get("arcs", [])]):
            for ring in polygon:
                out.append(np.concatenate([arcs[i] if i >= 0 else arcs[~i][::-1] for i in ring]))
    return out


def inside(ring, x, y):
    """Even-odd rule: does a ray to the east from each point cross the ring an odd number of times?"""
    x0, y0, x1, y1 = ring[:-1, 0], ring[:-1, 1], ring[1:, 0], ring[1:, 1]
    odd = np.zeros(len(x), dtype=bool)
    for a, b, c, d in zip(x0, y0, x1, y1):
        if b == d:
            continue
        crosses = ((b > y) != (d > y)) & (x < a + (y - b) * (c - a) / (d - b))
        odd ^= crosses
    return odd


def main():
    world = json.loads((ROOT / "python/outlines.json").read_text())["world"]["outlines"]
    lat = np.arange(-90, 90, STEP)
    lon = np.arange(-180, 180, STEP)
    land = np.zeros((len(lat), len(lon)), dtype=bool)
    offsets = [STEP * k / 6 for k in (1, 3, 5)]
    gx, gy = np.meshgrid(lon, lat)
    for ring in rings(world):
        west, south, east, north = ring[:, 0].min(), ring[:, 1].min(), ring[:, 0].max(), ring[:, 1].max()
        # An outline that crosses the date line (Russia, Fiji) would be filled around the globe:
        # its western part is moved 360 degrees east, and the points are tried there too.
        # Antarctica does run around the globe and is filled as it is.
        crosses = east - west > 300 and south > -85
        if crosses:
            ring = np.where(ring[:, :1] < 0, ring + [360, 0], ring)
            west, east = -180, 180
        near = (gx + STEP >= west) & (gx <= east) & (gy + STEP >= south) & (gy <= north)
        if not near.any():
            continue
        for dx in offsets:
            for dy in offsets:
                hit = inside(ring, gx[near] + dx, gy[near] + dy)
                if crosses:
                    hit |= inside(ring, gx[near] + dx + 360, gy[near] + dy)
                cells = np.flatnonzero(near.ravel())[hit]
                land.ravel()[cells] = True
    wide = land.copy()
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            shifted = np.roll(land, dx, axis=1)            # the grid closes around the date line
            if dy == 1:
                shifted = np.vstack([shifted[1:], np.zeros((1, len(lon)), dtype=bool)])
            elif dy == -1:
                shifted = np.vstack([np.zeros((1, len(lon)), dtype=bool), shifted[:-1]])
            wide |= shifted
    rows = ["".join("1" if cell else "0" for cell in row) for row in wide]
    (ROOT / "python/land.json").write_text(json.dumps({"step": STEP, "rows": rows}, separators=(",", ":")))
    print(f"land: {land.mean():.0%} of the cells, {wide.mean():.0%} with their neighbours")
    for row in rows[::-3][:30]:
        print(row[::2])


if __name__ == "__main__":
    main()
