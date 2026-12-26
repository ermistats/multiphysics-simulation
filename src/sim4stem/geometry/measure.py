# © 2026 Ermis Tatsis. All rights reserved.
"""Volume, moments, sections and silhouettes of a closed triangle mesh.

The divergence theorem turns volume integrals into sums over the faces. With d = a.(b x c)
for a face (a, b, c) and s = a + b + c, the tetrahedra to a reference point give exactly

    V = sum d / 6,    int x dV = sum d s / 24,
    int x x^T dV = sum d (a a^T + b b^T + c c^T + s s^T) / 120,

and the inertia tensor about the centre of mass is  I = rho (tr(C) 1 - C)  with
C = int (x - g)(x - g)^T dV. Nothing is sampled: the only error is the file's own facets.

A plane cuts each face in one segment. The segments of a section give its area (Green's
theorem) and, projected, the width of the silhouette on that line.
"""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Moments:
    volume: float
    centre: np.ndarray          # (3,)
    second: np.ndarray          # (3, 3), int (x - g)(x - g)^T dV

    def about(self, axis, point=None):
        """int r^2 dV about a line: times the density, the moment of inertia."""
        axis = np.asarray(axis, float) / np.linalg.norm(axis)
        value = np.trace(self.second) - axis @ self.second @ axis
        if point is not None:
            arm = np.asarray(point) - self.centre
            value += self.volume * (arm @ arm - (arm @ axis) ** 2)
        return float(value)


def moments(mesh):
    reference = np.mean(mesh.bounds, axis=0)
    a, b, c = np.moveaxis(mesh.triangles - reference, 1, 0)
    d = np.einsum("ij,ij->i", a, np.cross(b, c))
    s = a + b + c
    volume = d.sum() / 6
    if volume == 0:
        return Moments(0.0, reference, np.zeros((3, 3)))
    centre = d @ s / 24 / volume
    second = sum(np.einsum("i,ij,ik->jk", d, v, v) for v in (a, b, c, s)) / 120
    return Moments(float(volume), reference + centre, second - volume * np.outer(centre, centre))


def inertia(parts):
    """(mass, centre of mass, inertia tensor about it) of parts given as (mass, centre, second moment of mass)."""
    mass = sum(m for m, _, _ in parts)
    centre = sum(m * np.asarray(g) for m, g, _ in parts) / mass
    second = sum(c + m * np.outer(g - centre, g - centre) for m, g, c in parts)
    return mass, centre, np.trace(second) * np.eye(3) - second


def area(mesh):
    return float(np.linalg.norm(mesh.area_vectors, axis=1).sum())


def expand(low, high):
    """Every integer of the ranges low[i]..high[i]-1, as (i, integer)."""
    count = np.maximum(high - low, 0)
    item = np.repeat(np.arange(len(low)), count)
    return item, np.arange(count.sum()) - np.repeat(np.cumsum(count) - count, count) + low[item]


def cut(mesh, stations, axis=0):
    """Segments where the planes x[axis] = station cross the faces: (station index, face, p, q).

    p and q are the two other coordinates (in x, y, z order), directed counter-clockwise
    round the solid in that plane. Half-open on each edge, so a plane through a vertex
    still gives closed outlines.
    """
    stations = np.asarray(stations, float)
    triangles = mesh.triangles
    height = triangles[:, :, axis]
    face, station = expand(np.searchsorted(stations, height.min(axis=1), "left"),
                           np.searchsorted(stations, height.max(axis=1), "right"))
    level, h = stations[station], height[face]
    above = h > level[:, None]
    crossing = above != np.roll(above, -1, axis=1)
    kept = crossing.any(axis=1)
    face, station, level, h, crossing = face[kept], station[kept], level[kept], h[kept], crossing[kept]
    others = [k for k in range(3) if k != axis]
    corners = triangles[face][:, :, others]
    step = np.roll(h, -1, axis=1) - h
    share = (level[:, None] - h) / np.where(step == 0, 1, step)
    points = corners + share[:, :, None] * (np.roll(corners, -1, axis=1) - corners)
    first = np.argmax(crossing, axis=1)
    last = 2 - np.argmax(crossing[:, ::-1], axis=1)
    rows = np.arange(len(face))
    p, q = points[rows, first], points[rows, last]
    normal = mesh.area_vectors[face][:, others]
    wrong = (q[:, 1] - p[:, 1]) * normal[:, 0] - (q[:, 0] - p[:, 0]) * normal[:, 1] < 0
    p[wrong], q[wrong] = q[wrong], p[wrong].copy()
    return station, face, p, q


def section_areas(mesh, stations, axis=0):
    """Exact cross-section area at each station."""
    station, _, p, q = cut(mesh, stations, axis)
    twice = p[:, 0] * q[:, 1] - q[:, 0] * p[:, 1]
    return np.bincount(station, twice, len(stations)) / 2


def silhouette(mesh, resolution, axis=0):
    """Projected area along an axis: exact widths on scan lines `resolution` apart (midpoint rule)."""
    low, high = (b[2 if axis != 2 else 1] for b in mesh.bounds)
    rows = max(int(np.ceil((high - low) / resolution)), 1)
    step = (high - low) / rows
    lines = low + (np.arange(rows) + 0.5) * step
    scan = 2 if axis != 2 else 1
    row, _, p, q = cut(mesh, lines, scan)
    across = [k for k in range(3) if k != scan].index(3 - axis - scan)
    start, end = np.minimum(p, q)[:, across], np.maximum(p, q)[:, across]
    # Rows are laid end to end on one line, so a single running maximum merges all intervals.
    left = start.min()
    offset = row * 2 * (end.max() - left + 1)
    start, end = start - left + offset, end - left + offset
    order = np.argsort(start)
    start, end = start[order], end[order]
    reached = np.concatenate([[-np.inf], np.maximum.accumulate(end)[:-1]])
    return float(np.maximum(end - np.maximum(start, reached), 0).sum() * step)


def clip(triangles, normal, limit):
    """The part of the triangles (k, 3, 3) where normal . x >= limit, as triangles."""
    distance = triangles @ np.asarray(normal, float) - limit
    keep = distance >= 0
    count = keep.sum(axis=1)
    pieces = [triangles[count == 3]]
    for number, lone in ((1, keep), (2, ~keep)):
        # Turn each triangle so that the corner alone on its side of the plane comes first.
        chosen = np.flatnonzero(count == number)
        order = (np.argmax(lone[chosen], axis=1)[:, None] + np.arange(3)) % 3
        t = np.take_along_axis(triangles[chosen], order[:, :, None], axis=1)
        d = np.take_along_axis(distance[chosen], order, axis=1)
        a, b, c = np.moveaxis(t, 1, 0)
        ab = a + (d[:, 0] / (d[:, 0] - d[:, 1]))[:, None] * (b - a)
        ac = a + (d[:, 0] / (d[:, 0] - d[:, 2]))[:, None] * (c - a)
        pieces += [np.stack([a, ab, ac], axis=1)] if number == 1 else [np.stack([ab, b, c], axis=1), np.stack([ab, c, ac], axis=1)]
    return np.concatenate(pieces)
