# © 2026 Ermis Tatsis. All rights reserved.
"""A triangle mesh as a grid of solid cells, for the flow solver and the space checks.

A ray runs through each column of cell centres. Every face it meets changes the winding
number by one (up on entering, down on leaving) and a cell is solid where the winding
number at its centre is not zero. Overlapping bodies then stay solid, with winding 2.

A ray that hits an edge must be counted by exactly one of the two faces. The side of each
edge is computed once, with its vertices in a fixed order, so both faces see the same
rounding, and an exact hit is decided as if the ray were shifted by (e, e^2) with e -> 0.
Columns whose winding does not return to zero have met a hole in the surface; if there are
any, all three axes are filled and the majority of the sound columns decides.
"""

from dataclasses import dataclass

import numpy as np

from .measure import expand


@dataclass(frozen=True)
class Voxels:
    """solid[i, j, k] belongs to the cell centred at origin + cell * (i + 0.5, j + 0.5, k + 0.5)."""

    solid: np.ndarray           # bool, (nx, ny, nz)
    origin: np.ndarray          # corner of cell (0, 0, 0)
    cell: float
    overlap: float = 0.0        # volume covered by more than one body
    leaking: int = 0            # columns that met a hole in the surface

    @property
    def volume(self):
        return float(self.solid.sum()) * self.cell ** 3

    def centres(self, axis):
        return self.origin[axis] + (np.arange(self.solid.shape[axis]) + 0.5) * self.cell


def grid(mesh, cell, before=(1, 1, 0), after=(1, 1, 1)):
    """(origin, shape) of a grid round the mesh with this many empty cells before and after it."""
    low, high = mesh.bounds
    before, after = np.asarray(before), np.asarray(after)
    shape = np.ceil((high - low) / cell - 1e-9).astype(int) + before + after
    return low - before * cell, tuple(int(n) for n in shape)


def voxelise(mesh, cell, origin=None, shape=None):
    """The solid cells of a mesh. Give origin and shape to use a grid you already have."""
    if origin is None:
        origin, shape = grid(mesh, cell)
    origin = np.asarray(origin, float)
    winding, sound = _fill(mesh.vertices, mesh.faces, cell, origin, shape)
    if sound.all():
        return Voxels(winding != 0, origin, cell, float((np.abs(winding) > 1).sum()) * cell ** 3)
    votes = np.zeros(shape, dtype=np.int8)
    for turn in range(3):
        order = np.roll(np.arange(3), turn)         # the ray runs along the last one
        if turn:
            winding, sound = _fill(mesh.vertices[:, order], mesh.faces, cell, origin[order], tuple(np.array(shape)[order]))
        ballot = np.where(sound[:, :, None], np.where(winding != 0, 1, -1), 0).astype(np.int8)
        votes += np.moveaxis(ballot, (0, 1, 2), order)
        leaking = int((~sound).sum()) if turn == 0 else leaking
    return Voxels(votes > 0, origin, cell, 0.0, leaking)


def coverage(mesh, cell, origin, shape, axis):
    """Share of each cell that is solid along the line through its centre in the direction of `axis`: exact on that line."""
    order = np.roll(np.arange(3), 2 - axis)             # the ray runs along the last one
    count = shape[axis]
    steps = np.zeros((*np.asarray(shape)[order[:2]], count + 1), dtype=np.float32)
    for i, j, level, side in _crossings(mesh.vertices[:, order], mesh.faces, cell, np.asarray(origin, float)[order], np.asarray(shape)[order]):
        k = np.floor(level + 0.5)
        beyond = np.clip(np.where(k < 0, 1.0, k + 0.5 - level), 0, 1)       # share of the cell past the face
        k = np.clip(k, 0, count).astype(np.int64)
        np.add.at(steps, (i, j, k), -side * beyond)
        kept = k < count
        np.add.at(steps, (i[kept], j[kept], k[kept] + 1), (-side * (1 - beyond))[kept])
    return np.moveaxis(np.cumsum(steps, axis=2)[:, :, :-1], (0, 1, 2), order)


def height_map(mesh, cell, origin, shape, axis, sign):
    """Highest point of the mesh above each cell column, seen from the +axis (sign 1) or -axis side.

    Measured from the far side of the grid along the line of sight; -inf where the ray misses.
    """
    order = np.roll(np.arange(3), 2 - axis)
    top = np.full(np.asarray(shape)[order[:2]], -np.inf)
    for i, j, level, _ in _crossings(mesh.vertices[:, order], mesh.faces, cell, np.asarray(origin, float)[order], np.asarray(shape)[order]):
        depth = (level + 0.5) * cell
        np.maximum.at(top, (i, j), depth if sign > 0 else shape[axis] * cell - depth)
    return top if axis != 1 else top.T


def _fill(vertices, faces, cell, origin, shape):
    """(winding number of every cell, which columns came back to zero), with rays along the last axis."""
    steps = np.zeros(shape, dtype=np.int16)
    net = np.zeros(shape[:2], dtype=np.int64)
    for i, j, level, side in _crossings(vertices, faces, cell, origin, shape):
        k = np.clip(np.floor(level).astype(np.int64) + 1, 0, shape[2])
        np.add.at(net, (i, j), -side.astype(np.int64))
        kept = k < shape[2]
        np.add.at(steps, (i[kept], j[kept], k[kept]), -side[kept].astype(np.int16))
    return np.cumsum(steps, axis=2, out=steps), net == 0


def _crossings(vertices, faces, cell, origin, shape, chunk=2_000_000):
    """Where the rays along the last axis meet the faces, in batches: (i, j, level, +1 where the face looks up)."""
    place = (vertices - origin) / cell - 0.5            # cell centres are the integers
    corners = place[faces]
    u, v, w = corners[:, :, 0], corners[:, :, 1], corners[:, :, 2]
    doubled = (u[:, 1] - u[:, 0]) * (v[:, 2] - v[:, 0]) - (u[:, 2] - u[:, 0]) * (v[:, 1] - v[:, 0])
    low = np.maximum(np.ceil(corners.min(axis=1)[:, :2]), 0).astype(np.int64)
    high = np.minimum(np.floor(corners.max(axis=1)[:, :2]) + 1, shape[:2]).astype(np.int64)
    span = np.maximum(high - low, 0)
    work = np.flatnonzero((doubled != 0) & (span.prod(axis=1) > 0))
    batch = np.cumsum(span[work].prod(axis=1)) // chunk
    for part in np.split(work, np.flatnonzero(np.diff(batch)) + 1):
        row, i = expand(low[part, 0], high[part, 0])
        again, j = expand(low[part[row], 1], high[part[row], 1])
        face, i = part[row[again]], i[again]
        weights = np.zeros((len(face), 3))
        sides = np.zeros((len(face), 3), dtype=np.int8)
        for k in range(3):
            a, b = faces[face, (k + 1) % 3], faces[face, (k + 2) % 3]
            swap = a > b
            a, b = np.where(swap, b, a), np.where(swap, a, b)
            du, dv = place[b, 0] - place[a, 0], place[b, 1] - place[a, 1]
            value = du * (j - place[a, 1]) - dv * (i - place[a, 0])
            side = np.sign(value)
            side = np.where(side == 0, np.where(dv != 0, -np.sign(dv), np.sign(du)), side)
            weights[:, k] = np.where(swap, -value, value)
            sides[:, k] = np.where(swap, -side, side)
        hit = np.abs(sides.sum(axis=1)) == 3
        weights = weights[hit]
        yield i[hit], j[hit], (weights * w[face[hit]]).sum(axis=1) / weights.sum(axis=1), sides[hit, 0]
