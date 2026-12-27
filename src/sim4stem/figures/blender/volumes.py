# © 2026 Ermis Tatsis. All rights reserved.
"""Vortices as surfaces, from the velocity on a grid.

    Q = -tr(G G) / 2,   G = grad u in units of U / L

is positive where rotation beats strain. A level surface of Q is found with surface nets: every cube of eight
neighbouring centres that the level passes through gets one corner, the mean of the points where it cuts the
cube's edges, and every cut edge of the grid gets the four-sided face between the four cubes round it.
"""

import numpy as np
from scipy.ndimage import binary_dilation, gaussian_filter, map_coordinates
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components


def spin(box, length, near=2):
    """Q in (U / L)^2, zero within `near` cells of a surface, where differences would reach into the solid."""
    k = length / box.cell
    total = np.zeros(box.solid.shape, np.float32)
    for i in range(3):
        for j in range(i, 3):
            one = np.gradient(box.velocity[..., i], axis=j)
            total -= 0.5 * one ** 2 if i == j else one * np.gradient(box.velocity[..., j], axis=i)
    return np.where(beside_walls(box.solid, near), 0, total * np.float32(k * k))


def swirl(box, length):
    """Spin about the direction of travel, (dw/dy - dv/dz) in U / L: positive turns y towards z."""
    k = length / box.cell
    return ((np.gradient(box.velocity[..., 2], axis=1) - np.gradient(box.velocity[..., 1], axis=2)) * np.float32(k))


def beside_walls(solid, near):
    """Cells of the solid and the road, and those within `near` cells of them."""
    held = solid.copy()
    held[:, :, 0] = True
    return binary_dilation(held, iterations=near)


def isosurface(field, level):
    """(corners in cells from the centre of cell 0, faces of four corners, outside to the front) of field = level."""
    inside = field > level
    count = np.zeros([n - 1 for n in field.shape], np.uint8)
    cube = [(x, y, z) for x in (0, 1) for y in (0, 1) for z in (0, 1)]
    for corner in cube:
        count += inside[tuple(slice(c, n - 1 + c) for c, n in zip(corner, field.shape))]
    cubes = np.argwhere((count > 0) & (count < 8))
    place = np.full(count.shape, -1, np.int32)
    place[tuple(cubes.T)] = np.arange(len(cubes))
    total, cuts = np.zeros((len(cubes), 3)), np.zeros(len(cubes))
    for axis in range(3):
        step = np.eye(3, dtype=int)[axis]
        for corner in (np.array(c) for c in cube if c[axis] == 0):
            a, b = field[tuple((cubes + corner).T)], field[tuple((cubes + corner + step).T)]
            cut = (a > level) != (b > level)
            share = (level - a[cut]) / (b[cut] - a[cut])
            total[cut] += corner + share[:, None] * step
            cuts[cut] += 1
    faces = []
    for axis in range(3):
        one, two = (axis + 1) % 3, (axis + 2) % 3
        low, high = (np.take(inside, range(*r), axis) for r in ((0, field.shape[axis] - 1), (1, field.shape[axis])))
        edges = np.argwhere(low != high)
        edges = edges[np.all([(edges[:, k] > 0) & (edges[:, k] < field.shape[k] - 1) for k in (one, two)], axis=0)]
        around = []
        for a, b in ((-1, -1), (0, -1), (0, 0), (-1, 0)):
            cell = edges.copy()
            cell[:, one] += a
            cell[:, two] += b
            around.append(place[tuple(cell.T)])
        quad = np.stack(around, axis=1)
        turned = ~low[tuple(edges.T)]                       # from outside to inside along the axis: the front looks back
        quad[turned] = quad[turned, ::-1]
        faces.append(quad)
    return cubes + total / cuts[:, None], np.concatenate(faces)


def whole(corners, faces, least):
    """The surface without the pieces that have fewer than `least` faces."""
    count = len(corners)
    links = coo_matrix((np.ones(3 * len(faces), bool), (np.tile(faces[:, 0], 3), faces[:, 1:].T.ravel())), (count, count))
    piece = connected_components(links, directed=False)[1][faces[:, 0]]
    faces = faces[np.bincount(piece)[piece] >= least]
    used, faces = np.unique(faces, return_inverse=True)
    return corners[used], faces.reshape(-1, 4)


def filled(q, box, level, margin=4):
    """(Q, corner, cell, [loss]) of the part of the box in which Q reaches the level: empty air would only cost memory."""
    held = tuple(slice(max(f[0] - margin, 0), f[-1] + margin + 1) for f in (np.flatnonzero((q > level).any(axis=a)) for a in ((1, 2), (0, 2), (0, 1))))
    return q[held].copy(), box.low + box.cell * np.array([h.start for h in held]), box.cell, [box.loss[held].copy()]


def vortices(q, low, cell, colours, level, finer=False, smooth=0.6, least=0.0):
    """The surface Q = level in metres: (corners, faces, each field of `colours` at the corners).

    `finer` puts a point between every two by cubic interpolation, `smooth` is a blur in cells against the
    steps of the grid, and pieces of less than `least` square metres are left out: crumbs hide the vortices.
    """
    q = gaussian_filter(q, smooth) if smooth else q
    step = 0.5 if finer else 1.0
    corners, faces = isosurface(doubled(q) if finer else q, level)
    if least:
        corners, faces = whole(corners, faces, least / (step * cell) ** 2)
    corners = corners * step
    values = [map_coordinates(c, corners.T, order=1, mode="nearest") for c in colours]
    return low + (corners + 0.5) * cell, faces, values


def doubled(q):
    """The field with one more point between every two, (9 (b + c) - a - d) / 16 from the four round it: exact for cubics.

    The spline of a library would keep 32 bytes for each of its points, 6 GB for the draft's box.
    """
    for axis in range(q.ndim):
        q = np.moveaxis(q, axis, 0)
        out = np.empty((2 * len(q) - 1, *q.shape[1:]), np.float32)
        out[::2] = q
        out[1::2] = 0.5 * (q[1:] + q[:-1])
        out[3:-3:2] += (q[1:-2] + q[2:-1] - q[:-3] - q[3:]) / 16
        q = np.moveaxis(out, 0, axis)
    return q
