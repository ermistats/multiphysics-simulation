# © 2026 Ermis Tatsis. All rights reserved.
"""Signed distance from points to a closed triangle surface, exact for its flat facets.

    patches     a face is halved across its longest side until no side is longer than `size`
    search      the faces of the few nearest patch centres give a distance that the true one cannot
                exceed. A tree of boxes round the patches then drops every box further away than
                that, and the faces of the patches that are left are measured exactly
    sign        d = (p - q) . n at the closest point q. On an edge n is the sum of its two faces'
                normals and at a corner the sum weighted with the faces' angles there, because the
                normal of one face alone gives the wrong side near a sharp edge

Positive outside. The sign needs a closed surface; the size of the distance does not.
"""

from dataclasses import dataclass
from functools import cached_property

import numpy as np
from scipy.spatial import cKDTree

BATCH = 30_000              # points at a time


@dataclass(frozen=True)
class Patches:
    """A surface in small flat pieces."""

    corners: np.ndarray             # (k, 3, 3)
    face: np.ndarray                # (k,), the face of the mesh each was cut from

    @cached_property
    def centre(self):
        return self.corners.mean(axis=1)

    @cached_property
    def vectors(self):
        """Outward normal times area."""
        a, b, c = np.moveaxis(self.corners, 1, 0)
        return np.cross(b - a, c - a) / 2

    @cached_property
    def area(self):
        return np.linalg.norm(self.vectors, axis=1)

    @cached_property
    def normal(self):
        return self.vectors / self.area[:, None]

    def samples(self, size):
        """(centre, normal, area) of one patch for each cube of this size and each way a surface can face in it.

        The largest patch stands for all of them and carries their area. A fine mesh has far more patches than places.
        """
        axis = np.argmax(np.abs(self.normal), axis=1)
        side = 2 * axis + (self.normal[np.arange(len(axis)), axis] > 0)
        place = np.floor((self.centre - self.centre.min(axis=0)) / size).astype(np.int64)
        spread = place.max(axis=0) + 1
        group = np.unique(((place[:, 0] * spread[1] + place[:, 1]) * spread[2] + place[:, 2]) * 6 + side, return_inverse=True)[1]
        order = np.lexsort((-self.area, group))
        chosen = order[np.unique(group[order], return_index=True)[1]]
        return self.centre[chosen], self.normal[chosen], np.bincount(group, self.area)


def patches(mesh, size):
    """The faces of a mesh, cut until no side is longer than `size`. Faces without area are left out."""
    span = np.linalg.norm(np.ptp(np.array(mesh.bounds), axis=0))
    face = np.flatnonzero(np.linalg.norm(mesh.area_vectors, axis=1) > 1e-14 * span ** 2)
    corners, done = mesh.triangles[face], []
    while len(corners):
        side = np.linalg.norm(np.roll(corners, -1, axis=1) - corners, axis=2)
        long = side.max(axis=1) > size
        done.append((corners[~long], face[~long]))
        order = (np.argmax(side[long], axis=1)[:, None] + np.arange(3)) % 3
        a, b, c = np.moveaxis(np.take_along_axis(corners[long], order[:, :, None], axis=1), 1, 0)
        middle = (a + b) / 2
        corners = np.concatenate([np.stack([a, middle, c], axis=1), np.stack([middle, b, c], axis=1)])
        face = np.tile(face[long], 2)
    return Patches(*(np.concatenate(part) for part in zip(*done)))


class Surface:
    """A closed mesh that answers how far away it is."""

    def __init__(self, mesh, size=1e-3):
        self.corners, self.patches = mesh.triangles, patches(mesh, size)
        centre = self.patches.centre
        self._tree = cKDTree(centre)
        self._nothing = 1e-12 * np.ptp(centre, axis=0).max()        # no other face can be closer than this
        self._order = np.argsort(_morton(centre))
        boxes = [np.stack([self.patches.corners.min(axis=1), self.patches.corners.max(axis=1)], axis=1)[self._order]]
        while len(boxes[-1]) > 8:
            pair = boxes[-1] if len(boxes[-1]) % 2 == 0 else np.concatenate([boxes[-1], boxes[-1][-1:]])
            boxes.append(np.stack([np.minimum(pair[::2, 0], pair[1::2, 0]), np.maximum(pair[::2, 1], pair[1::2, 1])], axis=1))
        self._boxes = boxes[::-1]               # from the whole surface down to single patches; box i holds 2 i and 2 i + 1
        vectors = mesh.area_vectors
        length = np.linalg.norm(vectors, axis=1, keepdims=True)
        face = vectors / np.where(length > 0, length, 1)
        ahead = np.roll(self.corners, -1, axis=1) - self.corners
        ahead /= np.maximum(np.linalg.norm(ahead, axis=2, keepdims=True), 1e-300)
        angle = np.arccos(np.clip(-(ahead * np.roll(ahead, 1, axis=1)).sum(axis=2), -1, 1))
        corner = np.zeros((len(mesh.vertices), 3))
        np.add.at(corner, mesh.faces, angle[:, :, None] * face[:, None])
        ends = np.sort(np.stack([mesh.faces, np.roll(mesh.faces, -1, axis=1)], axis=2), axis=2)
        _, edge = np.unique(ends.reshape(-1, 2), axis=0, return_inverse=True)
        across = np.zeros((edge.max() + 1, 3))
        np.add.at(across, edge.ravel(), np.repeat(face, 3, axis=0))
        # One row per face: the normal of the face, of its three sides and of its three corners.
        self._normals = np.concatenate([face[:, None], across[edge.reshape(-1, 3)], corner[mesh.faces]], axis=1)

    def nearest(self, points, still=0.0):
        """(signed distance, closest point) for each point. A size below `still` is only an upper bound, found much faster."""
        points = np.asarray(points, float)
        parts = [self._nearest(some, max(still, self._nothing)) for some in np.array_split(points, len(points) // BATCH + 1)]
        return tuple(np.concatenate(part) for part in zip(*parts))

    def _nearest(self, points, still):
        _, near = self._tree.query(points, k=np.arange(1, min(4, len(self._order)) + 1))
        point, face = np.repeat(np.arange(len(points)), near.shape[1]), self.patches.face[near.ravel()]
        limit = np.linalg.norm(points[point] - _closest(points[point], self.corners[face])[0], axis=1).reshape(near.shape).min(axis=1)
        open_, node = (part.ravel() for part in np.meshgrid(np.flatnonzero(limit > still), np.arange(len(self._boxes[0])), indexing="ij"))
        for level, box in enumerate(self._boxes):
            if level:
                open_, node = np.repeat(open_, 2), (2 * node[:, None] + (0, 1)).ravel()
                real = node < len(box)
                open_, node = open_[real], node[real]
            away = np.maximum(np.maximum(box[node, 0] - points[open_], points[open_] - box[node, 1]), 0)
            kept = np.linalg.norm(away, axis=1) <= limit[open_] + self._nothing
            open_, node = open_[kept], node[kept]
        pairs = np.unique(np.concatenate([np.stack([point, face]), np.stack([open_, self.patches.face[self._order[node]]])], axis=1), axis=1)
        point, face = pairs
        spot, feature = _closest(points[point], self.corners[face])
        gap = np.linalg.norm(points[point] - spot, axis=1)
        order = np.lexsort((gap, point))
        best = order[np.unique(point[order], return_index=True)[1]]
        normal = self._normals[face[best], feature[best]]
        side = np.where(((points - spot[best]) * normal).sum(axis=1) < 0, -1.0, 1.0)
        return side * gap[best], spot[best]


def _morton(points):
    """One number per point such that near numbers are near places: the bits of x, y and z in turn."""
    low = points.min(axis=0)
    place = ((points - low) / max(np.ptp(points, axis=0).max(), 1e-300) * 1023).astype(np.int64)
    return sum(((place[:, k] >> bit) & 1) << (3 * bit + k) for bit in range(10) for k in range(3))


def _closest(points, corners):
    """(closest point of each triangle, where it is: 0 the face, 1-3 a side, 4-6 a corner)."""
    a, b, c = np.moveaxis(corners, -2, 0)
    arm, normal = points - a, np.cross(b - a, c - a)
    square = (normal * normal).sum(axis=-1)
    second = (np.cross(arm, c - a) * normal).sum(axis=-1) / square
    third = (np.cross(b - a, arm) * normal).sum(axis=-1) / square
    over = (second >= 0) & (third >= 0) & (second + third <= 1)
    spot = a + second[..., None] * (b - a) + third[..., None] * (c - a)
    feature = np.zeros(over.shape, dtype=np.int64)
    least = np.where(over, -1.0, np.inf)
    for k, (p, q) in enumerate(((a, b), (b, c), (c, a))):
        along = np.clip(((points - p) * (q - p)).sum(axis=-1) / ((q - p) ** 2).sum(axis=-1), 0, 1)
        on = p + along[..., None] * (q - p)
        gap = ((points - on) ** 2).sum(axis=-1)
        closer = gap < least
        least = np.where(closer, gap, least)
        spot = np.where(closer[..., None], on, spot)
        feature = np.where(closer, np.where(along <= 0, 4 + k, np.where(along >= 1, 4 + (k + 1) % 3, 1 + k)), feature)
    return spot, feature
