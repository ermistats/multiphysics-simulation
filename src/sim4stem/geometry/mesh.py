# © 2026 Ermis Tatsis. All rights reserved.
"""Triangle meshes: STL and OBJ files, welding, health and separate bodies.

A closed, outward-oriented surface uses every edge twice, once in each direction. That one
fact gives the health check (open, non-manifold and inconsistent edges), the repair of the
winding (a two-colouring of the faces) and the split into bodies (faces connected through
their edges). Whether a shell is a body or a cavity follows from its nesting:

    winding number  w(p) = 1/(4 pi) sum of the signed solid angles of the faces seen from p

Coordinates keep the file's own unit here; car.py finds the unit and converts to metres.
"""

from dataclasses import dataclass
from pathlib import Path
import re

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree


@dataclass(frozen=True)
class Mesh:
    vertices: np.ndarray                # (n, 3)
    faces: np.ndarray                   # (m, 3), counter-clockwise from outside
    labels: np.ndarray = None           # (m,), index into names
    names: tuple = ("",)                # object names from the file, if it has any

    def __post_init__(self):
        if self.labels is None:
            object.__setattr__(self, "labels", np.zeros(len(self.faces), dtype=np.int64))

    @property
    def triangles(self):
        return self.vertices[self.faces]

    @property
    def area_vectors(self):
        """Outward normal times area, one row per face."""
        a, b, c = np.moveaxis(self.triangles, 1, 0)
        return np.cross(b - a, c - a) / 2

    @property
    def bounds(self):
        used = self.vertices[np.unique(self.faces)]
        return used.min(axis=0), used.max(axis=0)

    @property
    def signed_volume(self):
        a, b, c = np.moveaxis(self.triangles - self.bounds[0], 1, 0)
        return float(np.einsum("ij,ij->", a, np.cross(b, c)) / 6)

    def flipped(self):
        return Mesh(self.vertices, self.faces[:, ::-1], self.labels, self.names)

    def part(self, mask):
        """The chosen faces only, with their own vertex list."""
        used, faces = np.unique(self.faces[mask], return_inverse=True)
        return Mesh(self.vertices[used], faces.reshape(-1, 3), self.labels[mask], self.names)

    def placed(self, rotation=None, offset=(0.0, 0.0, 0.0), scale=1.0):
        """scale * (rotation @ vertex) + offset."""
        turned = self.vertices if rotation is None else self.vertices @ np.asarray(rotation).T
        return Mesh(scale * turned + np.asarray(offset), self.faces, self.labels, self.names)


def merged(meshes):
    vertices, faces, labels, names, count = [], [], [], [], 0
    for mesh in meshes:
        vertices.append(mesh.vertices)
        faces.append(mesh.faces + count)
        labels.append(mesh.labels + len(names))
        names.extend(mesh.names)
        count += len(mesh.vertices)
    return Mesh(np.concatenate(vertices), np.concatenate(faces), np.concatenate(labels), tuple(names))


# --- files --------------------------------------------------------------------------------

def read(path):
    """An STL (binary or ASCII) or OBJ file, welded, in the file's own unit; or a Blender file, in metres."""
    path = Path(path)
    if path.suffix.lower() == ".blend":
        from .blend import load
        return load(path)
    data = path.read_bytes()
    if path.suffix.lower() == ".obj":
        return weld(*_read_obj(data.decode("utf-8", "replace")))
    if path.suffix.lower() != ".stl":
        raise ValueError(f"{path.name}: only STL, OBJ and Blender files can be read. Export the assembly as STL.")
    return weld(*_read_stl(data, path.name))


def _read_stl(data, name):
    count = int.from_bytes(data[80:84], "little") if len(data) >= 84 else -1
    # Many binary files also start with the word "solid", so the length decides.
    if count >= 0 and len(data) == 84 + 50 * count:
        binary = True
    elif data.lstrip()[:5].lower() == b"solid" and b"vertex" in data:
        binary = False
    elif count > 0 and len(data) > 84 + 50 * count:
        binary = True
    else:
        raise ValueError(f"{name}: not a complete STL file.")
    if binary:
        record = np.dtype([("floats", "<f4", (4, 3)), ("attribute", "<u2")])
        points = np.frombuffer(data, record, count, 84)["floats"][:, 1:].astype(float).reshape(-1, 3)
        labels, names = np.zeros(count, dtype=np.int64), ("",)
    else:
        solids = re.split(rb"(?im)^[ \t]*solid\b[ \t]*(.*)$", data)[1:]
        names = tuple(n.strip().decode("utf-8", "replace") for n in solids[::2])
        corners = [re.findall(rb"(?i)vertex\s+(\S+)\s+(\S+)\s+(\S+)", s) for s in solids[1::2]]
        if any(len(c) % 3 for c in corners):
            raise ValueError(f"{name}: a facet does not have three vertices.")
        labels = np.repeat(np.arange(len(names)), [len(c) // 3 for c in corners])
        points = np.array([c for solid in corners for c in solid], dtype=float).reshape(-1, 3)
    if not len(points) or not np.isfinite(points).all():
        raise ValueError(f"{name}: no triangles, or coordinates that are not numbers.")
    return points, np.arange(len(points)).reshape(-1, 3), labels, names


def _read_obj(text):
    points, faces, labels, names = [], [], [], [""]
    for line in text.replace("\\\n", " ").splitlines():
        key, *rest = line.split() or [""]
        if key == "v":
            points.append([float(value) for value in rest[:3]])
        elif key in ("o", "g"):
            names.append(" ".join(rest))
        elif key == "f":
            corners = [int(value.split("/")[0]) for value in rest]
            corners = [c - 1 if c > 0 else len(points) + c for c in corners]
            for triangle in _triangulate(corners, points):
                faces.append(triangle)
                labels.append(len(names) - 1)
    if not faces:
        raise ValueError("The OBJ file has no faces.")
    return np.array(points, dtype=float), np.array(faces), np.array(labels), tuple(names)


def _triangulate(corners, points):
    """Ear clipping, so a concave polygon is not covered twice."""
    if len(corners) == 3:
        return [corners]
    xyz = np.array([points[c] for c in corners])
    normal = np.cross(xyz, np.roll(xyz, -1, axis=0)).sum(axis=0)

    def turn(a, b, c):
        return float(np.dot(np.cross(xyz[b] - xyz[a], xyz[c] - xyz[a]), normal))

    left, triangles = list(range(len(corners))), []
    while len(left) > 3:
        for i, b in enumerate(left):
            a, c = left[i - 1], left[(i + 1) % len(left)]
            others = (p for p in left if p not in (a, b, c))
            if turn(a, b, c) > 0 and not any(min(turn(a, b, p), turn(b, c, p), turn(c, a, p)) >= 0 for p in others):
                break
        triangles.append((a, b, c))
        left.pop(i)
    return [[corners[i] for i in t] for t in (*triangles, left)]


def write_stl(mesh, path, scale=1.0):
    """Binary STL. scale converts to the file's unit (1000 for a mesh in metres and a file in mm)."""
    records = np.zeros(len(mesh.faces), np.dtype([("floats", "<f4", (4, 3)), ("attribute", "<u2")]))
    normals = mesh.area_vectors
    length = np.linalg.norm(normals, axis=1, keepdims=True)
    records["floats"][:, 0] = normals / np.where(length > 0, length, 1)
    records["floats"][:, 1:] = mesh.triangles * scale
    Path(path).write_bytes(b"sim4stem".ljust(80) + len(records).to_bytes(4, "little") + records.tobytes())


# --- welding and edges --------------------------------------------------------------------

def _unique_points(points, faces):
    points = points + 0.0       # -0.0 and 0.0 are the same place
    order = np.lexsort(points.T)
    fresh = np.ones(len(points), dtype=bool)
    fresh[1:] = (np.diff(points[order], axis=0) != 0).any(axis=1)
    index = np.empty(len(points), dtype=np.int64)
    index[order] = np.cumsum(fresh) - 1
    return points[order][fresh], index[faces]


def weld(points, faces, labels=None, names=("",)):
    """Join equal vertices. If the surface is still open, join vertices closer than 1e-5 of its size."""
    vertices, faces = _unique_points(points, faces)
    if len(_open_edges(faces)):
        size = np.linalg.norm(np.ptp(vertices, axis=0))
        pairs = cKDTree(vertices).query_pairs(1e-5 * size, output_type="ndarray")
        if len(pairs):
            graph = coo_matrix((np.ones(len(pairs)), pairs.T), shape=(len(vertices),) * 2)
            count, group = connected_components(graph, directed=False)
            place = np.zeros((count, 3))
            np.add.at(place, group, vertices)
            vertices, faces = place / np.bincount(group)[:, None], group[faces]
    # A face that uses one vertex twice has no area and no effect on its neighbours.
    keep = (faces[:, 0] != faces[:, 1]) & (faces[:, 1] != faces[:, 2]) & (faces[:, 2] != faces[:, 0])
    return Mesh(vertices, faces[keep], None if labels is None else labels[keep], names)


def _edge_table(faces):
    """Every use of an edge, sorted so equal edges are neighbours: (edge id, face, forward, lo, hi, third vertex)."""
    a = faces.ravel()
    b = np.roll(faces, -1, axis=1).ravel()
    third = np.roll(faces, -2, axis=1).ravel()
    face = np.repeat(np.arange(len(faces)), 3)
    low, high = np.minimum(a, b), np.maximum(a, b)
    order = np.lexsort((high, low))
    low, high = low[order], high[order]
    fresh = np.ones(len(low), dtype=bool)
    fresh[1:] = (low[1:] != low[:-1]) | (high[1:] != high[:-1])
    return np.cumsum(fresh) - 1, face[order], (a < b)[order], low, high, third[order]


def _open_edges(faces):
    uses = np.bincount(_edge_table(faces)[0])
    return np.flatnonzero(uses == 1)


def _wedge_pairs(vertices, face, forward, low, high, third):
    """Pair the faces of an edge that several solids share.

    Looking along the edge, a backward face opens material and a forward face closes it, so
    matching them like brackets gives each solid its own two faces.
    """
    axis = vertices[high] - vertices[low]
    axis /= np.linalg.norm(axis)
    first = np.cross(axis, np.eye(3)[np.argmin(np.abs(axis))])
    first /= np.linalg.norm(first)
    spoke = vertices[third] - vertices[low]
    angle = np.arctan2(spoke @ np.cross(axis, first), spoke @ first) % (2 * np.pi)
    angle = np.round(angle, 6) % round(2 * np.pi, 6)
    order = np.lexsort((~forward, angle))
    if not (~forward).any():
        return [(face[0], other) for other in face[1:]]
    order = np.roll(order, -int(np.argmax(~forward[order])))
    pairs, waiting, spare = [], [], []
    for k in order:
        if not forward[k]:
            waiting.append(face[k])
        elif waiting:
            pairs.append((waiting.pop(), face[k]))
        else:
            spare.append(face[k])
    rest = waiting + spare
    return pairs + [(rest[0], other) for other in rest[1:]]


# --- health and bodies --------------------------------------------------------------------

@dataclass(frozen=True)
class Health:
    triangles: int
    open_edges: int             # used once: a hole in the surface
    nonmanifold_edges: int      # used more than twice (touching bodies share edges like this)
    inconsistent_edges: int     # two neighbours wound in opposite senses (repaired)
    flat_faces: int             # three different corners but no area
    duplicate_faces: int        # the same face twice (removed)
    reversed_bodies: int        # wound inside out (repaired)
    notes: tuple = ()

    @property
    def closed(self):
        return self.open_edges == 0


@dataclass(frozen=True)
class Shell:
    """One solid: its outer surface and any cavities inside it."""

    mesh: Mesh
    closed: bool
    cavities: int = 0
    inside_another: bool = False

    @property
    def name(self):
        """The object name most of its faces carry."""
        return self.mesh.names[int(np.bincount(self.mesh.labels).argmax())]


def inside(mesh, points):
    """Winding number of the surface about each point: 1 inside, 0 outside (van Oosterom-Strackee solid angles)."""
    result = []
    for point in np.atleast_2d(points):
        a, b, c = np.moveaxis(mesh.triangles - point, 1, 0)
        la, lb, lc = (np.linalg.norm(side, axis=1) for side in (a, b, c))
        top = np.einsum("ij,ij->i", a, np.cross(b, c))
        bottom = (la * lb * lc + np.einsum("ij,ij->i", a, b) * lc + np.einsum("ij,ij->i", b, c) * la
                  + np.einsum("ij,ij->i", c, a) * lb)
        result.append(np.arctan2(top, bottom).sum() / (2 * np.pi))
    return np.array(result)


def split(mesh):
    """(shells, health): every solid on its own, oriented outwards, cavities kept with their owner."""
    total = len(mesh.faces)
    # The same corners in the same cyclic order.
    start = np.argmin(mesh.faces, axis=1)[:, None]
    canonical = np.take_along_axis(mesh.faces, (start + np.arange(3)) % 3, axis=1)
    _, first = np.unique(canonical, axis=0, return_index=True)
    duplicates = total - len(first)
    if duplicates:
        mesh = mesh.part(np.sort(first))
    size = np.linalg.norm(np.ptp(mesh.vertices, axis=0))
    flat = int((np.linalg.norm(mesh.area_vectors, axis=1) < 1e-14 * size ** 2).sum())

    edge, face, forward, low, high, third = _edge_table(mesh.faces)
    uses = np.bincount(edge)
    starts = np.concatenate([[0], np.cumsum(uses)[:-1]])
    pair = starts[uses == 2]
    f, g = face[pair], face[pair + 1]
    agree = forward[pair] != forward[pair + 1]
    many = np.flatnonzero(uses > 2)
    if len(many):
        extra = [p for e in many for p in _wedge_pairs(
            mesh.vertices, face[starts[e]:starts[e] + uses[e]], forward[starts[e]:starts[e] + uses[e]],
            low[starts[e]], high[starts[e]], third[starts[e]:starts[e] + uses[e]])]
        extra = np.array(extra)
        f, g = np.concatenate([f, extra[:, 0]]), np.concatenate([g, extra[:, 1]])
        agree = np.concatenate([agree, np.ones(len(extra), dtype=bool)])
    count = len(mesh.faces)
    faces = mesh.faces
    if not agree.all():
        # Two copies of each face, one per winding; neighbours connect the copies that match.
        # The copy that lands in the same component as copy 0 of the first face is the right one.
        rows = np.concatenate([f, f + count])
        columns = np.concatenate([np.where(agree, g, g + count), np.where(agree, g + count, g)])
        _, cover = connected_components(coo_matrix((np.ones(len(rows)), (rows, columns)), shape=(2 * count,) * 2), directed=False)
        _, piece = connected_components(coo_matrix((np.ones(len(f)), (f, g)), shape=(count, count)), directed=False)
        _, leader = np.unique(piece, return_index=True)
        turn = cover[:count] != cover[leader[piece]]
        faces = np.where(turn[:, None], faces[:, ::-1], faces)
        mesh = Mesh(mesh.vertices, faces, mesh.labels, mesh.names)
    pieces, piece = connected_components(coo_matrix((np.ones(len(f)), (f, g)), shape=(count, count)), directed=False)

    open_faces = np.zeros(pieces, dtype=bool)
    open_faces[piece[face[starts[uses == 1]]]] = True
    parts = [mesh.part(piece == k) for k in range(pieces)]
    shells, turned, notes = _nest(parts, ~open_faces)
    health = Health(total, int((uses == 1).sum()), len(many), int((~agree).sum()), flat, duplicates, turned, notes)
    return shells, health


def _nest(parts, closed):
    """Sort closed shells into solids and cavities, and turn inside-out ones."""
    volumes = [p.signed_volume for p in parts]
    boxes = [p.bounds for p in parts]
    probes = []
    for part in parts:
        # A point just under the largest face stands for the whole shell.
        vectors = part.area_vectors
        k = int(np.argmax(np.einsum("ij,ij->i", vectors, vectors)))
        depth = 1e-5 * np.linalg.norm(part.bounds[1] - part.bounds[0])
        probes.append(part.triangles[k].mean(axis=0) - np.sign(part.signed_volume or 1) * depth * vectors[k] / np.linalg.norm(vectors[k]))
    holders = [[j for j in range(len(parts)) if j != i and closed[j] and abs(volumes[j]) > abs(volumes[i])
                and (boxes[j][0] <= probes[i]).all() and (boxes[j][1] >= probes[i]).all()
                and abs(inside(parts[j], probes[i])[0]) > 0.5] for i in range(len(parts))]
    sign = [1 if v >= 0 else -1 for v in volumes]
    turn = [False] * len(parts)
    for i in range(len(parts)):
        # An inside-out file reverses a body and its cavities together.
        outermost = max(holders[i], key=lambda j: abs(volumes[j]), default=i)
        turn[i] = sign[outermost] < 0
    is_cavity = [len(holders[i]) % 2 == 1 and sign[i] * (-1 if turn[i] else 1) < 0 for i in range(len(parts))]
    for i in range(len(parts)):
        if not is_cavity[i] and sign[i] * (-1 if turn[i] else 1) < 0:
            turn[i] = not turn[i]
    ready = [p.flipped() if t else p for p, t in zip(parts, turn)]
    shells, notes = [], []
    for i in range(len(parts)):
        if is_cavity[i]:
            continue
        own = [k for k in range(len(parts)) if is_cavity[k] and holders[k]
               and min(holders[k], key=lambda j: abs(volumes[j])) == i]
        embedded = len(holders[i]) % 2 == 1
        shells.append(Shell(merged([ready[i], *(ready[k] for k in own)]) if own else ready[i], bool(closed[i]), len(own), embedded))
    if any(s.inside_another for s in shells):
        notes.append("A body lies inside the solid of another: that volume is counted twice.")
    turned = sum(t for t, c in zip(turn, is_cavity) if not c)
    return sorted(shells, key=lambda s: -s.mesh.signed_volume), turned, tuple(notes)
