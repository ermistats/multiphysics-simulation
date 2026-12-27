# © 2026 Ermis Tatsis. All rights reserved.
"""The car's surface made ready to carry data.

CAD cuts a flat floor into triangles as long as the car and half as wide as a hair. A value kept at their
corners says nothing about the middle, and halving them until they are short makes tens of millions of
slivers. So every part is covered again with even triangles: Blender turns it into a level set and back, and
the new corners are then moved onto the CAD surface, so that they lie exactly on it. Two kinds of part need more:

    CAD with holes      has no inside for a level set; it is filled first by the ray count of geometry/voxel.py
    knife edges         thinner than a cell are not in the level set; such a part keeps its CAD, with every edge
                        that is too long halved in both faces that share it, until none is left

    python -m sim4stem.figures.blender.skin geometry.pkl out/car/skin.npz --size 0.3
"""

import argparse
from pathlib import Path
import pickle
import tempfile

import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.sparse import coo_matrix, identity
from scipy.spatial import cKDTree

from ...geometry.blend import run_script
from ...geometry.mesh import Mesh, merged
from ...geometry.voxel import grid, voxelise
from .volumes import isosurface

WHOLE = 0.8             # least share of its area that a part keeps when it was understood
SHARP = 40.0            # degrees between two faces whose edge must stay an edge
NEAR = 0.6              # of a triangle's size: corners closer than this to a sharp edge belong on it
BLUNT = 0.08            # largest share of its sharp edges that a part may lose
HALVED = 2.5            # longest edge of a part that keeps its CAD, over the triangle's size

EVEN = """
import bpy, sys, numpy as np
source, out, size = sys.argv[sys.argv.index("--") + 1:]

def made(corners, faces, name):
    m = bpy.data.meshes.new(name)
    m.vertices.add(len(corners)), m.loops.add(faces.size), m.polygons.add(len(faces))
    m.vertices.foreach_set("co", corners.astype(np.float32).ravel())
    m.loops.foreach_set("vertex_index", faces.astype(np.int32).ravel())
    m.polygons.foreach_set("loop_start", np.arange(0, faces.size, faces.shape[1], dtype=np.int32))
    m.update(calc_edges=True)
    o = bpy.data.objects.new(name, m)
    bpy.context.collection.objects.link(o)
    return o

held, result = np.load(source), {}
for k in range(int(held["count"])):
    cad = made(held[f"{k}|v"], held[f"{k}|f"], "cad")
    skin = made(held[f"{k}|cv"], held[f"{k}|cf"], "skin") if f"{k}|cv" in held else made(held[f"{k}|v"], held[f"{k}|f"], "skin")
    m = skin.modifiers.new("even", "REMESH")
    m.mode, m.voxel_size = "VOXEL", float(size)
    m = skin.modifiers.new("onto", "SHRINKWRAP")
    m.target, m.wrap_method = cad, "NEAREST_SURFACEPOINT"
    skin.modifiers.new("cut", "TRIANGULATE")
    m = skin.evaluated_get(bpy.context.evaluated_depsgraph_get()).to_mesh()
    v, f = np.empty(3 * len(m.vertices), np.float32), np.empty(3 * len(m.polygons), np.int32)
    m.vertices.foreach_get("co", v), m.loops.foreach_get("vertex_index", f)
    result[f"{k}|v"], result[f"{k}|f"] = v.reshape(-1, 3), f.reshape(-1, 3)
    for o in (cad, skin):
        bpy.data.objects.remove(o)
np.savez(out, **result)
"""


def whole_car(geometry):
    """A CarGeometry as one Mesh, with the pieces of one name joined to one part."""
    names = list(dict.fromkeys(b.name for b in geometry.bodies))
    mesh = merged([b.mesh for b in geometry.bodies])
    label = np.concatenate([np.full(len(b.mesh.faces), names.index(b.name)) for b in geometry.bodies])
    return Mesh(mesh.vertices, mesh.faces, label, tuple(names))


def area(vertices, faces):
    a, b, c = np.moveaxis(vertices[faces], 1, 0)
    return float(np.linalg.norm(np.cross(b - a, c - a), axis=1).sum() / 2)


def even(mesh, size):
    """The Mesh again with triangles of about `size` metres on every part."""
    parts = [mesh.part(mesh.labels == k) for k in range(len(mesh.names))]
    done = _covered([(p, None) for p in parts], size)
    lost = [k for k, (p, (v, f)) in enumerate(zip(parts, done)) if area(v, f) < WHOLE * area(p.vertices, p.faces)]
    if lost:
        for k, again in zip(lost, _covered([(parts[k], _closed(parts[k], size)) for k in lost], size)):
            done[k] = again
    for k, (part, (corners, faces)) in enumerate(zip(parts, done)):
        edges = along_edges(part, 0.1 * size)
        if len(edges):
            missed = np.mean(cKDTree(corners).query(edges)[0] > size)
            done[k] = halved(part.vertices, part.faces, HALVED * size) if missed > BLUNT else (onto(edges, corners, NEAR * size), faces)
    return merged([Mesh(v, f, None, (name,)) for name, (v, f) in zip(mesh.names, done)])


def sharp_edges(mesh):
    """(first ends, second ends) of the edges where two faces of the mesh meet at more than SHARP degrees."""
    normal = mesh.area_vectors
    normal /= np.maximum(np.linalg.norm(normal, axis=1), 1e-30)[:, None]
    ends = np.sort(np.concatenate([mesh.faces[:, [k, (k + 1) % 3]] for k in range(3)]), axis=1)
    owner = np.tile(np.arange(len(mesh.faces)), 3)
    order = np.argsort(ends[:, 0] * len(mesh.vertices) + ends[:, 1], kind="stable")
    twin = np.flatnonzero((ends[order[1:]] == ends[order[:-1]]).all(axis=1))
    one, two = order[twin], order[twin + 1]
    bent = np.einsum("ij,ij->i", normal[owner[one]], normal[owner[two]]) < np.cos(np.radians(SHARP))
    return mesh.vertices[ends[one[bent], 0]], mesh.vertices[ends[one[bent], 1]]


def along_edges(mesh, spacing):
    """Points on the sharp edges, at most `spacing` apart."""
    start, stop = sharp_edges(mesh)
    count = np.maximum(np.ceil(np.linalg.norm(stop - start, axis=1) / spacing).astype(int), 1)
    which = np.repeat(np.arange(len(start)), count)
    share = (np.arange(count.sum()) - np.repeat(np.cumsum(count) - count, count) + 0.5) / np.repeat(count, count)
    return start[which] + share[:, None] * (stop - start)[which]


def onto(points, corners, reach):
    """The corners, with those that have one of the points within `reach` moved onto it."""
    away, nearest = cKDTree(points).query(corners, distance_upper_bound=reach)
    held = np.isfinite(away)
    corners[held] = points[nearest[held]]
    return corners


def halved(vertices, faces, longest):
    """(vertices, faces) with no edge longer than `longest`. The surface keeps its shape and stays closed.

    An edge is cut at its middle in both faces, so a face becomes 2, 3 or 4 with 1, 2 or 3 long edges.
    """
    done = []
    while len(faces):
        ends = np.stack([faces, np.roll(faces, -1, axis=1)], axis=-1)                   # edge k runs from corner k to k + 1
        long = np.linalg.norm(vertices[ends[..., 0]] - vertices[ends[..., 1]], axis=-1) > longest
        kept = ~long.any(axis=1)
        done.append(faces[kept])
        faces, ends, long = faces[~kept], np.sort(ends[~kept], axis=-1), long[~kept]
        if not len(faces):
            break
        key = ends[..., 0] * len(vertices) + ends[..., 1]
        unique, place = np.unique(key[long], return_inverse=True)
        middle = np.full(key.shape, -1)
        middle[long] = len(vertices) + place
        low, high = np.divmod(unique, len(vertices))
        vertices = np.concatenate([vertices, (vertices[low] + vertices[high]) / 2])
        faces = _cut(faces, middle)
    return vertices, np.concatenate(done)


def _cut(faces, middle):
    """Faces cut at the middles of their long edges; -1 marks an edge that is not long."""
    count = (middle >= 0).sum(axis=1)
    # Turn each face so that its first edge is long and, of two long ones, the second is too.
    first = np.where(count == 2, (np.argmin(middle, axis=1) + 1) % 3, np.argmax(middle >= 0, axis=1))
    order = (first[:, None] + np.arange(3)) % 3
    a, b, c = np.take_along_axis(faces, order, 1).T
    ab, bc, ca = np.take_along_axis(middle, order, 1).T
    pieces = {1: ((a, ab, c), (ab, b, c)), 2: ((ab, b, bc), (a, ab, bc), (a, bc, c)), 3: ((a, ab, ca), (ab, b, bc), (ca, bc, c), (ab, bc, ca))}
    return np.concatenate([np.stack([k[count == n] for k in corners], axis=1) for n, made in pieces.items() for corners in made])


def _covered(parts, size):
    """[(vertices, faces)] of the parts, each given as (CAD, closed stand-in or None). Blender works in millimetres here."""
    held = {"count": len(parts)}
    for k, (cad, closed) in enumerate(parts):
        held |= {f"{k}|v": cad.vertices * 1e3, f"{k}|f": cad.faces}
        if closed is not None:
            held |= {f"{k}|cv": closed[0] * 1e3, f"{k}|cf": closed[1]}
    with tempfile.TemporaryDirectory() as folder:
        source, out = Path(folder) / "in.npz", Path(folder) / "out.npz"
        np.savez(source, **held)
        run_script(EVEN, source, out, size * 1e3)
        with np.load(out) as new:
            return [(new[f"{k}|v"].astype(float) * 1e-3, new[f"{k}|f"].astype(np.int64)) for k in range(len(parts))]


def _closed(part, size):
    """A closed surface round the cells that the ray count finds inside a leaking part."""
    origin, shape = grid(part, size, before=(3, 3, 3), after=(3, 3, 3))
    solid = voxelise(part, size, origin, shape).solid
    corners, faces = isosurface(gaussian_filter(solid.astype(np.float32), 0.7), 0.5)
    return origin + (corners + 0.5) * size, faces


def normals(vertices, faces):
    """Unit normals at the vertices, each face weighted by its area."""
    a, b, c = np.moveaxis(vertices[faces], 1, 0)
    face = np.cross(b - a, c - a)
    total = np.stack([sum(np.bincount(faces[:, j], face[:, k], len(vertices)) for j in range(3)) for k in range(3)], axis=1)
    return total / np.maximum(np.linalg.norm(total, axis=1), 1e-30)[:, None]


def smoothed(values, faces, times):
    """Values at the corners, each `times` times averaged with its neighbours along the edges; nan takes no part and stays."""
    count = len(values)
    ends = np.concatenate([faces[:, [k, (k + 1) % 3]] for k in range(3)])
    links = coo_matrix((np.ones(len(ends), np.float32), ends.T), (count, count)).tocsr()
    known = np.isfinite(values).all(axis=1)
    links = links + links.T + identity(count, np.float32, "csr")
    weight = links @ known.astype(np.float32)
    held = np.where(known[:, None], values, 0).astype(np.float32)
    for _ in range(times):
        held = np.where(known[:, None], (links @ held) / np.maximum(weight, 1)[:, None], 0)
    return np.where(known[:, None], held, np.nan)


def main(argv=None):
    parser = argparse.ArgumentParser(description="Cover a car with even triangles that can carry data.")
    parser.add_argument("geometry", type=Path, help="a pickled CarGeometry")
    parser.add_argument("out", type=Path)
    parser.add_argument("--size", type=float, default=0.3, help="mm")
    given = parser.parse_args(argv)
    with open(given.geometry, "rb") as file:
        mesh = even(whole_car(pickle.load(file)), given.size * 1e-3)
    np.savez(given.out, vertices=mesh.vertices.astype(np.float32), faces=mesh.faces.astype(np.int32),
             part=mesh.labels.astype(np.int16), names=np.array(mesh.names))
    print(f"{given.out}: {len(mesh.vertices):,} corners, {len(mesh.faces):,} triangles")


if __name__ == "__main__":
    main()
