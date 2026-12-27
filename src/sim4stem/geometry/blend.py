# © 2026 Ermis Tatsis. All rights reserved.
"""A car straight from a Blender file, with its parts and its true size.

Blender does the reading, without a window and with the scripts inside the file switched off
(--factory-startup --disable-autoexec). Only solids are taken: a sticker is a sheet and encloses nothing.

A Blender file says how large things were drawn, not how large they are. find_scale() recovers the size from
the drawing itself. A designer types round numbers, so the diameters of holes and edges are whole tenths of
a millimetre at the right scale and scattered at any other one:

    score(s) = share of the diameters D for which D / s is within 0.004 mm of a multiple of 0.5 mm

A length that is known, such as the 65 mm of a cartridge, then checks the answer.
"""

from pathlib import Path
import os
import shutil
import subprocess
import tempfile

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from .mesh import Mesh, _open_edges, merged, weld

PLACES = ("/Applications/Blender.app/Contents/MacOS/Blender", "C:/Program Files/Blender Foundation/Blender/blender.exe")
ROUND_SIZE = 0.5            # mm, the step designers use for holes and edges
SHEET = 0.05                # share of open edges above which a part is a sheet, such as a sticker, and not a solid with a few holes
SMALLEST = 2.0              # mm; below this every size is near some round one
CAR_LENGTH = (0.14, 0.30)   # m, with a cartridge standing out behind

EXPORT = """
import bpy, sys, numpy as np
out, solids = sys.argv[sys.argv.index("--") + 1], {}
for o in bpy.data.objects:
    if o.type != "MESH" or len(o.data.polygons) < 4:
        continue
    m = o.data
    m.calc_loop_triangles()
    v = np.empty(3 * len(m.vertices), np.float32)
    m.vertices.foreach_get("co", v)
    f = np.empty(3 * len(m.loop_triangles), np.int32)
    m.loop_triangles.foreach_get("vertices", f)
    place = np.array(o.matrix_world, float)
    solids[o.name + "|v"] = v.reshape(-1, 3).astype(float) @ place[:3, :3].T + place[:3, 3]
    solids[o.name + "|f"] = f.reshape(-1, 3) if np.linalg.det(place[:3, :3]) > 0 else f.reshape(-1, 3)[:, ::-1]
np.savez(out, **solids)
"""


def blender():
    """The Blender program, from $BLENDER, the PATH or its usual place."""
    for place in (os.environ.get("BLENDER"), shutil.which("blender"), *PLACES):
        if place and Path(place).exists():
            return str(place)
    raise FileNotFoundError("Blender is needed to read a .blend file. Install it or set BLENDER to the program.")


def run_script(script, *arguments, source=None, timeout=600):
    """Run a Python text inside Blender without a window. `source` is opened first, with its own scripts switched off."""
    with tempfile.TemporaryDirectory() as folder:
        file = Path(folder) / "script.py"
        file.write_text(script)
        opened = [str(Path(source).resolve())] if source else []
        done = subprocess.run([blender(), "--background", "--factory-startup", "--disable-autoexec", *opened, "--python-exit-code", "3",
                               "--python", str(file), "--", *map(str, arguments)], capture_output=True, text=True, timeout=timeout)
    if done.returncode:
        raise RuntimeError(f"Blender stopped with an error:\n{(done.stdout + done.stderr)[-2000:]}")
    return done.stdout


def read_blend(path, scale=None):
    """(Mesh in metres with the parts' names, scale). `scale` is how many times too large the file is drawn."""
    with tempfile.TemporaryDirectory() as folder:
        file = Path(folder) / "solids.npz"
        run_script(EXPORT, file, source=path)
        with np.load(file) as held:
            names = [k[:-2] for k in held.files if k.endswith("|v")]
            solids = [(held[n + "|v"], held[n + "|f"].astype(np.int64)) for n in names]
    # Each part is welded on its own: corners that two parts share must not join them into one body.
    parts = [weld(v, f, np.zeros(len(f), np.int64), (short(n),)) for n, (v, f) in zip(names, solids)]
    parts = [p for p in parts if len(p.faces) and len(_open_edges(p.faces)) < SHEET * 1.5 * len(p.faces)]
    if not parts:
        raise ValueError("The file has no solid parts.")
    mesh = merged(parts)
    if scale is None:
        scale, share, typical = find_scale(circles(mesh), np.ptp(mesh.bounds, axis=0).max())
        if share < 3 * typical:
            raise ValueError("The drawing's true size could not be told from its holes and edges. Give the scale.")
    return mesh.placed(scale=1 / scale), scale


def load(path):
    """The Mesh in metres of a Blender file. The result is kept beside the file, because reading takes a while."""
    path = Path(path)
    kept = path.with_suffix(".npz")
    stamp = np.array([path.stat().st_size, path.stat().st_mtime_ns])
    if kept.exists():
        with np.load(kept) as held:
            if "stamp" in held and (held["stamp"] == stamp).all():
                return Mesh(held["vertices"], held["faces"], held["labels"], tuple(str(n) for n in held["names"]))
    mesh, scale = read_blend(path)
    np.savez(kept, vertices=mesh.vertices, faces=mesh.faces, labels=mesh.labels, names=np.array(mesh.names), scale=scale, stamp=stamp)
    return mesh


def short(name):
    """A part's name without what CAD programs add to it."""
    for tail in (".step", ".stp", ".ipt", ".sldprt"):
        name = name.replace(tail, "")
    name = name.split(" - ", 1)[-1]
    while name[-2:] in ("-1", "-2") and name.count("-") > 1:
        name = name[:-2]
    return name.strip()


def circles(mesh, bend=16.0):
    """Diameters of the round holes, pins and edges that run along x, y or z, one per feature, in the mesh's unit."""
    a, b, c = np.moveaxis(mesh.triangles, 1, 0)
    normal = np.cross(b - a, c - a)
    size = np.linalg.norm(normal, axis=1)
    kept = size > 0
    faces, normal = mesh.faces[kept], normal[kept] / size[kept, None]
    edges = np.sort(np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]]), axis=1)
    owner = np.tile(np.arange(len(faces)), 3)
    key = edges[:, 0] * len(mesh.vertices) + edges[:, 1]
    order = np.argsort(key, kind="stable")
    twice = np.flatnonzero(key[order][1:] == key[order][:-1])
    i, j = owner[order[twice]], owner[order[twice + 1]]
    smooth = np.einsum("ij,ij->i", normal[i], normal[j]) > np.cos(np.radians(bend))
    found = []
    for axis in range(3):
        across = [k for k in range(3) if k != axis]
        side = np.abs(normal[:, axis]) < 2e-4
        joined = smooth & side[i] & side[j]
        label = connected_components(coo_matrix((np.ones(joined.sum()), (i[joined], j[joined])), (len(faces),) * 2), directed=False)[1]
        members = np.flatnonzero(side)
        members = members[np.argsort(label[members], kind="stable")]
        for group in np.split(members, np.flatnonzero(np.diff(label[members])) + 1):
            if len(group) < 16:
                continue
            turns = np.unique(np.round(np.degrees(np.arctan2(*normal[group][:, across].T)), 2))
            if len(turns) < 8:
                continue
            p = np.unique(mesh.vertices[faces[group].ravel()][:, across], axis=0)
            p = p - p.mean(axis=0)
            x = np.linalg.lstsq(np.c_[2 * p, np.ones(len(p))], (p ** 2).sum(axis=1), rcond=None)[0]
            radius = np.sqrt(x[2] + x[0] ** 2 + x[1] ** 2)
            if np.abs(np.linalg.norm(p - x[:2], axis=1) - radius).max() < 5e-4 * radius:
                found.append(2 * radius)
    return np.array(found)


def find_scale(diameters, longest):
    """(how many times too large the car is drawn, share of the diameters that come out round, the same at a typical wrong scale).

    `diameters` and `longest`, the car's longest side, are in metres as drawn. Every scale that makes the car
    as long as the rules allow is tried; the best one is then fitted to the diameters that agree with it.
    """
    d = np.unique(np.round(np.asarray(diameters) * 1e3, 3))
    trial = np.exp(np.arange(np.log(longest / CAR_LENGTH[1]), np.log(longest / CAR_LENGTH[0]), 2e-5))
    size = d[None, :] / trial[:, None]
    off = np.abs(size - ROUND_SIZE * np.round(size / ROUND_SIZE))
    hit = (off < 4e-3) & (size > SMALLEST)
    score = hit.sum(axis=1) / (size > SMALLEST).sum(axis=1)
    k = int(score.argmax())
    true = ROUND_SIZE * np.round(size[k] / ROUND_SIZE)
    agree = (np.abs(size[k] - true) < 8e-3) & (true > SMALLEST)
    return float(d[agree] @ true[agree] / (true[agree] @ true[agree])), float(score[k]), float(np.median(score))
