# © 2026 Ermis Tatsis. All rights reserved.
"""A first set of data for the pictures from the nested solver, in the format of data.py.

    python -m sim4stem.figures.blender.draft geometry.pkl out/car --cell 1

The solver knows forces on walls, not pressure and friction on the CAD surface. Both are read here from the
air beside it: Cp one and a half cells off the wall, and friction as if the speed grew in a straight line from
the wall to the first cell. At 1 mm that is far too coarse for a drag; it shows where, not how much.
"""

import argparse
from pathlib import Path
import pickle
import time

import numpy as np

from ...cfd.nested import NestedTunnel
from ...cfd.shapes import Wheel
from ...cfd.tunnel import AIR_VISCOSITY
from . import data, skin

LOW, HIGH = np.array([-0.12, -0.09, 0.0]), np.array([0.45, 0.09, 0.12])     # m, the box that is kept
WRAPS = (0.12, 1.0, 0.14, 0.14), (0.3, 1.25, 0.35, 0.35)                    # the fine grid holds the wake up to one length behind
MARGINS = (0.8, 2.2, 0.7, 0.75)


class Sampler:
    """The air of every grid of a NestedTunnel on one uniform box of the finest cells."""

    def __init__(self, wind, origin):
        self.wind, cell = wind, wind.cell
        first = np.round((LOW - origin) / cell).astype(int)
        self.low, self.shape = origin + first * cell, tuple(np.round((HIGH - LOW) / cell).astype(int))
        grids, self.levels = wind.lattice.grids, []
        for depth, (grid, corner) in enumerate(zip(grids, wind.corners)):
            scale = 2.0 ** (depth - len(grids) + 1)             # finest cells times this are cells of the grid
            index = [corner[k] - 0.5 + scale * (first[k] + np.arange(n) + 0.5) for k, n in enumerate(self.shape)]
            index[2] = np.maximum(index[2], 1.0)                # layer 0 is the road and holds no air
            # Up to its two outermost layers, no less: further in, the grid outside holds old air, because it is not stepped there.
            inside = [(i > 1.5 if k < 2 else i > 0.5) & (i < grid.shape[k] - 2.5) for k, i in enumerate(index)]
            place = tuple(slice(held.argmax(), len(held) - held[::-1].argmax()) for held in inside)
            index = [i[p] for i, p in zip(index, place)]
            low = [max(int(i[0]) - 1, 0) for i in index]
            high = [min(int(i[-1]) + 3, n) for i, n in zip(index, grid.shape)]
            self.levels.append((grid, place, [i - a for i, a in zip(index, low)], (*low, *high)))
        whole = [k for k, level in enumerate(self.levels) if tuple(p.stop - p.start for p in level[1]) == self.shape]
        self.levels = self.levels[max(whole, default=0):]       # what lies under a grid that fills the box is never seen
        solid = np.zeros(self.shape, bool)
        grid, place, index, box = self.levels[-1]
        labels = grid.labels[tuple(slice(a, b) for a, b in zip(box[:3], box[3:]))]
        solid[place] = labels[np.ix_(*(np.rint(i).astype(int) for i in index))] > 0
        self.solid = solid

    def __call__(self):
        """(velocity / U, Cp) now. The finer grid overwrites the coarser one where both hold air."""
        out = np.empty((*self.shape, 4), np.float32)
        u = self.wind.lattice_speed
        scale = np.array([1 / u, 1 / u, 1 / u, (2 / 3) / u ** 2], np.float32)
        for grid, place, index, box in self.levels:
            velocity, excess = grid.observe(box)
            values = np.concatenate([velocity, excess[..., None]], axis=-1) * scale
            out[place] = between(values, index)
        return out[..., :3], out[..., 3]


def between(values, index):
    """Linear interpolation of a grid at the crossings of the given positions, one axis after the other."""
    for axis, i in enumerate(index):
        first = np.minimum(np.floor(i + 1e-6).astype(int), values.shape[axis] - 2)
        share = (i - first).astype(np.float32).reshape([-1 if k == axis else 1 for k in range(values.ndim)])
        if np.abs(share).max() < 1e-5:
            values = values[(slice(None),) * axis + (slice(first[0], first[-1] + 1),)]
        else:
            values = np.take(values, first, axis) * (1 - share) + np.take(values, first + 1, axis) * share
    return values


def tunnel(geometry, cell, speed):
    """(NestedTunnel, corner of its mask in the car's frame) round a CarGeometry."""
    voxels, wheels = geometry.flow_grid(cell / 2)
    wind = NestedTunnel(voxels.solid, voxels.cell, 2, speed=speed, wheels=[Wheel(**w) for w in wheels], wraps=WRAPS, margins=MARGINS, half_storage=True)
    return wind, voxels.origin


def rolling(vertices, faces, part, names, geometry):
    """Speed of the surface itself over U: wheels turn with the road."""
    moves = np.zeros((len(vertices), 3))
    for wheel in geometry.wheels:
        for name in {b.name for b in wheel.bodies}:
            held = np.unique(faces[part == names.index(name)])
            arm = (vertices[held] - wheel.centre) / wheel.radius
            moves[held, 0], moves[held, 2] = -arm[:, 2], arm[:, 0]
    return moves


def surface(box, geometry, mesh=None):
    """What surface_<tag>.npz holds, read from the air beside the car's surface; `mesh` is its even skin if there is one already."""
    mesh = mesh or skin.even(skin.whole_car(geometry), 0.3e-3)
    vertices, faces, part, names = mesh.vertices, mesh.faces, mesh.labels, list(mesh.names)
    normal = skin.normals(vertices, faces)
    cp = data.beside(box, vertices + 1.5 * box.cell * normal, box.pressure)[0]
    slip = np.stack(data.beside(box, vertices + box.cell * normal, *np.moveaxis(box.velocity, -1, 0)), axis=1) - rolling(vertices, faces, part, names, geometry)
    slip -= np.einsum("ij,ij->i", slip, normal)[:, None] * normal
    friction = 2 * AIR_VISCOSITY / (box.speed * box.cell) * slip
    yplus = np.sqrt(np.linalg.norm(friction, axis=1) / 2) * box.speed * box.cell / 2 / AIR_VISCOSITY
    return dict(vertices=vertices.astype(np.float32), faces=faces.astype(np.int32), part=part.astype(np.int16), names=np.array(names),
                cp=cp.astype(np.float32), friction=friction.astype(np.float32), yplus=yplus.astype(np.float32))


def make(geometry, folder, tag="draft", cell=1e-3, speed=20.0, settle=7.0, averaged=5.0, looks=60, frames=240, filmed=1.5):
    """Run the tunnel and write flow_<tag>, surface_<tag> and film_<tag>. Lengths are in car lengths of air."""
    folder = Path(folder)
    wind, origin = tunnel(geometry, cell, speed)
    look, per_length = Sampler(wind, origin), wind.length_cells / wind.lattice_speed

    def steps(lengths):
        return max(1, round(lengths * per_length / wind.lattice.stride)) * wind.lattice.stride

    def travel(lengths):
        return wind.lattice.run(steps(lengths), sample=2000)[2]
    seconds = travel(settle)
    print(f"{look.shape} box, {[g.shape for g in wind.lattice.grids]} grids, {seconds / settle:.0f} s of GPU per length", flush=True)
    mean, square = np.zeros((*look.shape, 4), np.float32), np.zeros(look.shape, np.float32)
    for _ in range(looks):
        travel(averaged / looks)
        velocity, pressure = look()
        mean[..., :3] += velocity / looks
        mean[..., 3] += pressure / looks
        square += np.einsum("...i,...i->...", velocity, velocity) / looks
    rms = np.sqrt(np.maximum(square - np.einsum("...i,...i->...", mean[..., :3], mean[..., :3]), 0))
    common = dict(low=look.low, cell=wind.cell, speed=speed, solver_cell=wind.cell)
    np.savez(folder / f"flow_{tag}.npz", velocity=mean[..., :3].astype(np.float16), pressure=mean[..., 3].astype(np.float16), solid=look.solid,
             velocity_now=velocity.astype(np.float16), pressure_now=pressure.astype(np.float16), rms=rms.astype(np.float16), **common)
    box = data.Box(mean[..., :3], mean[..., 3], look.solid, look.low, wind.cell, speed, wind.cell)
    held = surface(box, geometry)
    np.savez(folder / f"surface_{tag}.npz", **held)
    if not frames:
        return
    kept = folder / f"film_{tag}"
    kept.mkdir(exist_ok=True)
    apart = steps(filmed / frames) * wind.lattice_speed * wind.cell / speed      # s between instants
    for frame in range(frames):
        travel(filmed / frames)
        box.velocity, box.pressure = look()
        np.savez_compressed(kept / f"{frame:04d}.npz", **data.pack(box.loss), **common, apart=apart)
        if frame % 40 == 0:
            print("instant", frame, time.strftime("%H:%M:%S"), flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description="Simulate a car with the nested solver and write the data for the pictures.")
    parser.add_argument("geometry", type=Path, help="a pickled CarGeometry")
    parser.add_argument("folder", type=Path)
    parser.add_argument("--tag", default="draft")
    parser.add_argument("--cell", type=float, default=1.0, help="mm")
    parser.add_argument("--frames", type=int, default=240)
    given = parser.parse_args(argv)
    given.folder.mkdir(parents=True, exist_ok=True)
    with open(given.geometry, "rb") as file:
        make(pickle.load(file), given.folder, given.tag, given.cell * 1e-3, frames=given.frames)


if __name__ == "__main__":
    main()
