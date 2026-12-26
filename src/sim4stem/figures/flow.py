# © 2026 Ermis Tatsis. All rights reserved.
"""The air around a car from its 3D model: mesh, voxels, lattice Boltzmann on the GPU, pictures.

    Q = (|W|^2 - |S|^2) / 2,   S and W the symmetric and antisymmetric parts of grad u

Q > 0 where rotation beats strain, so its level surfaces show the vortices. Q is given in units
of (U/L)^2 and pressure as Cp = (p - p0) / (rho U^2 / 2).
"""

from dataclasses import dataclass

import numpy as np

from ..cfd.shapes import Wheel
from ..cfd.tunnel import WindTunnel


@dataclass
class Field:
    velocity: np.ndarray        # / U, [x, y, z, 3]
    pressure: np.ndarray        # Cp
    solid: np.ndarray
    low: np.ndarray             # m, corner of the box from the corner of the car's grid
    cell: float
    length: float               # m, of the car

    def gradient(self):
        """du_i/dx_j in U / L."""
        k = self.length / self.cell
        return np.stack([np.stack(np.gradient(self.velocity[..., i] * k), axis=-1) for i in range(3)], axis=-2)

    @property
    def away(self):
        """False within two cells of a surface, where differences reach into the solid."""
        near = self.solid.copy()
        near[:, :, 0] = True
        for _ in range(2):
            grown = near.copy()
            for axis in range(3):
                grown |= np.roll(near, 1, axis) | np.roll(near, -1, axis)
            near = grown
        return ~near

    def vortices(self):
        """(Q, vorticity magnitude), zero next to surfaces."""
        g = self.gradient()
        q = -0.5 * np.einsum("...ij,...ji->...", g, g, optimize=True)       # incompressible: Q = -tr(G G) / 2
        spin = np.sqrt((g[..., 2, 1] - g[..., 1, 2]) ** 2 + (g[..., 0, 2] - g[..., 2, 0]) ** 2 + (g[..., 1, 0] - g[..., 0, 1]) ** 2)
        away = self.away
        return np.where(away, q, 0), np.where(away, spin, 0)


def tunnel(geometry, mask_cell=0.5e-3, coarsen=4, **settings):
    """The wind tunnel around a CarGeometry, wheels rolling on a moving road."""
    voxels, wheels = geometry.flow_grid(mask_cell)
    return WindTunnel(voxels.solid, voxels.cell, coarsen, wheels=[Wheel(**w) for w in wheels], half_storage=True, **settings)


def look(wind, behind=1.3, ahead=0.12, aside=0.28, above=0.35):
    """The Field now, in a box round the car; margins in car lengths."""
    lattice, n = wind.lattice, wind.length_cells
    solid = np.argwhere(np.isin(lattice.labels, wind.on))
    low, high = solid.min(axis=0), solid.max(axis=0) + 1
    start = np.maximum(low - [int(ahead * n), int(aside * n), 0], 1)
    stop = np.minimum(high + [int(behind * n), int(aside * n), int(above * n)], np.array(lattice.shape) - 1)
    velocity, excess = lattice.observe((*start, *stop))
    u = wind.lattice_speed
    held = lattice.labels[tuple(slice(a, b) for a, b in zip(start, stop))] > 0
    return Field(velocity / u, excess * (1 / 3) / (0.5 * u * u), held, (start - wind.corner) * wind.cell, wind.cell, n * wind.cell)


def average(wind, lengths=4.0, frames=60, **box):
    """The mean Field over this many car lengths of air."""
    steps = max(1, int(lengths * wind.length_cells / wind.lattice_speed / frames))
    total = look(wind, **box)
    for _ in range(frames - 1):
        wind.lattice.run(steps)
        now = look(wind, **box)
        total.velocity += now.velocity
        total.pressure += now.pressure
    total.velocity /= frames
    total.pressure /= frames
    return total


def travel(wind, lengths):
    """Let the air move this many car lengths; returns GPU seconds."""
    return wind.lattice.run(int(lengths * wind.length_cells / wind.lattice_speed), sample=2000)[2]


def pressure_drag(field):
    """Drag area (m2) of the pressure on every cell face that looks up or down the stream.

    Returns (indices of the solid cells [n, 3], their drag areas [n]). Each face counts the pressure of the
    air cell in front of it; skin friction is not in it.
    """
    cells, areas = [], []
    for side in (-1, 1):            # the air is upstream of the cell, or downstream
        beside = np.roll(field.solid, -side, axis=0)
        face = field.solid & ~beside
        face[0 if side < 0 else -1] = False
        where = np.argwhere(face)
        air = where + (side, 0, 0)
        cells.append(where)
        areas.append(-side * field.pressure[tuple(air.T)] * field.cell ** 2)
    return np.concatenate(cells), np.concatenate(areas)
