# © 2026 Ermis Tatsis. All rights reserved.
"""A wind tunnel around a voxel body: drag, lift, side force and moments, straight or in yaw.

    dx = cell, dt = U_lattice cell / U,  nu_lattice = U_lattice (L / cell) / Re_L
    CdA = F_x / (1/2 rho U^2),  Cd = CdA / frontal area (projected from the mask)

The car stands still and the air and the road move at U, as seen from the car. Sides and top
are frictionless walls. Forces are averaged after a warm-up, and their standard error comes
from batch means, because neighbouring samples of a wake are not independent.

A car whose nose points `yaw_deg` to the left of its path sees air and road come at it as one, along
(cos, -sin, 0). So the air and the road are turned and the car stays square to the cells: every angle has
the same cells, its wheels turn in their own planes at U cos(yaw) / r, and mirrored angles have mirrored
flows. The air then crosses the sides, which join each other (periodic) instead of being walls.

A `jet` blows out of cells of the body. The push back on them is the thrust, momentum flux and pressure
together. It is kept apart as the last part, after the ring of wall round it (shapes.Jet.face), and neither
is in the force of the reading, which then holds only what the air does to the rest of the car. `end_area`
is what the two would add if they were wall at the pressure of the wall beside them, and `thrust_area` the
push of the jet that really came out: a few cells across lose a fifth or more of what was asked for.

The drag of our car comes from sparse.py, which replaced this tunnel. What its numbers are good for is
stated in docs/ideas/cfd.md. In short: at 200 mm and 20 m/s the boundary layer is about one cell thick,
so read ratios between shapes on the same grid, not absolute drag.
"""

from dataclasses import dataclass
import math
import warnings

import numpy as np
from scipy.ndimage import distance_transform_edt

from .lattice import Lattice, Wall

AIR_VISCOSITY = 1.5e-5      # m2/s, dry air near 20 C


@dataclass
class Reading:
    """Averages over the kept part of a run, SI units. Order of components: x, y, z."""

    force: np.ndarray               # N on the whole body, without the ring and the nozzle of a jet
    force_error: np.ndarray         # standard error of the time average, N
    part_force: np.ndarray          # N on the body, then on each wheel, then on the ring and on the nozzle of a jet
    pitching_moment: float          # N m about the reference point, nose-up positive
    history: np.ndarray             # N, every sample from the start of the run
    sample_time: float              # s between samples
    points: np.ndarray              # m from the mask's corner, one per surface link ...
    load: np.ndarray                # ... and the mean force on it, N: shows where drag arises
    drag_area: float                # CdA along the car's path, m2
    drag_area_error: float          # m2, time averaging only: not the model's error
    lift_area: float                # ClA, m2
    drag_coefficient: float
    drag_coefficient_error: float
    updates_per_second: float       # lattice updates per second of GPU time
    moment: np.ndarray              # N m about the reference point; about z it is nose-left positive
    moment_error: np.ndarray        # standard error of the time average, N m
    side_area: float                # m2, force to the left of the car's path over the dynamic pressure ...
    side_area_error: float
    yaw_volume: float               # ... and moment about z over it, m3
    yaw_volume_error: float
    end_area: float = 0.0           # m2 of CdA to add if the ring and the nozzle were wall like the wall beside them
    thrust_area: float = 0.0        # m2, push on the ring and the nozzle over the dynamic pressure


def coarse_distance(solid, factor, road, slab=16):
    """Signed distance (coarse cells) from a mask that is `factor` times finer than the lattice.

    Returned with a rim of 2 coarse cells, except below a body that stands on the road. The mask
    is padded at its far ends to whole coarse cells. Error: about 0.25 fine cells. Right up to 2
    cells and only a lower bound of the size beyond, because it works in slabs of `slab` cells.
    """
    rim = 2 * factor
    pad = [(rim, rim + -n % factor) for n in solid.shape]
    if road:
        pad[2] = (0, pad[2][1])
    fine = np.pad(solid, pad)
    blocks = [n // factor for n in fine.shape]
    signed = np.empty(blocks, np.float32)
    reach = 3 * factor
    for start in range(0, blocks[0], slab):
        stop = min(start + slab, blocks[0])
        low = max(start * factor - reach, 0)
        part = fine[low:stop * factor + reach]
        if part.any() and not part.all():
            distance = np.where(part, 0.5 - distance_transform_edt(part), distance_transform_edt(~part) - 0.5)
        else:
            distance = np.full(part.shape, -reach if part.any() else reach, float)
        distance = distance[start * factor - low:stop * factor - low]
        shape = (stop - start, factor, blocks[1], factor, blocks[2], factor)
        signed[start:stop] = distance.reshape(shape).mean(axis=(1, 3, 5)) / factor
    signed[np.abs(signed) < 1e-6] = 0       # a cell exactly half full: rounding must not decide left from right
    return signed


def _silhouette(solid, cell, wheel):
    """Frontal area of what a mask holds of a wheel."""
    x, y, z = np.meshgrid(*((np.arange(n) + 0.5) * cell for n in solid.shape), indexing="ij", sparse=True)
    return float((solid & wheel.mask(x, y, z)).any(axis=0).sum()) * cell ** 2


class WindTunnel:
    """`solid[nx, ny, nz]` with x downstream and z up; with a road, z index 0 stands on it.

    `cell` is the mask's cell in metres. With `coarsen` = k > 1 the lattice cells are k times larger
    and the finer mask places the walls between them; with 1 the walls are staircases.
    `wheels` (shapes.Wheel, metres from the mask's corner) mark which solid cells spin; they roll
    at the road's speed. `margins` is the free space upstream, downstream, at each side and above
    (and below without a road) in body lengths. `still` stops the air and the road, for a jet on its
    own; `speed` is then only the scale of what is reported.
    """

    def __init__(self, solid, cell, coarsen=1, speed=20.0, density=1.2, viscosity=AIR_VISCOSITY, wheels=(), road=True,
                 moving_road=True, reynolds=None, margins=(0.8, 1.7, 0.6, 0.75), lattice_speed=0.1,
                 smagorinsky=0.0, half_storage=False, yaw_deg=None, jet=None, still=False):
        solid, near = self._read(solid, cell, coarsen, speed, density, viscosity, road, reynolds, lattice_speed, wheels)
        wind, sides = self._turn(yaw_deg, still)
        ground = wind if road and moving_road else (0.0, 0.0, 0.0)
        ahead, behind, side, above = (int(round(m * self.length_cells)) for m in margins)
        self.corner = np.array([ahead, side, 1 if road else above])
        shape = (ahead + solid.shape[0] + behind, 2 * side + solid.shape[1], solid.shape[2] + above + self.corner[2])
        labels, distance, walls = self._fill(shape, solid, near, wheels, road, ground, jet)
        self.blockage = self.frontal_area / ((shape[1] - 2) * (shape[2] - 2) * self.cell ** 2)
        faces = ("inlet", "outlet", sides, sides, "wall" if road else "slip", "slip")
        self.lattice = Lattice(labels, self.lattice_viscosity, walls, faces, inlet=wind,
                               smagorinsky=smagorinsky, sponge=behind // 4,
                               sponge_viscosity=0.02, distance=distance, half_storage=half_storage)
        # A symmetric body in perfectly uniform air can keep a symmetric wake that no real one has,
        # so the first instant carries 1 % of fixed random disturbance.
        noise = np.random.default_rng(0).uniform(-0.01, 0.01, (*shape, 3)).astype(np.float32)
        self.lattice.set_state(lattice_speed * noise + np.array(wind, np.float32))

    def _turn(self, yaw_deg, still):
        """(velocity of the air and the road in lattice units, kind of the side faces). None: straight, between walls."""
        self.yaw = math.radians(yaw_deg or 0.0)
        c, s = math.cos(self.yaw), math.sin(self.yaw)
        self.axes = np.array([[c, -s, 0], [-s, -c, 0], [0, 0, 1]])      # back along the path, to its left, up
        wind = tuple(float(0 if still else self.lattice_speed * a) for a in self.axes[0])
        return wind, "slip" if yaw_deg is None else "periodic"

    def _read(self, solid, cell, coarsen, speed, density, viscosity, road, reynolds, lattice_speed, wheels):
        """The body in cells of the lattice: (mask, signed distances or None). Sets the scales."""
        solid = np.asarray(solid, bool)
        self.frontal_area = float(solid.any(axis=0).sum()) * cell ** 2
        filled = np.flatnonzero(solid.any(axis=(1, 2)))
        metres = (filled[-1] + 1 - filled[0]) * cell            # the mask may have empty cells round it
        near = None
        if coarsen > 1:
            near = coarse_distance(solid, coarsen, road)
            seen = [_silhouette(solid, cell, wheel) for wheel in wheels]
            solid, cell = near[2:-2, 2:-2, 0 if road else 2:-2] <= 0, cell * coarsen
            kept = [_silhouette(solid, cell, wheel) / area for wheel, area in zip(wheels, seen)]
            if kept and min(kept) < 0.8:
                warnings.warn(f"Cells of {cell * 1e3:.2g} mm keep only {min(kept):.0%} of a wheel's frontal area: "
                              "its walls are thinner than a cell.", stacklevel=3)
        self.cell, self.speed, self.density, self.lattice_speed = cell, speed, density, lattice_speed
        self.reynolds = speed * metres / viscosity if reynolds is None else reynolds
        self.length_cells = round(metres / cell, 6)
        self.lattice_viscosity = lattice_speed * self.length_cells / self.reynolds
        self.body_shape = solid.shape
        return solid, near

    def _fill(self, shape, solid, near, wheels, road, ground, jet=None):
        """(labels, distances, walls) of a grid of this shape with the body at self.corner."""
        centres = [(np.arange(n) + 0.5) * self.cell for n in solid.shape]
        x, y, z = np.meshgrid(*centres, indexing="ij", sparse=True)
        part = solid.astype(np.uint8)
        walls = [Wall()]
        for i, wheel in enumerate(wheels):
            part[solid & wheel.mask(x, y, z, 0.2 * self.cell)] = i + 2      # the whole rim must spin
            # The side towards the road moves downstream with it: spin about y is negative.
            hub = self.corner + np.array([wheel.x, wheel.y, wheel.z]) / self.cell - 0.5
            c, s = math.cos(wheel.toe), math.sin(wheel.toe)
            spin = (ground[0] * c + ground[1] * s) * self.cell / wheel.radius
            walls.append(Wall(rotation=(spin * s, -spin * c, 0.0), centre=tuple(hub)))
        self.jet = jet
        if jet is not None:
            looks_back = solid & ~np.concatenate([solid[1:], np.zeros((1, *solid.shape[1:]), bool)])
            whole = max(jet.face, jet.radius)
            nozzle, end, beside = (looks_back & jet.mask(x, y, z, self.cell, r) for r in (jet.radius, whole, 2 * whole))
            areas = [float(held.sum()) * self.cell ** 2 for held in (nozzle, end, beside & ~end)]
            self.jet_area, self.end, self.beside = areas        # of the cells, m2: the speed makes up for the rounding
            self.jet_speed = self.speed * math.sqrt(jet.momentum_area / (2 * self.jet_area))
            blown = self.lattice_speed * self.jet_speed / self.speed
            if blown > 0.3:
                raise ValueError(f"The jet is {blown:.2f} fast on the lattice; lower lattice_speed until it is below 0.3.")
            for held, speed in ((end, 0.0), (nozzle, blown)):
                part[held] = len(walls) + 1
                walls.append(Wall(velocity=(speed, 0.0, 0.0)))
        self.on = tuple(range(1, len(walls) + 1))
        labels = np.zeros(shape, np.uint8)
        labels[tuple(slice(c, c + n) for c, n in zip(self.corner, solid.shape))] = part
        if road:
            walls.append(Wall(velocity=ground))
            labels[:, :, 0] = len(walls)
            # Air one cell high between a rolling wheel and the road is pumped to 20 times the
            # dynamic pressure. The contact is closed with cells that stand still (label 1).
            contact = np.isin(labels[:, :, 2], self.on[1:len(wheels) + 1]) & (labels[:, :, 1] == 0)
            labels[:, :, 1][contact] = 1
        if near is None:
            return labels, None, walls
        distance = np.full(shape, 2.0, np.float32)
        start = self.corner - (2, 2, 0 if road else 2)
        distance[tuple(slice(c, c + n) for c, n in zip(start, near.shape))] = near
        if road:
            distance = np.minimum(distance, np.arange(shape[2], dtype=np.float32) - 0.5)
        return labels, distance, walls

    def run(self, lengths=30.0, warm_up=12.0, moment_about=None, batches=6):
        """Let the air travel `lengths` body lengths; average what follows the first `warm_up`.

        `moment_about` is a point in metres from the mask's corner (default: on the road under the
        middle of the body).
        """
        if moment_about is None:
            moment_about = (0.5 * self.length_cells * self.cell, 0.5 * self.body_shape[1] * self.cell, 0.0)
        about = self.corner + np.asarray(moment_about) / self.cell - 0.5
        per_length = self.length_cells / self.lattice_speed
        stride = self.lattice.stride
        sample = max(10, int(per_length / 20), stride) // stride * stride
        before = int(round(warm_up * per_length / sample)) * sample
        after = max(batches, int(round((lengths - warm_up) * per_length / sample))) * sample
        early, _, seconds = self.lattice.run(before, sample, self.on, about)
        force, moment, more = self.lattice.run(after, sample, self.on, about)
        if not np.isfinite(force).all():
            raise RuntimeError("The flow diverged. Try a finer grid, or smagorinsky=0.1.")
        points, load = self.lattice.surface_load()
        scale = self.density * self.cell ** 2 * (self.speed / self.lattice_speed) ** 2
        points, load = (points - self.corner + 0.5) * self.cell, load * scale
        outside = slice(None, None if self.jet is None else -2)
        total, twist = force[:, outside].sum(axis=1) * scale, moment[:, outside].sum(axis=1) * scale * self.cell

        def average(values):
            blocks = np.array([b.mean(axis=0) for b in np.array_split(values, batches)])
            return values.mean(axis=0), blocks.std(axis=0, ddof=1) / batches ** 0.5
        (mean, error), (turning, turning_error) = average(total), average(twist)
        pressure = 0.5 * self.density * self.speed ** 2
        area, area_error = (a / pressure for a in average(total @ self.axes.T))     # along the path, to its left, up
        filled = thrust = 0.0
        if self.jet is not None:
            thrust = -float(force[:, -2:, 0].sum(axis=1).mean()) * scale / pressure
        if self.jet is not None and self.beside:
            (x, y, z), r = points.T, max(self.jet.face, self.jet.radius)
            away = np.hypot(y - self.jet.y, z - self.jet.z)
            wall = (np.abs(x - self.jet.x) < 0.75 * self.cell) & (away > r + 0.25 * self.cell) & (away < 2 * r + 0.25 * self.cell)
            filled = float(load[wall, 0].sum()) / pressure * self.end / self.beside
        return Reading(
            force=mean, force_error=error, part_force=force.mean(axis=0) * scale,
            pitching_moment=float(turning[1]), moment=turning, moment_error=turning_error,
            history=np.concatenate([early[:, outside].sum(axis=1) * scale, total]),
            sample_time=sample * self.lattice_speed * self.cell / self.speed,
            points=points, load=load,
            drag_area=area[0], drag_area_error=area_error[0], lift_area=area[2],
            side_area=area[1], side_area_error=area_error[1],
            yaw_volume=turning[2] / pressure, yaw_volume_error=turning_error[2] / pressure, end_area=filled,
            thrust_area=thrust,
            drag_coefficient=area[0] / self.frontal_area, drag_coefficient_error=area_error[0] / self.frontal_area,
            updates_per_second=(before + after) * self.lattice.work / (seconds + more))
