# © 2026 Ermis Tatsis. All rights reserved.
"""The checks behind the claims in docs/ideas/cfd.md. Run one with

    python -m sim4stem.cfd.validation analytic | sphere | cube | ahmed | wheel | cars | storage | speed
    python -m sim4stem.cfd.validation seams | nested-sphere | nested-ahmed | nested-wheel | car
    python -m sim4stem.cfd.validation yaw | nested-yaw | plate | base-jet | blowing | jet

Published values used (what was opened to read them is listed in docs/ideas/cfd.md):
    sphere Re 100, 300   Cd 1.084-1.10, 0.655-0.683   table 5 of arXiv:1604.01814 (its own and six other studies)
    sphere Re 1000       Cd 0.471-0.478               table 6 of arXiv:2612.00777
    sphere Re 3700-5000  Cd 0.38-0.40                 table 7 of arXiv:2612.00777
    cube, face on        Cd 1.05 for Re 1e4-1e6       MIT OpenCourseWare 16.01, table of 3D bodies
    Ahmed body, 261 mm   Cx 0.412 at Re_height 65 000, on four 8 mm legs, 20 mm clear   arXiv:2504.01231
    hollow base          -9.5 % drag for a depth of 0.33 heights   Lucas et al., J. Fluid Mech. (2017)
    square back in yaw   Cy 0.43, Cx 0.325 -> 0.366 from 0 to 5 deg   figure 13 of doi:10.1017/jfm.2022.382, read off its colours
    jet from a cylinder  base Cd 0.17, 0.75, 0.99 at jet momentum 0, 10, 25 q S; a choked jet a third of that gain
                         figures 7 and 5a of College of Aeronautics Note 60 (1957) and Report 129 (1960), A. H. Craven
    jet from a plate     pulls it back with 0.9 % of its thrust, plate 69.5 times the nozzle   figure 5 of NASA TM 100032
    blowing at a base    base drag 0.189 -> 0.165, drag -5 % at a flow of 0.0244 U w h   arXiv:2504.01231
"""

import sys
import time

import numpy as np

from ..geometry.own import own_car
from ..geometry.car import analyse
from . import shapes, yaw
from .lattice import Lattice, Wall
from .nested import NestedLattice, NestedTunnel
from .tunnel import WindTunnel

BOX = ("periodic",) * 6


def taylor_green(n, reynolds=50.0, speed_at_16=0.08):
    """Relative velocity error of a decaying vortex after one e-folding; speed falls as 1/n.

    Nearly all of it comes from the start, whose stresses are missing, and not from the decay: see `thickness`.
    """
    return nested_vortex(n, 1, reynolds, speed_at_16)[0]


def thickness(n, reynolds=50.0, speed_at_16=0.08):
    """Relative error of the viscosity, from the vortex's decay between half an e-folding and a whole one."""
    return nested_vortex(n, 1, reynolds, speed_at_16, viscosity_too=True)[1][0]


def nested_vortex(n, grids=2, reynolds=50.0, speed_at_16=0.08, viscosity_too=False):
    """The same in a box whose middle half holds a finer grid, and so on inwards: one error per grid, or with `viscosity_too` two lists."""
    speed, k = speed_at_16 * 16 / n, 2 * np.pi / n
    viscosity = speed * n / reynolds
    lattice = Lattice(np.zeros((n, 4, n)), viscosity, ())
    origins, cells = [0.0], [1.0]           # x (and z) of the low edge of each grid, and its cell
    for _ in range(grids - 1):
        size = lattice.shape[0] // 2 if len(cells) == 1 else lattice.shape[0] // 4
        seat = (lattice.shape[0] - size) // 2
        shape = (2 * size, 2 * lattice.shape[1], 2 * size)
        lattice = NestedLattice(np.zeros(shape), lattice, (seat, 0, seat), (), ("seam", "seam", *BOX[:2], "seam", "seam"))
        origins.append(origins[-1] + lattice.origin[0] * cells[-1])
        cells.append(cells[-1] / 2)

    def field(grid, origin, cell):
        x, _, z = ((np.indices(grid.shape) + 0.5) * cell + origin) * k
        velocity = speed * np.stack([-np.cos(x) * np.sin(z), 0 * x, np.sin(x) * np.cos(z)], axis=-1)
        return velocity, -0.75 * speed ** 2 * (np.cos(2 * x) + np.cos(2 * z))

    for place in zip(lattice.grids, origins, cells):
        place[0].set_state(*field(*place))
    steps = int(round(1 / (2 * viscosity * k * k)))
    seen = []
    for part in (steps // 2, steps - steps // 2):
        lattice.run(part * lattice.stride, sample=50 * lattice.stride)
        seen.append([place[0].observe()[0] for place in zip(lattice.grids, origins, cells)])
    decay, errors, slips = np.exp(-2 * viscosity * k * k * (steps - 1)), [], []          # what is seen is the air before the last collision
    for place, half, whole in zip(zip(lattice.grids, origins, cells), *seen):
        shape, own = field(*place)[0], place[0].stepped
        errors.append(float(np.linalg.norm((whole - shape * decay)[own]) / np.linalg.norm(shape[own] * decay)))
        rate = np.log((half * shape)[own].sum() / (whole * shape)[own].sum()) / (steps - steps // 2)
        slips.append(float(rate / (2 * viscosity * k * k) - 1))
    return (errors, slips) if viscosity_too else errors


def poiseuille(n, axis=2, reynolds=20.0, speed_at_16=0.05):
    """(relative velocity error, wall force / driving force) between plates n cells apart."""
    speed = speed_at_16 * 16 / n
    viscosity = speed * n / reynolds
    shape = [4, 4, 4]
    shape[axis] = n + 2
    labels = np.zeros(shape, np.uint8)
    np.moveaxis(labels, axis, 0)[[0, -1]] = 1
    flow, force = (axis + 1) % 3, np.zeros(3)
    force[flow] = 8 * viscosity * speed / n ** 2
    lattice = Lattice(labels, viscosity, faces=BOX, force=force)
    lattice.run(int(1.2 * n * n / viscosity))
    y = np.arange(n) + 0.5
    exact = 4 * speed * y * (n - y) / n ** 2
    profile = np.moveaxis(lattice.observe()[0][..., flow], axis, 0)[1:-1, 0, 0]
    drag = lattice.run(10, sample=10, on=(1,))[0][0, 0, flow]
    return float(np.linalg.norm(profile - exact) / np.linalg.norm(exact)), float(drag / (force[flow] * n * 16))


def _channel(n, seam, viscosity, speed, length):
    """(grids with the parabola as their state, its exact values, force) between plates n cells apart."""
    force = 8 * viscosity * speed / n ** 2
    labels = np.zeros((length, 4, n + 2), np.uint8)
    labels[:, :, [0, -1]] = 1
    lattice = Lattice(labels, viscosity, force=(force, 0, 0))
    if seam:
        shape, seat = ((2 * length, 8, n + 2), 0) if seam == "along" else ((length // 2 * 2, 8, 2 * n + 2), length // 4)
        labels = np.zeros(shape, np.uint8)
        labels[:, :, 0] = 1
        if seam == "across":
            labels[:, :, -1] = 1
        faces = BOX[:4] + ("wall", "seam") if seam == "along" else ("seam", "seam", *BOX[:2], "wall", "wall")
        lattice = NestedLattice(labels, lattice, (seat, 0, 1), (Wall(),), faces)
    exact = []
    for grid, cell in zip(lattice.grids, (1.0, 0.5)):
        z = (np.arange(grid.shape[2]) - 0.5) * cell
        exact.append(np.where(grid.labels > 0, 0.0, 4 * speed * z * (n - z) / n ** 2))
    return lattice, exact, force


def nested_channel(n, seam, reynolds=20.0, speed_at_16=0.05):
    """Velocity error in each grid of a channel started from rest, fine along one plate or across."""
    speed = speed_at_16 * 16 / n
    lattice, exact, _ = _channel(n, seam, speed * n / reynolds, speed, 12)
    lattice.run(int(1.2 * n * reynolds / speed) * lattice.stride, sample=50 * lattice.stride)
    return [float(np.linalg.norm((g.observe()[0][..., 0] - e)[g.stepped]) / np.linalg.norm(e[g.stepped]))
            for g, e in zip(lattice.grids, exact)]


def nested_flow_rate(viscosity, n=16, speed=0.05):
    """Flow through a channel with two seams across it over the exact flow: 1 if seams add no force."""
    lattice, exact, _ = _channel(n, "across", viscosity, speed, 40)
    for grid, u in zip(lattice.grids, exact):
        grid.set_state(np.stack([u, 0 * u, 0 * u], axis=-1))
    lattice.run(int(0.2 * n * n / viscosity) * lattice.stride, sample=50 * lattice.stride)
    return float(lattice.grids[0].observe()[0][2, 1, :, 0].sum() / exact[0][2, 1].sum())


def nested_pulse(width=8.0, height=1e-3):
    """(largest echo / height, relative change of mass) of a plane sound pulse sent through a finer slab."""
    outer = Lattice(np.zeros((400, 4, 4)), 1e-4, ())
    lattice = NestedLattice(np.zeros((120, 8, 8)), outer, (200, 0, 0), (), ("seam", "seam", *BOX[:4]))
    pulse = height * np.exp(-((np.arange(400) + 0.5 - 100) / width) ** 2)[:, None, None] * np.ones(outer.shape)
    outer.set_state(np.stack([pulse * 3 ** -0.5, 0 * pulse, 0 * pulse], axis=-1), pulse)
    lattice.run(int(250 * 3 ** 0.5) * lattice.stride, sample=lattice.stride)
    (_, wide), (_, fine) = (grid.observe() for grid in lattice.grids)
    share = outer.stepped.astype(float)
    share[[200, 258]] = 0.5                         # the fine cells begin half way through these
    mass = (wide * share).sum() + fine[2:-2].sum(dtype=float) / 8
    return float(np.abs(wide[:195]).max() / height), float(mass / pulse.sum() - 1)


def annulus(radius, viscosity=0.1):
    """Torque on a cylinder spinning inside a fixed one (2.5 times wider) over its exact value."""
    outer = 2.5 * radius
    n = int(2 * outer) + 4
    centre = (n - 1) / 2
    x, _, z = np.indices((n, 2, n))
    r = np.hypot(x - centre, z - centre)
    labels = np.where(r <= radius, 1, np.where(r >= outer, 2, 0))
    spin = 0.03 / radius
    lattice = Lattice(labels, viscosity, (Wall(rotation=(0, spin, 0), centre=(centre, 0, centre)), Wall()))
    lattice.run(int(outer ** 2 / viscosity))
    moment = lattice.run(20, sample=20, on=(1, 2), about=(centre, 0, centre))[1][0, :, 1]
    exact = 4 * np.pi * viscosity * spin * radius ** 2 * outer ** 2 / (outer ** 2 - radius ** 2) * 2
    return float(-moment[0] / exact), float(moment[1] / exact)


def sphere(reynolds, cells, coarsen=3, margins=(3, 5, 3, 3), lengths=30, warm_up=15, **settings):
    """Reading for a sphere of unit diameter; divide drag_area by pi / 4 for Cd."""
    cell = 1 / (cells * coarsen)
    tunnel = WindTunnel(shapes.sphere(1.0, cell), cell, coarsen, speed=1, density=1, road=False,
                        reynolds=reynolds, margins=margins, **{"lattice_speed": 0.08, **settings})
    return tunnel, tunnel.run(lengths, warm_up)


def nested_sphere(reynolds, cells, grids=3, coarsen=3, margins=(3, 5, 3, 3), lengths=30, warm_up=15, **settings):
    """`sphere` with fine cells only near it. With 4 grids the wraps are closer, for finer cells."""
    cell = 1 / (cells * coarsen)
    wraps = {2: ((0.4, 1.0, 0.4, 0.4),), 3: ((0.4, 1.0, 0.4, 0.4), (1.0, 2.5, 1.0, 1.0)),
             4: ((0.25, 0.8, 0.25, 0.25), (0.6, 1.8, 0.6, 0.6), (1.5, 4.0, 1.5, 1.5))}[grids]
    tunnel = NestedTunnel(shapes.sphere(1.0, cell), cell, coarsen, speed=1, density=1, road=False, reynolds=reynolds,
                          margins=margins, wraps=wraps, **{"lattice_speed": 0.08, **settings})
    return tunnel, tunnel.run(lengths, warm_up)


def cube(cells, reynolds=1e4, margins=(3, 5, 3, 3), lengths=30, warm_up=12, **settings):
    tunnel = WindTunnel(shapes.box((1, 1, 1), 1 / cells), 1 / cells, speed=1, density=1, road=False,
                        reynolds=reynolds, margins=margins, **settings)
    return tunnel, tunnel.run(lengths, warm_up)


def ahmed(cells, lengths=16, warm_up=7, coarsen=3, margins=(0.8, 1.5, 0.77, 1.18), cavity=0.0, **settings):
    """The 261 mm body of arXiv:2504.01231 at 13.6 m/s in a tunnel of the same section (0.4 x 0.5 m).

    Not given there and assumed here: nose radius (Ahmed's own proportion), positions of the
    legs, floor boundary layer (a fixed floor from the inlet on).
    """
    length = 0.261
    cell = length / (cells * coarsen)
    body = shapes.ahmed(length, cell, clearance=0.020 / length, leg=0.008 / length, cavity=cavity)
    tunnel = WindTunnel(body, cell, coarsen, speed=13.6, reynolds=65000 * 1044 / 288, moving_road=False,
                        margins=margins, **settings)
    return tunnel, tunnel.run(lengths, warm_up)


def nested_ahmed(cells, cavity=0.0, coarsen=3, lengths=16, warm_up=7, **settings):
    """The same car and tunnel with `cells` along the body only near it. 261 cells are 1 mm."""
    length = 0.261
    cell = length / (cells * coarsen)
    body = shapes.ahmed(length, cell, clearance=0.020 / length, leg=0.008 / length, cavity=cavity)
    tunnel = NestedTunnel(body, cell, coarsen, speed=13.6, reynolds=65000 * 1044 / 288, moving_road=False,
                          **{"margins": (0.8, 1.5, 0.77, 1.18), "half_storage": True, **settings})
    return tunnel, tunnel.run(lengths, warm_up)


def square_back(cell, yaw_deg, coarsen=2, lengths=16, warm_up=7, **settings):
    """The 560 x 180 x 200 mm body of doi:10.1017/jfm.2022.382 at 16 m/s, 20 mm over a fixed floor on four 15 mm legs.

    Its forces are along and across the body, as in `Reading.force`. Assumed: where the legs stand and the
    floor's boundary layer. The section of the tunnel is theirs, but the sides are open.
    """
    length = 0.560
    body = shapes.ahmed(length, cell / coarsen, 0.020 / length, 0.015 / length, section=(180 / 560, 200 / 560, 70 / 560))
    tunnel = NestedTunnel(body, cell / coarsen, coarsen, speed=16.0, yaw_deg=yaw_deg, moving_road=False,
                          **{"margins": (0.8, 1.5, 0.91, 0.68), "half_storage": True, **settings})
    return tunnel, tunnel.run(lengths, warm_up)


def blown_ahmed(cells, flow, lengths=16, **settings):
    """`nested_ahmed` that blows air out of a tenth of its base at `flow` times U w h m3/s. The nozzle is round, theirs square.

    Returns (tunnel, reading, drag coefficient, base drag coefficient), the nozzle's place counted as wall.
    """
    length, area = 0.261, 0.09725 * 0.072
    nozzle = shapes.Jet(length, 0.09725 / 2, 0.020 + 0.072 / 2, (0.1 * area / np.pi) ** 0.5, 0.2 * area * (flow / 0.1) ** 2)
    tunnel, r = nested_ahmed(cells, lengths=lengths, jet=nozzle, **settings)
    base = r.load[r.points[:, 0] > length - 0.75 * tunnel.cell, 0].sum() - r.part_force[-2:, 0].sum()
    base /= 0.5 * tunnel.density * tunnel.speed ** 2
    return tunnel, r, (r.drag_area + r.end_area) / area, (base + r.end_area) / area


def base_jet(cells, momentum, lattice_speed, lengths=6, warm_up=2.5, coarsen=2):
    """(jet momentum over q S as it came out, base drag coefficient, mean base pressure) of Craven's cylinder.

    102 mm wide, 19 mm jet from the middle of its flat base, 36.6 m/s, tunnel of 9 widths. Its nose and length are
    assumed (an ellipsoid, 3.5 widths in all). The ring of 2.6 cells round the jet is left out, and pressures count
    from the one ahead of the body, because at a low lattice speed the outlet lifts all of them.
    """
    wide = 0.1016
    cell, length = wide / cells / coarsen, 3.5 * wide
    x, count = (np.arange(int(round(length / cell))) + 0.5) * cell, 2 * int(np.ceil(0.5 * wide / cell))
    y = (np.arange(count) + 0.5 - count / 2) * cell
    radius = 0.5 * wide * np.sqrt(np.clip(1 - np.clip(1 - x / wide, 0, 1) ** 2, 0, 1))
    solid = np.hypot(*np.meshgrid(y, y, indexing="ij"))[None] <= radius[:, None, None]
    area, middle, nozzle = np.pi * wide ** 2 / 4, count * cell / 2, 0.1875 * wide / 2
    blown = shapes.Jet(len(x) * cell, middle, middle, nozzle, max(momentum, 1e-9) * area, face=nozzle + 2.6 * cell * coarsen)

    def room(ahead, behind, side):
        return tuple(np.array([ahead, behind, side, side]) * wide / length)
    tunnel = NestedTunnel(solid, cell, coarsen, speed=36.6, road=False, jet=blown, lattice_speed=lattice_speed,
                          wraps=(room(0.2, 1.6, 0.3), room(0.8, 4, 1.0), room(2, 7, 2.2)), margins=room(4, 12, 4))
    r = tunnel.run(lengths, warm_up)
    outer, step = tunnel.lattice.grids[0], tunnel.cell
    ahead = outer.observe((3, 2, 2, 5, outer.shape[1] - 2, outer.shape[2] - 2))[1].mean() / 3 / (0.5 * lattice_speed ** 2)
    away = np.hypot(r.points[:, 1] - middle, r.points[:, 2] - middle)
    base = (np.abs(r.points[:, 0] - len(x) * cell) < 0.75 * step) & (away > blown.face)
    straight = base & (np.abs(r.points[:, 1:] / step % 1 - 0.5) < 0.1).all(axis=1)
    pressure = -r.load[base, 0].sum() / (straight.sum() * step ** 2) / (0.5 * tunnel.density * tunnel.speed ** 2) - ahead
    return r.thrust_area / area, -pressure * (1 - 0.1875 ** 2), pressure


def plate(cells, area_ratio=69.5, coarsen=2, box=1.0, lattice_speed=0.04):
    """(share of the thrust that a round plate is pulled back with, its error) by a jet from its middle into still air.

    The nozzle is 12 mm and `cells` cells wide and blows 100 m/s; the plate is a quarter of that thick. The jet
    runs for 160 nozzle widths over its speed and the last 100 are averaged.
    """
    wide, cell = 0.012, 0.012 / cells / coarsen
    count, deep = 2 * int(np.ceil(wide * area_ratio ** 0.5 / cell / 2)), int(round(wide / 4 / cell))
    y, z = np.meshgrid(*[(np.arange(count) + 0.5) * cell - count * cell / 2] * 2, indexing="ij")
    disc = np.hypot(y, z) <= wide * area_ratio ** 0.5 / 2
    middle = count * cell / 2
    nozzle = shapes.Jet(deep * cell, middle, middle, wide / 2, 2 * np.pi * wide ** 2 / 4 * 5.0 ** 2, face=wide / 2 + 2.6 * cell * coarsen)

    def room(ahead, behind, side):
        return tuple(np.array([ahead, behind, side, side]) * wide / (deep * cell))
    tunnel = NestedTunnel(np.repeat(disc[None], deep, 0), cell, coarsen, speed=20.0, road=False, still=True, jet=nozzle, lattice_speed=lattice_speed,
                          wraps=(room(1.5, 14, 1.5), room(6, 30, 6), room(14, 50, 14)), margins=room(30 * box, 90 * box, 30 * box))
    unit = wide / (deep * cell) / 5.0           # the plate's thickness is the tunnel's length
    r = tunnel.run(160 * unit, 60 * unit)
    return (r.drag_area + r.end_area) / r.thrust_area, r.drag_area_error / r.thrust_area


def jet_car(cell, area_cm2, width_mm, lattice_speed, coarsen=2, lengths=24, warm_up=4, **settings):
    """Your car blowing at C = `area_cm2` (cfd/jet.py): (tunnel, reading, CdA in cm2 with the cartridge's end counted as wall).

    Three things that a run without a jet does not need. The tunnel is wider, for the air that the jet draws in.
    The end is counted at the pressure of the body's rear face, because the wall beside the nozzle feels the
    lattice's thick jet edge. And drag moves with the lattice speed, 13 % from 0.1 to 0.01 on 2 mm cells, so
    compare only runs with the same one. Average over 20 lengths or more: starting after 3 instead of 4 and
    keeping 5 read the drag without a jet 0.6 cm2 too high.
    """
    geometry = own_car()
    voxels, wheels = geometry.flow_grid(cell / coarsen)
    axle, middle, height = wheels[0]["x"], 0.5 * voxels.solid.shape[1] * voxels.cell, float(geometry.chamber.closed[2])
    nozzle = shapes.Jet(axle + float(geometry.chamber.cartridge_end[0]), middle, height, 0.5e-3 * width_mm, 1e-4 * area_cm2, face=11e-3)
    tunnel = NestedTunnel(voxels.solid, voxels.cell, coarsen, wheels=[shapes.Wheel(**w) for w in wheels], jet=nozzle, lattice_speed=lattice_speed,
                          **{"wraps": ((0.08, 0.35, 0.1, 0.1), (0.25, 0.9, 0.3, 0.3), (0.8, 2.0, 0.8, 0.8)), "margins": (1.6, 4.0, 1.8, 1.8), **settings})
    r = tunnel.run(lengths, warm_up)
    x, y, z = r.points.T
    rim = geometry.chamber.diameter / 2 + 3e-3               # the ring of body round the cartridge, 3 mm wide by the rules
    rear = (np.abs(x - axle - geometry.chamber.opening[0]) < 0.75 * cell) & (np.hypot(y - middle, z - height) < rim)
    straight = rear & (np.abs(y / cell % 1 - 0.5) < 0.1) & (np.abs(z / cell % 1 - 0.5) < 0.1)      # one link per cell of the face
    pressure = r.load[rear, 0].sum() / (straight.sum() * cell ** 2) / (0.5 * tunnel.density * tunnel.speed ** 2)
    return tunnel, r, 1e4 * (r.drag_area + pressure * tunnel.end)


def car_run(cell, coarsen=2, lengths=16, warm_up=7, turning=0.0, **settings):
    """Your car (geometry/own.py) with a cartridge in it, at 20 m/s on a moving road.

    Moments are about the middle of the road, yaw.ABOUT_MM behind the front axle. `turning` bends the car (yaw.bent).
    """
    geometry = own_car()
    voxels, wheels = geometry.flow_grid(cell / coarsen)
    solid, wheels = voxels.solid, [shapes.Wheel(**w) for w in wheels]
    about = wheels[0].x + 1e-3 * yaw.ABOUT_MM
    if turning:
        solid, wheels = yaw.bent(solid, voxels.cell, wheels, turning, about)
    tunnel = NestedTunnel(solid, voxels.cell, coarsen, wheels=wheels, **{"half_storage": True, **settings})
    return tunnel, tunnel.run(lengths, warm_up, (about, 0.5 * solid.shape[1] * voxels.cell, 0.0))


def wheel(cells, rolling, reynolds=5.3e5, coarsen=3, lengths=20, warm_up=8, nested=False, **settings):
    """A plain disc 0.46 diameters wide on the road, Reynolds number on its diameter."""
    cell, width = 1 / (cells * coarsen), 0.46
    disc = shapes.Wheel(0.5, width / 2, 0.5, 0.5, width)
    x, y, z = np.meshgrid(*[(np.arange(int(round(s / cell))) + 0.5) * cell for s in (1, width, 1)],
                          indexing="ij", sparse=True)
    if nested:
        settings = {"wraps": ((0.25, 1.0, 0.25, 0.25), (0.8, 2.5, 0.8, 0.8)), **settings}
    tunnel = (NestedTunnel if nested else WindTunnel)(
        disc.mask(x, y, z), cell, coarsen, speed=1, density=1, reynolds=reynolds, wheels=(disc,), moving_road=rolling,
        margins=(3, 5, 2.5, 3), **settings)
    return tunnel, tunnel.run(lengths, warm_up)


CARS = {
    "block": {},
    "wedge nose": {"nose_drop": 1.0},
    "tapered tail": {"tail": 1.0},
    "no wheels": {"wheels": False},
    "wide body": {"width": 0.056},
}


def car(name, cells=80, coarsen=4, lengths=20, warm_up=8, **settings):
    """One of the original block cars of shapes.block_car at 20 m/s on a moving road."""
    cell = 0.200 / (cells * coarsen)
    body, wheels = shapes.block_car(cell, **CARS[name])
    tunnel = WindTunnel(body, cell, coarsen, wheels=wheels, **settings)
    return tunnel, tunnel.run(lengths, warm_up)


def speed(half_storage, size=(224, 160, 160)):
    """(updates per second of GPU time, bytes of GPU memory per cell) in open air."""
    lattice = Lattice(np.zeros(size), 1e-3, half_storage=half_storage)
    lattice.set_state(np.array([0.05, 0.0, 0.0]))
    lattice.run(20)
    steps = 100
    seconds = lattice.run(steps)[2]
    return steps * np.prod(size) / seconds, (lattice.populations_bytes + np.prod(size)) / np.prod(size)


def _row(name, tunnel, reading, area, started):
    cells = sum(np.prod(grid.shape) for grid in tunnel.lattice.grids) / 1e6
    print(f"{name:42s} {len(tunnel.lattice.grids)} grids, {cells:5.1f} M cells  blockage {tunnel.blockage:.3f}  "
          f"Cd {reading.drag_area / area:.3f} +- {reading.drag_area_error / area:.3f}  Cl {reading.lift_area / area:+.3f}  "
          f"{time.time() - started:.0f} s", flush=True)


# cell, width of the jet in mm, lattice speed, C asked for in cm2 (what comes out is a fifth to a third less)
JETS = ((2e-3, 12, 0.033, 100), (2e-3, 12, 0.0182, 330), (2e-3, 12, 0.0105, 1000), (2e-3, 16, 0.0243, 330),
        (1e-3, 12, 0.0162, 250), (1e-3, 8, 0.0162, 300))


def main(what):
    started = time.time()
    if what == "analytic":
        for label, case, sizes in (("Taylor-Green", taylor_green, (16, 32, 64)),
                                   ("Poiseuille", lambda n: poiseuille(n)[0], (8, 16, 32))):
            errors = [case(n) for n in sizes]
            print(label, sizes, ["%.2e" % e for e in errors],
                  "order", np.round(np.log2(np.divide(errors[:-1], errors[1:])), 2))
        print("annulus torque / exact", [np.round(annulus(r), 4).tolist() for r in (6.0, 12.0, 24.0)])
    elif what == "sphere":
        for reynolds, cells, settings in (
                (100, 10, {}), (100, 16, {}), (100, 24, {}),
                (100, 10, {"margins": (7, 10, 7, 7)}),      # twice as wide: the effect of the walls
                (300, 16, {}), (300, 24, {}), (1000, 16, {"lengths": 90, "warm_up": 30}),
                (1000, 24, {"lengths": 60, "warm_up": 20, "half_storage": True}), (1e4, 16, {}), (1e4, 24, {})):
            started = time.time()
            _row(f"sphere Re {reynolds:g}, {cells} cells", *sphere(reynolds, cells, **settings), np.pi / 4, started)
    elif what == "cube":
        for cells in (16, 24):
            started = time.time()
            _row(f"cube Re 1e4, {cells} cells", *cube(cells), 1.0, started)
    elif what == "ahmed":
        for cells in (50, 75):
            for cavity in (0.0, 0.33):
                started = time.time()
                _row(f"Ahmed {cells} cells, cavity {cavity}", *ahmed(cells, cavity=cavity, half_storage=True),
                     0.09725 * 0.072, started)
    elif what == "wheel":
        for cells in (15, 24):
            for rolling in (False, True):
                started = time.time()
                _row(f"{'rolling' if rolling else 'still'} wheel, {cells} cells", *wheel(cells, rolling, half_storage=True),
                     0.46, started)
    elif what == "cars":
        for cells in (60, 80, 100):
            for name in CARS:
                started = time.time()
                _row(f"{name}, {200 / cells:.2f} mm (CdA cm2)", *car(name, cells, half_storage=True), 1e-4, started)
    elif what == "storage":
        for half in (False, True):
            for reynolds, cells in ((100, 16), (1e4, 16)):
                started = time.time()
                _row(f"sphere Re {reynolds:g}, half {half}", *sphere(reynolds, cells, half_storage=half), np.pi / 4, started)
    elif what == "seams":
        print("vortex, 32 and 64 cells, error in each of 3 grids", *(np.round(nested_vortex(n, 3), 5) for n in (32, 64)))
        for seam in ("along", "across"):
            print(f"channel, seam {seam}, 8, 16 and 32 cells", *(np.round(nested_channel(n, seam), 5) for n in (8, 16, 32)))
        print("flow through two seams / exact", [round(nested_flow_rate(v), 4) for v in (0.01, 0.005, 0.002)])
        print("sound pulse: echo %.1e, mass %+.1e" % nested_pulse())
    elif what == "nested-sphere":
        wide = {"grids": 4, "margins": (6, 10, 6, 6)}
        for reynolds, cells, settings in (
                (100, 16, {}), (100, 24, {}), (1000, 16, {"lengths": 90, "warm_up": 30}),
                (1000, 24, {"lengths": 60, "warm_up": 20}), (1e4, 16, {"lengths": 60}), (1e4, 24, {"lengths": 60}),
                (100, 48, wide), (1000, 48, {"lengths": 60, "warm_up": 25, **wide}),
                (1e4, 48, {"lengths": 50, "warm_up": 20, **wide})):
            started = time.time()
            _row(f"nested sphere Re {reynolds:g}, {cells} cells", *nested_sphere(reynolds, cells, **settings), np.pi / 4, started)
    elif what == "nested-ahmed":
        for cells in (75, 130, 261):
            for cavity in (0.0, 0.33):
                started = time.time()
                _row(f"nested Ahmed {261 / cells:.1f} mm, cavity {cavity}", *nested_ahmed(cells, cavity), 0.09725 * 0.072, started)
    elif what == "nested-wheel":
        for reynolds in (5.3e5, 3.7e4):
            for rolling in (False, True):
                started = time.time()
                _row(f"{'rolling' if rolling else 'still'} wheel, Re {reynolds:g}, 60 cells",
                     *wheel(60, rolling, reynolds, nested=True, half_storage=True), 0.46, started)
    elif what == "car":
        for cell in (2e-3, 1e-3):
            started = time.time()
            _row(f"your car, {cell * 1e3:g} mm (CdA cm2)", *car_run(cell), 1e-4, started)
    elif what == "yaw":
        for cell, angles in ((1.5e-3, (0, 3, -3, 6, -6)), (1e-3, (0, 3, -3, 6, -6))):
            rows = []
            for angle in angles:
                _, r = car_run(cell, yaw_deg=float(angle))
                rows.append((angle, 1e4 * r.drag_area, 1e4 * r.drag_area_error, 1e4 * r.side_area, 1e4 * r.side_area_error,
                             1e6 * r.yaw_volume, 1e6 * r.yaw_volume_error))
                print(f"{cell * 1e3:g} mm, ({', '.join(f'{value:.2f}' for value in rows[-1])}),", flush=True)
            turned = []
            for rate in (0.6, -0.6):
                r = car_run(cell, coarsen=4, turning=rate, yaw_deg=0.0)[1]
                turned.append((rate, 1e6 * r.yaw_volume, 1e6 * r.yaw_volume_error))
                print(f"{cell * 1e3:g} mm, bent, ({', '.join(f'{value:.2f}' for value in turned[-1])}),", flush=True)
            print("    yaw_damping_cm4 {:8.0f} +- {:.0f}".format(*yaw.damping(turned)))
            values, errors = yaw.fit(rows)
            for name in values:
                print(f"    {name:16s}{values[name]:8.2f} +- {errors[name]:.2f}")
    elif what == "nested-yaw":
        for cell in (4e-3, 2e-3):
            for angle in (0.0, -5.0):
                started = time.time()
                tunnel, r = square_back(cell, angle)
                area = 0.5 * tunnel.density * tunnel.speed ** 2 * 0.180 * 0.200
                _row(f"square back {cell * 1e3:g} mm, yaw {angle:g}, Cy {r.force[1] / area:+.3f} +- {r.force_error[1] / area:.3f}, Cx {r.force[0] / area:.3f}; along the path",
                     tunnel, r, 0.180 * 0.200, started)
    elif what == "base-jet":
        for momentum, speed in ((0.0, 0.0185), (10.0, 0.0185), (25.0, 0.0117)):
            print("cylinder with a jet from its base: momentum {:.1f} q S, base Cd {:.3f}".format(*base_jet(48, momentum, speed)[:2]), flush=True)
    elif what == "plate":
        for cells, box in ((8, 1.0), (8, 3.0), (12, 1.0)):
            print(f"nozzle {cells} cells wide, room x {box:g}: the jet pulls the plate back with {{:.4f}} +- {{:.4f}} of its thrust".format(*plate(cells, box=box)), flush=True)
    elif what == "blowing":
        for cells in (130, 261):
            for flow in (0.0, 0.0244):
                _, r, drag, base = blown_ahmed(cells, flow, 30 if cells < 200 else 16)
                print(f"Ahmed {261 / cells:.1f} mm, blowing {flow}: Cd {drag:.4f} +- {r.drag_area_error / 0.09725 / 0.072:.4f}, base {base:.4f}", flush=True)
    elif what == "jet":
        for cell, width, speed, area in JETS:
            without = jet_car(cell, 0.0, width, speed)[2]
            _, r, drag = jet_car(cell, area, width, speed)
            print(f"{cell * 1e3:g} mm, jet {width} mm wide, C {1e4 * r.thrust_area:.0f} cm2: CdA {without:.2f} -> {drag:.2f} +- {1e4 * r.drag_area_error:.2f}", flush=True)
    elif what == "speed":
        for half in (False, True):
            rate, memory = speed(half)
            print(f"half storage {half}: {rate / 1e6:.0f} million updates/s, {memory:.0f} bytes per cell")
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "")
