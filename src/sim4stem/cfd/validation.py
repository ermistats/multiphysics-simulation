# © 2026 Ermis Tatsis. All rights reserved.
"""The checks behind the claims in docs/ideas/cfd.md. Run one with

    python -m sim4stem.cfd.validation analytic | sphere | cube | ahmed | wheel | cars | storage | speed
    python -m sim4stem.cfd.validation seams | nested-sphere | nested-ahmed | nested-wheel | test-car

Published values used (what was opened to read them is listed in docs/ideas/cfd.md):
    sphere Re 100, 300   Cd 1.084-1.10, 0.655-0.683   table 5 of arXiv:1604.01814 (its own and six other studies)
    sphere Re 1000       Cd 0.471-0.478               table 6 of arXiv:2612.00777
    sphere Re 3700-5000  Cd 0.38-0.40                 table 7 of arXiv:2612.00777
    cube, face on        Cd 1.05 for Re 1e4-1e6       MIT OpenCourseWare 16.01, table of 3D bodies
    Ahmed body, 261 mm   Cx 0.412 at Re_height 65 000, on four 8 mm legs, 20 mm clear   arXiv:2504.01231
    hollow base          -9.5 % drag for a depth of 0.33 heights   Lucas et al., J. Fluid Mech. (2017)
"""

import sys
import time

import numpy as np

from ..geometry import testcar
from ..geometry.car import analyse
from . import shapes
from .lattice import Lattice, Wall
from .nested import NestedLattice, NestedTunnel
from .tunnel import WindTunnel

BOX = ("periodic",) * 6


def taylor_green(n, reynolds=50.0, speed_at_16=0.08):
    """Relative velocity error of a decaying vortex after one e-folding; speed falls as 1/n."""
    return nested_vortex(n, 1, reynolds, speed_at_16)[0]


def nested_vortex(n, grids=2, reynolds=50.0, speed_at_16=0.08):
    """The same in a box whose middle half holds a finer grid, and so on inwards: one error per grid."""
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
    lattice.run(steps * lattice.stride, sample=50 * lattice.stride)
    decay, errors = np.exp(-2 * viscosity * k * k * steps), []
    for place in zip(lattice.grids, origins, cells):
        exact, own = field(*place)[0] * decay, place[0].stepped
        errors.append(float(np.linalg.norm((place[0].observe()[0] - exact)[own]) / np.linalg.norm(exact[own])))
    return errors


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


def test_car(cell, coarsen=2, lengths=16, warm_up=7, shape=None, **settings):
    """The plain car of geometry/testcar.py with a cartridge in it, at 20 m/s on a moving road."""
    geometry = analyse(testcar.build(shape or testcar.Shape()).mesh, unit="m")
    voxels, wheels = geometry.flow_grid(cell / coarsen)
    tunnel = NestedTunnel(voxels.solid, cell / coarsen, coarsen, wheels=[shapes.Wheel(**w) for w in wheels],
                          **{"half_storage": True, **settings})
    return tunnel, tunnel.run(lengths, warm_up)


test_car.__test__ = False           # not a pytest case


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
    elif what == "test-car":
        for cell in (2e-3, 1e-3):
            started = time.time()
            _row(f"test car, {cell * 1e3:g} mm (CdA cm2)", *test_car(cell), 1e-4, started)
    elif what == "speed":
        for half in (False, True):
            rate, memory = speed(half)
            print(f"half storage {half}: {rate / 1e6:.0f} million updates/s, {memory:.0f} bytes per cell")
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "")
