# © 2026 Ermis Tatsis. All rights reserved.
"""The checks behind the claims in docs/ideas/cfd.md. Run one with

    python -m sim4stem.cfd.validation analytic | sphere | cube | ahmed | wheel | cars | storage | speed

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

from . import shapes
from .lattice import Lattice, Wall
from .tunnel import WindTunnel

BOX = ("periodic",) * 6


def taylor_green(n, reynolds=50.0, speed_at_16=0.08):
    """Relative velocity error of a decaying vortex after one e-folding; speed falls as 1/n."""
    speed, k = speed_at_16 * 16 / n, 2 * np.pi / n
    viscosity = speed * n / reynolds
    x, _, z = np.indices((n, 4, n)) * k
    velocity = speed * np.stack([-np.cos(x) * np.sin(z), 0 * x, np.sin(x) * np.cos(z)], axis=-1)
    lattice = Lattice(np.zeros((n, 4, n)), viscosity)
    lattice.set_state(velocity, -0.75 * speed ** 2 * (np.cos(2 * x) + np.cos(2 * z)))
    steps = int(round(1 / (2 * viscosity * k * k)))
    lattice.run(steps)
    exact = velocity * np.exp(-2 * viscosity * k * k * steps)
    return float(np.linalg.norm(lattice.observe()[0] - exact) / np.linalg.norm(exact))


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


def wheel(cells, rolling, coarsen=3, lengths=20, warm_up=8, **settings):
    """A plain disc 0.46 diameters wide on the road, at Re 530 000 on its diameter."""
    cell, width = 1 / (cells * coarsen), 0.46
    disc = shapes.Wheel(0.5, width / 2, 0.5, 0.5, width)
    x, y, z = np.meshgrid(*[(np.arange(int(round(s / cell))) + 0.5) * cell for s in (1, width, 1)],
                          indexing="ij", sparse=True)
    tunnel = WindTunnel(disc.mask(x, y, z), cell, coarsen, speed=1, density=1, reynolds=5.3e5, wheels=(disc,),
                        moving_road=rolling, margins=(3, 5, 2.5, 3), **settings)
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
    print(f"{name:34s} grid {'x'.join(map(str, tunnel.lattice.shape)):>13s}  blockage {tunnel.blockage:.3f}  "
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
    elif what == "speed":
        for half in (False, True):
            rate, memory = speed(half)
            print(f"half storage {half}: {rate / 1e6:.0f} million updates/s, {memory:.0f} bytes per cell")
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "")
