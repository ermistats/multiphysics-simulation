# © 2026 Ermis Tatsis. All rights reserved.
"""The air on a car whose nose points off its path, as mechanics/body.py wants it.

    across the path     S = q (A_s psi + b r / v)   to the side the nose is on; the second part to the inside of a turn
    yaw moment          N = q (V psi - W r / v)     turns the nose further when V > 0, resists the turning when W > 0
    along the path      D = q CdA (1 + k psi^2)     q = rho v^2 / 2, psi in radians, r the rate of turning to the left

All of it belongs to one point on the centre line, `ABOUT_MM` behind the front axle: psi is the angle between the nose
and the path of that point. The centre of mass is 33 to 39 mm further back and has another path when the car turns, so
body.py takes the angle and the speed at the point, and carries the force across the car from there:

    N' = N + d (S cos psi + D sin psi)              about a point d further back; a turned car's drag pushes across it too

The tunnel has no turning air, so the car is bent instead: a parabola gives every station in straight air the angle
that it has while the straight car turns, psi - r l / v at l ahead of the point.

Left out:
    the pull of the air's own curved path on the body
    300 to 550 cm4 of W, 5 to 10 %: the bend also moves the drag of each part to the side, and the bent car reads that
    much too little resistance. It is a range because only the wheels turn with the bend, the rest is shifted slice by slice
    the discs in the wheels, which stand still on the car and were flown spinning

The real car flies in the fine tunnel (sparse.py), and there the car is turned, not the wind: walls stand where the
triangles are, so a turned car loses nothing to the cells, and the inlet, the road and the sides stay as they are
(`turned`). With 1 mm cells near the car these numbers are COARSE: its thin edges and the layer at its walls are not
resolved.

    python -m sim4stem.cfd.yaw 1 --angles 0 3 6 --rates 0.6         the flights, 1 mm cells
    python -m sim4stem.cfd.yaw                                      what that air costs in the race
"""

from dataclasses import astuple, dataclass, replace
import gc
import math
from pathlib import Path
import time
from types import SimpleNamespace

import numpy as np

from ..mechanics.body import Shape
from .surface import Body

ABOUT_MM = 75.0         # the point of the tunnel's moments; the loaded car's centre of mass is 39 mm further back, the empty car's 33
REACHED_DEG = 4.0       # the weaving car stays below this, so only flights up to it count
# Where the forces act, above the track. They go together: each alone moves the race the other way.
SIDE_HEIGHT_MM = 10.0   # rolling moment over side force of the flights below: 11.2 +- 1.2 at 3 degrees, 9.6 +- 0.3 at 6
DRAG_HEIGHT_MM = 17.0   # pressure and friction on the surface of the second fine flight; that map holds 14.2 of the 16.5 cm2

# The real car with 1 mm cells near it, 32 bits, 4 car lengths before the average and 7.5 to 9 in it. The errors are those of
# the time average alone; what the cells do is larger (docs/ideas/air-forces.md).
# (yaw deg, CdA and its error in cm2, side area and its error in cm2, yaw volume and its error in cm3)
READINGS = ((0, 19.49, 0.03, -0.06, 0.05, 1.0, 0.4),
            (3, 19.60, 0.03, 3.15, 0.08, 19.3, 0.7),
            (6, 20.70, 0.03, 6.34, 0.06, 33.3, 0.6))
# (r / v in 1/m, yaw volume and its error in cm3): straight, and bent for turning to the left
TURNING = ((0.0, 1.0, 0.4), (0.6, -31.4, 0.6))
# (the same, side area and its error in cm2)
TURNING_SIDE = ((0.0, -0.06, 0.05), (0.6, 1.67, 0.07))


def _line(x, y, error):
    """(constant, slope, their standard errors) of the weighted straight line. Where the points miss it, the errors grow with the misfit."""
    rows = np.column_stack([np.ones_like(x), x]) / error[:, None]
    cover = np.linalg.inv(rows.T @ rows)
    found = cover @ rows.T @ (y / error)
    misfit = ((y / error - rows @ found) ** 2).sum() / (len(x) - 2) if len(x) > 2 else 0.0
    return *found, *np.sqrt(np.diag(cover) * max(1.0, misfit))


def fit(readings):
    """({coefficient of Shape: value}, {the same: standard error}) by weighted least squares.

    Every column may have a constant of its own. For side force and moment it is what the tunnel shows at zero
    yaw and should not; it is returned as "side_zero_cm2" and "yaw_zero_cm3" and is not a coefficient.
    """
    psi, drag, drag_error, side, side_error, volume, volume_error = np.array(readings, float).T
    psi = np.radians(psi)
    a0, a2, a0_error, a2_error = _line(psi ** 2, drag, drag_error)
    s0, s1, s0_error, s1_error = _line(psi, side, side_error)
    v0, v1, v0_error, v1_error = _line(psi, volume, volume_error)
    values = {"side_area_cm2": s1, "yaw_volume_cm3": v1, "yaw_drag": a2 / a0, "side_zero_cm2": s0, "yaw_zero_cm3": v0}
    errors = {"side_area_cm2": s1_error, "yaw_volume_cm3": v1_error, "yaw_drag": math.hypot(a2_error, a2 / a0 * a0_error) / a0,
              "side_zero_cm2": s0_error, "yaw_zero_cm3": v0_error}
    return tuple({name: float(value) for name, value in found.items()} for found in (values, errors))


def damping(turning):
    """(W in cm4, its standard error) from the yaw volumes of the bent car."""
    _, slope, _, error = _line(*np.array(turning, float).T)
    return -100 * float(slope), 100 * float(error)


def side_of_turning(turning):
    """(b in cm3, its standard error) from the side areas of the bent car."""
    _, slope, _, error = _line(*np.array(turning, float).T)
    return 100 * float(slope), 100 * float(error)


def in_yaw(shape=Shape()):
    """This Shape with the air of our car on it, whatever car it is. It belongs with a drag at DRAG_HEIGHT_MM."""
    found = fit([row for row in READINGS if abs(row[0]) <= REACHED_DEG])[0]
    return replace(shape, yaw_about_mm=ABOUT_MM, side_height_mm=SIDE_HEIGHT_MM, yaw_damping_cm4=damping(TURNING)[0], turn_side_cm3=side_of_turning(TURNING_SIDE)[0],
                   **{name: found[name] for name in ("side_area_cm2", "yaw_volume_cm3", "yaw_drag")})


def bent(solid, cell, wheels, rate, about):
    """(mask, wheels) of the car bent for turning to the left at `rate` = r / v (1/m) about the station x = `about` (m).

    Each slice across the car moves aside by a whole number of cells, so take a mask 4 times finer than the lattice.
    """
    aside = np.rint(0.5 * rate * ((np.arange(len(solid)) + 0.5) * cell - about) ** 2 / cell).astype(int)
    room = -(-int(np.abs(aside).max()) // 4) * 4
    wide = np.pad(solid, ((0, 0), (room, room), (0, 0)))
    wide = np.stack([np.roll(piece, step, axis=0) for piece, step in zip(wide, aside)])
    return wide, [replace(wheel, y=wheel.y + room * cell + 0.5 * rate * (wheel.x - about) ** 2, toe=rate * (wheel.x - about),
                          width=wheel.width + 4 * cell) for wheel in wheels]


def turned(body, degrees=0.0, rate=0.0, about=1e-3 * ABOUT_MM):
    """The surface.Body of a car with its nose `degrees` to the left of its path, bent for turning to the left at `rate` = r / v (1/m).

    The tunnel's axes: x back, z up, so the car's left is -y. Each slice across the car moves aside, a wheel with the slice
    of its axle and then in its own plane, and all of it turns about the station x = `about`. A wheel rolls as fast as the
    road runs along it, and the patch under it goes with it.
    """
    angle, vertices = math.radians(degrees), np.array(body.mesh.vertices, float)

    def aside(x):
        return 0.5 * rate * (x - about) ** 2

    def onto(places, toe, x, y, dy):
        """Turn by `toe` about (x, y), move aside by dy, turn with the car about its middle."""
        c, s = np.cos(toe), np.sin(toe)
        a, b = places[..., 0] - x, places[..., 1] - y
        a, b = x + c * a - s * b - about, y + s * a + c * b + dy
        c, s = math.cos(angle), math.sin(angle)
        return np.stack([about + c * a - s * b, s * a + c * b, places[..., 2]], axis=-1)
    owner = np.zeros(len(vertices), int)
    owner[body.mesh.faces.ravel()] = np.repeat(body.mesh.labels, 3)
    out, parts = onto(vertices, 0.0, 0.0, 0.0, aside(vertices[:, 0])), []
    for k, part in enumerate(body.parts):
        if any(part.rotation):
            (x, y, _), toe, own = part.centre, rate * (part.centre[0] - about), owner == k
            out[own] = onto(vertices[own], toe, x, y, aside(x))
            whole = angle + toe
            axle = np.array([-math.sin(whole), math.cos(whole), 0.0]) * part.rotation[1] * math.cos(whole)
            part = replace(part, rotation=tuple(axle), centre=tuple(onto(np.array(part.centre), toe, x, y, aside(x))))
        parts.append(part)
    fills = [_Moved(fill, angle, rate, about) for fill in body.fills]
    return Body(replace(body.mesh, vertices=out), parts, fills, body.gap, body.least)


@dataclass(frozen=True)
class _Moved:
    """A Contact or Plug of the straight car, where `turned` has put it."""

    fill: object
    angle: float
    rate: float
    about: float

    @property
    def part(self):
        return self.fill.part

    def mask(self, x, y, z, gap):
        c, s, fill = math.cos(self.angle), math.sin(self.angle), self.fill
        x, y = self.about + c * (x - self.about) + s * y, c * y - s * (x - self.about)
        if hasattr(fill, "low"):                            # under a wheel, which stays as it is
            middle, toe = 0.5 * (fill.low + fill.high), self.rate * (fill.x - self.about)
            c, s = math.cos(toe), math.sin(toe)
            a, b = x - fill.x, y - middle - 0.5 * self.rate * (fill.x - self.about) ** 2
            x, y = fill.x + c * a + s * b, middle + c * b - s * a
        else:
            y = y - 0.5 * self.rate * (x - self.about) ** 2
        return fill.mask(x, y, z, gap)


def tunnel(body, cell, coarse=8e-3, **settings):
    """The SparseTunnel for a car from `turned`, with the room of sparse_checks.car_tunnel; moments about ABOUT_MM.

    The finest cells are a shell of 8 round the car; the wake behind it has cells twice as large, in boxes that are wide
    enough for 6 degrees and the same at every angle.
    """
    from .sparse import SparseTunnel
    from .sparse_checks import car_boxes
    room = np.array(body.bounds)
    room[1, 1] = max(0.047, np.abs(room[:, 1]).max())
    boxes = car_boxes(2 * cell, SimpleNamespace(bounds=room, length=body.length))
    levels = int(round(math.log2(coarse / cell))) + 1
    return SparseTunnel(body, cell, levels, about=(1e-3 * ABOUT_MM, 0.0, 0.0),
                        **{"half_storage": False, "shell": 8, "trail": 8, "boxes": boxes, "margins": (1.0, 2.8, 0.9, 1.0), **settings})


def averages(flown, lengths, batches=8):
    """(CdA along the path, its error, side area to the nose's side, error, yaw volume, error) of the last car lengths: cm2, cm3."""
    kept = flown.samples[-round(lengths / flown.sample_lengths):].sum(axis=1) * flown.coarse ** 2 / (0.5 * flown.lattice_speed ** 2)
    kept = kept[:, [0, 1, 8]] * (1e4, -1e4, 1e6 * flown.coarse)
    error = np.std([part.mean(axis=0) for part in np.array_split(kept, batches)], axis=0, ddof=1) / batches ** 0.5
    return tuple(float(v) for pair in zip(kept.mean(axis=0), error) for v in pair)


def along(flown, degrees, step=5e-3):
    """(stations ahead of the middle in m, force across the car on each over q in m2, to the nose's side): where the push arises."""
    skin, angle = flown.skin(), math.radians(degrees)
    x, y = skin.foot[:, 0] - 1e-3 * ABOUT_MM, skin.foot[:, 1]
    ahead = -(math.cos(angle) * x + math.sin(angle) * y)
    across = math.sin(angle) * skin.push[:, 0] - math.cos(angle) * skin.push[:, 1]
    edges = np.arange(-0.135, 0.1351, step)
    return 0.5 * (edges[1:] + edges[:-1]), np.histogram(ahead, edges, weights=across)[0]


def fly(cell, angles, rates=(), settle=4.0, averaged=9.0, folder=None):
    """Fly your car at these angles (deg), then bent at these rates (1/m); print each reading and keep it at once.

    What earlier flights with this cell have left in the file stays there. `folder` is out/ and the name of the folder
    that holds the car's file, if not given.
    """
    from ..geometry.own import own_car, own_file
    from .sparse_checks import balanced
    from .surface import car_body
    straight, file = car_body(own_car(), 20.0), Path(folder or Path("out") / own_file().parent.name) / f"yaw_{1e3 * cell:g}mm.npz"
    kept = dict(np.load(file)) if file.exists() else {}
    for degrees, rate in [(a, 0.0) for a in angles] + [(0.0, r) for r in rates]:
        started = time.time()
        flown = tunnel(turned(straight, degrees, rate), cell)
        print(f"{sum(v.fluid_cells for v in flown.lattice.levels) / 1e6:.2f} M cells, {flown.lattice.work * flown.strides_per_length:.2e} updates per length", flush=True)
        if averaged <= 0:
            continue
        flown.run(settle)
        flown.run(averaged, tally=True)
        found = averages(flown, averaged)
        kept[f"{degrees:g} {rate:g}"] = found
        kept[f"along {degrees:g} {rate:g}"] = np.array(along(flown, degrees))
        kept[f"samples {degrees:g} {rate:g}"] = flown.samples.astype(np.float32)        # [sample, part, 9], units of the lattice
        np.savez(file, **kept)
        print(f"nose {degrees:+g} deg, r / v {rate:+g} 1/m: CdA {found[0]:.2f} +- {found[1]:.2f} cm2, side {found[2]:+.2f} +- {found[3]:.2f} cm2, "
              f"moment {found[4]:+.1f} +- {found[5]:.1f} cm3; {flown.seconds:.0f} s of GPU, {time.time() - started:.0f} s in all", flush=True)
        print("  " + balanced(flown, flown.reading(averaged), 1e-4), flush=True)
        del flown
        gc.collect()
    return kept


WHERE = "where the drag acts"


def costs(starts=12):
    """(finish times without this air, {part of it: finish times}) of our car, one per crooked start.

    Every other layer of models/full.py is on. The starts are the three of mechanics/study.py and more that are as crooked.
    The drag acts at DRAG_HEIGHT_MM in every run. WHERE lets the plain drag act at its point along the car, where it pushes
    a turned car across; each other part is added to that one alone, and the last run has them all.
    """
    from ..cartridge.closures import STAND_FIT
    from ..cartridge.transient import TransientCartridge
    from ..mechanics import body, study
    from ..mechanics.lateral import Alignment
    from ..mechanics.resistance import TestedWheel
    from ..models.car import CAR, CHASSIS, LINE, SHAPE
    gas, random = TransientCartridge(moving_kg=CAR.loaded_kg + CAR.rotational_kg, **STAND_FIT), np.random.default_rng(1)
    spread = np.sqrt(np.mean([np.square(astuple(one)) for one in study.CREW], axis=0))
    crew = [*study.CREW, *(Alignment(*(spread * random.normal(size=len(spread)))) for _ in range(starts - len(study.CREW)))][:starts]
    chassis = CHASSIS.with_(drag_height_mm=DRAG_HEIGHT_MM)

    def race(shape):
        return np.array([body.race(CAR, gas, chassis=chassis, shape=shape, line=LINE, alignment=one, front=TestedWheel(), rear=TestedWheel()).finish_time
                         for one in crew])
    whole = in_yaw(SHAPE)
    placed = replace(SHAPE, yaw_about_mm=ABOUT_MM, side_height_mm=SIDE_HEIGHT_MM)
    parts = {"side force": "side_area_cm2", "moment": "yaw_volume_cm3", "extra drag": "yaw_drag", "resistance to turning": "yaw_damping_cm4",
             "side force of turning": "turn_side_cm3"}
    found = {WHERE: race(placed), **{label: race(replace(placed, **{name: getattr(whole, name)})) for label, name in parts.items()}}
    return race(SHAPE), {**found, "all together": race(whole)}


def main(argv=None):
    import argparse
    parser = argparse.ArgumentParser(description="Fly your car with its nose off its path, and bent as if it turned.")
    parser.add_argument("cell", type=float, nargs="?", help="mm; without it the race is run with and without this air")
    parser.add_argument("--angles", type=float, nargs="*", default=(0.0, 3.0, 6.0), help="degrees to the left of the path")
    parser.add_argument("--rates", type=float, nargs="*", default=(), help="yaw rate over speed, 1/m, to the left")
    parser.add_argument("--settle", type=float, default=4.0, help="car lengths of air before the average")
    parser.add_argument("--averaged", type=float, default=9.0, help="car lengths in it; 0 only says what a flight costs")
    given = parser.parse_args(argv)
    if given.cell is None:
        plain, found = costs()
        print(f"without this air {plain.mean():.4f} s, from {plain.min():.4f} to {plain.max():.4f} over {len(plain)} crooked starts")
        for label, times in found.items():
            lost = 1e3 * (times - (plain if label in (WHERE, "all together") else found[WHERE]))
            print(f"{label:24s}{lost.mean():+6.2f} ms ({lost.min():+.2f} to {lost.max():+.2f})")
        return
    fly(1e-3 * given.cell, given.angles, given.rates, given.settle, given.averaged)


if __name__ == "__main__":
    main()
