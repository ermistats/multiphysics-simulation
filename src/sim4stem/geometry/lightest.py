# © 2026 Ermis Tatsis. All rights reserved.
"""sim4stem lightest car.stl --density body=0.16 --density wheel=1 --density '*=0.527' --drag 0.404 --incline 2.25

The lightest body that the rules leave possible inside today's body, on a grid of cells.

    must stay   chamber wall: every cell within 3.0 mm of the chamber's side and closed end. T5.5's
                    text asks for it round the minimum depth, its figure draws it round the whole hole
                virtual cargo: the solid plate of T4.2, at the legal place where it shares most cells
                    with what stays anyway
                axle seats: every cell within `wall` of an axle
    lower bound sum of the cells of the union times the block's density. No body that holds these
                parts where this car has them weighs less
    same shape  the same, plus every cell within `wall` of the present outside
    worth       ms saved per gram taken out at (x, z). In the paper's race it is the same
                everywhere, k_m. The planar car with grip adds the shift of the balance (b, h):
                    k = k_m + (dt/db (x - b) + dt/dh (z - h)) / m
    seams       CAD files leave hairline cracks between faces. What is seen through them from d away is
                the part of the winding number that is not whole: w / (2 pi d) for a crack of width w,
                about 1/4 beside any real hole. It follows from the open edges alone, because a surface
                on the same edges changes it by whole numbers only. Cracks are accepted, holes are not

Without a file it is your own car, as weighed (models/car.py). pockets.py says what a cutter can reach.

The rules state one wall thickness only, 3.0 mm round the chamber. `wall` for axles and skin is
assumed. Nothing here knows about strength: UNKNOWN lists what a real body needs besides.
"""

import argparse
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from scipy.ndimage import binary_erosion, distance_transform_edt, label
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

from .. import plausible
from ..analysis import ensemble
from ..analysis.improve import MINIMUM_MASS_G
from ..analysis.sensitivity import sensitivities
from ..models import paper
from .car import analyse, engine_car, vehicle_chassis
from .design import paint
from .mesh import _edge_table
from .report import _pairs
from .rules import CARGO, cargo_spare
from .voxel import voxelise

CHAMBER_WALL = 3.0e-3       # m, T5.5
AXLE_RADIUS = 1.5e-3        # m, assumed where the file has no axles
HAIRLINE = 0.05e-3          # m, a tenth of a cell: a wider gap is a hole
NEAR = 0.25e-3              # m, from where the gaps are looked at
UNSURE = 0.01               # share of the volume that the seams may leave open
AIR, SPARE, CARGO_CELL, WALL_CELL, SEAT_CELL = range(5)

UNKNOWN = ("strength: bending of the foam, the 2 kg and 300 g halo tests (T4.4.5, T4.4.6), 300 g on each guide and wheel (T6.3, T7.13), the finish-line brake",
           "the halo with its pocket and the block under it (T4.4), tether guides (T6), wheel supports (T7.12): the file does not name them",
           "whether a cutter can reach the material: a closed hollow cannot be milled from one piece (T4.1)",
           "the drag of a new outside, and glue, screws and paint")


@dataclass(frozen=True)
class Zone:
    """Removable material in one part of the body."""

    place: str
    volume: float               # m3
    inside: float               # m3 of it deeper than the wall under today's outside
    centre: np.ndarray          # m
    worth: float | None = None  # ms saved per gram


@dataclass(frozen=True)
class Seams:
    """The edges at which a surface does not close."""

    edges: int
    length: float               # m, both sides of every crack
    width: float                # m, of the widest, as a crack
    volume: float               # m3 that they leave open, at most
    place: np.ndarray           # m, the widest
    across: float               # m, from end to end of the hole or crack there


@dataclass(frozen=True)
class Worth:
    """Time saved by taking out a gram, for this car."""

    finish_time: float          # s
    anywhere: float             # ms per g, paper's race
    turning: float              # ms per g of sum I / r^2
    back: float                 # ms per mm that the centre of mass goes to the rear; planar car, assumed grip
    up: float                   # ms per mm that it goes up
    mass: float                 # g
    centre: np.ndarray          # m
    notes: tuple = ()           # inputs that are possible but unusual

    def at(self, point):
        arm = 1e3 * (np.asarray(point) - self.centre)
        return self.anywhere + (self.back * arm[0] + self.up * arm[2]) / self.mass


@dataclass
class Lightest:
    kind: np.ndarray            # AIR, SPARE, CARGO_CELL, WALL_CELL or SEAT_CELL for each cell; a shared cell counts for the later one
    skin: np.ndarray            # cells within the wall of today's outside
    origin: np.ndarray
    cell: float
    wall: float
    cargo: tuple                # m: (front end, underside), and whether the narrow end is in front
    volume: float               # m3 of today's body, exact
    must_stay: float            # m3
    same_shape: float           # m3 that stays if today's outside also does
    joints: float               # m3 of the shortest bars, wall x wall, that join the parts to the one piece T4.1 asks for
    zones: list
    density: float | None       # kg/m3
    others: float | None        # kg of all other parts
    notes: list = field(default_factory=list)

    @property
    def body(self):
        """kg today."""
        return None if self.density is None else self.density * self.volume

    @property
    def least(self):
        """kg, lower bound of the body."""
        return None if self.density is None else self.density * self.must_stay

    @property
    def total(self):
        """kg of the whole car today, without a cartridge."""
        return None if self.body is None or self.others is None else self.body + self.others

    @property
    def useful(self):
        """kg that can go before the car needs ballast (T3.6)."""
        return None if self.total is None else min(max(self.total - MINIMUM_MASS_G * 1e-3, 0.0), self.body - self.least)


def lightest(geometry, wall=3e-3, cell=0.5e-3, worth=None):
    """Lightest for a CarGeometry. `wall` (m) is assumed: the least thickness round the axles and under the outside."""
    if not cell <= wall <= 15e-3:
        raise ValueError(f"A wall of {1e3 * wall:g} mm is not possible here. It is in millimetres, at least one cell ({1e3 * cell:g} mm) and at most 15.")
    body, chamber = next(b for b in geometry.bodies if b.role == "body"), geometry.chamber
    if chamber is None:
        raise ValueError("No cartridge chamber was found in this model, so what must stay round it is unknown.")
    cracks, notes = seams(body.mesh), []
    if cracks is not None:
        if cracks.width > HAIRLINE or cracks.volume > UNSURE * body.moments.volume:
            raise ValueError("The body's surface has holes, so its inside and its mass are unknown. The widest is {:.3g} mm across, at x {:.1f}, y {:.1f}, z {:.1f} mm. "
                             "Repair the file first.".format(1e3 * cracks.across, *1e3 * cracks.place))
        notes.append(f"The body's surface has {cracks.edges} open edges, {1e3 * cracks.length:.2g} mm in all: hairline seams, not holes. "
                     f"They leave at most {100 * cracks.volume / body.moments.volume:.1g} % of its volume open.")
    low, high = body.mesh.bounds
    before, half = int(np.ceil(-low[0] / cell)) + 1, int(np.ceil(max(high[1], -low[1]) / cell)) + 1
    origin = np.array([-before * cell, -half * cell, low[2] - cell])
    shape = (before + int(np.ceil(high[0] / cell)) + 1, 2 * half, int(np.ceil((high[2] - low[2]) / cell)) + 2)
    solid = voxelise(body.mesh, cell, origin, shape).solid
    x, y, z = (origin[k] + (np.arange(shape[k]) + 0.5) * cell for k in range(3))

    away, inside = _from_cylinder(x, y, z, chamber.closed, chamber.direction, chamber.depth, chamber.diameter / 2)
    void = inside & (away <= 0)
    chamber_wall = solid & inside & (away > 0) & (away <= CHAMBER_WALL)
    seats = np.zeros(shape, dtype=bool)
    for start, end, radius in _axles(geometry, notes):
        length = np.linalg.norm(end - start)
        gap = _from_cylinder(x, y, z, start, (end - start) / length, length, radius)[0]
        seats |= (gap > 0) & (gap <= wall)
    seats &= solid
    # Beside a part that touches the body there is no outside.
    outside = ~(solid | other_parts(geometry, cell, origin, shape) | void)
    skin = solid & (distance_transform_edt(~outside) * cell - cell / 2 < wall)

    spare = cargo_spare(solid[before:before + int(geometry.wheelbase / cell)], cell)
    if spare.max() < 0:
        raise ValueError(f"The virtual cargo does not fit in this body (T4.2): it is {-1e3 * spare.max():.1f} mm too narrow at the best place. "
                         "The lightest legal body is looked for inside today's body, so that must hold the cargo first.")
    fixed = chamber_wall | seats
    cargo, place = _best_cargo(solid, fixed, spare, before, cell)
    whole = fixed | skin
    must_stay, same_shape = fixed | cargo, whole | _best_cargo(solid, whole, spare, before, cell)[0]
    kind = np.where(solid, SPARE, AIR).astype(np.int8)
    for cells, value in ((cargo, CARGO_CELL), (chamber_wall, WALL_CELL), (seats, SEAT_CELL)):
        kind[cells] = value

    missing = float((inside & (away > 0) & (away <= CHAMBER_WALL) & ~solid).sum()) * cell ** 3
    if missing > 0.01 * float(chamber_wall.sum()) * cell ** 3:
        notes.append(f"{1e6 * missing:.2f} cm3 of the 3.0 mm round the chamber (T5.5) are not there today. A legal body needs them on top of the lower bound.")
    front, under = place[1] * cell, origin[2] + place[2] * cell
    others = [b.mass for b in geometry.bodies if b.role not in ("body", "cartridge")]
    return Lightest(kind, skin, origin, cell, wall, (front, under, bool(place[0] == 0)), body.moments.volume,
                    float(must_stay.sum()) * cell ** 3, float(same_shape.sum()) * cell ** 3, _joints(must_stay, cell) * wall ** 2,
                    _zones(solid & ~must_stay, skin, x, y, z, (front, under), chamber, cell, worth), body.density,
                    None if None in others else sum(others), notes)


def other_parts(geometry, cell, origin, shape):
    """The cells of everything else that does not turn. One part at a time: all of a detailed car at once needs gigabytes."""
    solid = np.zeros(shape, dtype=bool)
    for part in geometry.bodies:
        if part.role not in ("body", "cartridge", "wheel") and len(part.mesh.faces) > 10:         # smaller ones are splinters of the export
            solid |= voxelise(part.mesh, cell, origin, shape).solid
    return solid


def seams(mesh):
    """Seams of a mesh, or None if every edge is used as often in one direction as in the other."""
    edge, face, forward, low, high, _ = _edge_table(mesh.faces)
    first = np.unique(edge, return_index=True)[1]
    spare = np.bincount(edge, np.where(forward, 1, -1)).astype(np.int64)
    first, times = first[spare != 0], spare[spare != 0]
    if not len(first):
        return None
    a, b = np.where(times > 0, low[first], high[first]), np.where(times > 0, high[first], low[first])
    start, end = mesh.vertices[a], mesh.vertices[b]
    out = mesh.area_vectors[face[first]]
    flat = np.linalg.norm(out, axis=1) < 1e-20
    out[flat] = np.cross(end - start, (0.36, 0.48, 0.80))[flat]
    out /= np.linalg.norm(out, axis=1, keepdims=True)
    points = np.concatenate([start + t * (end - start) + side * NEAR * out for t in (1 / 6, 1 / 2, 5 / 6) for side in (1, -1)])
    part = np.abs(_fraction(points, start, end, np.abs(times))).reshape(6, -1).max(axis=0)
    lengths = np.linalg.norm(end - start, axis=1) * np.abs(times)
    group = connected_components(coo_matrix((np.ones(len(a)), (a, b)), shape=(len(mesh.vertices),) * 2), directed=False)[1][a]
    each = np.bincount(group, lengths)
    # No loop of length L needs more than L^2 / 4 pi to close it, and none that passed as a crack more than its length times HAIRLINE.
    open_area = np.minimum(each ** 2 / (4 * np.pi), each * HAIRLINE).sum()
    reach = np.linalg.norm(start - np.mean(mesh.bounds, axis=0), axis=1).max()          # moments() measures the volume from there
    worst = int(np.argmax(part))
    there = start[group == group[worst]]
    return Seams(len(first), float(lengths.sum()), float(2 * np.pi * NEAR * part[worst]), float(open_area * reach / 3), start[worst],
                 float(np.linalg.norm(np.ptp(there, axis=0))))


def _fraction(points, start, end, times, batch=2_000_000):
    """How far the winding number about each point is from a whole number: solid angles of a cone on the open edges."""
    tip = start.mean(axis=0) + (0.137e-3, 0.211e-3, 0.173e-3)       # off every plane that a car is drawn on
    found = []
    for some in np.array_split(points, len(points) * len(start) // batch + 1):
        a, b, c = (corner - some[:, None] for corner in (start[None], end[None], tip[None, None]))
        la, lb, lc = (np.linalg.norm(side, axis=2) for side in (a, b, c))
        top = (a * np.cross(b, c)).sum(axis=2)
        bottom = la * lb * lc + (a * b).sum(axis=2) * lc + (b * c).sum(axis=2) * la + (c * a).sum(axis=2) * lb
        winding = (np.arctan2(top, bottom) * times).sum(axis=1) / (2 * np.pi)
        found.append(winding - np.round(winding))
    return np.concatenate(found)


def _from_cylinder(x, y, z, start, direction, length, radius):
    """(distance of each cell from a solid cylinder, whether it lies before the cylinder's end)."""
    arms = np.meshgrid(x - start[0], y - start[1], z - start[2], indexing="ij", sparse=True)
    along = sum(d * arm for d, arm in zip(direction, arms))
    out = np.sqrt(np.maximum(sum(arm ** 2 for arm in arms) - along ** 2, 0)) - radius
    return np.hypot(np.maximum(out, 0), np.maximum(np.maximum(-along, along - length), 0)), along < length


def _axles(geometry, notes):
    """(one end, other end, radius) of every axle, from the axles in the file or between the wheels."""
    found = []
    for name in ("front", "rear"):
        wheels = [w for w in geometry.wheels if w.axle == name]
        drawn = [b for b in geometry.bodies if b.role == "axle" and abs(b.moments.centre[0] - wheels[0].centre[0]) < 5e-3]
        for b in drawn:
            low, high = b.mesh.bounds
            found.append((np.array([b.moments.centre[0], low[1], b.moments.centre[2]]), np.array([b.moments.centre[0], high[1], b.moments.centre[2]]),
                          (high[2] - low[2]) / 2))
        if not drawn:
            found.append((*(w.centre * (1, 0, 1) + (0, side * w.inner_face, 0) for w, side in zip(wheels, (-1, 1))), AXLE_RADIUS))
            notes.append(f"The file has no {name} axle. One of {2e3 * AXLE_RADIUS:g} mm from wheel to wheel was assumed.")
    return found


def _best_cargo(solid, stays, spare, before, cell):
    """(cells of the virtual cargo where it shares most with what stays, (narrow end, first cell along x, first cell up z))."""
    half = solid.shape[1] // 2
    shared = np.cumsum(stays[:, half:].astype(np.int32) + stays[:, half - 1::-1], axis=1)
    length, thick = (round(side / cell) for side in CARGO[:2])
    middle = (np.arange(length) + 0.5) / length
    best = None
    for turned in (0, 1):
        width = (CARGO[2] + (CARGO[3] - CARGO[2]) * (middle if turned == 0 else 1 - middle)) / 2
        cells = np.round(width / cell).astype(int)
        places = spare[turned].shape
        common = np.zeros(places, dtype=np.int64)
        for i, count in enumerate(cells):
            column = np.pad(np.cumsum(shared[before + i:before + i + places[0], count - 1], axis=1, dtype=np.int64), ((0, 0), (1, 0)))
            common += column[:, thick:] - column[:, :-thick]
        score = np.where(spare[turned] >= 0, common + np.clip(spare[turned], 0, 0.05), -1)      # the roomier of two equal places
        at = np.unravel_index(np.argmax(score), places)
        if best is None or score[at] > best[0]:
            best = score[at], (turned, int(at[0]), int(at[1])), cells
    _, (turned, front, under), cells = best
    cargo = np.zeros(solid.shape, dtype=bool)
    for i, count in enumerate(cells):
        cargo[before + front + i, half - count:half + count, under:under + thick] = True
    return cargo, (turned, front, under)


def _joints(kept, cell):
    """m, total length of the shortest straight bars that connect the separate pieces."""
    names, count = label(kept, np.ones((3, 3, 3)))
    names[binary_erosion(kept)] = 0         # their outer cells are enough
    pieces = [np.argwhere(names == k + 1) * cell for k in range(count)]
    joined, total = [0], 0.0
    trees = [cKDTree(piece) for piece in pieces]
    while len(joined) < count:
        gap, k = min((trees[j].query(pieces[k])[0].min(), k) for j in joined for k in range(count) if k not in joined)
        joined.append(k)
        total += gap - cell
    return total


def _zones(spare, skin, x, y, z, cargo, chamber, cell, worth):
    """The removable cells by place, the most valuable gram first."""
    i, j, k = np.nonzero(spare)
    at = np.stack([x[i], y[j], z[k]], axis=1)
    hidden = ~skin[i, j, k]
    wall_front = chamber.closed[0] - CHAMBER_WALL
    along = (at[:, 0] - chamber.closed[0]) / chamber.direction[0]
    axis = chamber.closed[2] + along * chamber.direction[2]
    reach = chamber.diameter / 2 + CHAMBER_WALL
    behind, cargo_end = at[:, 0] >= wall_front, cargo[0] + CARGO[0]
    over = (at[:, 0] >= cargo[0]) & (at[:, 0] < min(cargo_end, wall_front))
    places = ((~behind & (at[:, 0] < 0), "ahead of the front axle"), (~behind & (at[:, 0] >= 0) & (at[:, 0] < cargo[0]), "front axle to cargo"),
              (over & (at[:, 2] >= cargo[1] + CARGO[1]), "above the cargo"), (over & (at[:, 2] < cargo[1]), "below the cargo"),
              (over & (at[:, 2] >= cargo[1]) & (at[:, 2] < cargo[1] + CARGO[1]), "beside the cargo"),
              (~behind & (at[:, 0] >= cargo_end), "between cargo and chamber"),
              (behind & (at[:, 2] > axis + reach), "above the chamber"), (behind & (at[:, 2] < axis - reach), "below the chamber"),
              (behind & (np.abs(at[:, 2] - axis) <= reach), "beside the chamber"))
    zones = []
    for cells, name in places:
        if cells.any():
            centre = at[cells].mean(axis=0)
            zones.append(Zone(name, float(cells.sum()) * cell ** 3, float((cells & hidden).sum()) * cell ** 3, centre,
                              None if worth is None else worth.at(centre)))
    return sorted(zones, key=lambda zone: -zone.volume if worth is None else -zone.worth)


def worth(geometry, drag, incline):
    """Worth of a gram on this car, by the exact slopes of the paper's race and differences of the planar one."""
    from ..mechanics.study import GRIP, QUICK
    from ..mechanics.vehicle import race
    car = engine_car(geometry, drag, incline)
    unusual = plausible.check(vars(car))
    flat = ensemble.inputs(car)
    found = sensitivities(flat)
    radius = 0.5e-3 * car.wheel_diameter_mm
    chassis = vehicle_chassis(geometry)

    def slope(name):
        ends = [race(car, paper.cartridge(), chassis=chassis.with_(**{name: getattr(chassis, name) + step}), grip=GRIP, **QUICK).finish_time for step in (1, -1)]
        return 1e3 * (ends[0] - ends[1]) / 2
    return Worth(found.finish_time, 1e3 * found.slopes["mass_g"], 1e3 * found.slopes["wheel_inertia_g_cm2"] * 1e-3 * radius ** 2 / 4 * 1e7,
                 slope("body_com_behind_mm"), slope("body_com_height_mm"), car.mass_g, geometry.mass_properties[1], tuple(unusual))


def gained(geometry, drag, incline, grams):
    """ms saved in the paper's race by a car this much lighter."""
    flat = ensemble.inputs(engine_car(geometry, drag, incline))
    times = ensemble.race_many({**flat, "mass_g": np.array([flat["mass_g"], flat["mass_g"] - grams])})[0]
    return 1e3 * float(times[0] - times[1])


# --- the report ---------------------------------------------------------------------------

def describe(geometry, found, value=None, saving=None):
    """The bound as plain text."""
    weighs = found.density is not None
    rho = found.density or 0.0

    def line(name, volume, more=""):
        return f"{name:44s}{1e6 * volume:9.2f} cm3" + (f"{1e3 * rho * volume:9.2f} g" if weighs else "") + more
    cells = {kind: float((found.kind == kind).sum()) * found.cell ** 3 for kind in range(5)}
    front, under, narrow = found.cargo
    lines = [f"Body today, all in cells of {1e3 * found.cell:g} mm" + (f", block of {1e-3 * rho:.3g} g/cm3 (as given)" if weighs else ""), "",
             line("today", found.volume, f"   ({100 * (sum(list(cells.values())[1:]) / found.volume - 1):+.2f} % in cells)"),
             line("  chamber wall, 3.0 mm (T5.5)", cells[WALL_CELL]),
             line("  virtual cargo (T4.2)", cells[CARGO_CELL], f"   x {1e3 * front:.0f} to {1e3 * (front + CARGO[0]):.0f}, z {1e3 * under:.0f} to {1e3 * (under + CARGO[1]):.0f} mm, narrow end {'in front' if narrow else 'behind'}"),
             line(f"  axle seats, {1e3 * found.wall:g} mm (assumed)", cells[SEAT_CELL]),
             line("LOWER BOUND: only that", found.must_stay, f"   {100 * found.must_stay / found.volume:.0f} % of today"),
             line("  to join it to one piece (T4.1), about", found.joints, "   not in the bound"),
             line(f"lower bound with today's outside, {1e3 * found.wall:g} mm skin", found.same_shape, "   skin thickness assumed"), ""]
    if found.total is not None:
        least = found.others + found.least
        lines += [f"Whole car     {1e3 * found.total:.2f} g today: body {1e3 * found.body:.2f} g, other parts {1e3 * found.others:.2f} g, no cartridge",
                  f"              {1e3 * least:.2f} g with the lightest body; the rules ask for {MINIMUM_MASS_G:.1f} g (T3.6)"]
        if found.total < MINIMUM_MASS_G * 1e-3:
            lines.append(f"              It is already {MINIMUM_MASS_G - 1e3 * found.total:.2f} g under the minimum: a lighter body only needs more ballast.")
        elif least < MINIMUM_MASS_G * 1e-3:
            lines.append(f"              So only {1e3 * found.useful:.2f} g are worth taking out" + (f", {saving:.1f} ms" if saving is not None else "")
                         + f". The other {1e3 * (found.body - found.least - found.useful):.1f} g would come back as ballast.")
        else:
            lines.append(f"              All {1e3 * found.useful:.2f} g could go" + (f", {saving:.1f} ms" if saving is not None else "") + ", and the car would still be above the minimum.")
        lines.append("")
    else:
        lines += ["Whole car     unknown: give a density for every body, --density '*=1' for the rest", ""]
    lines.append(f"{'What can go' + (', best gram first' if value else ''):34s}{'cm3':>9s}{'g' if weighs else '':>9s}{'inside*':>9s}{'x mm':>8s}{'z mm':>7s}" + (f"{'ms per g':>10s}" if value else ""))
    for zone in found.zones:
        lines.append(f"{zone.place:34s}{1e6 * zone.volume:9.2f}" + (f"{1e3 * rho * zone.volume:9.2f}" if weighs else " " * 9)
                     + f"{100 * zone.inside / zone.volume:7.0f} %{1e3 * zone.centre[0]:8.0f}{1e3 * zone.centre[2]:7.0f}" + (f"{zone.worth:10.2f}" if value else ""))
    lines.append("* deeper than the skin: it can go without changing the outside, if a cutter gets there")
    if value:
        heaviest = max(geometry.wheels, key=lambda w: w.inertia_factor)
        lines += [f"A gram is worth {value.anywhere:.2f} ms of {value.finish_time:.4f} s anywhere on the body in the paper's race. The differences come from the balance: planar car, grip assumed.",
                  f"A gram of wheel is worth {value.anywhere + heaviest.inertia_factor * value.turning:.1f} ms, at its rim {value.anywhere + value.turning:.1f} ms: moved from there into the body it still saves {value.turning:.1f} ms."]
    coat = paint(geometry, 1e-5)
    lines += [f"Paint: every 0.01 mm on the body's {1e4 * coat[0]:.0f} cm2 outside weighs {1e3 * coat[1]:.2f} g" + (f", {1e3 * coat[1] * value.anywhere:.1f} ms" if value else "") + " (paint of 1.2 g/cm3, assumed)", ""]
    lines += [f"Check this: {note}" for note in (value.notes if value else ())] + [f"Note: {note}" for note in found.notes]
    return "\n".join(lines + ["Not known here:", *(f"  - {item}" for item in UNKNOWN)])


def main(argv=None):
    from ..models.car import CAR, weigh
    from . import pockets
    from .own import own_car
    parser = argparse.ArgumentParser(prog="sim4stem lightest", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("file", nargs="?", help="STL or OBJ of the assembled car, wheels as separate bodies; your own car, as weighed, if none is given")
    parser.add_argument("--unit", choices=["mm", "cm", "in", "m"])
    parser.add_argument("--density", action="append", metavar="NAME=G_PER_CM3", help="by body name or role (wheel, axle, body, part, *)")
    parser.add_argument("--weighed", action="append", metavar="NAME=G", help="mass of one such body on the scales")
    parser.add_argument("--wall", type=float, default=3.0, help="least wall round the axles and under the skin, mm (assumed; the rules give 3.0 round the chamber only)")
    parser.add_argument("--drag", type=float, help="drag at 20 m/s and 1.22 kg/m3, N")
    parser.add_argument("--incline", type=float, help="grade at which it starts to roll, percent")
    parser.add_argument("--picture", type=Path, metavar="PNG", help="also draw what must stay inside a ghost of the body (needs a Mac's GPU)")
    given = parser.parse_args(argv)
    if given.file is None and (given.unit or given.density or given.weighed):
        parser.error("--unit, --density and --weighed belong to a file. Your own car takes its weights from models/car.py.")
    try:
        if given.file is None:
            car = weigh(own_car())
            given.drag, given.incline = (own if value is None else value for value, own in ((given.drag, CAR.drag_ref_n), (given.incline, CAR.incline_percent)))
        else:
            car = analyse(given.file, given.unit, _pairs(given.density), _pairs(given.weighed))
        timed = given.drag is not None and given.incline is not None and car.mass_properties is not None and car.chamber is not None
        value = worth(car, given.drag, given.incline) if timed else None
        found = lightest(car, 1e-3 * given.wall, worth=value)
        saving = gained(car, given.drag, given.incline, 1e3 * found.useful) if timed else None
        reached = pockets.pockets(car, found, worth=value) if found.total is not None else []
    except (ValueError, FileNotFoundError) as problem:
        parser.error(str(problem))
    print(describe(car, found, value, saving))
    if found.total is not None:
        print(pockets.describe(car, found, reached))
    if not timed:
        print("\nNo times: they need the mass of every body, --drag and --incline.")
    if given.picture:
        from ..figures.shape import draw_lightest
        draw_lightest(car, found, value, saving, given.picture)
    return 0
