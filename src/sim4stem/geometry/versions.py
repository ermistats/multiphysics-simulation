# © 2026 Ermis Tatsis. All rights reserved.
"""sim4stem versions old.stl new.stl --density body=0.16 --density wheel=1 --density '*=0.527' --drag 0.404 --incline 2.25

Two versions of one car: where the surface moved, and what each move is worth. Both cars stand in
the axle frame of car.py (x behind the front axle, y to the right, z above the track).

    moved       signed distance from each patch of a body to the other version of that body
                (distance.py): positive where material was added, negative where it was removed
    region      cells of space whose solid share changed. Each belongs to the nearest patch that
                moved face to face (its way to the other surface is along its own normal); touching
                cells with the same facing and the same sign are one region, and
                    dV = cell^3 sum of (n_x^2 c_x + n_y^2 c_y + n_z^2 c_z)
                with n that patch's normal and c_k the change of the cell's share along axis k,
                exact on its line: a flat face that moved 0.05 mm counts as 0.05 mm in any cell
    wheel       one region each, from its exact mass and I / r^2
    time        explain.py splits the difference exactly between mass, wheel inertia and drag; a
                region's share is its grams times that part per gram. What the regions miss of the
                full rerun is the left-over
    balance     the paper's race does not see the centre of mass. The planar car with grip does
                (mechanics/vehicle.py), so its effect is a line of its own, not part of the sum

Drag is not in a mesh. It is given for each version, or assumed equal, or, if asked for, assumed
to follow the frontal area at a constant drag coefficient. The report says which.
"""

import argparse
from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np
from scipy.ndimage import label
from scipy.optimize import linear_sum_assignment
from scipy.spatial import cKDTree

from .. import plausible
from ..analysis import ensemble
from ..analysis.explain import explain_difference
from ..analysis.improve import MINIMUM_MASS_G
from ..analysis.sensitivity import sensitivities
from ..models import paper
from . import measure
from .car import analyse, engine_car, vehicle_chassis
from .distance import Surface, patches
from .report import _pairs
from .voxel import coverage, voxelise

SIDES = ("front-facing", "rear-facing", "left side", "right side", "underside", "top", "chamber")      # 2 axis + (normal points along +axis)
STILL = 2e-5                # m; less is the same surface: a 32-bit file rounds to 1e-8, 96 facets on a wheel cut 8e-6 inside the circle
NEAR = 10e-3                # m; a body whose box moved further and overlaps no more is a new body
CELLS = 4e6                 # at most, or the cells grow
TINY = 1e-3                 # g; below this a share per gram is the slope and not a quotient


@dataclass(frozen=True)
class Region:
    body: str
    place: str
    volume: float                   # m3, new minus old
    mass: float | None = None       # kg, or None without a density
    rotating: float | None = 0.0    # kg of sum I / r^2
    moved: float | None = None      # m, area mean of the signed distance; None where the shape is the same or has no partner
    furthest: float | None = None   # m, the largest one, signed

    @property
    def name(self):
        return f"{self.body}, {self.place}"


@dataclass
class Versions:
    old: object                     # CarGeometry
    new: object
    regions: list                   # largest change first
    points: np.ndarray              # (k, 3), samples of the new car's surface
    distance: np.ndarray            # (k,), how far each moved
    notes: list = field(default_factory=list)

    @property
    def volume(self):
        """m3, exact: new minus old."""
        return _solid(self.new) - _solid(self.old)

    @property
    def mass(self):
        return _difference(None if c.mass_properties is None else c.mass_properties[0] for c in (self.old, self.new))

    @property
    def rotating(self):
        return _difference(c.rotational_mass for c in (self.old, self.new))

    @property
    def centre(self):
        """m, how far the centre of mass went; None without densities."""
        return _difference(None if c.mass_properties is None else c.mass_properties[1] for c in (self.old, self.new))

    def unplaced(self, quantity):
        """What the regions miss of the exact change of "volume", "mass" or "rotating"."""
        return getattr(self, quantity) - sum(getattr(r, quantity) for r in self.regions)


def _difference(pair):
    first, second = pair
    return None if first is None or second is None else second - first


def _solid(car):
    return sum(b.moments.volume for b in car.bodies if b.role != "cartridge")


# --- which body became which --------------------------------------------------------------

def pairs(old, new):
    """[(body of the old car, body of the new one)], None where it has no partner. Names are not used: most STL files have none."""
    result = []
    for roles in (("wheel",), ("axle",), ("body", "part")):
        first, second = ([b for b in car.bodies if b.role in roles] for car in (old, new))
        left, right = set(range(len(first))), set(range(len(second)))
        if first and second:
            a, b = (np.array([body.mesh.bounds for body in some]) for some in (first, second))
            shift = np.abs(a[:, None] - b[None]).max(axis=(2, 3))
            apart = np.maximum(a[:, None, 0] - b[None, :, 1], b[None, :, 0] - a[:, None, 1]).max(axis=2)
            possible = (shift < NEAR) | (apart <= 0)
            for i, j in zip(*linear_sum_assignment(np.where(possible, shift, 1e3))):
                if possible[i, j]:
                    result.append((first[i], second[j]))
                    left.discard(i), right.discard(j)
        result += [(first[i], None) for i in sorted(left)] + [(None, second[j]) for j in sorted(right)]
    return result


def _shift(a, b):
    """How far a body moved, if it only moved."""
    step = b.moments.centre - a.moments.centre
    size = np.trace(a.moments.second)
    same = abs(b.moments.volume / a.moments.volume - 1) < 1e-4 and np.abs(b.moments.second - a.moments.second).max() < 1e-4 * size \
        and np.abs(np.subtract(b.mesh.bounds, a.mesh.bounds) - step).max() < STILL
    return step if same and np.abs(step).max() > STILL else None


def _still(first, second):
    """The same triangles in the same place: no point of a face moves further than its corners do."""
    return first.faces.shape == second.faces.shape and first.vertices.shape == second.vertices.shape \
        and (first.faces == second.faces).all() and np.linalg.norm(first.vertices - second.vertices, axis=1).max() < STILL


# --- the regions --------------------------------------------------------------------------

def compare(old, new, cell=0.5e-3, size=1.5e-3):
    """Versions of two CarGeometry. `size` is the largest patch that gets its own distance, `cell` the grid of the regions."""
    regions, points, distance, notes = [], [], [], []
    for name, car in (("old", old), ("new", new)):
        if not car.health.closed:
            raise ValueError(f"The {name} car's surface has {car.health.open_edges} open edges, so what is inside it is unknown. Repair the file first.")
    wheel_of = {id(b): w for car in (old, new) for w in car.wheels for b in w.bodies}

    def rotating(body):
        wheel = wheel_of.get(id(body))
        if body is None or wheel is None:
            return 0.0
        return None if body.density is None else body.density * body.moments.about(wheel.axis, wheel.centre) / wheel.radius ** 2

    changed = _changed(old, new)
    if changed > 1:
        raise ValueError("These two files share hardly any material, so they are not two versions of one car.")
    if changed > 0.4:
        notes.append(f"{100 * changed:.0f} % of the car's volume was added or removed. After so large a change the regions say little.")
    couples = pairs(old, new)
    for a, b in couples:
        some = b or a
        wheel, name = wheel_of.get(id(some)), some.name
        if wheel is not None:
            name = f"{wheel.axle} {wheel.side} wheel" + (f" ({name})" if len(wheel.bodies) > 1 else "")
        volume, mass = [body.moments.volume if body else 0.0 for body in (a, b)], [body.mass if body else 0.0 for body in (a, b)]
        whole = dict(volume=_difference(volume), mass=_difference(mass), rotating=_difference([rotating(a), rotating(b)]))
        if a is None or b is None:
            regions.append(Region(name, "removed" if b is None else "added", **whole))
            if b is not None:
                spot = patches(b.mesh, size).samples(size / 2)[0]
                points.append(spot), distance.append(np.abs(Surface(old.mesh, size).nearest(spot, STILL)[0]))
            continue
        step, denser = _shift(a, b), None not in mass and abs(b.density / a.density - 1) > 1e-9
        if _still(a.mesh, b.mesh):
            spot = patches(b.mesh, size).samples(size / 2)[0]
            points.append(spot), distance.append(np.zeros(len(spot)))
            sides = None
        else:
            before, after = (Surface(body.mesh, size) for body in (a, b))
            sides = [(*to.patches.samples(size / 2), since, car.chamber, sign) for to, since, car, sign in ((after, before, new, 1), (before, after, old, -1))]
            sides = [(centre, normal, area, *since.nearest(centre, STILL), chamber, sign) for centre, normal, area, since, chamber, sign in sides]
            points.append(sides[0][0]), distance.append(sides[0][3])
        if step is not None:
            regions.append(Region(name, "moved {:+.2f}, {:+.2f}, {:+.2f} mm".format(*np.round(1e3 * step, 2) + 0.0), **whole))
        elif some.role in ("wheel", "axle"):
            both, share = (np.zeros(1), np.ones(1)) if sides is None else (np.concatenate([sides[0][3], -sides[1][3]]), np.concatenate([sides[0][2], sides[1][2]]))
            if denser or np.abs(both).max() > STILL:
                regions.append(Region(name, "whole", moved=float(both @ share / share.sum()), furthest=_furthest(both), **whole))
        else:
            found = [] if sides is None else _regions(sides, a.mesh, b.mesh, cell)
            regions += [Region(name, place, dv, None if b.density is None else b.density * dv, 0.0, *rest) for place, dv, *rest in found]
            if denser:
                regions.append(Region(name, f"material of {b.density * 1e-3:.4g} instead of {a.density * 1e-3:.4g} g/cm3", 0.0,
                                      (b.density - a.density) * volume[0]))
    regions.sort(key=lambda r: abs(r.volume) if r.mass is None else abs(r.mass) + abs(r.rotating), reverse=True)
    alone = sum(None in couple for couple in couples)
    if alone:
        notes.append(f"{alone} bodies are in one file only. If a file joins or splits bodies, the same material shows as removed here and added there.")
    for what, value, unit in (("wheelbase", 1e3 * (new.wheelbase - old.wheelbase), "x = 0 is the front axle in both"),
                              ("wheels' mean radius", 1e3 * float(np.mean([w.radius for w in new.wheels]) - np.mean([w.radius for w in old.wheels])),
                               "z = 0 is the track in both")):
        if abs(value) > 1e3 * STILL:
            notes.append(f"The {what} changed by {value:+.2f} mm. {unit[0].upper() + unit[1:]}, so parts that kept their place on the body show as moved.")
    return Versions(old, new, regions, np.concatenate(points), np.concatenate(distance), notes)


def _changed(old, new, cell=1e-3):
    """Volume that is in one car only, as a share of the old car's, on coarse cells."""
    low, high = (pick([car.mesh.bounds[k] for car in (old, new)], axis=0) for k, pick in enumerate((np.min, np.max)))
    shape = tuple(int(n) for n in np.ceil((high - low) / cell))
    first, second = (voxelise(car.mesh, cell, low, shape).solid for car in (old, new))
    return float((first != second).sum() / first.sum())


def _furthest(gap):
    return float(gap[np.argmax(np.abs(gap))])


def _regions(sides, old, new, cell):
    """[(place, volume, mean move, largest move)] of one body, from both of its surfaces."""
    columns = []
    for centre, normal, area, gap, spot, chamber, sign in sides:
        moved, facing = np.abs(gap) > STILL, np.abs(((centre - spot) * normal).sum(axis=1)) > 0.7 * np.abs(gap)
        columns.append([part[moved] for part in (centre, normal, area, sign * gap, facing, _in_chamber(centre, chamber))])
    centre, normal, area, gap, facing, hole = (np.concatenate(part) for part in zip(*columns))
    if not len(gap):
        return []
    low, high = centre.min(axis=0) - 3e-3, centre.max(axis=0) + 3e-3
    cell = max(cell, float(np.cbrt(np.prod(high - low) / CELLS)))
    shape = tuple(int(n) for n in np.ceil((high - low) / cell))
    change = np.stack([coverage(new, cell, low, shape, axis) - coverage(old, cell, low, shape, axis) for axis in range(3)], axis=-1)
    if facing.any():
        centre, normal, area, gap, hole = (part[facing] for part in (centre, normal, area, gap, hole))
    where = np.argwhere(np.abs(change).max(axis=-1) > 1e-4)
    away, near = cKDTree(centre).query(low + (where + 0.5) * cell)
    kept = away < np.abs(gap[near]) + 2 * cell
    where, near = where[kept], near[kept]
    volume = (normal[near] ** 2 * change[tuple(where.T)]).sum(axis=1) * cell ** 3

    axis = np.argmax(np.abs(normal), axis=1)
    side = np.where(hole, 6, 2 * axis + (normal[np.arange(len(axis)), axis] > 0))
    kind = 2 * side + (gap > 0)
    region, count = np.zeros(len(where), dtype=np.int64), 0
    for k in np.unique(kind[near]):
        own = kind[near] == k
        held = np.zeros(shape, dtype=bool)
        held[tuple(where[own].T)] = True
        names, more = label(held, np.ones((3, 3, 3)))
        region[own] = count + names[tuple(where[own].T)] - 1
        count += more
    totals = np.bincount(region, volume, count)
    large = np.abs(totals) >= 0.02 * np.abs(totals).sum()
    found = []
    for r in np.flatnonzero(large):
        own = np.unique(near[region == r])
        first, last = 1e3 * centre[own, 0].min() + 0.0, 1e3 * centre[own, 0].max() + 0.0
        looks = SIDES[side[own[0]]]
        half = "" if looks in SIDES[2:4] else " left" if centre[own, 1].max() < 0 else " right" if centre[own, 1].min() > 0 else ""
        found.append((f"{looks}{half}, x {first:.0f} to {last:.0f} mm", float(totals[r]), float(gap[own] @ area[own] / area[own].sum()), _furthest(gap[own])))
    if not large.all():
        found.append((f"{(~large).sum()} small places", float(totals[~large].sum())))
    return found


def _in_chamber(points, chamber):
    if chamber is None:
        return np.zeros(len(points), dtype=bool)
    arm = points - chamber.closed
    along = arm @ chamber.direction
    out = np.linalg.norm(arm - np.outer(along, chamber.direction), axis=1)
    return (out < chamber.diameter / 2 + 5e-4) & (along > -5e-4) & (along < chamber.depth - 5e-4)


# --- what it is worth ---------------------------------------------------------------------

@dataclass
class Account:
    """The change of the finish time in parts. Seconds; negative is faster."""

    old_time: float
    new_time: float
    regions: list                   # one number per region of Versions
    drag: float
    left_over: float                # full rerun minus everything above
    drags: tuple                    # N, of the old and the new car
    drag_basis: str                 # given, equal or area
    area_only: float                # what drag that follows the frontal area would add to a race with equal drag
    ballasted: float                # the total if a car below the minimum mass carries ballast up to it
    notes: list                     # inputs that are possible but unusual
    balance: float | None = None    # planar car with assumed grip: the new centre of mass and thrust line alone
    planar: float | None = None     # the whole difference in that model

    @property
    def total(self):
        return self.new_time - self.old_time


def account(versions, drag, incline, new_drag=None, follows_area=False, balance=True):
    """Account of two versions. drag, new_drag: N at 20 m/s and 1.22 kg/m3; incline: percent, the same for both cars."""
    old, new = versions.old, versions.new
    if new_drag is not None and follows_area:
        raise ValueError("Give the new car's drag or let it follow the frontal area, not both.")
    ratio = new.frontal_area / old.frontal_area
    drags = drag, new_drag if new_drag is not None else drag * ratio if follows_area else drag
    cars = [engine_car(car, force, incline) for car, force in zip((old, new), drags)]
    unusual = list(dict.fromkeys(note for car in cars for note in plausible.check(vars(car))))
    # Only sum I / r^2 enters the race, so the new car is written with the old wheels' diameter: one part instead of two.
    radius = 0.5e-3 * cars[0].wheel_diameter_mm
    per_gram = 1e-3 * radius ** 2 / 4 * 1e7
    first = ensemble.inputs(cars[0])
    second = {**ensemble.inputs(cars[1]), "wheel_diameter_mm": first["wheel_diameter_mm"], "wheel_inertia_g_cm2": 1e3 * cars[1].rotational_kg * per_gram}
    split, slopes = explain_difference(first, second), None
    each = {}
    for key, grams in (("mass_g", 1.0), ("wheel_inertia_g_cm2", per_gram)):
        step = (second[key] - first[key]) / grams
        if abs(step) < TINY:
            slopes = slopes or sensitivities(first).slopes
        each[key] = slopes[key] * grams if abs(step) < TINY else split.parts[key] / step
    parts = [1e3 * (r.mass * each["mass_g"] + r.rotating * each["wheel_inertia_g_cm2"]) for r in versions.regions]
    by_drag = split.parts.get("drag_ref_n", 0.0)
    before, after = (paper.simulate(car).finish_time for car in cars)           # the full rerun, by the other integrator
    equal = {**second, "drag_ref_n": first["drag_ref_n"]}
    scaled = {**equal, "drag_ref_n": first["drag_ref_n"] * ratio}
    legal = [float(ensemble.race_many({**flat, "mass_g": max(flat["mass_g"], MINIMUM_MASS_G)})[0][0]) for flat in (first, second)]
    result = Account(before, after, parts, by_drag, after - before - sum(parts) - by_drag, drags,
                     "given" if new_drag is not None else "area" if follows_area else "equal",
                     float(ensemble.race_many(scaled)[0][0] - ensemble.race_many(equal)[0][0]),
                     legal[1] - legal[0], unusual)
    if balance and old.chamber is not None and new.chamber is not None:
        result.balance, result.planar = _balance(old, new, cars)
    return result


def _balance(old, new, cars):
    from ..mechanics.study import GRIP, QUICK
    from ..mechanics.vehicle import race

    def time(car, geometry):
        return race(car, paper.cartridge(), chassis=vehicle_chassis(geometry), grip=GRIP, **QUICK).finish_time
    start, mixed, end = time(cars[0], old), time(cars[1], old), time(cars[1], new)
    return end - mixed, end - start


# --- the report ---------------------------------------------------------------------------

def _signed(value, digits):
    """Nine columns wide, and never "-0.00"."""
    return f"{round(value, digits) + 0.0:+9.{digits}f}"


def describe(versions, told=None, most=12):
    """The comparison as plain text."""
    old, new, regions = versions.old, versions.new, versions.regions
    moved = np.abs(versions.distance) > STILL
    lines = [f"Old car read in {old.unit}, new car in {new.unit}. {100 * moved.mean():.0f} % of the samples of the new car's surface moved by more than {1e3 * STILL:g} mm.", ""]
    if not regions:
        lines.append("No region of the shape or the materials changed.")
    else:
        known, timed = versions.mass is not None, told is not None
        lines.append(f"{'Region (- removed, + added)':52s}{'mean mm':>9s}{'most mm':>9s}{'cm3':>9s}" + (f"{'g':>9s}{'I/r2 g':>9s}" if known else "") + (f"{'ms':>9s}" if timed else ""))
        times = [1e3 * t for t in told.regions] if timed else [0.0] * len(regions)

        def row(name, volume, mass, spin, ms, mean=None, most=None):
            text = f"{name[:51]:52s}" + "".join(" " * 9 if v is None else _signed(1e3 * v, 2) for v in (mean, most)) + _signed(1e6 * volume, 3)
            return text + (_signed(1e3 * mass, 3) + _signed(1e3 * spin, 3) if known else "") + (_signed(ms, 2) if timed else "")
        for r, ms in list(zip(regions, times))[:most]:
            lines.append(row(r.name, r.volume, r.mass, r.rotating, ms, r.moved, r.furthest))
        rest = regions[most:]
        if rest:
            total = [sum(getattr(r, q) or 0 for r in rest) for q in ("volume", "mass", "rotating")]
            lines.append(row(f"{len(rest)} more regions", *total, sum(times[most:])))
        if timed:
            lines.append(f"{'air drag':52s}" + " " * 45 + _signed(1e3 * told.drag, 2))
        missed = [versions.unplaced(q) if known or q == "volume" else 0.0 for q in ("volume", "mass", "rotating")]
        lines.append(row("left over: changes in no region", *missed, 1e3 * told.left_over if timed else 0.0))
        lines.append(row("full rerun" if timed else "whole car", versions.volume, versions.mass or 0, versions.rotating or 0, 1e3 * told.total if timed else 0.0))
    lines += ["", f"Frontal area  {1e4 * old.frontal_area:.2f} to {1e4 * new.frontal_area:.2f} cm2 ({100 * (new.frontal_area / old.frontal_area - 1):+.2f} %)"]
    if versions.mass is None:
        lines.append("Mass          unknown: give a density for every body, --density '*=1' for the rest")
    else:
        weights = [1e3 * car.mass_properties[0] for car in (old, new)]
        lines.append("Mass          {:.2f} to {:.2f} g without a cartridge, from the given densities".format(*weights))
        lines.append("Balance       centre of mass moved {:+.2f} mm to the rear, {:+.2f} mm up".format(*1e3 * versions.centre[[0, 2]]))
        light = [name for name, grams in zip(("old", "new"), weights) if grams < MINIMUM_MASS_G]
        if light:
            lines.append(f"              below {MINIMUM_MASS_G:g} g (T3.6) without ballast: the {' and the '.join(light)} car. With it"
                         + (f" the change is {1e3 * told.ballasted:+.2f} ms instead of {1e3 * told.total:+.2f} ms" if told else " their grams count for less"))
    if told is None:
        lines += ["", "No times: they need the mass of every body, --drag and --incline."]
    else:
        lines += [f"Finish time   {told.old_time:.4f} to {told.new_time:.4f} s ({1e3 * told.total:+.2f} ms) in the paper's model, incline equal for both (assumed)"]
        lines.append({"given": "Drag          {:.4g} and {:.4g} N, as given",
                      "equal": "Drag          ASSUMED equal, {:.4g} N for both. The meshes do not say what the new shape's drag is",
                      "area": "Drag          ASSUMED to follow the frontal area at the same drag coefficient: {:.4g} and {:.4g} N"}[told.drag_basis].format(*told.drags))
        if told.drag_basis == "equal":
            lines.append(f"              if it followed the frontal area (an assumption, not a result) it would add {1e3 * told.area_only:+.2f} ms")
        if told.balance is not None:
            size = 1e3 * told.balance
            lines.append(f"Balance       {size:+.2f} ms on top{' (does not matter)' if abs(size) < 0.05 else ''}: planar car, grip assumed, {1e3 * told.planar:+.2f} ms in all there")
        lines += [f"Check this: {note}" for note in told.notes]
    lines += [f"Note: {note}" for note in versions.notes]
    return "\n".join(lines)


def main(argv=None):
    parser = argparse.ArgumentParser(prog="sim4stem versions", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("old", help="STL or OBJ of the assembled car, wheels as separate bodies")
    parser.add_argument("new")
    parser.add_argument("--unit", choices=["mm", "cm", "in", "m"])
    parser.add_argument("--density", action="append", metavar="NAME=G_PER_CM3", help="of both cars, by body name or role (wheel, axle, body, part, *)")
    parser.add_argument("--weighed", action="append", metavar="NAME=G", help="one such body of the old car on the scales; the new one gets the same density")
    parser.add_argument("--drag", type=float, nargs="+", metavar="N", help="at 20 m/s and 1.22 kg/m3: one value for both cars, or the old and the new one's")
    parser.add_argument("--drag-follows-area", action="store_true", help="assume the same drag coefficient instead of the same drag")
    parser.add_argument("--incline", type=float, help="grade at which both start to roll, percent")
    parser.add_argument("--picture", type=Path, metavar="PNG", help="also draw the new car, red where material was added, blue where it was removed (needs a Mac's GPU)")
    given = parser.parse_args(argv)
    if given.drag and len(given.drag) > 2:
        parser.error("--drag takes one value, or two: the old and the new car's")
    try:
        density, weighed = _pairs(given.density), _pairs(given.weighed)
        old, new = analyse(given.old, given.unit, density, weighed), analyse(given.new, given.unit, density)
        for a, b in pairs(old, new):
            if a and b and (b.density is None or a.name in weighed or a.role in weighed):
                b.density = a.density
        versions, told = compare(old, new), None
        if given.drag and given.incline is not None and versions.mass is not None:
            told = account(versions, given.drag[0], given.incline, *given.drag[1:], follows_area=given.drag_follows_area)
    except ValueError as problem:
        parser.error(str(problem))
    print(describe(versions, told))
    if given.picture:
        from ..figures.shape import draw_versions
        draw_versions(versions, told, given.picture)
    return 0
