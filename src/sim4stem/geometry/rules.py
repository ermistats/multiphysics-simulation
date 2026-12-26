# © 2026 Ermis Tatsis. All rights reserved.
"""The dimensions of the World Finals Technical Regulations that a mesh can answer.

Source: "Aramco STEM Racing World Finals 2026 Singapore - Technical Regulations", STEM Racing
Ltd, 10 February 2026, read on 26 December 2026 from https://www.stemracing.com/resources.
Every limit below was read in that document. T4.2 and T7.9 give their dimensions only in
figures; those were read from the figures. Another season or a national final may differ.

Zones are measured by cutting the surface with the zone's own planes, so the result is exact
for the mesh; only the virtual cargo is searched on a grid of cells.

These are measurements against limits, not a ruling: the judges measure the real car, with
paint, on its real wheels. NOT_MEASURED lists the articles this module does not touch.
"""

from dataclasses import dataclass

import numpy as np

from .car import CARTRIDGE_LENGTH, chamber_end, chamber_wall
from .measure import clip
from .voxel import voxelise

SOURCE = "World Finals 2026 Technical Regulations, 10 February 2026"

NOT_MEASURED = {
    "T4.4": "halo: compare with the official part, whose position a mesh does not label",
    "T6": "tether line guides: small rings that would have to be named in the file",
    "T7.12": "wheel supports inside the wheels' cylinder: needs the supports named",
    "T8.6, T9.5": "wing span, chord and thickness: the team defines which surfaces are the wing",
    "T8.7, T9.6": "5 mm of clear air round the wings: needs the wings named",
}


@dataclass(frozen=True)
class Check:
    article: str
    title: str
    value: float | None             # None: the mesh or the given masses do not settle it
    low: float | None
    high: float | None
    unit: str = "mm"
    tolerance: float = 0.0          # of this measurement, from the cell size
    note: str = ""

    @property
    def inside(self):
        """True or False, or None when it cannot be told within the tolerance."""
        if self.value is None:
            return None
        margins = [m for m in (None if self.low is None else self.value - self.low,
                               None if self.high is None else self.high - self.value) if m is not None]
        margin = min(margins)
        # Coordinates of an STL carry about seven digits.
        return None if abs(margin) < self.tolerance else margin >= -1e-3


CARGO = 60e-3, 10e-3, 10e-3, 55e-3          # m: length, thickness, narrow and wide end of the virtual cargo (T4.2)


def cargo_spare(solid, cell):
    """Sideways spare (m) of the virtual cargo at every place of a grid that is symmetric about y = 0.

    [0 with the narrow end to the front or 1 to the rear, first cell along x, first cell up z]
    """
    half = solid.shape[1] // 2
    both = solid[:, half:] & solid[:, half - 1::-1]
    reach = np.where(both.all(axis=1), half, np.argmin(both, axis=1)) * cell        # solid from the centre out to here
    length, thick = (round(side / cell) for side in CARGO[:2])
    need = (CARGO[2] + (CARGO[3] - CARGO[2]) * (np.arange(length) + 1) / length) / 2
    if reach.shape[0] < length or reach.shape[1] < thick:
        return np.full((2, 1, 1), -np.inf)
    windows = np.lib.stride_tricks.sliding_window_view(reach, (length, thick))
    return np.stack([(windows - n[:, None]).min(axis=(2, 3)) for n in (need, need[::-1])])


def virtual_cargo(body, wheelbase, cell=0.5e-3):
    """Largest sideways spare (m) of the virtual cargo in the body: negative if it does not fit.

    T4.2: a 10 mm thick plate, 60 mm long, tapering from 55 to 10 mm, level and centred,
    inside the body and between the axles. Every position along and up the car is tried,
    with the narrow end to the front and to the rear.
    """
    low, high = body.bounds
    half = int(np.ceil(max(high[1], -low[1]) / cell)) + 1
    shape = (int(wheelbase / cell), 2 * half, int(np.ceil((high[2] - low[2]) / cell)) + 1)
    return float(cargo_spare(voxelise(body, cell, (0.0, -half * cell, low[2]), shape).solid, cell).max())


def _beside(triangles, plane):
    """What lies further out than |y| = plane, both sides folded onto y > 0."""
    return np.concatenate([clip(triangles * (1, side, 1), (0, 1, 0), plane) for side in (-1, 1)])


def _least(triangles, normal, start=0.0):
    """Smallest normal . x - start on the surface; infinite if there is none."""
    return float((triangles @ np.asarray(normal, float)).min() - start) if len(triangles) else np.inf


def check(car, cell=0.5e-3):
    """All measurable articles for a CarGeometry. Lengths in the result are in mm; `cell` serves the virtual cargo only."""
    fixed, wheels, base = car.fixed, car.wheels, car.wheelbase
    low, high = car.mesh.bounds
    results = []

    def add(article, title, value, low=None, high=None, unit="mm", tolerance=0.0, note="", scale=1e3):
        results.append(Check(article, title, None if value is None else float(value) * scale, low, high, unit, tolerance * 1e3, note))

    properties = car.mass_properties
    add("T3.4", "total width", high[1] - low[1], 65, 85)
    add("T3.5", "total height", high[2], None, 65)
    add("T3.6", "mass without cartridge", None if properties is None else properties[0], 48, None, "g",
        note="From the given densities or masses, not from scales." if properties else "Needs a mass or density for every body.")
    add("T3.7", "track clearance", fixed.bounds[0][2], 1.5)
    body = next(b.mesh for b in car.bodies if b.role == "body")
    add("T4.2", "virtual cargo, sideways spare", virtual_cargo(body, base, cell), 0, tolerance=cell, note="Best position found.")

    chamber = car.chamber
    if chamber is not None:
        add("T5.1", "chamber diameter", chamber.diameter, 18.0, 18.5)
        add("T5.2", "thrust line above the track", chamber.cartridge_end[2], 30, 40, note="At the rear centre of a cartridge pushed to the end.")
        add("T5.3", "chamber depth", chamber.depth, 45, 58)
        add("T5.4", "chamber angle", chamber.angle_deg, -3, 3, "deg", scale=1)
        add("T5.5", "material round the chamber", chamber_wall(fixed, chamber), 3.0, note="Over the 45 mm nearest the opening.")
        add("T5.5", "material behind the closed end", chamber_end(fixed, chamber), 3.0,
            note="The figure of T5.5 draws the 3 mm round the closed end too; its text speaks of the minimum depth.")
        add("T5.6", "cartridge beyond the rear of the car", chamber.cartridge_end[0] - high[0], 5.0, tolerance=0.5e-3,
            note=f"With a {CARTRIDGE_LENGTH * 1e3:.0f} mm cartridge; its own tolerance is 0.5 mm.")

    add("T7.1", "wheels", len(wheels), 4, 4, "", scale=1)
    add("T7.3", "wheelbase", base, 120, 140)
    pairs = {axle: [w for w in wheels if w.axle == axle] for axle in ("front", "rear")}
    for axle, article, distance, width, contact in (("front", "T7.2.1", 38, 12, "T7.4.1"), ("rear", "T7.2.2", 34, 15, "T7.4.2")):
        add(article, f"between the {axle} wheels", sum(w.inner_face for w in pairs[axle]), distance)
        for w in pairs[axle]:
            add(contact, f"contact width, {axle} {w.side}", w.contact_width, width)
            add("T7.5", f"wheel diameter, {axle} {w.side}", 2 * w.radius, 28, 32)
    add("T7.6", "wheel furthest from the track", max(abs(w.centre[2] - w.radius) for w in wheels), None, 0.05,
        note="The rule asks for contact; 0.05 mm is this module's own limit for a model.")

    surface = fixed.triangles
    inner = {axle: min(abs(w.centre[1]) - w.contact_width / 2 for w in pair) for axle, pair in pairs.items()}
    outer = {axle: max(abs(w.centre[1]) + w.contact_width / 2 for w in pair) for axle, pair in pairs.items()}
    radius = {axle: max(w.radius for w in pair) for axle, pair in pairs.items()}
    f, r = radius["front"], base - radius["rear"]           # rear edge of the front wheels, front edge of the rear ones
    front, rear = _beside(surface, inner["front"]), _beside(surface, inner["rear"])
    add("T7.9.1", "clear in front of the front wheels", _least(clip(front, (-1, 0, 0), f), (-1, 0, 0), f), 5)
    slope = 1 / np.tan(np.radians(60))
    behind = clip(clip(front, (1, 0, 0), f), (-1, 0, 0), -r)
    add("T7.9.2", "clear behind the front wheels", _least(behind, (1, -slope, 0), f - slope * inner["front"]), 15,
        note="At the inner edge of the contact; the zone widens outwards at 60 degrees.")
    before = clip(clip(rear, (-1, 0, 0), -r), (1, 0, 0), f)
    add("T7.9.3", "clear in front of the rear wheels", _least(before, (-1, -1, 0), -r - inner["rear"]), 5,
        note="At the inner edge of the contact; the zone widens outwards at 45 degrees.")
    past = base + radius["rear"]
    add("T7.9.4", "clear behind the rear wheels", _least(clip(rear, (1, 0, 0), past), (1, 0, 0), past), 5)
    for axle, x in (("front", 0.0), ("rear", base)):
        # The wheel's outline as a 24-gon, which lies inside the circle by less than 1 % of the radius.
        hidden = _beside(surface, outer[axle] + 1e-4)
        for turn in np.arange(24) * np.pi / 12:
            n = np.array([np.cos(turn), 0, np.sin(turn)])
            hidden = clip(hidden, -n, -(n @ (x, 0, radius[axle])) - radius[axle] * np.cos(np.pi / 24))
        add("T7.10", f"parts outside the {axle} wheels in side view", len(hidden) > 0, None, 0, "", scale=1,
            note="1 if any; the rule allows wheel supports, and those are not told apart here.")
    ahead = clip(clip(front, (0, -1, 0), -outer["front"]), (-1, 0, 0), f)
    add("T7.11", "front wheels hidden from the front up to", max(-_least(ahead, (0, 0, -1)), 0), None, 20)

    nose = clip(surface, (-1, 0, 0), 16e-3)
    add("T8.2", "nose overhang from plane A", -16e-3 - low[0], None, 40)
    middle = clip(clip(nose, (0, 1, 0), -15e-3), (0, -1, 0), -15e-3)
    further = _beside(nose, 15e-3)
    add("T8.5.1", "height ahead of plane A, centre 30 mm", max(-_least(middle, (0, 0, -1)), 0), None, 25)
    add("T8.5.2", "height ahead of plane A, further out", max(-_least(clip(further, (0, -1, 0), -outer["front"]), (0, 0, -1)), 0), None, 20)
    add("T8.5.3", "front end plates outside the wheels", max(-_least(clip(further, (0, 1, 0), outer["front"]), (0, 0, -1)), 0), None, 25)
    add("T9.4.2", "rear overhang from plane B", high[0] - base - 16e-3, None, 40)
    if properties is not None and chamber is not None:
        add("T2.7.2", "lighter axle at rest with a cartridge", min(car.axle_loads()), 0, None, "N", note="Below zero the car does not stand on four wheels.", scale=1)
    return results
