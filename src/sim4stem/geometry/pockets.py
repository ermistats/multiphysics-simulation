# © 2026 Ermis Tatsis. All rights reserved.
"""Which of the body's spare grams a cutter can reach, in what order to take them, and what that does to the balance.

    outside     stays as it is seen from the front, above and the sides. A pocket opens to the road, or behind
                another part that covers its mouth
    reach       straight in from one side with a flat cutter. A cell can go if it is spare (lightest.py) and
                SLIP away from what must stay, if every cell before it can go, if a disc of the cutter's size
                fits there at every depth, and if no air lies within `wall` of it, beside it or ahead of it
    walls       the sides are cut one after another, from below first, and what is out counts as air for the
                next. So `wall` also stands between pockets from different sides
    halo        its block has a rule of its own (T4.4) that is not in here, so nothing is cut under its footprint
    order       by ms per gram at the pocket's own place. These differ by about 1 %, less than the model
                knows. From the tail forward is the other order: it leaves the most load on the front axle
    balance     a hole is a body of negative mass. In a car at rest a gram taken out at x changes the load on
                the front axle by -g (1 - x / L): it falls ahead of the rear axle and rises behind it

`wall` is assumed. Strength is not checked, nor is the air in an open pocket.
"""

from dataclasses import dataclass, replace

import numpy as np
from scipy.ndimage import binary_dilation, binary_opening, label
from scipy.signal import fftconvolve

from ..dynamics.trajectory import GRAVITY
from . import lightest as least
from .car import Body
from .measure import Moments
from .mesh import Mesh
from .rules import CARGO

CUTTER = 3e-3               # m, diameter, assumed
SLIP = 0.5e-3               # m, how far the cutter may stray into what must stay, assumed
COVER = 1e-3                # m, another part this close hides a mouth
HALO = 50e-3, 25e-3         # m, length and width by which the halo is known among the parts, read from our car's file
SMALLEST = 0.1e-6           # m3: smaller pockets are not worth a tool path
SIDES = {"below": (2, 1), "above": (2, -1), "the front": (0, 1), "behind": (0, -1), "the left": (1, 1), "the right": (1, -1)}     # axis and direction of the cut


@dataclass(frozen=True)
class Pocket:
    side: str                       # where the cutter comes from
    cells: np.ndarray               # on the grid of Lightest
    moments: Moments
    low: np.ndarray                 # m, corners of its box; |y|, because left and right are one pocket
    high: np.ndarray
    covered: float                  # share of it behind another part
    worth: float | None = None      # ms per gram


def pockets(geometry, found, wall=None, cutter=CUTTER, worth=None):
    """Every Pocket of the body, the most valuable gram first."""
    wall, cell = wall or found.wall, found.cell
    solid = found.kind != least.AIR
    parts = least.other_parts(geometry, cell, found.origin, solid.shape)
    must_stay = binary_dilation((found.kind > least.SPARE) | under_halo(geometry, found), np.ones((3, 3, 3)), iterations=int(np.ceil(SLIP / cell - 1e-9)))
    half, result = solid.shape[1] // 2, []
    for side, (axis, way) in SIDES.items():
        cells, covered = _reach(solid, solid & ~must_stay, parts, axis, way, wall, cutter, cell, side == "below")
        folded = cells[:, half:] | cells[:, half - 1::-1]
        names, count = label(folded, np.ones((3, 3, 3)))
        names = np.concatenate([names[:, ::-1], names], axis=1) * cells
        for k in range(1, count + 1):
            one = names == k
            if one.sum() * cell ** 3 >= SMALLEST:
                result.append(_pocket(side, one, float((one & covered).sum() / one.sum()), found, worth))
                solid = solid & ~one
    return sorted(result, key=lambda p: -p.moments.volume if worth is None else -p.worth)


def under_halo(geometry, found):
    """The body's cells under the halo, if a part has its size."""
    cells = np.zeros(found.kind.shape, dtype=bool)
    for part in geometry.bodies:
        if part.role == "part" and len(part.mesh.faces) > 10:
            low, high = part.mesh.bounds
            if np.abs(high - low - (*HALO, high[2] - low[2])).max() < 0.5e-3:
                x, y = (slice(*np.clip(np.round((np.array([low[k], high[k]]) - found.origin[k]) / found.cell).astype(int), 0, None)) for k in (0, 1))
                cells[x, y] = True
    return cells & (found.kind != least.AIR)


def _pocket(side, cells, covered, found, worth):
    at = np.argwhere(cells)
    points = found.origin + (at + 0.5) * found.cell
    centre, volume = points.mean(axis=0), len(at) * found.cell ** 3
    arm = points - centre
    second = found.cell ** 3 * (arm.T @ arm) + volume * found.cell ** 2 / 12 * np.eye(3)
    points[:, 1] = np.abs(points[:, 1])
    return Pocket(side, cells, Moments(volume, centre, second), points.min(axis=0) - found.cell / 2, points.max(axis=0) + found.cell / 2,
                  covered, None if worth is None else worth.at(centre))


def _reach(solid, spare, parts, axis, way, wall, cutter, cell, open_mouth):
    """(cells that a cutter from this side can take, those of them behind another part)."""
    turn = lambda grid: np.moveaxis(grid, axis, -1)[..., ::way]             # the cut now runs along the last index
    solid, spare, parts = turn(solid), turn(spare), turn(parts)
    reach = int(wall / cell + 0.5)
    step = np.arange(-reach, reach + 1) * cell
    # The surface of an air cell is half a cell nearer than its centre.
    ahead = (step[:, None, None] ** 2 + step[:, None] ** 2 + step ** 2 < (wall + cell / 2) ** 2) & (step >= 0)
    near_air = fftconvolve((~np.pad(solid, reach)).astype(np.float32), ahead[::-1, ::-1, ::-1].astype(np.float32), mode="valid") > 0.5
    mouth = np.argmax(solid, axis=-1)[..., None]
    covered = np.zeros(mouth.shape, dtype=bool)
    for k in range(1, int(round(COVER / cell)) + 2):
        covered |= (mouth >= k) & np.take_along_axis(parts, np.maximum(mouth - k, 0), axis=-1)
    clear = np.logical_and.accumulate(~solid | (spare & ~near_air & (covered | open_mouth)), axis=-1)
    size = np.arange(-int(cutter / 2 / cell), int(cutter / 2 / cell) + 1) * cell
    disc = size[:, None] ** 2 + size ** 2 <= (cutter / 2) ** 2
    cells = np.zeros_like(solid)
    for k in np.flatnonzero((clear & solid).any(axis=(0, 1))):
        cells[..., k] = binary_opening(clear[..., k], disc) & solid[..., k]
    back = lambda grid: np.moveaxis(grid[..., ::way], -1, axis)
    return back(cells), back(cells & covered)


def without(geometry, chosen):
    """The CarGeometry after (Pocket, share of it) are taken out, for its balance and its races."""
    body = next(b for b in geometry.bodies if b.role == "body")
    nothing = Mesh(np.zeros((0, 3)), np.zeros((0, 3), dtype=np.int64))
    holes = [Body("hole", "part", nothing, True, Moments(share * p.moments.volume, p.moments.centre, share * p.moments.second), 0.0, -body.density)
             for p, share in chosen]
    return replace(geometry, bodies=[*geometry.bodies, *holes])


def tail_first(chosen):
    return sorted(chosen, key=lambda p: -p.moments.centre[0])


def first(chosen, density, kilograms):
    """[(Pocket, share)] from the front of the list until this much is out."""
    plan, left = [], kilograms
    for p in chosen:
        share = min(1.0, left / (density * p.moments.volume))
        if share <= 1e-9:
            break
        plan.append((p, share))
        left -= share * density * p.moments.volume
    return plan


def place(geometry, found, p):
    """Where a pocket is, in words."""
    if p.moments.centre[0] > geometry.chamber.closed[0]:
        return "under the chamber"
    if p.high[0] < found.cargo[0] + 5e-3:
        return "ahead of the cargo"
    if p.low[0] > found.cargo[0] + CARGO[0]:
        return "behind the cargo"
    if p.side != "below":
        return "above the cargo"
    return "in the side pods" if p.low[2] < found.cargo[1] - 5e-3 else "beside the cargo"


def front_axle(geometry, x):
    """N that the front axle gains at rest for every kg taken out at x (m behind it)."""
    return -GRAVITY * (1 - x / geometry.wheelbase)


def describe(geometry, found, chosen):
    """The pockets and the other parts as plain text. Needs a density for every body."""
    density, needed = found.density, found.useful
    before = geometry.axle_loads()
    lines = ["", f"What a {1e3 * CUTTER:g} mm cutter can take while today's outside stays, with walls of {1e3 * found.wall:g} mm (assumed), best gram first",
             f"{'where':20s}{'cut from':11s}{'x mm':>12s}{'|y| mm':>10s}{'z mm':>10s}{'covered':>9s}{'g':>7s}{'sum g':>7s}{'ms':>7s}{'front axle mN':>15s}"]
    total = 0.0
    for p in chosen:
        grams = 1e3 * density * p.moments.volume
        total += grams
        span = [f"{1e3 * a:.0f} to {1e3 * b:.0f}" for a, b in zip(p.low, p.high)]
        lines.append(f"{place(geometry, found, p):20s}{p.side:11s}{span[0]:>12s}{span[1]:>10s}{span[2]:>10s}{100 * p.covered:7.0f} %{grams:7.2f}{total:7.2f}"
                     + (f"{grams * p.worth:7.1f}" if p.worth is not None else f"{'':7s}") + f"{grams * front_axle(geometry, p.moments.centre[0]):+15.1f}")
    if needed > 0:
        plans = [first(some, density, needed) for some in (chosen, tail_first(chosen))]
        after = [without(geometry, plan).axle_loads()[0] for plan in plans]
        lack = needed - sum(share * density * p.moments.volume for p, share in plans[0])
        lines += [f"{1e3 * (needed - lack):.2f} g of them" + (f", {1e3 * lack:.2f} g less than needed" if lack > 1e-6 * needed else "")
                  + f": the front axle goes from {before[0]:.3f} N to {after[0]:.3f} N in this order, to {after[1]:.3f} N from the tail forward (at rest, full cartridge).",
                  "An open pocket faces the road: what the air does there is not computed. Strength is not checked.",
                  "Nothing is cut under the halo, whose block has a rule of its own (T4.4)." if under_halo(geometry, found).any()
                  else "No halo was found among the parts. Its block has a rule of its own (T4.4): leave that whole."]
    lines += ["", f"The other parts{'':15s}{'cm3':>7s}{'g':>7s}{'x mm':>7s}{'front axle, mN per g':>23s}{'g/cm3 now, and to save ' + format(1e3 * needed, '.2f') + ' g':>36s}"]
    names = dict.fromkeys(b.name for b in geometry.bodies if b.role in ("part", "axle") and b.moments.volume > SMALLEST)
    for name in names:
        own = [b for b in geometry.bodies if b.name == name and b.role in ("part", "axle")]
        volume, mass = sum(b.moments.volume for b in own), sum(b.mass for b in own)
        x = sum(b.mass * b.moments.centre[0] for b in own) / mass
        left = 1e-3 * (mass - needed) / volume
        lines.append(f"{name[:28]:30s}{1e6 * volume:7.2f}{1e3 * mass:7.2f}{1e3 * x:7.0f}{front_axle(geometry, x):+23.1f}"
                     + f"{1e-3 * mass / volume:27.2f}{format(left, '9.2f') if left > 0 else '     none'}")
    return "\n".join(lines)
