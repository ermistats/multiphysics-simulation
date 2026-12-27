# © 2026 Ermis Tatsis. All rights reserved.
"""The checks behind docs/ideas/cfd-sparse.md, and the runs of the car with the files that the pictures are made from.

    python -m sim4stem.cfd.sparse_checks ahmed 0.5
    python -m sim4stem.cfd.sparse_checks car 0.5 --tag early

Published values:
    261 mm Ahmed body       Cx 0.412 +- 0.002, base drag 0.189 +- 0.001 (table 1 of arXiv:2504.01231)
    round-nosed plate       bubble 2.75 thicknesses long at Re 3450 with less than 0.2 % turbulence (measured), 2.69, 2.59 and
                            3.00 (computed), 3.90 in quiet air (computed); all as quoted in arXiv:1809.00866, section 4.1
    flat-faced round        drag 1.07 for a length of 1 diameter and 0.76 for 2, Re 1.0e5 and 1.3e5, held by magnets, extrapolated to
    cylinder along the wind no blockage; 1.23 and 0.86 at 3.7 % blockage, 1.13 and 0.79 at 2.2 %. Fluids 10(2), 42 (MDPI, 2025)
    SD7003 wing, Re 60 000  at 8 degrees lift 0.92-0.97, drag 0.039-0.051, bubble from 0.02-0.05 to 0.26-0.34 of the chord:
                            computed by five groups, table 2 of arXiv:2009.06072. Its shape: UIUC airfoil database
"""

import argparse
from concurrent.futures import ThreadPoolExecutor
import gc
import json
from pathlib import Path

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.spatial import cKDTree

from ..geometry.mesh import Mesh
from . import surface
from .sparse import Box, Gusts, SparseTunnel, axle_loads

SD7003 = np.array([float(v) for v in """
1 0 .99681 .00031 .98745 .00132 .97235 .0031 .95193 .00547 .92639 .00824 .896 .01139 .86112 .01494 .82224 .01884 .77985 .02304
.73449 .02744 .68673 .03197 .63717 .03649 .58641 .04086 .53499 .04494 .4835 .04859 .43249 .05171 .3825 .05415 .33405 .05581
.2876 .05658 .24358 .05639 .2024 .05518 .16442 .05292 .12993 .04961 .09921 .04526 .07244 .03993 .04978 .03372 .0313 .02677
.01702 .01932 .00697 .01172 .00127 .00438 .00025 -.00186 .00457 -.00741 .01408 -.01285 .02839 -.01759 .04763 -.02141
.07182 -.02438 .10073 -.0266 .13407 -.02809 .1715 -.02888 .21268 -.029 .25719 -.02852 .30456 -.02752 .35426 -.02608
.40572 -.02428 .45837 -.02217 .51161 -.0198 .56484 -.01723 .61748 -.0145 .66898 -.01167 .71883 -.00887 .76644 -.00628
.81118 -.00403 .85241 -.0022 .88957 -.00082 .9221 .00008 .94952 .00052 .97134 .00057 .98718 .00037 .99679 .00011 1 0""".split()]).reshape(-1, 2)
LOW, HIGH = (-0.12, -0.09, 0.0), (0.45, 0.09, 0.12)         # m, the box of air that is kept for the pictures ...
WING = (-0.064, -0.040, 0.0), (-0.008, 0.040, 0.032)        # ... and the one round the front wing, at the finest cell
WHEELBASE = 0.138                                           # m
GUST = 0.010                                                # m, the middle wave length of the oncoming air's turbulence
TRAIL = 0.015                                               # m that the finest cells go on behind every surface


def ahmed_body(length=0.261, clearance=0.020, leg=0.008):
    """The body of shapes.ahmed as triangles: square back, rounded nose, four legs. Its front stands at x = 0, the floor is z = 0.

    The nose radius and the places of the legs are assumed, as in validation.ahmed: the paper does not give them.
    """
    width, height, edge = (length * part / 1044 for part in (389, 288, 100))
    turn = np.linspace(0, np.pi / 2, 65)
    x, inset = np.append(edge * (1 - np.cos(turn)), length), np.append(edge * (1 - np.sin(turn)), 0.0)
    corners = np.stack([np.column_stack([x, a * (width / 2 - inset), clearance + height / 2 + b * (height / 2 - inset)])
                        for a, b in ((-1, -1), (1, -1), (1, 1), (-1, 1))], axis=1).reshape(-1, 3)
    faces = [(0, 3, 2), (0, 2, 1)] + [(4 * len(x) - 4 + a, 4 * len(x) - 4 + b, 4 * len(x) - 4 + c) for a, b, c in ((0, 1, 2), (0, 2, 3))]
    for k in range(len(x) - 1):
        for a in range(4):
            b = (a + 1) % 4
            faces += [(4 * k + a, 4 * k + b, 4 * k + 4 + b), (4 * k + a, 4 * k + 4 + b, 4 * k + 4 + a)]
    meshes = [Mesh(corners, np.array(faces))]
    for along in (0.2, 0.7):
        for across in (-0.3, 0.3):
            meshes.append(cylinder((along * length, across * width), leg / 2, -0.002, clearance + 0.003))
    count = np.cumsum([0] + [len(m.vertices) for m in meshes])
    mesh = Mesh(np.concatenate([m.vertices for m in meshes]), np.concatenate([m.faces + n for m, n in zip(meshes, count)]),
                np.concatenate([np.full(len(m.faces), min(k, 1)) for k, m in enumerate(meshes)]))
    return surface.Body(mesh, (surface.Part("body"), surface.Part("legs"))), width * height


def flat_cylinder(cells, ratio, settle=30.0, averaged=60.0, side=5.0, **settings):
    """(tunnel, reading, drag coefficient, -Cp on the base) of a round cylinder with flat ends along the wind at Re 100 000.

    `cells` across the diameter, which is 1; `ratio` is its length. Nothing holds it, no floor is near, every edge is sharp.
    """
    held_ = cylinder((0.0, 0.0), 0.5, 0.0, ratio, sides=720)
    mesh = Mesh(held_.vertices[:, [2, 0, 1]], held_.faces)
    h = 1 / cells
    boxes = (Box(2 * h, (-0.1, -0.85, -0.85), (ratio + 2.3, 0.85, 0.85)), Box(4 * h, (-0.3, -1.1, -1.1), (ratio + 3.5, 1.1, 1.1)), Box(8 * h, (-0.6, -1.5, -1.5), (ratio + 6.0, 1.5, 1.5)))
    levels = int(round(np.log2(cells / 6))) + 1
    tunnel = SparseTunnel(surface.Body(mesh if mesh.signed_volume > 0 else mesh.flipped()), h, levels, speed=1.0, density=1.0, viscosity=1e-5, road=False, length=1.0,
                          margins=(5.0, 10.0, side, side), boxes=boxes, **{"half_storage": False, **settings})
    tunnel.run(settle)
    tunnel.run(averaged, tally=True)
    reading, skin = tunnel.reading(averaged), tunnel.skin()
    base = (skin.normal[:, 0] > 0.99) & (skin.foot[:, 0] > ratio - 1e-3)
    return tunnel, reading, reading.drag_area / (np.pi / 4), -float(np.average(skin.cp[base], weights=skin.area[base]))


def say_cylinder(cells, ratio, tunnel, r, cd, base):
    area = np.pi / 4
    air = tunnel.field((ratio, -0.05, -0.05), (ratio + 4, 0.05, 0.05), 0.02)
    u = np.nanmean(air.velocity[..., 0], axis=(1, 2))
    skin = tunnel.skin()
    x, friction = skin.foot[:, 0], skin.friction[:, 0]
    side = np.abs(skin.normal[:, 0]) < 0.1
    bins = np.digitize(x[side], np.linspace(0, ratio, 41))
    rub = np.array([friction[side][bins == k].mean() if (bins == k).any() else np.nan for k in range(1, 41)])
    back = np.flatnonzero(rub < 0)
    where = (f"on the side the air runs backwards up to {np.linspace(0, ratio, 41)[back[-1] + 1]:.2f}" if len(back) and back[-1] < 38
             else "on the side it runs backwards to the end")
    print(f"flat cylinder, length {ratio:g}, {cells} cells across: Cd {cd:.4f} +- {r.drag_area_error / area:.4f} (halves {r.halves[0] / area:.4f} {r.halves[1] / area:.4f}), "
          f"-Cp on the base {base:.4f}, blockage {tunnel.blockage:.2%}; reversed flow {(u < 0).sum() * 0.02:.2f} long; {where}; "
          f"{sum(v.fluid_cells for v in tunnel.lattice.levels) / 1e6:.1f} M cells, {tunnel.seconds:.0f} s of GPU", flush=True)
    print("  " + held(tunnel, r.lengths) + "\n  " + balanced(tunnel, r, area), flush=True)


def extruded(outline, low, high):
    """The body between y = low and high whose section is an outline (n, 2) in x and z, star-shaped about its middle."""
    n, middle = len(outline), outline.mean(axis=0)
    corners = np.concatenate([np.insert(outline, 1, y, axis=1) for y in (low, high)] + [[[middle[0], low, middle[1]], [middle[0], high, middle[1]]]])
    a, b = np.arange(n), (np.arange(n) + 1) % n
    mesh = Mesh(corners, np.concatenate([np.column_stack(f) for f in ((a, b, b + n), (a, b + n, a + n), (b, a, np.full(n, 2 * n)), (a + n, b + n, np.full(n, 2 * n + 1)))]))
    return mesh if mesh.signed_volume > 0 else mesh.flipped()


def wing(cells, incidence=8.0, span=0.2, settle=8.0, averaged=10.0, **settings):
    """(tunnel, reading, lift, drag, x, friction along the upper side) of the SD7003 at Re 60 000, quiet air, endless span.
    Written, but never flown so far.

    The chord is 1 and `cells` long: 320, 640 or 1280, so that the span holds whole blocks. The section is a spline
    through the published points; its trailing edge is sharp.
    """
    along = np.append(0, np.cumsum(np.hypot(*np.diff(SD7003, axis=0).T)))
    section = CubicSpline(along, SD7003)(np.linspace(0, along[-1], 1201)[:-1])
    a = np.radians(incidence)
    turned = section @ np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
    h = 1 / cells
    boxes = (Box(h, (-0.02, -9.0, -0.02), (0.75, 9.0, 0.10)), Box(2 * h, (0.6, -9.0, -0.24), (1.5, 9.0, 0.06)), Box(4 * h, (-0.2, -9.0, -0.35), (2.5, 9.0, 0.2)),
             Box(8 * h, (-0.5, -9.0, -0.6), (4.0, 9.0, 0.5)))
    tunnel = SparseTunnel(surface.Body(extruded(turned, -0.1, span + 0.1)), h, int(round(np.log2(cells * span / 8))) + 1, speed=1.0, density=1.0, viscosity=1 / 6e4,
                          road=False, span=span, length=1.0, margins=(3.0, 5.0, 0.0, 6.0), boxes=boxes, **{"half_storage": False, "calm": (0.4, 0.25), **settings})
    tunnel.run(settle)
    tunnel.run(averaged, tally=True)
    reading, skin = tunnel.reading(averaged), tunnel.skin()
    back, up = np.array([np.cos(a), 0, -np.sin(a)]), np.array([np.sin(a), 0, np.cos(a)])
    place, above = skin.foot @ back, (skin.normal @ up) > 0.3
    edges = np.linspace(0, 1, cells // 4 + 1)
    bin_ = np.clip(np.digitize(place[above], edges), 1, len(edges) - 1) - 1
    tangent = np.cross(np.array([0.0, 1.0, 0.0]), skin.normal[above])
    rub = np.bincount(bin_, np.einsum("ni,ni->n", skin.friction[above], tangent) * skin.area[above], len(edges) - 1)
    return tunnel, reading, reading.lift_area / span, reading.drag_area / span, 0.5 * (edges[1:] + edges[:-1]), rub / np.maximum(np.bincount(bin_, skin.area[above], len(edges) - 1), 1e-12)


def round_plate(cells, intensity=0.0, size=0.5, span=1.6, settle=40.0, averaged=60.0, **settings):
    """(tunnel, x, friction along x) of a plate with a half-round nose at Re 3450 on its thickness, which is 1; `cells` across it.

    The layer separates where the nose meets the flat and comes back as it turns turbulent. After 12 thicknesses the plate
    tapers off, so that its end sheds little. Gusts of `intensity` are made 5 to 4 thicknesses ahead of the nose.
    """
    turn = np.linspace(-np.pi / 2, np.pi / 2, 129)
    outline = np.concatenate([np.column_stack([0.5 - 0.5 * np.cos(turn), 0.5 * np.sin(turn)]), [[12, 0.5], [16, 0.01], [16, -0.01], [12, -0.5]]])
    mesh = extruded(outline, -1.0, span + 1.0)
    h = 1 / cells
    boxes = (Box(h, (-0.2, -9.0, -1.1), (5.5, 9.0, 1.1)), Box(min(2 * h, size / 10), (-5.4, -9.0, -1.6), (10.0, 9.0, 1.6)))
    gusts = Gusts(intensity, size, (-5.0, -9.0, -1.4), (-4.0, 9.0, 1.4)) if intensity else None
    tunnel = SparseTunnel(surface.Body(mesh), h, int(round(np.log2(0.2 * cells))) + 1, speed=1.0, density=1.0, viscosity=1 / 3450, road=False, span=span,
                          margins=(0.5, 0.35, 0.0, 0.5), boxes=boxes, gusts=gusts, **{"half_storage": False, "calm": (0.4, 0.5), **settings})
    unit = 1 / tunnel.length
    tunnel.run(settle * unit)
    tunnel.run(averaged * unit, tally=True)
    skin = tunnel.skin()
    flat = np.abs(skin.normal[:, 2]) > 0.99
    edges = np.arange(0.5, 10.0, 2 * h)
    place = np.digitize(skin.foot[flat, 0], edges)
    count = np.bincount(place, minlength=len(edges) + 1)
    rub = np.bincount(place, skin.friction[flat, 0], len(edges) + 1) / np.maximum(count, 1)
    return tunnel, 0.5 * (edges[1:] + edges[:-1]), rub[1:-1]


def bubble(x, friction):
    """(start, end) of the stretch where the mean friction points forward, from the end that is furthest back within it."""
    back = np.flatnonzero(friction < 0)
    if not len(back):
        return np.nan, np.nan
    last = back[-1]
    while last + 1 < len(x) and friction[last + 1] < 0:
        last += 1
    share = friction[last] / (friction[last] - friction[last + 1]) if last + 1 < len(x) else 0.0
    return float(x[back[0]]), float(x[last] + share * (x[1] - x[0]))


def cylinder(middle, radius, low, high, sides=96):
    turn = 2 * np.pi * np.arange(sides) / sides
    ring = np.column_stack([middle[0] + radius * np.cos(turn), middle[1] + radius * np.sin(turn)])
    corners = np.concatenate([np.column_stack([ring, np.full(sides, z)]) for z in (low, high)] + [[[*middle, low], [*middle, high]]])
    a, b = np.arange(sides), (np.arange(sides) + 1) % sides
    return Mesh(corners, np.concatenate([np.column_stack(f) for f in ((a, b, b + sides), (a, b + sides, a + sides),
                                                                     (b, a, np.full(sides, 2 * sides)), (a + sides, b + sides, np.full(sides, 2 * sides + 1)))]))


def gusts_ahead(low, high, intensity, size=GUST):
    """(Gusts made in a slab two gusts long that ends two gusts ahead of the box, the Box of fine cells from there to it)."""
    (x, y0, z0), (_, y1, z1) = low, high
    slab = (x - 4 * size, y0, z0), (x - 2 * size, y1, z1)
    return Gusts(intensity, size, *slab), Box(size / 8, (x - 4.3 * size, y0 - 0.3 * size, z0), (x + size, y1 + 0.3 * size, z1 + 0.3 * size))


def ahmed(cell, settle=7.0, averaged=9.0, coarse=4e-3, start=None, intensity=0.0, **settings):
    """(tunnel, reading, drag coefficient, share of the base and of the nose) of the 261 mm body at 13.6 m/s in its 0.4 x 0.5 m tunnel, floor at rest.

    The air is quiet, or carries gusts of `intensity` just ahead of the body.
    """
    body, area = ahmed_body()
    length = body.length
    boxes = (Box(2 * cell, (0.95 * length, -0.055, 0.0), (1.6 * length, 0.055, 0.10)), Box(4 * cell, (-0.06 * length, -0.06, 0.0), (1.9 * length, 0.06, 0.105)),
             Box(8 * cell, (-0.3 * length, -0.09, 0.0), (2.1 * length, 0.09, 0.13)))        # the reversed flow ends at 1.4 lengths: no seam before
    boxes = tuple(b for b in boxes if b.cell < coarse)
    if intensity:
        settings["gusts"], fine = gusts_ahead((0.0, -0.06, 0.0), (0.0, 0.06, 0.105), intensity)
        boxes += (fine,)
    tunnel = SparseTunnel(body, cell, int(round(np.log2(coarse / cell))) + 1, speed=13.6, viscosity=13.6 * length / (65000 * 1044 / 288), moving_road=False,
                          margins=(0.8, 1.5, 0.77, 1.18), boxes=boxes, **settings)
    if start is not None:
        tunnel.start_from(start)
    tunnel.run(settle)
    tunnel.run(averaged, tally=True)
    reading, skin = tunnel.reading(averaged), tunnel.skin()
    pressure = (skin.push - skin.friction * skin.area[:, None])[:, 0]
    base = (skin.normal[:, 0] > 0.99) & (skin.foot[:, 0] > length - 1e-4)
    nose = (skin.foot[:, 0] < length * 100 / 1044) & (skin.part == 0)
    return tunnel, reading, reading.drag_area / area, float(pressure[base].sum() / area), float(pressure[nose].sum() / area)


def base_pressure(skin, length=0.261, width=0.09725, low=0.020, height=0.072):
    """(-Cp averaged over the whole base, over 5 x 3 taps spread evenly on it). The paper averages up to 17 taps; where they sit is not known here."""
    on = (skin.normal[:, 0] > 0.99) & (skin.foot[:, 0] > length - 1e-4)
    y, z = np.meshgrid(width * (np.arange(5) + 0.5) / 5 - width / 2, low + height * (np.arange(3) + 0.5) / 3)
    taps = np.column_stack([np.full(y.size, length), y.ravel(), z.ravel()])
    return -float(np.average(skin.cp[on], weights=skin.area[on])), -float(np.nanmean(skin.onto(taps, np.tile([1.0, 0.0, 0.0], (len(taps), 1)))["cp"]))


def wake(tunnel, length=0.261, height=0.072, low=0.020):
    """(length of the reversed mean flow behind the base, furthest point over all heights, and the lowest -u in it) in heights and U."""
    air = tunnel.field((length, -0.02, low), (length + 3 * height, 0.02, low + height), 1e-3)
    u = np.nanmean(air.velocity[..., 0], axis=1)
    back = np.flatnonzero((u < 0).any(axis=1))
    return (back[-1] + 1) * air.cell / height if len(back) else 0.0, -float(np.nanmin(u))


def nose_bubble(tunnel, length=0.261, height=0.072, low=0.020):
    """Where the mean flow along the roof turns forward again behind the nose, m from the front; the nose itself ends at 25 mm."""
    skin = tunnel.skin()
    roof = (skin.normal[:, 2] > 0.99) & (skin.part == 0) & (np.abs(skin.foot[:, 1]) < 0.02) & (skin.foot[:, 2] > low + 0.9 * height)
    edges = np.arange(0.026, length, 2e-3)
    place = np.digitize(skin.foot[roof, 0], edges)
    rub = np.bincount(place, skin.friction[roof, 0], len(edges) + 1) / np.maximum(np.bincount(place, minlength=len(edges) + 1), 1)
    return bubble(0.5 * (edges[1:] + edges[:-1]), rub[1:-1])


def balance(tunnel, reading, front, back):
    """(drag area from the air's momentum between two sections, that of the links, the road's share, what the air between them gained and
    did not hand over, mass gained over the mass flow). The first two must agree: they share nothing but the flow."""
    (mass0, flow0, _), (mass1, flow1, _) = tunnel.section(front), tunnel.section(back)
    road, gained = tunnel.road_force(front, back), tunnel.gained(front, back)
    return flow0 - flow1 - road - gained, reading.drag_area, road, gained, mass1 / mass0 - 1


def balanced(tunnel, reading, unit, most=0.02):
    """One line for every log: the drag from the air's momentum against that from the links, with a warning above `most`.

    Taken between a section near the inlet and several behind the body, the furthest before the sponge. `unit` is an area.
    """
    if tunnel.lattice.half:
        return "balance: not given. In 16-bit storage rounding still moves the air's momentum by up to 7e-8 of itself in every step."
    low, step = tunnel.origin[0], tunnel.coarse

    def free(x):                                            # right beside a finer grid the road's share is cut in two: the first column there read 4 to 37 % off
        return all(tunnel.section(x + side) is not None for side in (-step, 0, step))
    front = next(x for x in low + step * np.arange(3, 60) if x > low + 0.15 * (tunnel.body.bounds[0, 0] - low) and free(x))
    sponge = low + tunnel.lattice.sponge[0] * step
    behind = [x for x in np.arange(sponge - step, tunnel.body.bounds[1, 0], -step) if free(x)]
    if not behind:
        return "balance: no section behind the body is free of finer grids"
    found = [balance(tunnel, reading, front, x) for x in behind[:: max(1, len(behind) // 3)][:4]]
    off = np.array([air / links - 1 for air, links, *_ in found])
    seams = [level.faces for level in tunnel.lattice.levels[1:]]
    faces, unpaid = sum(f["count"] + f["walled"] for f in seams), sum(f["unpaid"] for f in seams)
    line = (f"balance: drag from the air's momentum {np.mean([f[0] for f in found]) / unit:.4f}, from the links {reading.drag_area / unit:.4f} "
            f"({off.min():+.1%} to {off.max():+.1%} at {len(found)} sections; floor {found[0][2] / unit:.4f}, kept by the air {found[0][3] / unit:+.4f}, "
            f"mass {found[0][4]:+.1e}; {faces} seam faces repaid" + (f", {unpaid} not, because only solid lies beyond" if unpaid else "") + ")")
    return line + (f"  WARNING: more than {most:.0%}" if np.abs(off).max() > most else "")


def sections(tunnel, places):
    """{name: (Cp averaged over the whole cross-section, counted from the resting density)}, whatever the grid there."""
    ends = tunnel.origin + tunnel.blocks * 8 * tunnel.coarse
    found = {}
    for name, x in places.items():
        air = tunnel.field((x, tunnel.origin[1], 0.0), (x + tunnel.coarse, ends[1] - 2 * tunnel.coarse, ends[2] - 2 * tunnel.coarse), tunnel.coarse)
        found[name] = float(np.nanmean(air.pressure)) + tunnel.resting()
    return found


def ahead(tunnel, low, high, cell):
    """(rms of each component of the velocity over the wind, rms of Cp) of the air in a box: how quiet it is."""
    air = tunnel.field(low, high, cell)
    return np.sqrt(np.nanmean(air.stresses[..., :3], axis=(0, 1, 2))), float(np.sqrt(np.nanmean(air.pressure_rms ** 2)))


def held(tunnel, lengths):
    """One line on whether the wind ahead of the body stayed what it was."""
    (u0, p0), (u1, p1) = tunnel.steadiness(lengths)
    drag = tunnel.history()[1][-round(lengths / tunnel.sample_lengths):]
    tone, size = loudest(drag, tunnel.sample_lengths)
    return (f"wind ahead of the body: speed {u0:.5f} at first and {u1:.5f} at last, Cp {p0:+.4f} and {p1:+.4f}; drag swings by {drag.std() / drag.mean():.1%} rms, "
            f"most at {tone:.2f} cycles per length ({size / drag.mean():.1%})")


def loudest(values, spacing):
    """(cycles per body length, amplitude) of the strongest swing in a history. One sharp tone far above the rest means trapped sound."""
    window = np.hanning(len(values))
    size = 2 * np.abs(np.fft.rfft((values - values.mean()) * window)) / window.sum()
    k = int(size[1:].argmax()) + 1
    return float(np.fft.rfftfreq(len(values), spacing)[k]), float(size[k])


def say_ahmed(cell, tunnel, r, cd, base, nose):
    area, skin = r.drag_area / cd, tunnel.skin()
    friction = skin.by_part(2)[1][:, 0] / area
    print(f"Ahmed {cell * 1e3:g} mm: Cx {cd:.4f} +- {r.drag_area_error / area:.4f} (halves {r.halves[0] / area:.4f} {r.halves[1] / area:.4f}), base {base:.4f}, "
          f"nose {nose:.4f}, friction {friction.sum():.4f}, legs {r.area[1, 0] / area:.4f}, Cl {r.lift_area / area:+.4f}; "
          f"{sum(v.fluid_cells for v in tunnel.lattice.levels) / 1e6:.1f} M cells, blockage {tunnel.blockage:.3f}, {tunnel.seconds:.0f} s of GPU, "
          f"y+ median {np.median(skin.yplus):.1f}", flush=True)
    print("  " + held(tunnel, r.lengths), flush=True)
    step, length, height = tunnel.coarse, 0.261, 0.072
    end = tunnel.origin[0] + (tunnel.blocks[0] * 8 - 3) * step
    cp = sections(tunnel, {"inlet": tunnel.origin[0] + step, "2 heights ahead": -2 * height, "1 height ahead": -height, "15 mm ahead": -0.015,
                           "beside the middle": length / 2, "outlet": end})
    print("  Cp over the whole section, from the resting density: " + ", ".join(f"{name} {value:+.4f}" for name, value in cp.items()), flush=True)
    print("  " + balanced(tunnel, r, area), flush=True)
    reach, speed = wake(tunnel)
    off, on = nose_bubble(tunnel)
    print(f"  reversed flow behind the base: {reach:.2f} heights long, {speed:.2f} U at most; on the roof friction points forward from {1e3 * off:.0f} to {1e3 * on:.0f} mm", flush=True)
    whole, taps = base_pressure(skin)
    aside = cp["beside the middle"] - tunnel.resting()
    print(f"  -Cp on the base counted from the pressure beside the body: {whole + aside:.4f}, over the taps {taps + aside:.4f}", flush=True)
    gust, sound = ahead(tunnel, (-0.018, -0.05, 0.03), (-0.013, 0.05, 0.09), 1e-3)
    print(f"  -Cp on the base: {whole:.4f} over all of it, {taps:.4f} over 15 taps; 15 mm ahead of the nose the velocity swings by "
          f"{', '.join(f'{100 * g:.3f}' for g in gust)} % (u, v, w) and Cp by {sound:.4f}", flush=True)


def car_boxes(cell, body):
    """Fine cells in the wake: `cell` through the reversed flow right behind the car, twice that for a whole car length, then four and eight times."""
    (x0, _, _), (x1, _, top) = body.bounds
    side, length = body.bounds[1, 1], body.length
    return (Box(cell, (x1 - 0.18 * length, -side - 0.003, 0.0), (x1 + 0.22 * length, side + 0.003, top + 0.003)),
            Box(2 * cell, (x0 - 0.02 * length, -side - 0.005, 0.0), (x1 + length, side + 0.005, top + 0.006)),
            Box(4 * cell, (x0 - 0.1 * length, -side - 0.016, 0.0), (x1 + 1.4 * length, side + 0.016, top + 0.016)),
            Box(8 * cell, (x0 - 0.3 * length, -side - 0.04, 0.0), (x1 + 2.0 * length, side + 0.04, top + 0.045)))


def edges(places, parts, normals, reach, bend=40.0):
    """Which cells at walls lie within `reach` of a place where their own part's surface turns by more than `bend` degrees."""
    turned = np.zeros(len(places), bool)
    for part in np.unique(parts):
        own = np.flatnonzero(parts == part)
        away, near = cKDTree(places[own]).query(places[own], k=min(24, len(own)), distance_upper_bound=reach, workers=2)
        alike = np.einsum("nki,ni->nk", normals[own][np.minimum(near, len(own) - 1)], normals[own])
        turned[own] = ((alike < np.cos(np.radians(bend))) & np.isfinite(away)).any(axis=1)
    return turned


def where_drag_is_missing(body, whole, sharp, away, reach=0.6e-3):
    """The `focus` of a SparseTunnel by words in the names of parts: all of the walls of `whole`, only the edges of `sharp`, and
    nothing near `away`: parts that turn and narrow gaps, where a seam goes wrong."""
    names = [part.name for part in body.parts]
    all_of = [k for k, name in enumerate(names) if any(word in name for word in whole)]
    none_of = [k for k, name in enumerate(names) if any(word in name for word in away)]
    edge_of = [k for k, name in enumerate(names) if any(word in name for word in sharp)]

    def chosen(places, parts, normals):
        held, some = np.isin(parts, all_of).astype(int), np.flatnonzero(np.isin(parts, edge_of))
        held[some] = edges(places[some], parts[some], normals[some], reach)
        held[np.isin(parts, none_of)] = -1
        return held
    return chosen


def car_tunnel(cell, speed=20.0, coarse=8e-3, intensity=0.0, partly=False, wake=None, **settings):
    """Your own car on a moving road, its wheels rolling; moments about the road under the front axle.

    The air is quiet, as in a hall, or carries gusts of `intensity` just ahead of the car. With `partly` only some walls get
    cells of this size and the others twice as large ones. Which ones is said by focus.json beside the car's own file: the
    three lists of words of where_drag_is_missing. `wake` is the cell of the finest box behind the car, if not `cell` itself.
    """
    from ..geometry.own import own_car, own_file
    body = surface.car_body(own_car(), speed)
    boxes = car_boxes(wake or (2 * cell if partly else cell), body)
    if partly:
        settings["focus"] = where_drag_is_missing(body, **json.loads((own_file().parent / "focus.json").read_text()))
    if intensity:
        (x, y0, _), (_, y1, top) = body.bounds
        settings["gusts"], fine = gusts_ahead((x, y0 - 0.01, 0.0), (x, y1 + 0.01, top + 0.01), intensity)
        boxes += (fine,)
    levels = int(round(np.log2(coarse / cell))) + 1
    return SparseTunnel(body, cell, levels, speed, about=(0.0, 0.0, 0.0),
                        **{"half_storage": False, "trail": round(TRAIL / cell), "boxes": boxes, "margins": (1.0, 2.8, 0.9, 1.0), **settings})


def layer(skin):
    """Thickness of the layer at the wall in cells, for each cell at a wall, as if it were laminar and even with the wind outside.

    From Blasius: thickness 5 / sqrt(Re_x) and slope at the wall 0.332 U sqrt(Re_x) / x give 1.66 U / (du/dn). A turbulent
    layer is thicker than that, but its viscous part, which this stands for, is not.
    """
    return 0.415 * skin.per_metre * skin.cell / np.maximum(skin.yplus, 1e-3) ** 2


def behind_edges(skin, share=0.02, strip=1e-3):
    """Share of the friction drag that arises within the first `share` of the length behind where each strip of a surface begins.

    A strip is a part's cells of one side (the axis its wall faces) and 1 mm of width; its first cell is taken as the edge.
    """
    axis = np.argmax(np.abs(skin.normal), axis=1)
    held = axis > 0                                             # walls that face the wind have no friction along it
    side = 2 * axis + (skin.normal[np.arange(len(axis)), axis] > 0)
    across = np.floor(np.where(axis == 2, skin.foot[:, 1], skin.foot[:, 2]) / strip).astype(int)
    group = np.unique(np.column_stack([skin.part, side, across])[held], axis=0, return_inverse=True)[1].ravel()
    x, rub = skin.foot[held, 0], (skin.friction[:, 0] * skin.area)[held]
    first, last = np.full(group.max() + 1, np.inf), np.full(group.max() + 1, -np.inf)
    np.minimum.at(first, group, x)
    np.maximum.at(last, group, x)
    ahead = x - first[group] < share * (last - first)[group]
    return float(rub[ahead].sum() / (skin.friction[:, 0] * skin.area).sum())


def write_flow(tunnel, folder, tag, cell=1e-3, low=LOW, high=HIGH):
    """flow_<tag>.npz: the mean air of a box, one instant, and the size of the fluctuations."""
    mean, now = tunnel.field(low, high, cell), tunnel.field(low, high, cell, now=True)
    held = {"velocity": mean.velocity, "pressure": mean.pressure, "rms": mean.rms, "pressure_rms": mean.pressure_rms,
            "velocity_now": now.velocity, "pressure_now": now.pressure}
    np.savez(Path(folder) / f"flow_{tag}.npz", low=mean.low, cell=cell, speed=tunnel.speed, solver_cell=tunnel.cell, solid=mean.solid,
             **{name: np.nan_to_num(value).astype(np.float16) for name, value in held.items()})
    return mean


def write_surface(tunnel, folder, tag, mesh):
    """surface_<tag>.npz: pressure, friction and y+ at the corners of the even mesh in the file `mesh` (figures/blender/skin.py)."""
    with np.load(mesh) as held:
        vertices, faces, part, names = held["vertices"], held["faces"], held["part"], [str(n) for n in held["names"]]
    where = np.array([tunnel.names.index(n) for n in names])
    skin = tunnel.skin()
    found = skin.onto(vertices.astype(float), surface.corner_normals(vertices.astype(float), faces),
                               where[surface.corner_parts(faces, part, len(vertices))])
    whole, rub = skin.by_part(len(tunnel.names))
    pressure, links = (whole - rub)[where], float(whole[:, 0].sum())
    contact = whole[[k for k in range(len(tunnel.names)) if k not in where]].sum(axis=0)     # the patches under the wheels
    a, b = surface.summed(vertices, faces, found["cp"], found["friction"])
    print(f"drag area, cm2: links {1e4 * links:.3f} = parts {1e4 * whole[where, 0].sum():.3f} + contact patches {1e4 * contact[0]:.3f}; "
          f"added up over the map {1e4 * a[:, 0].sum():.3f} pressure (links {1e4 * pressure[:, 0].sum():.3f}) "
          f"and {1e4 * b[:, 0].sum():.3f} friction (links {1e4 * (whole[where, 0] - pressure[:, 0]).sum():.3f}); "
          f"{np.isnan(found['cp']).mean():.1%} of the corners touch no air", flush=True)
    np.savez(Path(folder) / f"surface_{tag}.npz", vertices=vertices, faces=faces, part=part, names=np.array(names), cp=found["cp"], cp_rms=found["cp_rms"],
             friction=found["friction"], slope=found["slope"], yplus=found["yplus"], drag_area=np.column_stack([pressure[:, 0], whole[where, 0] - pressure[:, 0]]),
             lift_area=np.column_stack([pressure[:, 2], rub[where, 2]]), area=whole[where], pressure_area=pressure, contact=contact, speed=tunnel.speed, solver_cell=tunnel.cell)
    return vertices, faces, part, found


def write_along(tunnel, folder, tag, lengths, low=-0.0574, high=0.2035):
    """along_<tag>.npz: the drag ahead of each station along the car, [station, part, (pressure, friction)] in m2, from the forces on the links.

    The maps on the skin lose a tenth of the drag at sharp edges; this does not. The last station holds the whole of each part.
    """
    skin = tunnel.skin()
    whole, rub = skin.by_part(len(tunnel.names))
    friction = skin.friction[:, 0] * skin.area
    curves = [surface.built_up(skin.foot[own, 0], np.column_stack([skin.push[own, 0] - friction[own], friction[own]]), low, high)
              for own in (skin.part == k for k in range(len(tunnel.names)))]
    drag = np.stack([c[1] for c in curves], axis=1)
    off = np.abs(drag[-1] - np.column_stack([whole[:, 0] - rub[:, 0], rub[:, 0]])).max()
    if off > 1e-9:
        raise RuntimeError(f"The drag along the car ends {off:.1e} m2 away from that of its parts.")
    np.savez(Path(folder) / f"along_{tag}.npz", x=curves[0][0], drag=drag, names=np.array(tunnel.names), lengths=lengths)


def film_from(rescue, folder, tag, frames=240, lengths=1.5, settle=0.1, **settings):
    """Go on from the air that `car` left in its rescue file, on the same grid, and film it. Also writes along_<tag> from the film's own average."""
    room(folder)
    tunnel = car_tunnel(**settings)
    resume(tunnel, rescue)
    room(folder)
    tunnel.lattice.run(round(settle * tunnel.strides_per_length), 8)
    tunnel.lattice.reset()
    write_film(tunnel, folder, tag, frames, lengths, tally=1)
    write_along(tunnel, folder, tag, lengths)
    whole, _ = tunnel.skin().by_part(len(tunnel.names))
    print(f"{frames} instants over {lengths:g} lengths; drag of the film's own average {1e4 * whole[:, 0].sum():.2f} cm2", flush=True)


def resume(tunnel, rescue):
    """Give a tunnel the air of a rescue file. Its grid must be the one that the file comes from."""
    with np.load(rescue) as held_:
        air = [held_[f"arr_{level.depth}"] for level in tunnel.lattice.levels]
    if [len(a) for a in air] != [level.count * 512 for level in tunnel.lattice.levels]:
        raise ValueError("The rescue file belongs to another grid.")
    tunnel.lattice.set_state([np.nan_to_num(a.astype(np.float32)) for a in air])


def write_film(tunnel, folder, tag, frames=240, lengths=1.5, cell=1e-3, tally=0):
    """film_<tag>/: evenly spaced instants of the loss of total pressure, packed as the pictures want them."""
    from ..figures.blender import data
    kept = Path(folder) / f"film_{tag}"
    kept.mkdir(exist_ok=True)
    shoot = tunnel.camera(LOW, HIGH, cell)
    steps = max(1, round(lengths / frames * tunnel.strides_per_length))
    apart = steps / tunnel.strides_per_length * tunnel.length / tunnel.speed

    def keep(frame, make):
        now = make()
        box = data.Box(np.nan_to_num(now.velocity), np.nan_to_num(now.pressure), now.solid, now.low, cell, tunnel.speed, tunnel.cell)
        part = kept / f"{frame:04d}.part"
        with part.open("wb") as file:
            np.savez_compressed(file, **data.pack(box.loss), low=now.low, cell=cell, speed=tunnel.speed, solver_cell=tunnel.cell, apart=apart)
        part.rename(part.with_suffix(".npz"))               # so that a half-written instant is never read
    with ThreadPoolExecutor(3) as hands:                    # packing takes longer than looking, and the GPU need not wait for it
        waiting = []
        for frame in range(frames):
            tunnel.lattice.run(steps, steps, tally)
            waiting.append(hands.submit(keep, frame, shoot()))
            if len(waiting) > 4:
                waiting.pop(0).result()
        for left in waiting:
            left.result()


def room(folder=Path("."), least=1.5e9):
    """Print what this process and the computer have left, and stop before the disk is full."""
    import resource
    import shutil
    import subprocess
    from .lattice import _device
    free = shutil.disk_usage(folder).free
    swap = subprocess.run(["sysctl", "-n", "vm.swapusage"], capture_output=True, text=True).stdout.split()
    print(f"free disk {free / 1e9:.1f} GB, swap used {swap[5] if len(swap) > 5 else 'unknown'}, GPU buffers {_device().currentAllocatedSize() / 1e9:.2f} GB, "
          f"most memory of this process {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e9:.2f} GB", flush=True)
    if free < least:
        raise RuntimeError("Less than 1.5 GB of disk is free.")


def report(tunnel, reading, wheelbase):
    front, rear = axle_loads(reading, 0.0, wheelbase)
    scale = 1e4
    lines = [f"cell {tunnel.cell * 1e3:g} mm, {tunnel.speed:g} m/s, Re {tunnel.reynolds:.3g}, blockage {tunnel.blockage:.2%}, "
             f"{sum(v.fluid_cells for v in tunnel.lattice.levels) / 1e6:.1f} M cells, {tunnel.seconds:.0f} s of GPU",
             f"CdA {scale * reading.drag_area:.2f} +- {scale * reading.drag_area_error:.2f} cm2 over {reading.lengths:.1f} lengths "
             f"(halves {scale * reading.halves[0]:.2f}, {scale * reading.halves[1]:.2f}), ClA {scale * reading.lift_area:.2f} +- {scale * reading.lift_area_error:.2f}",
             held(tunnel, reading.lengths),
             balanced(tunnel, reading, 1e-4),
             f"downforce over q with the drag held at the road, as at a steady speed: front axle {scale * front:.2f}, rear axle {scale * rear:.2f} cm2"]
    skin = tunnel.skin()
    thick, (whole, friction) = layer(skin), skin.by_part(len(reading.names))
    rub, slope = (np.linalg.norm(values, axis=1) * skin.area for values in (skin.friction, skin.slope))
    order = np.argsort(thick)
    share = np.cumsum(rub[order]) / rub.sum()
    lines.append(f"layer at the wall, cells: a quarter of the friction where it is under {thick[order][np.searchsorted(share, 0.25)]:.1f}, half under "
                 f"{thick[order][np.searchsorted(share, 0.5)]:.1f}, three quarters under {thick[order][np.searchsorted(share, 0.75)]:.1f}; "
                 f"y+ median {np.median(skin.yplus):.1f}, 95 % under {np.quantile(skin.yplus, 0.95):.1f}; "
                 f"the slope of the mean speed holds {slope.sum() / rub.sum():.0%} of the friction, gusts the rest; "
                 f"{behind_edges(skin):.0%} of the friction drag in the first 2 % behind an edge")
    lines.append("a layer that leaves the wall has about 1/3.8 of these cells to its half-thickness; at 1, 0.5 and 0.25 it breaks up at 0.9, 0.65 and 0.3 of the right rate")
    rows = np.vstack([np.column_stack([whole[:, 0], friction[:, 0], whole[:, 2]]), [whole[:, 0].sum(), friction[:, 0].sum(), whole[:, 2].sum()]])
    for name, (all_, drag, lift) in zip((*reading.names, "all"), rows * scale):
        lines.append(f"  {name[:24]:24s} {all_:7.3f}  pressure {all_ - drag:7.3f}  friction {drag:7.3f}  lift {lift:7.3f}")
    return "\n".join(lines)


def car(cell, tag, folder, settle=6.0, averaged=10.0, frames=0, speed=20.0, start=None, note="", rescue=None, **settings):
    """Fly the car and write everything that is known about it into `folder`, where skin.npz, the mesh of the maps, must lie. `start` (m) is the cell of a short coarser flight whose air to begin with.

    `rescue` is a file for the air and the forces so far, written anew every two lengths: a tenth of a full checkpoint, enough to go on from.
    """
    room(folder)
    tunnel = car_tunnel(cell, speed, **settings)
    print("million cells", [round(v.fluid_cells / 1e6, 2) for v in tunnel.lattice.levels], f"{tunnel.lattice.work * tunnel.strides_per_length:.2e} updates per length", flush=True)
    if start is not None:
        first = car_tunnel(start, speed, half_storage=True)
        first.run(4.0)
        tunnel.start_from(first)
        del first
        gc.collect()
    room(folder)
    tunnel.run(settle)
    done = 0.0
    while done < averaged - 1e-9:
        part = min(2.0, averaged - done)
        tunnel.run(part, tally=True)
        done += part
        r = tunnel.reading(done)
        print(f"{done:g} lengths averaged: CdA {1e4 * r.drag_area:.2f}, last two {1e4 * tunnel.reading(part).drag_area:.2f} cm2; {balanced(tunnel, r, 1e-4)}", flush=True)
        if rescue is not None:
            np.savez(rescue, *[a.astype(np.float16) for a in tunnel.instant()], samples=tunnel.samples, spacing=tunnel.sample_lengths)
    reading = tunnel.reading(averaged)
    words = report(tunnel, reading, WHEELBASE)
    print(words, flush=True)
    room(folder)
    write_flow(tunnel, folder, tag)
    write_flow(tunnel, folder, f"{tag}_wing", tunnel.cell, *WING)
    write_surface(tunnel, folder, tag, Path(folder) / "skin.npz")
    write_along(tunnel, folder, tag, averaged)
    lengths, drag, lift = tunnel.history()
    np.savez(Path(folder) / f"history_{tag}.npz", lengths=lengths, drag_area=drag, lift_area=lift, settled=settle)
    storage = "16-bit" if tunnel.lattice.half else "32-bit"
    (Path(folder) / f"README_{tag}.txt").write_text(
        f"{note}\n{storage}, {settle:g} car lengths of air before the average, {averaged:g} in it.\n{words}\n\n"
        f"flow_{tag}.npz: mean, fluctuation and one instant of the air at 1 mm. flow_{tag}_wing.npz: the same round the front wing at the finest cell.\n"
        f"surface_{tag}.npz: pressure, friction and y+ on skin.npz; nan where no air touches the surface; drag_area by part from the forces on the links,\n"
        f"and contact, the drag of the patches under the wheels, which are no part of the skin. history_{tag}.npz: drag and lift against time.\n")
    if frames:
        write_film(tunnel, folder, tag, frames)
    return tunnel, reading


def main(argv=None):
    parser = argparse.ArgumentParser(description="Fly the car in the sparse wind tunnel.")
    parser.add_argument("what", choices=("ahmed", "car"))
    parser.add_argument("cell", type=float, help="mm")
    parser.add_argument("--tag", default="run")
    parser.add_argument("--folder", type=Path, help="for the results; out/ and the name of the folder that holds the car's file, if not given")
    parser.add_argument("--settle", type=float, default=6.0, help="body lengths of air before the average")
    parser.add_argument("--averaged", type=float, default=10.0)
    parser.add_argument("--frames", type=int, default=0)
    parser.add_argument("--speed", type=float, default=20.0)
    parser.add_argument("--start", type=float, default=0.0, help="mm; begin with the air of a short flight with such cells")
    parser.add_argument("--partly", action="store_true", help="this cell only on the wings, the guides and the sharp edges, twice as large elsewhere")
    parser.add_argument("--wake", type=float, default=0.0, help="mm; cells of the finest box behind the car, if not the finest ones")
    parser.add_argument("--turbulence", type=float, default=0.0, help="percent of the wind speed, made just ahead of the body")
    parser.add_argument("--note", default="", help="a line for the README beside the files")
    given = parser.parse_args(argv)
    if given.what == "ahmed":
        room()
        say_ahmed(given.cell * 1e-3, *ahmed(given.cell * 1e-3, given.settle, given.averaged, intensity=given.turbulence / 100))
        room()
        return
    from ..geometry.own import own_file
    car(given.cell * 1e-3, given.tag, given.folder or Path("out") / own_file().parent.name, settle=given.settle, averaged=given.averaged, frames=given.frames, speed=given.speed, note=given.note, intensity=given.turbulence / 100, partly=given.partly, start=given.start * 1e-3 or None, wake=given.wake * 1e-3 or None)


if __name__ == "__main__":
    main()
