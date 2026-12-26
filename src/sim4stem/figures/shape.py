# © 2026 Ermis Tatsis. All rights reserved.
"""Pictures of the 3D model itself: what a redesign moved, and what of the body must stay.

Both use the ray tracer of render.py. Its pressure channel carries the move of the surface, and
its one-level skin, made for vortices, draws the body as a ghost round the parts that must stay.
"""

from dataclasses import replace

import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from scipy.ndimage import gaussian_filter
from scipy.spatial import cKDTree

from ..geometry import car as cars, lightest as least, testcar, versions as pair
from ..geometry.voxel import voxelise
from . import render
from .style import AQUA, BLUE, GRID, INK, ORANGE, QUIET, YELLOW, plt, save

DENSITY = {"body": 0.19, "wheel": 1.15, "axle": 1.6, "*": 1.0}      # g/cm3, assumed
DRAG, INCLINE = 0.985, 2.25                                         # car A's, borrowed: a mesh has neither
SOURCE = "Generated test car, densities assumed,\ndrag and friction borrowed from car A."
REDESIGN = {"deck": 46.0, "pod_half_width": 29.0, "rim": 0.7}       # mm: deck 1 lower, pods 0.5 wider on each side, rims 0.1 thinner
VIEWS = ((-0.24, -0.30, 0.24), (0.110, 0.034, 0.026), 18.5), ((0.47, -0.27, 0.23), (0.112, 0.034, 0.026), 18.5)      # eye, target, degrees
CELL, SMOOTH = 0.3e-3, 0.9                   # m; cells: rims of 0.7 mm must survive the rounding
POLES = LinearSegmentedColormap.from_list("moved", ["#1757ac", "#338ced", "#9dc8f7", "#c9cbd0", "#f3a9a0", "#eb6263", "#b52a2c"])     # render.PRESSURE
KEPT = {least.CARGO_CELL: YELLOW, least.WALL_CELL: ORANGE, least.SEAT_CELL: AQUA}
GHOST = "#9dc8f7"


def _linear(colour, shine):
    return (*((int(colour[i:i + 2], 16) / 255) ** 2.2 for i in (1, 3, 5)), shine)


def _corner(geometry, cell):
    """Where the corner of geometry.flow_grid(cell) lies in the car's frame."""
    low, high = geometry.mesh.bounds
    return np.array([low[0], -np.ceil(max(-low[1], high[1]) / cell) * cell, 0.0])


def _moves(found, corner, cell=0.7e-3, rim=6):
    """(texture, corner) with the move of the nearest surface patch in the pressure channel, in mm."""
    low, high = (np.array(bound) - corner for bound in found.new.mesh.bounds)
    start = low - rim * cell
    shape = np.ceil((high - low) / cell).astype(int) + 2 * rim
    at = start + (np.stack(np.meshgrid(*map(np.arange, shape), indexing="ij"), axis=-1) + 0.5) * cell
    away, near = cKDTree(found.points - corner).query(at.reshape(-1, 3), distance_upper_bound=4 * cell)
    moved = np.append(1e3 * found.distance, 0.0)[near].reshape(shape)
    none = np.zeros(shape)
    return render.texture(none, none, moved, none), start, cell


def draw_versions(found, told, path, source=""):
    """The new car from two sides, red where material was added and blue where it was removed, over what each region is worth."""
    largest = 1e3 * np.quantile(np.abs(found.distance[np.abs(found.distance) > pair.STILL]), 0.98) if found.regions and (np.abs(found.distance) > pair.STILL).any() else 1.0
    limit = next((step for step in (0.1, 0.2, 0.5, 1, 2, 5, 10) if largest <= step), 20)
    shell = render.shell(found.new, CELL, smooth=SMOOTH)
    car, (air, low, cell) = (render.texture(shell.distance, shell.part), shell), _moves(found, _corner(found.new, CELL))
    images = [render.draw(car, air, low, cell, render.camera(*view), size=(800, 560), by_pressure=True, pressure_range=(-limit, limit)) for view in VIEWS]
    values = [1e3 * t for t in told.regions] if told else [1e6 * r.volume for r in found.regions]
    rows = [(region.name, value) for region, value in zip(found.regions, values)]
    rows, rest = rows[:9], rows[9:]
    if rest:
        rows.append((f"{len(rest)} more regions", sum(value for _, value in rest)))
    if told and told.drag:
        rows.append(("air drag" + {"area": " (assumed)", "given": " (given)"}[told.drag_basis], 1e3 * told.drag))
    unit = "ms" if told else "cm³"
    tall = 4.95 + 0.27 * max(len(rows), 1)
    figure = plt.figure(figsize=(10, tall))
    title = f"The new version is {abs(1e3 * told.total):.1f} ms {'faster' if told.total < 0 else 'slower'}" if told else "What the new version changed"
    figure.text(0.03, 1 - 0.22 / tall, title, fontsize=15, fontweight="bold", va="top")
    figure.text(0.03, 1 - 0.55 / tall, "How far the surface moved from the old version to the new one. Red was added, blue was removed.", color=QUIET, va="top")
    for k, (image, name) in enumerate(zip(images, ("From the front", "From behind"))):
        axis = figure.add_axes((0.5 * k, 1 - (0.85 + 3.5) / tall, 0.5, 3.5 / tall))
        axis.imshow(np.clip(image, 0, 1), interpolation="none", aspect="auto"), axis.axis("off")
        axis.text(48 if k == 0 else 24, 40, name, fontsize=10.5, fontweight="bold")
    scale = figure.add_axes((0.755, 0.55 / tall, 0.21, 0.1 / tall))
    scale.imshow(np.linspace(0, 1, 256)[None], aspect="auto", cmap=POLES, extent=(-limit, limit, 0, 1))
    scale.set_yticks([]), scale.set_xticks((-limit, 0, limit)), scale.grid(False)
    scale.set_title("surface moved, mm", fontsize=9, fontweight="normal", pad=5, color=QUIET)
    if rows:
        bars = figure.add_axes((0.30, 0.18 / tall, 0.40, 0.27 * len(rows) / tall))
        names, sizes = zip(*rows)
        bars.barh(range(len(rows)), sizes, height=0.55, color=[BLUE if size < 0 else ORANGE for size in sizes])
        bars.axvline(0, color=GRID, lw=1)
        for row, size in enumerate(sizes):
            bars.annotate((f"{size:+.1f}" if told else f"{size:+.2f}").replace("-", "−"), (size, row), (5 if size >= 0 else -5, 0), textcoords="offset points", va="center", ha="left" if size >= 0 else "right")
        room = 0.22 * max(np.ptp([0, *sizes]), 1e-9)
        bars.set_xlim(min(0, *sizes) - room, max(0, *sizes) + room), bars.set_xticks([]), bars.grid(False)
        bars.set_yticks(range(len(rows)), names), bars.invert_yaxis(), bars.tick_params(axis="y", labelcolor=INK)
        bars.set_title("Change of the finish time by region, ms" if told else f"Change of the volume by region, {unit}")
    if told:
        text = {"equal": "Air drag is assumed equal:\nthe models do not contain it.", "area": "Air drag is assumed to follow\nthe frontal area.",
                "given": "Air drag as given for\neach version."}[told.drag_basis]
        figure.text(0.755, 1.35 / tall, text, color=QUIET, va="bottom", linespacing=1.4)
    figure.text(0.755, 1.95 / tall, source, color=QUIET, va="bottom", linespacing=1.4)
    save(figure, path)


def _core(geometry, found, rim=6):
    """(Shell of what must stay and the other parts, texture of today's body, its corner, its cell), from the lightest-body cells."""
    cell = found.cell
    low, high = geometry.mesh.bounds
    before = np.maximum(np.ceil((found.origin - low) / cell).astype(int), 0) + rim
    origin = found.origin - before * cell
    shape = np.maximum(np.ceil((high - origin) / cell).astype(int), before + found.kind.shape) + rim
    solid, part = np.zeros(shape, dtype=bool), np.zeros(shape, dtype=np.uint8)
    for body in geometry.bodies:
        if body.role not in ("body", "cartridge"):
            solid |= voxelise(body.mesh, cell, origin, tuple(shape)).solid
    part[solid] = 1
    box = tuple(slice(b, b + n) for b, n in zip(before, found.kind.shape))
    for number, kind in enumerate(KEPT):
        solid[box] |= found.kind == kind
        part[box][found.kind == kind] = (0, 2, 3)[number]
    for _ in range(3):                          # the colour of a cell next to a part, where the smoothed surface may lie
        for axis in range(3):
            for step in (1, -1):
                near = np.roll(np.where(solid, part, 255).astype(np.uint8), step, axis=axis)
                part = np.where(solid | (near == 255), part, near)
    whole = np.zeros(shape, dtype=np.float32)
    whole[box] = found.kind != least.AIR
    coarse = 2
    fits = tuple(slice(0, n - n % coarse) for n in shape)
    ghost = whole[fits].reshape(*(v for n in shape for v in (n // coarse, coarse))).mean(axis=(1, 3, 5))
    ghost = gaussian_filter(ghost, 0.8)
    return render.of_cells(solid, part, origin, cell, SMOOTH), render.texture(ghost, np.ones_like(ghost), np.zeros_like(ghost), np.zeros_like(ghost)), origin, coarse * cell


def draw_lightest(geometry, found, value, saving, path, source=""):
    """What must stay, inside a ghost of today's body, over the grams of each part."""
    shell, air, low, cell = _core(geometry, found)
    car = render.texture(shell.distance, shell.part), shell
    colours = [_linear(KEPT[least.CARGO_CELL], 0.2), _linear("#3a3d44", 0.25), _linear(KEPT[least.WALL_CELL], 0.2), _linear(KEPT[least.SEAT_CELL], 0.2)]
    turn = _corner(geometry, found.cell)            # the views are given from the corner of the flow grid
    images = [render.draw(car, air, low, cell, render.camera(np.add(eye, turn), np.add(target, turn), angle), size=(800, 560), iso=0.5, opacity=0.22,
                          speed_range=(0.0, 1.0), paint=colours, air_map=render.ramp(GHOST, GHOST)) for eye, target, angle in VIEWS]
    figure = plt.figure(figsize=(10, 7.3))
    share = 100 * found.must_stay / found.volume
    figure.text(0.03, 0.970, f"{share:.0f} % of this body must stay", fontsize=15, fontweight="bold", va="top")
    figure.text(0.03, 0.925, "What the rules ask for, inside a ghost of today's body. The rest could go as far as the rules care. Strength is not checked.", color=QUIET, va="top")
    for k, image in enumerate(images):
        axis = figure.add_axes((0.5 * k, 0.405, 0.5, 0.4795))
        axis.imshow(np.clip(image, 0, 1), interpolation="none", aspect="auto"), axis.axis("off")
    names = {least.CARGO_CELL: "Virtual cargo", least.WALL_CELL: "Chamber wall, 3 mm", least.SEAT_CELL: f"Axle seats, {1e3 * found.wall:g} mm (assumed)"}
    for row, (kind, name) in enumerate(names.items()):
        figure.text(0.055 + (0.0, 0.135, 0.31)[row], 0.375, "■", color=KEPT[kind], fontsize=11, va="center")
        figure.text(0.075 + (0.0, 0.135, 0.31)[row], 0.375, name, va="center")
    weighs = found.density is not None
    amount = 1e3 * found.density if weighs else 1e6
    bars = figure.add_axes((0.235, 0.06, 0.40, 0.245))
    sizes = [amount * zone.volume for zone in found.zones]
    hidden = [amount * zone.inside for zone in found.zones]
    rows = range(len(sizes))
    bars.barh(rows, sizes, height=0.55, color="#1757ac"), bars.barh(rows, hidden, height=0.55, color=BLUE)
    for row, zone in enumerate(found.zones):
        worth = "" if zone.worth is None else f"   {zone.worth:.1f} ms per g"
        bars.annotate(f"{sizes[row]:.1f} {'g' if weighs else 'cm³'}{worth}", (sizes[row], row), (6, 0), textcoords="offset points", va="center", fontsize=8.5)
    bars.set_yticks(rows, [zone.place for zone in found.zones]), bars.invert_yaxis(), bars.tick_params(axis="y", labelcolor=INK)
    bars.set_title("What could go; light blue without changing the outside"), bars.set_xticks([]), bars.grid(False), bars.set_xlim(0, 1.45 * max(sizes))
    if found.total is not None:
        head = f"{1e3 * found.useful:.1f} g are worth it" + (f",\n{saving:.0f} ms" if saving is not None else "")
        figure.text(0.70, 0.315, head, fontsize=13, fontweight="bold", va="top", linespacing=1.35)
        figure.text(0.70, 0.232, f"The car weighs {1e3 * found.total:.1f} g and must weigh\n{least.MINIMUM_MASS_G:.1f} g. Body {1e3 * found.body:.1f} g, lower bound {1e3 * found.least:.1f} g.\n"
                    "Below the minimum every gram comes\nback as ballast.", color=QUIET, va="top", linespacing=1.4)
    figure.text(0.70, 0.032, source, color=QUIET, va="bottom", linespacing=1.4)
    save(figure, path)


def _test_car(**changes):
    return cars.analyse(testcar.build(replace(testcar.Shape(), **changes)).mesh, unit="m", density=DENSITY)


def versions(folder):
    """The generated test car against the same car with three dimensions changed."""
    found = pair.compare(_test_car(), _test_car(**REDESIGN))
    draw_versions(found, pair.account(found, DRAG, INCLINE, balance=False), folder / "versions.png", SOURCE)


def lightest(folder):
    """What must stay of the generated test car's body."""
    geometry = _test_car()
    value = least.worth(geometry, DRAG, INCLINE)
    found = least.lightest(geometry, cell=CELL, worth=value)
    draw_lightest(geometry, found, value, least.gained(geometry, DRAG, INCLINE, 1e3 * found.useful), folder / "lightest.png", SOURCE)


PICTURES = {"versions": versions, "lightest": lightest}
