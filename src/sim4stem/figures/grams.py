# © 2026 Ermis Tatsis. All rights reserved.
"""python -m sim4stem.figures.grams [folder]: where the grams above the least mass can go, and what each does to the front axle.

The views are cuts through the same cells that geometry/lightest.py and geometry/pockets.py count, so the picture
shows what the numbers say. No GPU.
"""

from pathlib import Path
import sys

import numpy as np
from matplotlib.colors import ListedColormap, to_rgb

from ..geometry import lightest as least, pockets as cut
from .style import BLUE, GRID, INK, ORANGE, QUIET, SURFACE, YELLOW, head, plt, save

BODY, KEPT = "#4a4d55", "#8b8e97"            # what stays for strength and shape; under the halo
SHOWN = 0.05e-3                             # kg: smaller pockets are left out
CLASSES = ListedColormap([SURFACE, BODY, YELLOW, ORANGE, BLUE, KEPT])


def _classes(geometry, found, chosen):
    """0 air, 1 body, 2 cargo, 3 chamber wall, 4 pocket, 5 under the halo, for each cell."""
    kind = np.choose(found.kind, (0, 1, 2, 3, 3)).astype(np.int8)
    kind[cut.under_halo(geometry, found) & (kind == 1)] = 5
    for p in chosen:
        kind[p.cells] = 4
    return kind


def _view(axis, picture, found, across, title):
    low = 1e3 * found.origin
    high = low + 1e3 * found.cell * np.array(found.kind.shape)
    axis.imshow(picture.T, origin="lower", cmap=CLASSES, vmin=0, vmax=5, interpolation="none", extent=(low[0], high[0], low[across], high[across]))
    axis.set_title(title), axis.grid(False), axis.set_yticks([]), axis.set_xlim(low[0], high[0])


def _mark(axis, x, y, number):
    axis.text(1e3 * x, 1e3 * y, str(number), ha="center", va="center", fontsize=9, fontweight="bold", color=INK,
              bbox={"boxstyle": "circle,pad=0.22", "fc": SURFACE, "ec": INK, "lw": 0.8})


def grams(geometry, found, chosen, saving, path):
    """Two cuts with the pockets numbered from the tail forward, over their grams and their effect on the front axle."""
    density, needed = found.density, found.useful
    chosen = [p for p in cut.tail_first(chosen) if density * p.moments.volume >= SHOWN]
    kind, half = _classes(geometry, found, chosen), found.kind.shape[1] // 2
    free = sum(density * p.moments.volume for p in chosen)

    wide, across, high = 1e3 * found.cell * np.array(kind.shape)
    inch, rows_high = 7.6 / wide, 0.27 * (len(chosen) + 3)          # both views to the same scale
    tall = 1.65 + (high + across) * inch + 1.35 + rows_high
    top = lambda down, size: 1 - (down + size) / tall
    figure = plt.figure(figsize=(10, tall))
    head(figure, f"{1e3 * free:.1f} of the {1e3 * needed:.1f} g too many can be milled out of the body",
         f"Seen from above and the sides it stays as it is. All {1e3 * needed:.1f} g are worth {saving:.0f} ms. A block of {1e-3 * density:.2f} g/cm³ and {1e3 * found.wall:g} mm walls are assumed, strength is not checked.")
    side = figure.add_axes((0.12, top(1.55, high * inch), 0.76, high * inch / tall))
    under = figure.add_axes((0.12, top(1.95 + high * inch, across * inch), 0.76, across * inch / tall))
    _view(side, kind[:, half], found, 2, "Cut along the middle. The nose is on the left")
    # From below: the lowest cell of the body in each column, or the pocket that opens there.
    solid = kind > 0
    opens = np.any([p.cells.any(axis=2) for p in chosen if p.side == "below"], axis=0)
    lowest = np.minimum(np.take_along_axis(kind, np.argmax(solid, axis=2)[:, :, None], axis=2)[:, :, 0], 1)
    _view(under, np.where(opens, 4, lowest), found, 1, "From below: where the pockets open")
    under.set_xlabel("mm behind the front axle"), side.set_xticklabels([])
    for number, p in enumerate(chosen, 1):
        x, y, z = p.moments.centre
        middle = p.cells[:, half].any()
        if middle:
            i, k = np.nonzero(p.cells[:, half])
            _mark(side, *(found.origin[a] + (np.median(n) + 0.5) * found.cell for a, n in ((0, i), (2, k))), number)
        if p.side == "below":
            _mark(under, x, 0.0 if p.low[1] < 1e-3 else (p.low[1] + p.high[1]) / 2, number)
    for place, colour, text in ((0.03, BLUE, "Can be milled out"), (0.20, YELLOW, "Virtual cargo, stays (T4.2)"), (0.435, ORANGE, "Chamber wall, stays (T5.5)"),
                                (0.665, KEPT, "Under the halo, left whole (T4.4)"), (0.925, BODY, "Rest")):
        figure.text(place, top(1.0, 0), "■", color=colour, fontsize=11, va="center"), figure.text(place + 0.02, top(1.0, 0), text, va="center")

    others = [b for b in geometry.bodies if b.role == "part"]
    mean = lambda some: sum(b.mass * b.moments.centre[0] for b in some) / sum(b.mass for b in some)
    rows = [(f"{n}  {cut.place(geometry, found, p)}", density * p.moments.volume, p.moments.centre[0], BLUE)
            for n, p in enumerate(chosen, 1)]
    rows += [(name, needed, mean(some), GRID) for name, some in (("or: a lighter rear wing", [b for b in others if b.moments.centre[0] > geometry.wheelbase + 0.01]),
             ("or: every fixed part lighter", others), ("or: a lighter front wing", [b for b in others if b.moments.centre[0] < -0.015])) if some]
    names, mass, x, colours = zip(*rows)
    left, right = figure.add_axes((0.215, 0.12 / tall, 0.33, rows_high / tall)), figure.add_axes((0.62, 0.12 / tall, 0.35, rows_high / tall))
    change = [1e3 * m * cut.front_axle(geometry, at) for m, at in zip(mass, x)]
    total = 0.0
    for row, m in enumerate(mass):
        total += m if row < len(chosen) else 0
        text = f"{1e3 * m:.2f} g, {1e3 * m * saving / (1e3 * needed):.1f} ms"
        left.annotate(text + (f"   sum {1e3 * total:.1f}" if row < len(chosen) else ""), (1e3 * m, row), (5, 0), textcoords="offset points", va="center", fontsize=8.5)
        right.annotate(f"{change[row]:+.1f}".replace("-", "−"), (change[row], row), (5 if change[row] >= 0 else -5, 0), textcoords="offset points",
                       va="center", ha="left" if change[row] >= 0 else "right", fontsize=8.5)
    edge = [QUIET if c == GRID else c for c in colours]
    left.barh(range(len(rows)), [1e3 * m for m in mass], height=0.55, color=colours, edgecolor=edge, lw=0.6)
    right.barh(range(len(rows)), change, height=0.55, color=colours, edgecolor=edge, lw=0.6), right.axvline(0, color=QUIET, lw=0.8)
    for axis in (left, right):
        axis.set_xticks([]), axis.grid(False), axis.invert_yaxis()
    left.set_yticks(range(len(rows)), names), left.tick_params(axis="y", labelcolor=INK), right.set_yticks([])
    left.set_xlim(0, 1.75e3 * max(mass)), right.set_xlim(1.2 * min(change), max(0, *change) - 0.35 * min(change))
    left.set_title("What it gives"), right.set_title(f"Load on the front axle, mN (today {1e3 * geometry.axle_loads()[0]:.0f} at rest)")
    save(figure, path)


def main(folder="docs/images"):
    from ..geometry.own import own_car
    from ..models.car import CAR, weigh
    car = weigh(own_car())
    value = least.worth(car, CAR.drag_ref_n, CAR.incline_percent)
    found = least.lightest(car, worth=value)
    saving = least.gained(car, CAR.drag_ref_n, CAR.incline_percent, 1e3 * found.useful)
    grams(car, found, cut.pockets(car, found, worth=value), saving, Path(folder) / "car-grams.png")


if __name__ == "__main__":
    main(*sys.argv[1:])
