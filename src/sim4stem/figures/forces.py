# © 2026 Ermis Tatsis. All rights reserved.
"""What the air does to a car that points off its path, and to one that is pushed by its jet."""

from dataclasses import replace

import numpy as np

from ..cartridge.closures import STAND_FIT
from ..cartridge.transient import TransientCartridge
from ..cfd import yaw as slanted
from ..mechanics import body, study
from ..mechanics.resistance import TestedWheel
from ..mechanics.tether import Line
from ..models import paper
from .air import BLUES, CACHE
from .style import AQUA, BLUE, GRID, INK, ORANGE, QUIET, SURFACE, YELLOW, head, plt, save


def yaw(folder):
    """Side force and yaw moment against the angle, the weave of car A with and without them, and what each is worth."""
    angle, _, _, side, side_error, volume, volume_error = np.array(slanted.READINGS, float).T
    found = slanted.fit(slanted.READINGS)[0]
    figure = plt.figure(figsize=(10, 6.9))
    head(figure, "A car that points off its path",
         "Above: computed on the generated test car in 1 mm cells. Below: car A of the paper with that air on it. Grip, balance and misalignment are assumed.")
    fine = np.linspace(-7, 7, 2)
    for left, values, error, slope, zero, title in (
            (0.065, side, side_error, found["side_area_cm2"], found["side_zero_cm2"], "Side force over dynamic pressure, cm²"),
            (0.555, volume, volume_error, found["yaw_volume_cm3"], found["yaw_zero_cm3"], "Turning moment over dynamic pressure, cm³")):
        axis = figure.add_axes((left, 0.545, 0.42, 0.275))
        axis.plot(fine, zero + slope * np.radians(fine), color=BLUE, lw=1.4)
        axis.errorbar(angle, values, error, fmt="o", ms=7, color=BLUE, mec=SURFACE, mew=1.2, elinewidth=1.4)
        axis.set_title(title), axis.set_xlabel("degrees that the nose points to the left of the path"), axis.set_xlim(-7, 7)
    car, whole = paper.CAR_A, slanted.in_yaw()
    gas = TransientCartridge(moving_kg=car.loaded_kg + car.rotational_kg, **STAND_FIT)

    def race(*names, crew=study.CREW):
        shape = replace(body.Shape(), yaw_about_mm=whole.yaw_about_mm, **{name: getattr(whole, name) for name in names})
        return [body.race(car, gas, shape=shape, line=Line(), alignment=one, front=TestedWheel(), rear=TestedWheel()) for one in crew]
    parts = {"Extra drag": ("yaw_drag",), "Side force": ("side_area_cm2",), "Moment that turns\nthe nose further": ("yaw_volume_cm3",),
             "Air that resists\nthe turning": ("yaw_damping_cm4",)}
    parts["All together"] = tuple(name for names in parts.values() for name in names)
    plain, runs = race(), {label: race(*names) for label, names in parts.items()}
    path = figure.add_axes((0.065, 0.085, 0.50, 0.285))
    for run, colour, label in ((plain[0], QUIET, "Drag only"), (runs["All together"][0], ORANGE, "All of the air")):
        path.plot(run.x, np.degrees(run.yaw), color=colour, lw=1.6, label=label)
    path.set_title("Where the nose points along the track, degrees"), path.set_xlabel("distance from the start, m")
    path.set_xlim(0, 20), path.set_xticks(range(0, 21, 4)), path.set_ylim(-3.2, 4.2), path.legend(loc="upper right", ncols=2, handlelength=1.4)
    bars = figure.add_axes((0.745, 0.085, 0.23, 0.285))
    cost = [1e3 * np.mean([one.finish_time - other.finish_time for one, other in zip(run, plain)]) for run in runs.values()]
    bars.barh(range(len(cost)), cost, height=0.55, color=[BLUE] * (len(cost) - 1) + [ORANGE])
    for row, value in enumerate(cost):
        bars.annotate(f"{value:+.1f}".replace("-", "−"), (value, row), (6 if value > 0 else -6, 0), textcoords="offset points", va="center", ha="left" if value > 0 else "right")
    bars.axvline(0, color=QUIET, lw=1), bars.set_yticks(range(len(cost)), runs), bars.invert_yaxis(), bars.tick_params(axis="y", labelcolor=INK)
    bars.set_title("What each part costs, ms"), bars.set_xlabel("alone; mean of three crooked starts"), bars.set_xticks([]), bars.grid(False), bars.set_xlim(min(cost) - 2.2, max(cost) + 2.0)
    save(figure, folder / "yaw.png")


def _middle(wind, frames=40):
    """(mean air speed over the car's in the plane through the middle, what is solid there), from the finest grid."""
    lattice, total = wind.lattice, 0.0
    row = lattice.shape[1] // 2
    for _ in range(frames):
        lattice.run(40 * lattice.stride, sample=40 * lattice.stride)
        velocity, _ = lattice.observe((2, row - 1, 1, lattice.shape[0] - 2, row + 1, lattice.shape[2] - 2))
        total = total + np.linalg.norm(velocity, axis=-1).mean(axis=1) / wind.lattice_speed
    return total / frames, lattice.labels[2:-2, row, 1:-2] > 0


def _with_and_without():
    """[(air speed, solid)] for the jet off and on, simulated once (4 min) and then read from out/."""
    from ..cfd.validation import jet_car
    kept = CACHE / "jet.npz"
    if not kept.exists():
        near = {"wraps": ((0.12, 1.0, 0.1, 0.2), (0.3, 1.5, 0.3, 0.5), (0.8, 2.4, 0.8, 0.9))}
        (still, solid), (blown, _) = (_middle(jet_car(2e-3, area, 12, 0.0182, lengths=6, **near)[0]) for area in (0.0, 330.0))
        CACHE.mkdir(exist_ok=True)
        np.savez(kept, still=still.astype(np.float16), blown=blown.astype(np.float16), solid=solid)
    held = np.load(kept)
    return [(held[name].astype(np.float32), held["solid"]) for name in ("still", "blown")]


def jet(folder):
    """The air behind the car with the jet off and on, and the drag that the jet adds."""
    from ..cfd import jet as blown
    cuts = _with_and_without()
    long, high = cuts[0][0].shape
    tall = 4.75 + 2 * (panel := 9.2 / long) * high
    figure = plt.figure(figsize=(10, tall))
    head(figure, "Drag with the jet on", "Average air speed through the middle of the generated test car. Dark air is dragged along by the car, "
         "light air moves past it at full speed.")
    titles = "Jet off", "Jet on, 5 N at 19 m/s, as a wider and slower jet of air with the same push. Orange is faster than 1.3 times the car"
    for k, (title, (speed, solid)) in enumerate(zip(titles, cuts)):
        axis = figure.add_axes((0.055, 1 - (1.2 + (k + 1) * panel * high + 0.42 * k) / tall, 0.92, panel * high / tall))
        axis.imshow(np.ma.masked_array(speed, solid).T, origin="lower", cmap=BLUES.with_extremes(over=ORANGE), vmin=0, vmax=1.3, interpolation="bilinear", aspect="auto")
        axis.imshow(np.ma.masked_array(np.ones(solid.shape), ~solid).T, origin="lower", cmap="gray", vmin=0, vmax=3, interpolation="none", aspect="auto")
        axis.set_title(title), axis.grid(False), axis.set_xticks([]), axis.set_yticks([])
    axis = figure.add_axes((0.065, 0.62 / tall, 0.91, 1.85 / tall))
    end = 27.0                                              # sqrt(C) in cm: the drag grows straight with it
    axis.fill_between((0, end), *([0, k * end] for k in blown.RANGE_CM), color=GRID, alpha=0.75, lw=0, label="Measured on a cylinder, scaled to this back")
    for ((cell, width), points), colour in zip(blown.ADDED.items(), (QUIET, YELLOW, BLUE, AQUA)):
        c, added, error = np.array(points, float).T
        axis.errorbar(np.sqrt(c), added, error, fmt="o", ms=7, color=colour, mec=SURFACE, mew=1.2, elinewidth=1.4, label=f"{width:g} mm jet, {cell:g} mm cells")
    ticks = [30, 100, 200, 300, 400, 500, 600, 700]
    axis.set_xlim(0, end), axis.set_ylim(0, 15), axis.set_yticks([0, 5, 10]), axis.set_xticks(np.sqrt(ticks), [str(c) for c in ticks])
    axis.set_title("Drag area that the jet adds, cm². Without it the car has 24")
    axis.set_xlabel("thrust over dynamic pressure, cm²: 500 when half the thrust is spent, 200 at three quarters, 30 near the end")
    axis.legend(loc="upper left", ncols=5, handlelength=1.2, columnspacing=1.1, handletextpad=0.5, fontsize=8.5)
    save(figure, folder / "jet.png")


PICTURES = {"yaw": yaw, "jet": jet}
