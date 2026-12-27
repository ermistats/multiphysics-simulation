# © 2026 Ermis Tatsis. All rights reserved.
"""Charts of the cartridge, the race and the moving car. Every line is computed when the chart is made."""

import math

import numpy as np

from ..analysis import ensemble
from ..analysis.explain import explain_run
from ..analysis.sensitivity import sensitivities
from ..cartridge import closures
from ..cartridge.transient import TransientCartridge
from ..mechanics import body as whole, study
from ..models import car as real, full, paper
from .style import AQUA, BLUE, GRID, INK, ORANGE, QUIET, SURFACE, YELLOW, head, plt, save

GIVEN = (f"Our car: {real.CAR.mass_g:.0f} g on its owner's scales, drag {real.DRAG_AREA_CM2:g} cm² from our wind tunnel (not settled), friction borrowed from another car.\n"
         "Real cars of this class are slower than this model says.")


def cartridge(folder):
    """Thrust, pressure, temperature and gas left while the cartridge empties."""
    steps = dict(closures.STEPS)
    cases = (("Gas held at 18 °C (the paper)", BLUE, steps["isothermal, equilibrium outlet (the paper)"]),
             ("Heat only from the steel shell", ORANGE, steps["same, but heat only from the 21.6 g shell"]),
             ("Fitted to the stand curve", AQUA, steps["the same on a stand"]))
    runs = [(name, colour, closures.cartridge(real.CAR, **settings)) for name, colour, settings in cases]
    figure, axes = plt.subplots(2, 2, figsize=(10, 6.6))
    figure.subplots_adjust(left=0.065, right=0.975, top=0.795, bottom=0.08, hspace=0.38, wspace=0.17)
    head(figure, "Inside the CO₂ cartridge", "8 g of boiling CO₂ leaving through a hole of about 1 mm. Three models of the same half second.")
    thrust, pressure, heat, gas = axes.flat
    for name, colour, c in runs:
        ms = 1e3 * c.t
        thrust.plot(ms, c.thrust, color=colour, label=name)
        pressure.plot(ms, c.pressure / 1e5, color=colour)
        heat.plot(ms, c.temperature - 273.15, color=colour)
        gas.plot(ms, 1e3 * c.gas, color=colour)
    t, force = np.array(closures.STAND_CURVE).T
    thrust.plot(1e3 * t, force, "o", ms=5, color=INK, mec=SURFACE, mew=1, label="Published stand test")
    for axis, title in ((thrust, "Thrust, N"), (pressure, "Pressure, bar"), (heat, "CO₂ temperature, °C"), (gas, "CO₂ left, g")):
        axis.set_title(title)
        axis.set_xlim(0, 600)
    for axis in (heat, gas):
        axis.set_xlabel("ms after the cartridge is pierced")
    thrust.set_ylim(0), pressure.set_ylim(0), gas.set_ylim(0)
    figure.legend(*thrust.get_legend_handles_labels(), loc="upper left", bbox_to_anchor=(0.022, 0.892), ncols=4, handlelength=1.4, columnspacing=1.8)
    save(figure, folder / "cartridge.png")


def race(folder):
    """Forces and speed along the track, and what one more newton is worth at each place."""
    run, slopes = paper.simulate(real.CAR), sensitivities(ensemble.inputs(real.CAR), marks=np.linspace(0, 20, 41))
    figure, axes = plt.subplots(3, 1, figsize=(10, 7.4), sharex=True, height_ratios=(1.25, 1, 0.8))
    figure.subplots_adjust(left=0.065, right=0.90, top=0.835, bottom=0.075, hspace=0.33)
    head(figure, f"One race on paper, 20 m in {run.finish_time:.4f} s", GIVEN)
    forces, speed, worth = axes
    for values, colour, name in ((run.thrust, BLUE, "Thrust"), (run.drag, ORANGE, "Air drag"), (np.full_like(run.x, run.resistance), AQUA, "Rolling")):
        forces.plot(run.x, values, color=colour, label=name)
    forces.legend(loc="upper right", ncols=3, handlelength=1.4)
    forces.set_title("Forces, N"), forces.set_ylim(0)
    forces.axvline(run.knee_at, color=QUIET, lw=1.2, ls=(0, (5, 3)))
    forces.annotate(f"last liquid CO₂\ngone, {run.knee_at:.1f} m", (run.knee_at, 3.0), (-6, 0), textcoords="offset points", color=QUIET, ha="right", va="center")
    speed.plot(run.x, run.v, color=BLUE)
    speed.plot(run.peak_speed_at, run.peak_speed, "o", ms=7, color=BLUE, mec=SURFACE, mew=1.5)
    speed.annotate(f"{run.peak_speed:.1f} m/s at {run.peak_speed_at:.1f} m", (run.peak_speed_at, run.peak_speed), (0, 9), textcoords="offset points", ha="center", color=INK)
    speed.annotate(f"{run.finish_speed:.1f} m/s", (20, run.finish_speed), (6, 0), textcoords="offset points", va="center", color=INK, annotation_clip=False)
    speed.set_title("Speed, m/s"), speed.set_ylim(0, 27)
    middle = (slopes.marks[1:] + slopes.marks[:-1]) / 2
    worth.bar(middle, -1e3 * slopes.push_value / np.diff(slopes.marks), width=0.42, color=BLUE)
    worth.set_title("Time saved by one more newton over one metre there, ms")
    worth.set_xlabel("distance from the start, m"), worth.set_xlim(0, 20), worth.set_xticks(range(0, 21, 2)), worth.grid(axis="x", visible=False)
    save(figure, folder / "race.png")


def budget(folder):
    """Where the time goes, metre by metre."""
    told = explain_run(ensemble.inputs(real.CAR), marks=np.linspace(0, 20, 81))
    names = (("drag", "Air drag", BLUE), ("wheel_spin", "Spinning the wheels up", ORANGE), ("resistance", "Rolling resistance", AQUA))
    figure, axis = plt.subplots(figsize=(10, 5.2))
    figure.subplots_adjust(left=0.065, right=0.77, top=0.815, bottom=0.105)
    head(figure, "Where the car loses its time", f"Milliseconds lost by each point of the track, against {told.losses['thrust_and_mass_only']:.3f} s with thrust and mass alone.")
    base = np.zeros_like(told.marks)
    for key, name, colour in reversed(names):
        part = 1e3 * told.losses_along[key]
        axis.fill_between(told.marks, base, base + part, color=colour, lw=0, alpha=0.9)
        axis.plot(told.marks, base + part, color=SURFACE, lw=1.6)
        shift = -9 if key == "resistance" else 0
        axis.annotate(f"{name}, {part[-1]:.0f} ms", (20, base[-1] + part[-1] / 2), (16, shift), textcoords="offset points", va="center", color=INK, annotation_clip=False)
        axis.plot(20.35, base[-1] + part[-1] / 2, "s", ms=6, color=colour, clip_on=False)
        base = base + part
    axis.set_xlim(0, 20), axis.set_ylim(0), axis.set_xlabel("distance from the start, m")
    axis.set_title("Time lost so far, ms")
    save(figure, folder / "time-budget.png")


def design_map(folder, side=200):
    """The finish time of side x side cars: mass against drag."""
    mass, drag = np.linspace(48, 65, side), np.linspace(0.25, 1.15, side)
    grid_mass, grid_drag = np.meshgrid(mass, drag)
    flat = {name: np.full(side * side, float(value)) for name, value in ensemble.inputs(real.CAR).items()}
    flat["mass_g"], flat["drag_ref_n"] = grid_mass.ravel(), grid_drag.ravel()
    times = ensemble.race_many(flat)[0].reshape(side, side)
    shades = matplotlib_ramp()
    figure, axis = plt.subplots(figsize=(10, 6.2))
    figure.subplots_adjust(left=0.07, right=0.95, top=0.835, bottom=0.09)
    head(figure, f"{side * side:,} virtual cars", "Finish time against car mass and air drag, everything else as our car. Lines join cars that need the same time.")
    picture = axis.pcolormesh(mass, drag, times, cmap=shades, shading="gouraud", rasterized=True)
    lines = axis.contour(mass, drag, times, levels=np.arange(0.90, 1.5, 0.05), colors=INK, linewidths=0.8, alpha=0.75)
    axis.clabel(lines, fmt="%.2f s", fontsize=8.5, colors=INK)
    car = real.CAR
    axis.plot(car.mass_g, car.drag_ref_n, "o", ms=11, color=ORANGE, mec=SURFACE, mew=1.6, clip_on=False, zorder=5)
    axis.annotate("Our car", (car.mass_g, car.drag_ref_n), (-11, 0), textcoords="offset points", ha="right", va="center", color="#ffffff", fontweight="bold")
    axis.grid(False), axis.set_xlabel("car mass without cartridge, g"), axis.set_title("Air drag at 20 m/s, N")
    bar = figure.colorbar(picture, ax=axis, pad=0.015, fraction=0.035, ticks=np.arange(0.9, 1.5, 0.1), format="%.1f")
    bar.outline.set_visible(False), bar.ax.set_title("finish, s", fontsize=9, color=QUIET, fontweight="normal", loc="left")
    save(figure, folder / "design-map.png")


def matplotlib_ramp():
    """Fast is light, slow is dark: one blue hue."""
    from matplotlib.colors import LinearSegmentedColormap
    return LinearSegmentedColormap.from_list("blue", ["#9dc8f7", "#519ced", "#2370cd", "#1757ac", "#0e3d7e", "#0a2a57"])


def body(folder):
    """The load on each wheel at launch, wheel slip and the weave along the tether line."""
    car = real.CAR
    gas = TransientCartridge(moving_kg=car.loaded_kg + car.rotational_kg, **closures.STAND_FIT)
    runs = [whole.race(car, gas, chassis=real.CHASSIS, shape=real.SHAPE, line=real.LINE, alignment=alignment) for alignment in study.CREW]
    run = runs[0]
    figure, axes = plt.subplots(2, 2, figsize=(10, 6.8))
    figure.subplots_adjust(left=0.065, right=0.975, top=0.81, bottom=0.08, hspace=0.42, wspace=0.17)
    head(figure, "The car as a body in space", "17 equations solved together: forward, sway, bounce, roll, pitch, yaw and four spinning wheels. Balance and grip are assumed, nothing is tested.\n"
         "Left out: the lift that our wind tunnel finds at the front. With it the front wheels would leave the track.")
    load, rims, path, guide = axes.flat
    ms = 1e3 * run.t
    for k, (name, colour) in enumerate((("Front left", ORANGE), ("Front right", YELLOW), ("Rear left", BLUE), ("Rear right", AQUA))):
        load.plot(ms, run.loads[k], color=colour, lw=1.4, label=name)
        rims.plot(ms, run.rims[k], color=colour, lw=1.4)
    rims.plot(ms, run.velocity[0], color=INK, lw=1.4, label="Car")
    up = [(axle, 1e3 * np.trapezoid((run.loads[pair] <= 0).all(axis=0).astype(float), run.t)) for axle, pair in (("front", slice(0, 2)), ("rear", slice(2, 4)))]
    lifted = " and ".join(f"the {axle} is up for {time:.0f} ms" for axle, time in up if time > 0.5) or "all four stay down"
    load.set_title(f"Load on each wheel, N: {lifted}"), load.set_ylim(0, 1.4 * run.loads.max())
    load.legend(loc="upper right", ncols=2, handlelength=1.2, fontsize=8.5)
    rims.set_title("Wheel and car speed, m/s: the rear wheels skid"), rims.set_ylim(0), rims.legend(loc="lower right", handlelength=1.2)
    for axis in (load, rims):
        axis.set_xlabel("ms after launch"), axis.set_xlim(0, ms[-1])
    for k, (one, colour) in enumerate(zip(runs, (BLUE, ORANGE, AQUA))):
        path.plot(one.x, 1e3 * one.y, color=colour, label=f"Crooked start {k + 1}")
        guide.plot(one.x, one.guides.sum(axis=0), color=colour)
    path.set_title("Sideways position, mm"), guide.set_title("Push of the guides on the line, N"), guide.set_ylim(0)
    path.set_ylim(-60, 85), path.legend(loc="upper left", ncols=3, handlelength=1.0, columnspacing=1.0, handletextpad=0.5, fontsize=8.5)
    for axis in (path, guide):
        axis.set_xlabel("distance from the start, m"), axis.set_xlim(0, 20), axis.set_xticks(range(0, 21, 4))
    save(figure, folder / "moving-car.png")


def layers(folder):
    """The finish time as physics is added."""
    names, times = zip(*full.simulate().layers)
    rows = np.arange(len(names))
    figure, axis = plt.subplots(figsize=(10, 4.3))
    figure.subplots_adjust(left=0.235, right=0.90, top=0.775, bottom=0.115)
    head(figure, "Adding physics, one layer at a time", "Finish time of our car in seconds. Each row keeps everything above it. Nothing is fitted to a race time;\ngrip, balance and misalignment are assumed. In a normal run, real cars of this class are slower than any of these rows.")
    axis.plot(times, rows, color=BLUE, lw=1.9, alpha=0.55)
    axis.plot(times, rows, "o", ms=9, color=BLUE, mec=SURFACE, mew=1.6)
    for row, (time, before) in enumerate(zip(times, (None, *times))):
        change = "" if before is None else f"   {1e3 * (time - before):+.1f} ms".replace("-", "−")
        axis.annotate(f"{time:.3f}{change}", (time, row), (10, 0), textcoords="offset points", va="center", color=INK, annotation_clip=False,
                      bbox=dict(facecolor=SURFACE, edgecolor="none", pad=2))
    axis.set_yticks(rows, names), axis.set_ylim(len(names) - 0.5, -0.5), axis.tick_params(axis="y", labelcolor=INK)
    axis.set_xlim(min(times) - 0.004, max(times) + 0.004), axis.grid(axis="y", visible=False)
    save(figure, folder / "layers.png")


CHARTS = {"layers": layers, "cartridge": cartridge, "race": race, "budget": budget, "map": design_map, "body": body}
