# © 2026 Ermis Tatsis. All rights reserved.
"""Pictures and a film of the simulated air around the generated test car (geometry/testcar.py).

    python -m sim4stem.figures wake pressure slices drag     from one run, kept in out/
    python -m sim4stem.figures film                     the wake in slow motion

What they show is a coarse simulation: docs/ideas/cfd.md says what it can and cannot tell.
"""

from pathlib import Path
import subprocess

import numpy as np
from matplotlib.colors import LinearSegmentedColormap

from ..geometry import car as cars, testcar
from . import flow, render
from .style import INK, QUIET, plt, save

DENSITY = {"body": 0.19, "wheel": 1.15, "axle": 1.6, "*": 1.0}      # g/cm3, assumed; the air does not see it
CACHE = Path("out")
ISO = 220.0
VIEW = (-0.245, -0.40, 0.235), (0.215, 0.02, 0.022), 29.0
BLUES = LinearSegmentedColormap.from_list("speed", ["#0e3d7e", "#1b64be", "#338ced", "#84b9f3", "#e8f3ff"])
POLES = LinearSegmentedColormap.from_list("pressure", ["#1757ac", "#338ced", "#9dc8f7", "#c9cbd0", "#f3a9a0", "#eb6263", "#b52a2c"])


def test_car():
    return cars.analyse(testcar.build().mesh, unit="m", density=DENSITY)


def skin(geometry):
    """The renderer's car, kept in out/ because its distance field takes half a minute."""
    kept = CACHE / "shell.npz"
    if not kept.exists():
        made = render.shell(geometry)
        CACHE.mkdir(exist_ok=True)
        np.savez(kept, distance=(made.distance * 1e3).astype(np.float16), part=made.part, low=made.low, cell=made.cell)
    held = np.load(kept)
    shell = render.Shell(held["distance"].astype(np.float32) * 1e-3, held["part"], held["low"], float(held["cell"]))
    return render.texture(shell.distance, shell.part), shell


def keep(name, field):
    CACHE.mkdir(exist_ok=True)
    np.savez(CACHE / f"{name}.npz", velocity=field.velocity.astype(np.float16), pressure=field.pressure.astype(np.float16),
             solid=field.solid, low=field.low, cell=field.cell, length=field.length)


def fields(coarsen=2, warm_up=7, averaged=4):
    """(the air at one instant, its time average), simulated once and then read from out/."""
    names = [CACHE / f"air-{coarsen}-{kind}.npz" for kind in ("now", "mean")]
    if not all(name.exists() for name in names):
        wind = flow.tunnel(test_car(), coarsen=coarsen)
        flow.travel(wind, warm_up)
        keep(names[0].stem, flow.look(wind))
        keep(names[1].stem, flow.average(wind, averaged, 40))
    held = [np.load(name) for name in names]
    return [flow.Field(h["velocity"].astype(np.float32), h["pressure"].astype(np.float32), h["solid"], h["low"], float(h["cell"]),
                       float(h["length"])) for h in held]


def _air(field, haze=False):
    q, spin = field.vortices()
    return render.texture(q, np.linalg.norm(field.velocity, axis=-1), field.pressure, spin if haze else np.zeros_like(q))


def _frame(image, title, text, shades, low, high, name, ticks):
    """The picture with a title and its colour scale, pixel for pixel."""
    high_px, wide_px = image.shape[:2]
    figure = plt.figure(figsize=(wide_px / 160, high_px / 160))
    axis = figure.add_axes((0, 0, 1, 1))
    axis.imshow(np.clip(image, 0, 1), interpolation="none", aspect="auto"), axis.axis("off")
    figure.text(0.03, 0.945, title, fontsize=15, fontweight="bold", va="top")
    figure.text(0.03, 0.885, text, fontsize=9.5, color="#b8bcc4", va="top", linespacing=1.5)
    scale = figure.add_axes((0.03, 0.085, 0.22, 0.016))
    scale.imshow(np.linspace(0, 1, 256)[None], aspect="auto", cmap=shades, extent=(low, high, 0, 1))
    scale.set_yticks([]), scale.set_xticks(ticks), scale.grid(False), scale.set_title(name, fontsize=9, fontweight="normal", pad=5)
    scale.tick_params(colors="#b8bcc4", labelsize=8.5)
    return figure


def wake(folder):
    now, _ = fields()
    geometry = test_car()
    image = render.draw(skin(geometry), _air(now), now.low, now.cell, render.camera(*VIEW), iso=ISO, opacity=0.82, speed_range=(0.2, 1.2))
    save(_frame(image, "The air a car leaves behind", f"Vortices around a generated test car at 20 m/s, one instant.\n{now.cell * 1e3:.1f} mm cells, "
                "rolling wheels, moving road. Solved and drawn on the GPU.", BLUES, 0.2, 1.2, "air speed / car speed", (0.2, 0.7, 1.2)), folder / "wake.png")


def pressure(folder):
    _, mean = fields()
    view = render.camera((-0.27, -0.33, 0.215), (0.108, 0.035, 0.022), 25)
    image = render.draw(skin(test_car()), _air(mean), mean.low, mean.cell, view, by_pressure=True, pressure_range=(-0.6, 0.6))
    save(_frame(image, "Where the air pushes and pulls", "Average pressure on the same car. Red pushes in, blue sucks out.\n"
                "Red at the front and blue at the back are the drag.", POLES, -0.6, 0.6, "pressure coefficient", (-0.6, 0, 0.6)), folder / "pressure.png")


def slices(folder):
    now, mean = fields()
    long, wide, high = now.solid.shape
    panel = 9.2 / long                          # inches per cell, the same in all three
    tall = 2.95 + panel * (2 * high + wide)
    figure = plt.figure(figsize=(10, tall))
    tops = [tall - 1.05, tall - 1.65 - panel * high, tall - 2.25 - 2 * panel * high]
    axes = [figure.add_axes((0.055, (top - panel * n) / tall, 0.92, panel * n / tall)) for top, n in zip(tops, (high, high, wide))]
    inch = 1 / figure.get_figheight()
    figure.text(0.03, 1 - 0.22 * inch, "Cuts through the air", fontsize=15, fontweight="bold", va="top")
    figure.text(0.03, 1 - 0.55 * inch, "Air speed as seen from the car, as a share of the car's speed. Dark is air that the car drags along with it.", color=QUIET, va="top")
    middle, axle = now.solid.shape[1] // 2, int(round((0.0142 - now.low[2]) / now.cell))
    cuts = ((now, "Through the middle, one instant", (slice(None), middle), 2), (mean, "Through the middle, averaged", (slice(None), middle), 2),
            (mean, "From above at axle height, averaged", (slice(None), slice(None), axle), 1))
    for axis, (field, title, cut, across) in zip(axes, cuts):
        speed, held = np.linalg.norm(field.velocity, axis=-1)[cut], field.solid[cut]
        ends = [1e3 * (field.low[k] + np.array([0, field.solid.shape[k]]) * field.cell) for k in (0, across)]
        picture = axis.imshow(np.ma.masked_array(speed, held).T, origin="lower", extent=(*ends[0], *ends[1]), cmap=BLUES, vmin=0, vmax=1.2, interpolation="bilinear")
        axis.imshow(np.ma.masked_array(np.ones(held.shape), ~held).T, origin="lower", extent=(*ends[0], *ends[1]), cmap=LinearSegmentedColormap.from_list("car", ["#4a4d55"] * 2), interpolation="none")
        axis.set_title(title), axis.grid(False), axis.set_aspect("auto")
    axes[-1].set_xlabel("mm behind the nose")
    scale = figure.add_axes((0.055, 0.30 / tall, 0.25, 0.09 / tall))
    figure.colorbar(picture, cax=scale, orientation="horizontal", ticks=(0, 0.4, 0.8, 1.2)).outline.set_visible(False)
    save(figure, folder / "air-cuts.png")


def regions(field, geometry):
    """{part of the car: its pressure drag area in m2}, in the order in which the air meets them."""
    cells, areas = flow.pressure_drag(field)
    x, y, z = (field.low + (cells + 0.5) * field.cell).T
    _, wheels = geometry.flow_grid(1e-3)
    axles = sorted({round(w["x"], 4) for w in wheels})
    turning = {axle: np.zeros(len(x), bool) for axle in axles}
    for w in wheels:
        inside = ((x - w["x"]) ** 2 + (z - w["z"]) ** 2 < (w["radius"] + 1.5 * field.cell) ** 2) & (np.abs(y - w["y"]) < w["width"] / 2 + 1.5 * field.cell)
        turning[round(w["x"], 4)] |= inside
    low, high = geometry.mesh.bounds
    middle = -low[1]
    front, rear = turning[axles[0]], turning[axles[1]]
    rest = ~front & ~rear
    wing = rest & (x < 0.036) & (np.abs(y - middle) > 6.5e-3)
    tail = rest & (z > 0.0495) & (x > 0.19)
    body = rest & ~wing & ~tail
    groups = (("Front wing and end plates", wing), ("Nose and front of the body", body & (x < 0.152)), ("Front wheels", front),
              ("Back of the body and cartridge", body & (x >= 0.152)), ("Rear wheels", rear), ("Rear wing", tail))
    return {name: float(areas[held].sum()) for name, held in groups}


def drag(folder):
    """Where on the car the drag arises, from the front and from behind, and each part's share."""
    from ..analysis import ensemble
    from ..analysis.sensitivity import sensitivities
    _, mean = fields()
    geometry = test_car()
    car, air, parts = skin(geometry), _air(mean), regions(mean, geometry)
    total = sum(parts.values())
    percent = sensitivities(ensemble.inputs()).per_step()["drag_ref_n"][0]
    views = [render.camera((-0.24, -0.30, 0.20), (0.108, 0.034, 0.018), 27), render.camera((0.47, -0.27, 0.19), (0.122, 0.034, 0.018), 27)]
    images = [render.draw(car, air, mean.low, mean.cell, view, size=(800, 560), by_drag=True, pressure_range=(-0.6, 0.6)) for view in views]
    figure = plt.figure(figsize=(10, 7.3))
    figure.text(0.03, 0.970, "Where the drag comes from", fontsize=15, fontweight="bold", va="top")
    figure.text(0.03, 0.925, "Push of the air backwards on each spot of the generated test car. Red slows it down, blue helps it along.", color=QUIET, va="top")
    for k, (image, name) in enumerate(zip(images, ("From the front", "From behind"))):
        axis = figure.add_axes((0.5 * k, 0.405, 0.5, 0.4795))
        axis.imshow(np.clip(image, 0, 1), interpolation="none", aspect="auto"), axis.axis("off")
        axis.text(48 if k == 0 else 24, 40, name, fontsize=10.5, fontweight="bold")
    bars = figure.add_axes((0.285, 0.075, 0.44, 0.26))
    names, shares = list(parts), 100 * np.array(list(parts.values())) / total
    bars.barh(range(len(names)), shares, height=0.55, color="#338ced")
    for row, share in enumerate(shares):
        bars.annotate(f"{share:.0f} %", (max(share, 0), row), (6, 0), textcoords="offset points", va="center")
    bars.set_yticks(range(len(names)), names), bars.invert_yaxis(), bars.tick_params(axis="y", labelcolor=INK)
    bars.set_title("Share of the pressure drag"), bars.set_xticks([]), bars.grid(False)
    bars.set_xlim(min(0, shares.min()), shares.max() * 1.18)
    figure.text(0.755, 0.285, f"1 % of drag is\nworth {percent:.1f} ms", fontsize=13, fontweight="bold", va="top", linespacing=1.35)
    figure.text(0.755, 0.185, "for car A of the paper.\nShares are indicative, the\nwheels' most of all: the\nsimulation is coarse and\nleaves out skin friction.", color=QUIET, va="top", linespacing=1.4)
    save(figure, folder / "drag-map.png")


def film(folder, coarsen=2, warm_up=5, lengths=2.4, frames=96, size=(1120, 630)):
    """The wake as time passes. One second of film is about 1/90 s of air."""
    geometry = test_car()
    wind, car, view = flow.tunnel(geometry, coarsen=coarsen), skin(geometry), render.camera(*VIEW)
    flow.travel(wind, warm_up)
    writer = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{size[0]}x{size[1]}", "-r", "24", "-i", "-",
                               "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20", str(folder / "wake.mp4")], stdin=subprocess.PIPE)
    for _ in range(frames):
        flow.travel(wind, lengths / frames)
        now = flow.look(wind)
        image = render.draw(car, _air(now), now.low, now.cell, view, size=size, iso=ISO, opacity=0.82, speed_range=(0.2, 1.2))
        writer.stdin.write((np.clip(image, 0, 1) * 255).astype(np.uint8).tobytes())
    writer.stdin.close()
    if writer.wait():
        raise RuntimeError("ffmpeg could not write the film.")
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(folder / "wake.mp4"), "-vf",
                    "fps=16,scale=800:-1:flags=lanczos,split[a][b];[a]palettegen=max_colors=128[p];[b][p]paletteuse=dither=bayer:bayer_scale=4",
                    str(folder / "wake.gif")], check=True)
    print(folder / "wake.gif", flush=True)


PICTURES = {"wake": wake, "pressure": pressure, "slices": slices, "drag": drag, "film": film}
