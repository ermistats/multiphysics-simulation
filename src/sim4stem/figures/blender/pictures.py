# © 2026 Ermis Tatsis. All rights reserved.
"""What each still picture shows, and from where.

Every one is made from flow_<tag>.npz and surface_<tag>.npz alone, plus the car's CAD for its paint. The line at
the foot of a picture (cell, speed) and the numbers in it are read from those files.
"""

from dataclasses import dataclass
from functools import cached_property
import json
from pathlib import Path
import pickle

import numpy as np
from scipy.ndimage import gaussian_filter

from ..style import BLUE, ORANGE
from . import data, lines, skin, studio, volumes
from .studio import POLES, SPEED, Set, lay, load, shade, words

FRONT = {"eye": (-0.36, -0.33, 0.115), "target": (0.085, 0.0, 0.020), "lens": 63}
HIGH = {"eye": (-0.26, -0.44, 0.250), "target": (0.135, 0.0, 0.012), "lens": 48}
REAR = {"eye": (0.56, -0.38, 0.185), "target": (0.158, 0.0, 0.020), "lens": 48}
BELOW = {"eye": (0.02, -0.20, -0.44), "target": (0.062, 0.010, 0.0), "lens": 50}
WING = {"eye": (-0.205, -0.120, 0.050), "target": (-0.026, 0.002, 0.013), "lens": 68, "shift": (0.0, -0.032)}
PARTS = {"eye": (-0.30, -0.56, 0.30), "target": (0.070, 0.0, 0.022), "lens": 56}


STATE = {"draft": "early result", "early": "early result", "second": "not final"}     # what the solver's README says of a run; every picture repeats it


@dataclass
class Case:
    """One simulation and the car it was made for."""

    folder: Path                # with flow_<tag>.npz and surface_<tag>.npz
    tag: str
    private: Path               # with geometry.pkl and parts.json: these never leave the machine
    scratch: Path               # for what Blender reads and writes
    size: tuple = studio.SIZE
    samples: int = 256
    device: str = "GPU"

    @cached_property
    def mean(self):
        return data.flow(self.folder, self.tag)

    @cached_property
    def now(self):
        return data.flow(self.folder, self.tag, now=True)

    @cached_property
    def wing(self):
        """The finer box round the front wing, if the solver wrote one."""
        return data.flow(self.folder, self.tag, place="_wing") if (Path(self.folder) / f"flow_{self.tag}_wing.npz").exists() else None

    @cached_property
    def car(self):
        return data.car(self.folder, self.tag)

    @cached_property
    def looks(self):
        """{part: paint, group, move when taken apart} and {"groups": [[pixels right, pixels down] from a group to its name, [share across, share down] of the group where the line starts]}, kept beside the CAD because the names of its parts are private."""
        return json.loads((self.private / "parts.json").read_text())

    def look(self, name, key):
        return {"paint": "black", "group": "Other", "move": (0, 0, 0), **self.looks.get(name, {})}[key]

    @cached_property
    def painted(self):
        """The CAD in its own paint, for scene.py. It is read once and kept in the scratch folder, because it takes 2 GB to read."""
        path, source = self.scratch / "cad.npz", self.private / "geometry.pkl"
        if not path.exists() or path.stat().st_mtime < source.stat().st_mtime:
            with open(source, "rb") as file:
                geometry = pickle.load(file)
            mesh = skin.whole_car(geometry)
            axles = [np.mean([w.centre[0] for w in geometry.wheels if w.axle == axle]) for axle in ("front", "rear")]
            np.savez(path, vertices=mesh.vertices.astype(np.float32), faces=mesh.faces.astype(np.int32), part=mesh.labels.astype(np.int16),
                     names=np.array(mesh.names), axles=axles)
        with np.load(path) as held:
            names, axles = [str(n) for n in held["names"]], held["axles"].tolist()
        return {"mesh": str(path), "paints": [self.look(n, "paint") for n in names], "names": names, "axles": axles}

    def coloured(self, name, colour, value=None):
        """The car's even skin with a colour, and if given four numbers, at every corner."""
        path = self.scratch / f"{name}.npz"
        more = {} if value is None else {"value": np.asarray(value, np.float32)}
        np.savez(path, vertices=self.car.vertices, faces=self.car.faces, part=self.car.part, colour=colour, **more)
        return {"mesh": str(path), "paints": ["data"] * len(self.car.names)}

    def set(self, name, car, **job):
        return Set(self.scratch / name, car, size=self.size, samples=self.samples, device=self.device, **job)

    def facts(self, what, ground=", rolling wheels, moving road"):
        speed = data.only(self.folder, self.tag, "speed", data.SPEED)
        cell = data.only(self.folder, self.tag, "solver_cell", data.only(self.folder, self.tag, "cell"))
        return f"{what}   ·   {float(speed):.0f} m/s{ground}   ·   smallest cell {float(cell) * 1e3:.3g} mm" + (f"   ·   {STATE[self.tag]}" if self.tag in STATE else "")

    def finish(self, stand, camera, name, title, note, scales=(), retouch=None, ground=", rolling wheels, moving road", **frame):
        """Draw the one picture of a Set, lay the words over it and return the image."""
        raw = self.scratch / f"{name}-raw.png"
        stand.job["frames"].append({"out": str(raw), "camera": camera, **frame})
        stand.draw()
        if stand.job["car"]["mesh"] != str(self.scratch / "cad.npz"):       # made for this picture only
            Path(stand.job["car"]["mesh"]).unlink()
        picture = load(raw)
        raw.unlink()
        if retouch:
            picture = retouch(picture)
        return lay(picture, words(self.size, title, self.facts(note, ground) if note else "", scales))


def ticks(low, high, count=3, form="{:g}"):
    return [(v, form.format(v)) for v in np.linspace(low, high, count)]


SPEED_SCALE = (SPEED, 0.0, 1.2, "Air speed / car speed", ticks(0, 1.2, 3))
LOSS_SCALE = (SPEED, 0.0, 1.0, "Total pressure lost / dynamic pressure", ticks(0, 1, 3))
TURN_SCALE = (POLES, -30, 30, "Spin along the car, U/L", ticks(-30, 30, 3))
PRESSURE_SCALE = (POLES, -0.8, 0.8, "Pressure coefficient", [(-0.8, "-0.8 pulls"), (0, "0"), (0.8, "0.8 pushes")])


def beside_the_skin(case, count, away, group=None, seed=3):
    """Points `away` metres off the car's outside, or off one group of its parts, spread evenly over the area."""
    car = case.car
    a, b, c = np.moveaxis(car.vertices[car.faces].astype(float), 1, 0)
    cross = np.cross(b - a, c - a)
    size = np.linalg.norm(cross, axis=1)
    size[np.isnan(car.cp[car.faces]).any(axis=1)] = 0           # hidden inside another part
    if group:
        size[np.array([case.look(n, "group") != group for n in car.names])[car.part]] = 0
    random = np.random.default_rng(seed)
    pick = random.choice(len(size), count, p=size / size.sum())
    return (a + b + c)[pick] / 3 + away * cross[pick] / size[pick, None]


def cropped(found, ahead):
    """The lines from the plane x = ahead onwards."""
    return [(path[held], speed[held]) for path, speed in found for held in [path[:, 0] > ahead] if held.sum() > 1]


def around(case, count=2600, away=2.0e-3, distance=3.0e-3):
    """Streamlines that pass close to the car, spread evenly over it, and a few more under the floor."""
    low, high = case.car.vertices.min(axis=0), case.car.vertices.max(axis=0)
    floor = lines.curtain((0.05, 0.75 * low[1], 0.0009), (0, 1.5 * high[1], 0), (0, 0, 0), (9, 1))
    found = lines.trace(case.mean, np.concatenate([floor, beside_the_skin(case, count, away)]), longest=0.62)
    return lines.thinned(lines.apart(cropped(found, low[0] - 0.022), distance, shortest=0.09), 0.8e-3)


def streamlines(case):
    stand = case.set("streamlines", case.painted)
    stand.job["things"].append(stand.tubes(around(case), lambda v: shade(v, *SPEED_SCALE[:3]), radius=0.21e-3))
    return case.finish(stand, FRONT, "streamlines", "The way of the air", "Streamlines of the average flow", [SPEED_SCALE])


STEPS = 10                  # rounds of averaging the pressure over neighbours 0.3 mm apart, 0.9 mm, against the steps of the cells


SHUT = 1.2e-3               # m: the solver fills the wedge under a wheel where it is lower than 1 mm, so what is read there is not air


def even_pressure(case):
    """The mean pressure at the skin's corners, without the steps of the cells; nan where no air is, also in the wedge under each wheel."""
    car = case.car
    wheels = np.array([case.look(n, "group").endswith("wheels") for n in car.names])
    low = np.zeros(len(car.vertices), bool)
    low[car.faces[wheels[car.part]].ravel()] = True
    cp = np.where(low & (car.vertices[:, 2] < SHUT), np.nan, car.cp)
    return skin.smoothed(cp[:, None], car.faces, STEPS)[:, 0]


def pressure(case):
    stand = case.set("pressure", case.coloured("skin-pressure", shade(even_pressure(case), *PRESSURE_SCALE[:3])), light=0.62)
    return case.finish(stand, FRONT, "pressure", "Where the air pushes and pulls", "Average pressure on the surface", [PRESSURE_SCALE])


def project(points, camera, size):
    """(pixels right, pixels down, depth in m) of points as scene.py's camera sees them."""
    eye, target = np.asarray(camera["eye"], float), np.asarray(camera["target"], float)
    back = (eye - target) / np.linalg.norm(eye - target)
    right = np.cross((0, 0, 1), back)
    right /= np.linalg.norm(right)
    up = np.cross(back, right)
    away = np.asarray(points) - eye
    depth = -away @ back
    scale = size[0] * camera.get("lens", 70.0) / 36.0
    shift = np.array(camera.get("shift", (0, 0))) * size[0]
    return size[0] / 2 + scale * (away @ right) / depth - shift[0], size[1] / 2 - scale * (away @ up) / depth + shift[1], depth


def round_up(value):
    """The next of 1, 2, 3, 4, 5, 6, 8 or 10 times a power of ten: the end of a scale that people can read."""
    power = 10.0 ** np.floor(np.log10(value))
    return float(next(step * power for step in (1, 2, 3, 4, 5, 6, 8, 10) if step * power >= value * (1 - 1e-9)))


SMOOTH = 30                 # rounds of averaging over neighbours 0.3 mm apart: 1.6 mm, three cells, against the steps of the cells


def friction(case, camera=FRONT, name="friction", title="Oil on the car"):
    """Colour: size of the friction. Streaks: its direction, as oil would be dragged along the surface."""
    car = case.car
    rub = skin.smoothed(car.friction, car.faces, SMOOTH)
    size = np.linalg.norm(rub, axis=1)
    most = round_up(np.nanpercentile(size, 97))
    unit = rub / np.maximum(size, 1e-12)[:, None]
    step = 1e-5
    (x0, y0, _), (x1, y1, _) = (project(car.vertices + s * step * unit, camera, case.size) for s in (0, 1))
    seen = np.nan_to_num(np.column_stack([x1 - x0, y1 - y0, size, np.ones(len(size))]))
    scale = (SPEED, 0.0, most * 1e3, "Friction / dynamic pressure, thousandths", ticks(0, most * 1e3, 3))
    stand = case.set(name, case.coloured("skin-friction", shade(size * 1e3, *scale[:3]), seen), light=0.62)
    numbers = case.scratch / f"{name}-values.npy"

    def smear(picture):
        value = np.load(numbers)
        numbers.unlink()
        oil = lines.streaks(value[..., :2], value[..., 3] > 0.5, length=int(34 * case.size[0] / 2400))
        return picture * np.clip(0.9 + 0.22 * oil, 0.35, 1.1)[..., None]
    return case.finish(stand, camera, name, title, "Average friction and its direction on the surface", [scale], retouch=smear, values=str(numbers))


COARSE = 0.7e-3              # m, cells above this get a point in between, or their steps show
CRUMB = 70e-6               # m2, vortex surfaces smaller than this are left out
SKIN = {"middle": 0.72, "edge": 1.0, "own": 0.22}


def vortices(case, level=250.0):
    """Q of one instant, coloured by the total pressure that the air has lost.

    Beside the car only the far half is drawn, so that the car is seen; behind it all of them are.
    """
    box, rear = case.now, case.car.vertices[:, 0].max()
    q = volumes.spin(box, case.car.length)
    x, y = (box.low[k] + (np.arange(box.solid.shape[k]) + 0.5) * box.cell for k in (0, 1))
    q[np.ix_(x < rear, y < 0)] = 0
    corners, faces, (loss,) = volumes.vortices(*volumes.filled(q, box, level), level, finer=box.cell > COARSE, smooth=0.6, least=CRUMB)
    del box, q
    case.__dict__.pop("now")                    # a gigabyte that Blender can use better
    stand = case.set("vortices", case.painted)
    stand.job["things"].append(stand.surface("veil", corners, faces, shade(loss, *LOSS_SCALE[:3]), material=SKIN))
    return case.finish(stand, HIGH, "vortices", "The vortices the car sheds", f"Surfaces of Q = {level:g} (U/L)², one instant, near half beside the car left out", [LOSS_SCALE])


def standing(case, level=60.0):
    """Q of the average flow: the vortices that stay in their place behind each edge, coloured by the way they turn."""
    box = case.mean
    turn = gaussian_filter(volumes.swirl(box, case.car.length), 0.8)
    corners, faces, (turn,) = volumes.vortices(volumes.spin(box, case.car.length), box.low, box.cell, [turn], level, finer=box.cell > COARSE, smooth=0.8, least=CRUMB)
    stand = case.set("standing", case.painted)
    stand.job["things"].append(stand.surface("veil", corners, faces, shade(turn, *TURN_SCALE[:3]), material={"middle": 0.55, "edge": 1.0, "own": 0.25}))
    return case.finish(stand, HIGH, "standing", "The vortices that stay", f"Surfaces of Q = {level:g} (U/L)² in the average flow", [TURN_SCALE])


THICK, MEAN_THICK = 1.0, 0.5     # extinction per cm of air that has lost all its total pressure, at one instant and on average
CLEAN = 0.05                # loss up to which air counts as clean and is left out


def thickness(loss, solid):
    """The loss of total pressure (0 to 1) as the density of a cloud."""
    return np.where(solid, 0, np.clip((loss - CLEAN) / (1 - CLEAN), 0, 1)).astype(np.float32)


def wake(case):
    """The mean loss of total pressure as a cloud, thicker where more is lost."""
    box = case.mean
    stand = case.set("wake", case.painted)
    stand.job["things"].append(stand.cloud(thickness(box.loss, box.solid), box.low, box.cell, SPEED, thick=MEAN_THICK))
    return case.finish(stand, REAR, "wake", "The wake", "Average loss of total pressure", [LOSS_SCALE])


def cuts(case):
    """The same loss on planes across the stream: behind the front wheels, at the rear axle and twice behind the car."""
    box, rear = case.mean, float(case.car.vertices[:, 0].max())
    axles = case.painted["axles"]
    places = ((axles[0] + 0.026, "Behind the front wheels"), (axles[1], "Rear axle"), (rear + 0.02, "20 mm behind the car"), (rear + 0.12, "120 mm behind the car"))
    stand = case.set("cuts", case.painted)
    low, high = np.array([-0.055, 0.0003]), np.array([0.055, 0.075])
    y, z = (np.arange(a, b, box.cell / 3) for a, b in zip(low, high))
    index = np.arange(len(y) * len(z)).reshape(len(y), len(z))
    faces = np.stack([index[:-1, :-1], index[1:, :-1], index[1:, 1:], index[:-1, 1:]], axis=-1).reshape(-1, 4)
    tags = []
    for x, name in places:
        points = np.stack(np.meshgrid([x], y, z, indexing="ij"), axis=-1).reshape(-1, 3)
        loss = np.nan_to_num(data.beside(box, points, box.loss)[0])
        cover = 0.12 + 0.86 * np.clip((loss - 0.03) / 0.15, 0, 1)
        stand.job["things"].append(stand.surface("sheet", points, faces, shade(loss, *LOSS_SCALE[:3]), cover=cover))
        (right,), (down,), _ = project([(x, low[0], high[1])], REAR, case.size)
        tags.append((name, "", (right, down), None))
    return case.finish(stand, REAR, "cuts", "Cuts through the wake", "Average loss of total pressure", [LOSS_SCALE],
                       retouch=lambda picture: lay(picture, tagged(case.size, tags)))


def parts(case):
    """The car taken apart, with the drag of each group of parts beside it when the solver has handed it over."""
    car, named = case.car, case.looks["groups"]
    moves = {name: np.array(case.look(name, "move")) * 1e-3 for name in {*car.names, *case.painted["names"]}}
    painted = case.painted
    stand = case.set("parts", {**painted, "moves": [moves[n].tolist() for n in painted["names"]]})
    drag = None if car.drag_area is None else car.drag_area.sum(axis=1)
    owner = np.zeros(len(car.vertices), int)
    owner[car.faces.ravel()] = np.repeat(car.part, 3)
    whole = None if drag is None else drag.sum() + car.contact
    tags = []
    for group, (offset, at) in named.items():
        members = [k for k, n in enumerate(car.names) if case.look(n, "group") == group]
        points = np.concatenate([car.vertices[owner == k] + moves[car.names[k]] for k in members])
        near = points[points[:, 1] <= points[:, 1].min() + max(0.03, np.ptp(points[:, 1]) / 2)]     # of a pair, the one on the camera's side
        right, down, _ = project(near, PARTS, case.size)
        aim = np.argmin(np.hypot(right - right.min() - at[0] * np.ptp(right), down - down.min() - at[1] * np.ptp(down)))
        number = "" if drag is None else f"{1e4 * drag[members].sum():.2f} cm²  ·  {100 * drag[members].sum() / whole:.0f} %"
        tags.append((group, number, (right[aim], down[aim]), offset))
    what = "" if drag is None else f"Drag area, {1e4 * whole:.2f} cm² in all, {1e4 * car.contact:.2f} of it where the wheels touch the road"
    return case.finish(stand, PARTS, "parts", "The parts of the car" if drag is None else "Where the drag sits", what,
                       retouch=lambda picture: lay(picture, tagged(case.size, tags)))


def tagged(size, tags):
    """(name, number, place, offset) as an image to lay over a picture: the words stand `offset` pixels from the place, with a thin line to it.

    Without an offset they start at the place, on top of it.
    """
    unit = size[0] / 2400
    figure = studio.plt.figure(figsize=(size[0] / 200, size[1] / 200), dpi=200)
    figure.patch.set_alpha(0)
    axis = figure.add_axes((0, 0, 1, 1))
    axis.set_xlim(0, size[0]), axis.set_ylim(size[1], 0), axis.axis("off")
    for name, number, (x, y), offset in tags:
        if offset is None:
            axis.text(x, y - 12 * unit, name, ha="left", va="bottom", fontsize=9.6 * unit, color=studio.INK)
            continue
        right, down = offset
        to = x + right * unit, y + down * unit
        axis.plot([x, to[0]], [y, to[1]], color=studio.INK, lw=0.9 * unit, alpha=0.75)
        axis.plot([x], [y], "o", color=studio.INK, ms=2.6 * unit)
        above = down < 0
        text = f"{name}\n{number}" if number else name
        axis.text(to[0], to[1] + (-10 if above else 10) * unit, text, ha="center", va="bottom" if above else "top", fontsize=11.5 * unit, color=studio.INK, linespacing=1.4)
    figure.canvas.draw()
    image = np.asarray(figure.canvas.buffer_rgba()).astype(np.float32) / 255
    studio.plt.close(figure)
    return image[:size[1], :size[0]]


def front_wing(case):
    """Close to the ground in front of the wing: what comes through its slots and off its ends."""
    seeds = beside_the_skin(case, 1500, 1.2e-3, group="Front wing and nose")
    found = cropped(lines.trace(case.mean, seeds, longest=0.14, inner=case.wing), case.car.vertices[:, 0].min() - 0.012)
    found = lines.thinned(lines.apart(found, 1.7e-3, shortest=0.03), 0.4e-3)
    stand = case.set("front-wing", case.coloured("skin-pressure", shade(even_pressure(case), *PRESSURE_SCALE[:3])), light=0.62)
    stand.job["things"].append(stand.tubes(found, lambda v: shade(v, *SPEED_SCALE[:3]), radius=0.11e-3, taper=3e-3))
    return case.finish(stand, WING, "front-wing", "Through the front wing", "Average flow", [SPEED_SCALE, PRESSURE_SCALE])


def under_floor(case):
    """From below, with the road taken away."""
    box = case.mean
    low, high = case.car.vertices.min(axis=0), case.car.vertices.max(axis=0)
    seeds = np.concatenate([lines.curtain((x, -0.9 * high[1], 0.0007), (0, 1.8 * high[1], 0), (0, 0, 0.0016), (45, 2)) for x in (low[0] - 0.01, 0.02, 0.10)])
    found = lines.thinned(lines.apart(lines.unwound(lines.trace(box, seeds, longest=0.30)), 1.3e-3, shortest=0.03), 0.5e-3)
    stand = case.set("under-floor", case.coloured("skin-pressure", shade(even_pressure(case), *PRESSURE_SCALE[:3])), floor=False, lamps="under")
    stand.job["things"].append(stand.tubes(found, lambda v: shade(v, *SPEED_SCALE[:3]), radius=0.16e-3, taper=3e-3))
    return case.finish(stand, BELOW, "under-floor", "Under the floor", "Average flow, seen from below; dark: the wheels stand on the road, no air", [SPEED_SCALE, PRESSURE_SCALE])


SIDE = {"eye": (0.073, -3.0, 0.16), "target": (0.073, 0.0, 0.028), "lens": 300, "shift": (0.0, 0.135)}


def along(case):
    """The drag built up from nose to tail, over a side view of the car on the same length."""
    held, high = data.along(case.folder, case.tag), case.size[1]
    stand = case.set("along", case.painted)

    def chart(picture):
        unit = case.size[0] / 2400
        figure = studio.plt.figure(figsize=(case.size[0] / 200, high / 200), dpi=200)
        figure.patch.set_alpha(0)
        across = project(np.column_stack([held.x, 0 * held.x, 0 * held.x]), SIDE, case.size)[0]
        left, right = across[0] - 40 * unit, across[-1] + 40 * unit
        axis = figure.add_axes((left / case.size[0], 0.40, (right - left) / case.size[0], 0.42))
        axis.patch.set_alpha(0)
        lines_ = ((held.drag.sum(axis=1), studio.INK, 2.6, "all"), (held.drag[:, 0], BLUE, 1.9, "pressure"), (held.drag[:, 1], ORANGE, 1.9, "friction"))
        for values, colour, width, name in lines_:
            axis.plot(across, 1e4 * values, color=colour, lw=width * unit)
            axis.annotate(f"{1e4 * values[-1]:.2f}  {name}", (across[-1], 1e4 * values[-1]), (14 * unit, 0), textcoords="offset points", va="center",
                          fontsize=12 * unit, color=colour, annotation_clip=False)
        axis.set_xlim(left, right), axis.set_xticks([])
        axis.tick_params(axis="y", colors=studio.QUIET, labelsize=10.5 * unit)
        axis.set_title("Drag area ahead of each place, cm²", fontsize=11.5 * unit, color=studio.INK, fontweight="normal", pad=12 * unit)
        for x in case.painted["axles"]:
            axis.axvline(project([(x, 0, 0)], SIDE, case.size)[0][0], color=studio.QUIET, lw=0.7 * unit, alpha=0.5)
        figure.canvas.draw()
        image = np.asarray(figure.canvas.buffer_rgba()).astype(np.float32) / 255
        studio.plt.close(figure)
        return lay(picture, image[:high, :case.size[0]])
    whole = held.drag[-1].sum() + held.contact
    note = f"{1e4 * whole:.1f} cm² with the {1e4 * held.contact:.2f} where the wheels touch the road"
    if case.car.drag_area is not None and abs(longer := case.car.drag_area.sum() + case.car.contact - whole) > 5e-3 * whole:
        note += f": average of the film's flight, {held.lengths:.3g} car lengths; the long run gives {1e4 * (whole + longer):.1f}"
    return case.finish(stand, SIDE, "along", "Where along the car the drag arises", note, retouch=chart, ground="")


PICTURES = {"streamlines": streamlines, "pressure": pressure, "friction": friction, "vortices": vortices, "standing": standing, "wake": wake, "cuts": cuts,
            "parts": parts, "along": along, "front-wing": front_wing, "under-floor": under_floor}
