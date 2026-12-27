# © 2026 Ermis Tatsis. All rights reserved.
"""python -m sim4stem.analysis.search [file.json] --shapes 40 --prove 2

A search for a faster shape of your own car. The program bends the car's surface (geometry/bend.py), flies it in the
fine wind tunnel (cfd/sparse.py), learns from all flights so far (surrogate.py) and picks the next shape.

    refused     a shape that folds, or that makes any result of geometry/rules.py worse than its limit or than the
                car has it now. A refused shape is never flown
    learnt      CdA in cells of 1 mm. The variance of a reading is that of a repeated flight. What these cells misjudge is not told as
                noise: the model then takes most differences for chance. It is in the error of every gain, and the proof is for it
    mass        that of models/car.py + density * change of volume, never below 48.0 g: a lighter car carries ballast. The densities
                are assumed, so the time won by mass is also given for parts as light as the body block. The mass is worked
                out anew each time, so weighing the car again costs no flight
    cost        finish time of the race with  CdA = START_CDA * CdA(shape) / CdA(your car). The solver reads high, so
                only the ratio on the same grid and by the same solver is used. A change of the solver's files starts the
                readings anew: the shapes are kept and flown again
    front lift  a car whose front wheels leave the track is no gain. A coasting car slows down, and that presses its nose down by
                `drag_lever` times its drag; what is left of the lift is compared with that of your car on the same grid. A shape
                with more, by over twice the error of the difference, is marked and never called the best
    repeats     your car once more with other small disturbances and the grid moved by half a cell: what a ratio cannot tell. A
                shape that the model asks for a second time is flown like that too, and never a third time
    proof       your car and the best shapes again in cells of 0.5 mm, twice, the second time with the grid moved. Only this
                decides what is a gain by the air, and its error holds an assumed one for these cells too

The file is rewritten after every flight, so the program can be stopped at any second and loses at most one flight. A flight that
fails is tried once more after a pause, then its shape is passed over; only FAILURES in a row end the search. Limits of the
sliders may be changed at any time: what was flown stays, unless a slider that it uses now does something else.
It holds shapes of a private car: keep it in out/, which git ignores.
"""

import argparse
import ast
import contextlib
from dataclasses import dataclass
import fcntl
import hashlib
import inspect
import json
import os
from pathlib import Path
import re
import resource
import shlex
import signal
import subprocess
import sys
import time

import numpy as np

from ..geometry import rules
from ..geometry.bend import worse
from ..models.car import CAR, CHASSIS, DENSITY, DRAG_AREA_CM2
from . import ensemble
from .explain import shapley
from .improve import MINIMUM_MASS_G
from .surrogate import Search, Surrogate

FILE = Path("out/search/the-car.json")
START_CDA = DRAG_AREA_CM2   # cm2, computed (models/car.py)
COARSE, FINE = 1.0, 0.5     # mm, the finest cells: for the search and for the proof
GRID_ERROR = 0.03           # share of CdA by which 1 mm cells misjudge one shape against another. ASSUMED: what four shapes of another car
                            # scattered against 0.5 mm cells, in an older solver. Counted as four shapes beside those flown here in both cells
FINE_ERROR = 0.5            # the same for 0.5 mm cells against still finer ones, as a share of that of the 1 mm cells. ASSUMED: errors that shrink with the
                            # cell. No finer flight of a bent shape has tested it
LIFT_ERROR = 0.4            # cm2, that of the front axle's lift in one flight. ASSUMED, and counted as three flights beside the repeats made here
LIGHT = {"*": 0.16}         # g/cm3: what if every part that bends is as light as the body block? The other end of what the mass may be
APART = 0.03                # shapes whose sliders all lie closer than this share of their range count as one
REPEAT_ERROR = 0.01         # share of CdA by which a repeated flight differs. ASSUMED, and counted as three flights beside the repeats made here
SETTLE, AVERAGED = 4.0, 6.0 # car lengths of air before the average and in it
START = 16                  # shapes spread evenly before the model chooses
SPEED = 20.0                # m/s
FAILURES = 4                # failed flights in a row after which something is wrong with more than a shape
PAUSE = 60                  # s after a failed flight, four times as long after each further one: a full disk or memory may clear


class Stopped(RuntimeError):
    """No flight can be made: the queue has closed, or flight after flight fails. The file is as it was."""


class Failed(RuntimeError):
    """One flight ended without a reading."""


# --- the wind tunnel ----------------------------------------------------------------------

def solver():
    """A short name for the solver as it is now, with everything that a reading depends on. Readings with different names are not compared."""
    from ..cfd import lattice, sparse, sparse_checks, surface
    from ..cfd.tunnel import AIR_VISCOSITY
    folder = Path(sparse.__file__).parent
    words = [_meaning(folder / name) for name in ("sparse.py", "sparse.metal", "kernels.metal", "lattice.py", "surface.py")]
    words += [_meaning(inspect.getsource(part)) for part in (sparse_checks.car_boxes, tunnel, body_of)]
    words += [repr((sparse_checks.TRAIL, sparse_checks.WHEELBASE, AIR_VISCOSITY, SPEED, SETTLE, AVERAGED))]
    return hashlib.sha256("\n".join(words).encode()).hexdigest()[:10]


def _meaning(source):
    """A program without its comments and explanations, which change no reading."""
    text = source.read_text() if isinstance(source, Path) else source
    if isinstance(source, Path) and source.suffix == ".metal":
        return " ".join(re.sub(r"//[^\n]*|/\*.*?\*/", " ", text, flags=re.S).split())
    tree = ast.parse(text)
    for node in ast.walk(tree):
        body = getattr(node, "body", None)
        if isinstance(body, list) and body and isinstance(body[0], ast.Expr) and isinstance(body[0].value, ast.Constant) and isinstance(body[0].value.value, str):
            node.body = body[1:] or [ast.Pass()]
    return ast.dump(tree)


def body_of(geometry):
    """What is flown: the car with its cartridge, its wheels rolling."""
    from ..cfd.surface import car_body
    return car_body(geometry, SPEED)


def tunnel(body, cell_mm, seed=0, shift=0.0):
    """sparse_checks.car_tunnel for any body: the same boxes, margins and trail. The grid lies the same way round every shape."""
    from ..cfd.sparse import SparseTunnel
    from ..cfd.sparse_checks import TRAIL, car_boxes
    cell = 1e-3 * cell_mm
    return SparseTunnel(body, cell, round(np.log2(8 / cell_mm)) + 1, SPEED, half_storage=True, trail=round(TRAIL / cell), boxes=car_boxes(cell, body),
                        margins=(1.0, 2.8, 0.9, 1.0), about=(0.0, 0.0, 0.0), seed=seed, shift=(shift, shift, 0.0))


def flight(order):
    """One reading of the body in the file `order`, in cm2: CdA, the error of its time average, each part's share, the mean of each car length, and the lift."""
    from ..cfd.sparse import axle_loads
    from ..cfd.sparse_checks import WHEELBASE
    from ..geometry.bend import Bend
    began, now, given = time.time(), solver(), json.loads(Path(order).read_text())
    cell_mm, seed, shift = given["cell_mm"], given["seed"], given["shift"]
    body = body_of(Bend.read(given["car"]).shape(given["values"]))
    air = tunnel(body, cell_mm, seed, shift)
    print(f"{cell_mm:g} mm, {sum(level.fluid_cells for level in air.lattice.levels) / 1e6:.2f} M cells, {air.lattice.work * air.strides_per_length:.2e} updates per car length", flush=True)
    air.run(SETTLE)
    loads = []
    for _ in range(3):
        air.run(AVERAGED / 3)
        loads.append(axle_loads(air.reading(AVERAGED / 3), 0.0, WHEELBASE))
    reading, front = air.reading(AVERAGED), -1e4 * np.array(loads)[:, 0]
    lengths, drag, _ = air.history()
    return {"values": given["values"], "solver": now, "cell_mm": cell_mm, "seed": seed, "shift": shift, "cda": round(1e4 * reading.drag_area, 4), "error": round(1e4 * reading.drag_area_error, 4),
            "lift": round(1e4 * reading.lift_area, 3), "front_lift": round(float(front.mean()), 3), "rear_lift": round(float(1e4 * reading.lift_area - front.mean()), 3), "front_lift_error": round(float(front.std(ddof=1) / 3 ** 0.5), 3),
            "turning": [part.name for part in body.parts if any(part.rotation)],
            "parts": {name: round(float(1e4 * area[0]), 3) for name, area in zip(reading.names, reading.area)},
            "course": [round(float(1e4 * part.mean()), 2) for part in np.array_split(drag, round(lengths[-1]))], "gpu_seconds": round(air.seconds), "seconds": round(time.time() - began),
            "memory_gb": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1e9 if sys.platform == "darwin" else 1e6), 2)}


def fly(bend, values, cell_mm=COARSE, seed=0, shift=0.0, through=(), file=FILE):
    """flight() in a process of its own, started with the command `through` (a queue, for example). The car is out of this one's memory meanwhile.

    The order and the answer lie beside the search file `file` and bear its name: another search in the same folder has its own.
    """
    order, answer = (Path(file).with_suffix(f".{word}.json") for word in ("order", "answer"))
    order.parent.mkdir(parents=True, exist_ok=True)
    if bend.file is None:
        bend.keep(Path(file).with_suffix(".bend.pkl"))
    answer.unlink(missing_ok=True)
    order.write_text(json.dumps({"car": str(bend.file), "values": values, "cell_mm": cell_mm, "seed": seed, "shift": shift}))
    try:
        with bend.aside():
            job = subprocess.Popen([*through, sys.executable, "-m", "sim4stem.analysis.search", "--flight", str(order), str(answer)], start_new_session=True,
                                   env={"MallocLargeCache": "0", **os.environ})     # or macOS lets it keep a gigabyte that it has freed
            try:
                code = job.wait()
            except BaseException:                                                   # whoever stops the search stops the flight and its place in the queue too
                os.killpg(job.pid, signal.SIGTERM)
                raise
        if code == 75:
            raise Stopped("the queue takes no more jobs")
        if code or not answer.exists():
            raise Failed(f"code {code}")
        reading = json.loads(answer.read_text())
        if [reading.pop("values"), reading["cell_mm"], reading["seed"], reading["shift"]] != [values, cell_mm, seed, shift]:
            raise Failed("it answered for another shape")                           # one that an earlier, killed search had left behind
        return reading
    finally:
        order.unlink(missing_ok=True)
        answer.unlink(missing_ok=True)


# --- what is known exactly ----------------------------------------------------------------

def seconds(mass_g, cda_cm2):
    """Finish time of the race of models/car.py with this mass and drag. Below the least mass the car carries ballast."""
    mass, cda = np.broadcast_arrays(np.maximum(mass_g, MINIMUM_MASS_G), cda_cm2)
    flat = ensemble.inputs(CAR, mass_g=mass.ravel(), drag_ref_n=0.5 * CAR.drag_ref_density * CAR.drag_ref_speed ** 2 * 1e-4 * cda.ravel())
    return ensemble.race_many(flat)[0].reshape(mass.shape)


def drag_lever():
    """Share of the drag area that a coasting car's own slowing takes off the lift of its front axle.

    The flight holds the car against the road. A free car is held by its inertia, which acts at its centre of mass and at the rims
    of its wheels: (m h + 4 I / r) / (m + 4 I / r^2) / wheelbase, with an empty cartridge.
    """
    flat, radius = ensemble.inputs(CAR), CAR.wheel_diameter_mm / 20                                             # cm
    empty, spin = flat["cartridge_filled_g"] - flat["gas_g"], 4 * CAR.wheel_inertia_g_cm2 / radius ** 2
    height = 100 * CHASSIS.balance(1e-3 * CAR.mass_g, 1e-3 * empty, 1e-2 * radius)[1] + radius
    mass = CAR.mass_g + empty
    return (mass * height + spin * radius) / (mass + spin) / (0.1 * CHASSIS.wheelbase_mm)


def pooled(assumed, worth, values):
    """Standard deviation of `values`, held near an assumed one that counts as `worth` of them: two or three values can agree by luck."""
    return float(((worth * assumed ** 2 + np.sum((values - np.mean(values)) ** 2)) / (worth + len(values) - 1)) ** 0.5) if len(values) > 1 else assumed


# --- the file and the loop ----------------------------------------------------------------

@contextlib.contextmanager
def alone(path):
    """Nobody else may search in this file meanwhile. The system lets go of the lock however this process ends."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with Path(path).with_suffix(".lock").open("w") as held:
        try:
            fcntl.flock(held, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise ValueError(f"Another search is running in {path}.") from None
        yield


class Log:
    """The search file: the limits, and every shape with its readings. `bend` is a geometry.bend.Bend."""

    def __init__(self, path, bend, start=START, seed=1, tag=None):
        self.path, self.bend, self.in_a_row = Path(path), bend, 0
        self.data = {"limits": {}, "sliders": {}, "cell_mm": COARSE, "solver": tag, "start": start, "seed": seed, "refused": [], "shapes": [], "rooms": {}, "set_aside": [], "car": bend.identity}
        if self.path.exists():
            self.data.update(json.loads(self.path.read_text()))
            if self.data["car"] != bend.identity:
                raise ValueError(f"{self.path} is a search for another car, or for another version of your 3D file. Give a new file name.")
            self._adopt()
        self.data["limits"] = {name: list(ends) for name, ends in bend.limits.items()}
        self.data["sliders"] = {name: bend.marks_of(name) for name in bend.limits}

    def _adopt(self):
        """Take over a file whose sliders had other limits or were others. A shape stays if every slider that it moves still does the same."""
        now = {name: self.bend.marks_of(name) for name in self.bend.limits}
        if now == self.data["sliders"]:
            return
        same = {name for name in now if now[name] == self.data["sliders"].get(name)}
        kept = [all(name in same or not value for name, value in shape["values"].items()) for shape in self.shapes]
        self.data["set_aside"] += [shape for shape, stays in zip(self.shapes, kept) if not stays]
        self.data["shapes"] = [{**shape, "values": {name: shape["values"].get(name, 0.0) for name in now}} for shape, stays in zip(self.shapes, kept) if stays]
        self.data["refused"], self.data["rooms"] = [], {}

    @property
    def shapes(self):
        return self.data["shapes"]

    def save(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        fresh = self.path.with_suffix(".part")
        for shape in self.shapes:                               # for the reader of the file: the program does not use it
            shape["mass_g"] = round(self.mass(shape), 3)
        with fresh.open("w") as out:
            out.write(json.dumps(self.data, indent=1) + "\n")
            out.flush()
            os.fsync(out.fileno())                              # so that a power cut leaves the old file or the new one
        fresh.replace(self.path)

    def mass(self, shape):
        """g, from today's weight of the car and today's densities."""
        return CAR.mass_g + float(self.bend.grams(shape["values"]))

    def take(self, shape, reading, say=print):
        """Keep a reading. False if it was made by another solver than those before it, which then no longer count."""
        same = reading.setdefault("solver", self.data["solver"]) == self.data["solver"]
        if not same and self.flown:
            say("The solver's files have changed. The shapes are kept and flown again, because only readings of one solver may be compared.", flush=True)
        same, self.data["solver"] = same or not self.flown, reading["solver"]
        shape["readings"].append(reading)
        self.save()
        return same

    def failed(self, shape, cell_mm=None):
        """How often a flight of a shape on one grid has failed with the solver of this file."""
        return shape.get("failed", {}).get(f"{cell_mm or self.data['cell_mm']:g} {self.data['solver']}", 0)

    def given_up(self, shape, cell_mm=None):
        """Whether a shape is passed over. The car itself never is: without it nothing can be compared."""
        return shape is not self.shapes[0] and self.failed(shape, cell_mm) >= 2

    def runs(self, shape, cell_mm=None):
        """The readings of a shape on one grid by the solver of this file."""
        return [run for run in shape["readings"] if run["cell_mm"] == (cell_mm or self.data["cell_mm"]) and run["solver"] == self.data["solver"]]

    def drag(self, shape, cell_mm=None):
        """(mean CdA, standard error by which a repeat would move it) of a shape on one grid, or None if it was not flown there."""
        runs = self.runs(shape, cell_mm)
        if not runs:
            return None
        cda, error = np.array([(run["cda"], run["error"]) for run in runs]).T
        return float(cda.mean()), float((np.maximum(error, self.repeat_error * cda) ** 2).sum() ** 0.5 / len(runs))

    def front_lift(self, shape, cell_mm=None):
        """(how much more of the front axle a shape lifts off a coasting car than the car itself on that grid, its standard error), cm2 times
        the dynamic pressure. Zero for the car itself."""
        if shape is self.shapes[0]:
            return 0.0, 0.0
        lifts = [self._lifts(one, cell_mm) for one in (shape, self.shapes[0])]
        return float(np.mean(lifts[0]) - np.mean(lifts[1])), self.lift_error * float(sum(1 / len(one) for one in lifts) ** 0.5)

    def _lifts(self, shape, cell_mm=None):
        return [run["front_lift"] - drag_lever() * run["cda"] for run in self.runs(shape, cell_mm)]

    def lifts_more(self, shape, cell_mm=None):
        """True if a shape is marked: more front lift than the car, by over twice the error."""
        more, error = self.front_lift(shape, cell_mm)
        return more > 2 * error

    def lift_word(self, shape, cell_mm=None):
        more, error = self.front_lift(shape, cell_mm)
        return "" if shape is self.shapes[0] else "MORE" if more > 2 * error else "less" if more < -2 * error else "the same or cannot tell"

    @property
    def lift_error(self):
        """cm2 by which the front lift of one flight scatters."""
        return pooled(LIFT_ERROR, 3, self._lifts(self.shapes[0]) if self.shapes else [])

    @property
    def flown(self):
        """The shapes with a reading in the search's cells, or none as long as the car itself has none to compare them with."""
        return [shape for shape in self.shapes if self.runs(shape)] if self.shapes and self.runs(self.shapes[0]) else []

    @property
    def repeat_error(self):
        """Share of CdA by which flights of the car itself scatter with other disturbances and a moved grid."""
        return pooled(REPEAT_ERROR, 3, [np.log(run["cda"]) for run in self.runs(self.shapes[0])] if self.shapes else [])

    @property
    def flights(self):
        """Flights in the search's cells that count for --shapes: every one of a bent shape, and one of the car itself."""
        return sum(len(self.runs(shape)) if shape is not self.shapes[0] else 1 for shape in self.flown)

    @property
    def fine_error(self):
        """Share of CdA by which the fine cells misjudge one shape against another."""
        return FINE_ERROR * self.grid_error

    @property
    def both(self):
        """The shapes flown in the search's cells and in the fine ones."""
        return [shape for shape in self.flown if self.runs(shape, FINE)]

    @property
    def grid_error(self):
        """Share of CdA by which the search's cells misjudge one shape against another."""
        return pooled(GRID_ERROR, 4, [np.log(self.drag(shape, FINE)[0] / self.drag(shape)[0]) for shape in self.both])

    def search(self):
        """The Search with all that was flown, which knows how to ask for the next shape."""
        bend, first = self.bend, self.drag(self.shapes[0])[0] if self.flown else 1.0

        def cost(places, cda):
            low, high = np.array(list(bend.limits.values())).T
            sliders = dict(zip(bend.limits, (low + np.asarray(places) * (high - low)).T))
            return 1e3 * seconds(CAR.mass_g + bend.grams(sliders), START_CDA * cda / first)

        def limits(place):
            values = bend.values(place)
            if any(one["values"] == values and self.given_up(one) for one in self.shapes):
                return {"its flight failed twice": -1.0}
            key, rooms = ",".join(f"{name}={value:g}" for name, value in values.items() if value), self.data["rooms"]
            if key not in rooms:                            # half a minute for a detailed car, so it is kept in the file. More room than 3 is never asked for
                rooms[key] = {name: float(np.floor(1e4 * left) / 1e4) for name, left in bend.room(values).items() if left < 3}
                self.save()
            return rooms[key]
        search = Search(len(bend.limits), self.data["start"], bend.place(bend.first), cost, limits, self.data["seed"],
                        refused=[bend.place(values) for values in self.data["refused"]], apart=APART)
        for shape in self.flown:
            cda, error = self.drag(shape)
            search.tell(bend.place(shape["values"]), cda, error ** 2, (-self.front_lift(shape)[0], max(self.front_lift(shape)[1], 1e-3) ** 2), 2 if self.given_up(shape) else len(self.runs(shape)))
        return search

    def ranking(self):
        """The flown shapes, fastest first, by the drag that the model gives them rather than by their lucky readings."""
        search = self.search()
        if len(self.flown) < 2:
            return self.flown
        cost = search.costs(Surrogate(search.x, search.y, search.variance), np.array(search.x))[0]
        return [self.flown[k] for k in np.argsort(cost)]


def asked(log, shape, cell_mm, seed, shift, flight, say):
    """Fly a shape and keep the reading. True if it counts; False if the solver has changed, or if the flight failed twice and the shape is passed over."""
    while True:
        try:
            reading = flight(log.bend, shape["values"], cell_mm, seed, shift)
            log.in_a_row = 0
            return log.take(shape, reading, say)
        except Failed as problem:
            log.in_a_row += 1
            count, key = shape.setdefault("failed", {}), f"{cell_mm:g} {log.data['solver']}"
            count[key] = count.get(key, 0) + 1
            log.save()
            say(f"A flight of shape {number(log, shape)} failed ({problem}), {log.in_a_row} in a row.", flush=True)
            if log.in_a_row >= FAILURES:
                raise Stopped(f"{FAILURES} flights in a row have failed") from problem
            time.sleep(PAUSE * 4 ** (log.in_a_row - 1))
            if log.given_up(shape, cell_mm):
                return False


def number(log, shape):
    return next(k + 1 for k, one in enumerate(log.shapes) if one is shape)


def explore(log, shapes, flight=fly, say=print):
    """Fly one shape after another until the file holds this many flights by its solver, your car counted once."""
    while log.flights < shapes:
        shape = next((one for one in log.shapes if not log.runs(one) and not log.given_up(one)), None)
        if shape is None:
            search = log.search()
            place, model = search.ask()
            log.data["refused"] = [log.bend.values(away) for away in search.refused]
            values, expected = log.bend.values(place), None
            if model is not None:
                expected = [round(float(v[0]), 4) for v in model.predict(log.bend.place(values)[None])]
            shape = next((one for one in log.shapes if one["values"] == values), None)
            if shape is not None:                                               # a second look: other disturbances, and the grid moved by half a cell
                if asked(log, shape, log.data["cell_mm"], *_look(log, shape), flight, say):
                    say(f"{number(log, shape):3d} again   CdA {log.runs(shape)[-1]['cda']:6.2f} cm2, {log.drag(shape)[0]:.2f} on average", flush=True)
                continue
            shape = _added(log, "start" if not log.shapes else "spread" if model is None else "search", values, expected)
        _fly(log, shape, flight, say)


def _look(log, shape):
    """(disturbance, shift of the grid in cells) for the next flight of a shape: never one that it has had."""
    had = {run["seed"] for run in log.runs(shape)}
    seed = next(k for k in range(len(had) + 1) if k not in had)
    return seed, 0.5 * (seed % 2)


def attempt(log, changed, flight=fly, say=print):
    """Fly your car with these sliders only, {name: mm}, if that has not been done. The model learns from it like from any other shape."""
    values = {**log.bend.first, **changed}
    if set(values) != set(log.bend.first):
        raise ValueError(f"The sliders are {', '.join(log.bend.first)}.")
    shape = next((one for one in log.shapes if one["values"] == values), None)
    if shape is None:
        broken = [name for name, left in log.bend.room(values).items() if left < 0]
        if broken:
            raise ValueError(f"{changed} is refused: {', '.join(broken)}.")
        shape = _added(log, "by hand", values)
    if not log.runs(shape) and not log.given_up(shape):
        _fly(log, shape, flight, say)


def _added(log, how, values, expected=None):
    """A new shape in the file, kept before it is flown: a search that is stopped now goes on with it."""
    log.shapes.append({"how": how, "values": values, "expected": expected, "readings": []})
    log.save()
    return log.shapes[-1]


def _fly(log, shape, flight, say):
    if asked(log, shape, log.data["cell_mm"], 0, 0.0, flight, say):
        found, reading, expected = gain(log, shape), log.runs(shape)[-1], shape["expected"]
        say(f"{number(log, shape):3d} {shape['how']:7s} CdA {reading['cda']:6.2f} +- {reading['error']:.2f} cm2" + (f" (expected {expected[0]:.2f} +- {expected[1]:.2f})" if expected else "")
            + f"  {log.mass(shape):.2f} g  by the air {found.air:+.1f}, by mass {found.weight:+.1f}, together {found.total:+.1f} ms  front lift {log.front_lift(shape)[0]:+.2f} +- {log.front_lift(shape)[1]:.2f} cm2 {log.lift_word(shape)}"
            + f"  {reading.get('seconds', 0)} s  " + (", ".join(f"{name} {value:g}" for name, value in shape["values"].items() if value) or "your car"), flush=True)


def repeat(log, times, flight=fly, say=print):
    """Fly the car itself until it has this many readings, each with other disturbances and the grid moved by half a cell every second time."""
    while log.shapes and len(log.runs(log.shapes[0])) < times:
        first = log.shapes[0]
        if asked(log, first, log.data["cell_mm"], *_look(log, first), flight, say):
            reading = log.runs(first)[-1]
            say(f"your car again, disturbance {reading['seed']}, grid moved by {reading['shift']:g} cells: CdA {reading['cda']:.2f} cm2", flush=True)


def chosen(log, best=2, apart=0.15):
    """The car itself, and the `best` fastest shapes that really differ and are not marked for their front lift. One whose proof was cut short comes first."""
    picked = []
    for shape in sorted(log.ranking(), key=lambda shape: len(log.runs(shape, FINE)) != 1):
        place = log.bend.place(shape["values"])
        if shape is not log.shapes[0] and not log.lifts_more(shape) and len(picked) < best and all(np.abs(place - log.bend.place(other["values"])).max() > apart for other in picked):
            picked.append(shape)
    return [log.shapes[0], *picked]


def prove(log, which, seeds=(0, 1), flight=fly, say=print):
    """Fly these shapes again in the fine cells, every one once before any a second time, then with other disturbances and the grid moved by half a cell. False if the solver changed on the way."""
    for seed in seeds:
        for shape in which:
            if any(run["seed"] == seed for run in log.runs(shape, FINE)):
                continue
            if log.given_up(shape, FINE):
                continue
            solver_before = log.data["solver"]
            if asked(log, shape, FINE, seed, 0.5 * (seed % 2), flight, say):
                reading = log.runs(shape, FINE)[-1]
                say(f"shape {number(log, shape)}, {FINE:g} mm cells, disturbance {seed}: CdA {reading['cda']:.2f} +- {reading['error']:.2f} cm2, {reading.get('seconds', 0)} s", flush=True)
            elif log.data["solver"] != solver_before:
                return False
    return True


# --- what it found ------------------------------------------------------------------------

@dataclass(frozen=True)
class Gain:
    """A shape against the car itself on one grid. Milliseconds, negative is faster."""

    ratio: float                # of the drag areas
    ratio_error: float          # standard error of the ratio: repeats, and that of the grid, which is assumed or half assumed
    air: float                  # ms, by the new drag alone
    error: float                # ms, that of the ratio
    weight: float               # ms, by the mass, with the densities of models/car.py
    light: float                # ms, by the mass, if every part that bends is as light as the body block

    @property
    def total(self):
        return self.air + self.weight

    @property
    def by_air(self):
        """Whether the air alone makes it faster by more than twice the error."""
        return self.air < -2 * self.error

    @property
    def whatever_the_densities(self):
        """Whether it is faster by more than twice the error of the air, with the densities as they are and with light parts."""
        return self.air + max(self.weight, self.light) < -2 * self.error


def gain(log, shape, cell_mm=None):
    cell_mm = cell_mm or log.data["cell_mm"]
    (old, old_error), (new, new_error) = log.drag(log.shapes[0], cell_mm), log.drag(shape, cell_mm)
    ratio, grid = new / old, log.grid_error if cell_mm == log.data["cell_mm"] else log.fine_error
    error = 0.0 if shape is log.shapes[0] else ratio * float(np.linalg.norm([old_error / old, new_error / new, grid]))
    mass, light = log.mass(shape), CAR.mass_g + float(log.bend.grams(shape["values"], LIGHT))
    before, middle, after, bare, more = 1e3 * seconds([CAR.mass_g] * 2 + [mass, light, mass], START_CDA * np.array([1.0, ratio, ratio, ratio, ratio + error]))
    return Gain(ratio, error, float(middle - before), float(more - after), float(after - middle), float(bare - middle))


def changes(log, shape):
    """{slider: ms} that turn the car into this shape, as the model sees it: Shapley values, which add up to the whole."""
    search, names = log.search(), list(log.bend.limits)
    first, last = (log.bend.place(one["values"]) for one in (log.shapes[0], shape))
    switched = np.arange(2 ** len(names))[:, None] >> np.arange(len(names)) & 1
    cost, _ = search.costs(Surrogate(search.x, search.y, search.variance), np.where(switched, last, first))
    return dict(zip(names, map(float, shapley(cost))))


def describe(log):
    """The search as plain text."""
    flown = log.flown
    if not flown:
        return "Nothing has been flown yet."
    cell, count = log.data["cell_mm"], {how: sum(shape["how"] == how for shape in flown) for how in ("spread", "search", "by hand")}
    lines = [f"Your car, {len(log.bend.limits)} sliders. Flown in {cell:g} mm cells: the car itself, {count['spread']} shapes spread evenly, {count['search']} chosen by the model and {count['by hand']} by hand.",
             f"Drag as a ratio to your car's {START_CDA:.2f} cm2 (computed); your car weighs {CAR.mass_g:.1f} g, and no shape counts as lighter than {MINIMUM_MASS_G:.1f} g. The densities behind every other mass are assumed. Negative is faster.",
             f"By mass: with the assumed densities, and in brackets if every part that bends were as light as the body block ({LIGHT['*']:g} g/cm3).",
             "Front lift is that of the front axle of the coasting car against your car, cm2 on the same grid. MORE marks a shape whose front wheels leave the track sooner, by over twice the error: it does not count as a gain.",
             f"A repeated flight scatters by {100 * log.repeat_error:.1f} % (assumed {100 * REPEAT_ERROR:g} %, and {len(log.runs(log.shapes[0]))} flights of your car); "
             f"1 mm cells misjudge a shape by {100 * log.grid_error:.1f} % (assumed {100 * GRID_ERROR:g} %, and {len(log.both)} shapes flown in both cells); "
             f"{FINE:g} mm cells by {100 * log.fine_error:.1f} % (assumed: {FINE_ERROR:g} of that).", ""]
    proven = log.both if log.runs(log.shapes[0], FINE) else []
    head = f"{'shape':>6s}  {'found by':9s}{'CdA cm2':>9s}{'ratio':>8s}{'by air, ms':>14s}{'mass g':>8s}{'by mass, ms':>16s}   front lift"
    for title, size, which in ((f"Fastest in {cell:g} mm cells, in the model's order", cell, log.ranking()[:6]), (f"Flown again in {FINE:g} mm cells", FINE, proven)):
        if which:
            lines += [title, head]
            for shape in which:
                found, (more, error) = gain(log, shape, size), log.front_lift(shape, size)
                own = shape is log.shapes[0]
                lines.append(f"{log.shapes.index(shape) + 1:6d}  {shape['how']:9s}{log.drag(shape, size)[0]:9.2f}{found.ratio:8.3f}" + (f"{'':14s}{log.mass(shape):8.2f}" if own else
                             f"{f'{found.air:+.1f} +- {found.error:.1f}':>14s}{log.mass(shape):8.2f}{f'{found.weight:+.1f} ({found.light:+.1f})':>16s}   {more:+.2f} +- {error:.2f} {log.lift_word(shape, size)}"))
            lines.append("")
    best = min((shape for shape in proven if shape is not log.shapes[0] and not log.lifts_more(shape, FINE)), key=lambda shape: gain(log, shape, FINE).total, default=None)
    if best is None:
        lines.append(f"No shape that is not marked for its front lift has been flown in {FINE:g} mm cells, so nothing here is a proven gain.")
        return "\n".join(lines)
    found, worth = gain(log, best, FINE), changes(log, best)
    lines += [f"Shape {log.shapes.index(best) + 1}, the fastest in {FINE:g} mm cells:",
              f"  by the air   {found.air:+.1f} +- {found.error:.1f} ms. " + ("PROVEN: more than twice its error, which holds the repeats and an assumed error of these cells." if found.by_air
                                                                               else "Not proven: a gain has to be more than twice its error."),
              f"  by mass      {found.weight:+.1f} ms with the assumed densities, {found.light:+.1f} ms if the parts that bend are as light as the body block. Scales decide this, not the wind tunnel.",
              f"  together     {found.total:+.1f} ms. " + ("Faster with either density, by more than twice the error of the air." if found.whatever_the_densities else "Not certain: it depends on the densities or is within twice the error of the air."),
              f"  front lift   {log.lift_word(best, FINE)}, {log.front_lift(best, FINE)[0]:+.2f} +- {log.front_lift(best, FINE)[1]:.2f} cm2.",
              f"  {'slider':14s}{'mm':>7s}   what the model makes of it in {cell:g} mm cells, air and mass together, ms"]
    lines += [f"  {name:14s}{value:7.2f}{worth[name]:+8.1f}   {log.bend.sliders[name].words}" for name, value in best["values"].items()]
    return "\n".join(lines)


def check(log, which):
    """Every rule on a whole bent car, chamber and kept parts included, against the car as it is. Before a flight only what moves is measured."""
    if not 1 <= which <= len(log.shapes):
        raise ValueError(f"The file holds shapes 1 to {len(log.shapes)}.")
    before, after = (rules.check(log.bend.shape(values)) for values in (log.bend.first, log.shapes[which - 1]["values"]))
    lines = [f"{'rule':52s}{'your car':>10s}{f'shape {which}':>10s}"]
    lines += [f"{f'{a.article} {a.title}':52s}{a.value:10.3f}{b.value:10.3f} {b.unit}" + ("" if b.inside else "   outside" if b.inside is False else "   cannot be told")
              for a, b in zip(before, after) if b.value is not None and (abs(a.value - b.value) > 5e-4 or b.inside is not True)]
    found = worse(before, after)
    return "\n".join([*lines, "Rules that did not change and hold are left out.", f"WORSE THAN YOUR CAR: {'; '.join(found)}" if found else "No rule that is measured is worse than on your car."])


def main(argv=None):
    parser = argparse.ArgumentParser(prog="python -m sim4stem.analysis.search", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("file", nargs="?", type=Path, default=FILE, help=f"the search file, made if it is missing (default {FILE})")
    parser.add_argument("--shapes", type=int, default=0, metavar="N", help="fly until the file holds N flights, your car counted once (needs a Mac's GPU)")
    parser.add_argument("--repeats", type=int, default=0, metavar="N", help="fly your car itself until it has N readings")
    parser.add_argument("--try", dest="by_hand", action="append", default=[], metavar="NAME=MM,...", help="fly your car with these sliders only; may be given many times")
    parser.add_argument("--prove", type=int, default=0, metavar="N", help=f"then fly your car and the best N shapes again in {FINE:g} mm cells, twice each")
    parser.add_argument("--check", type=int, default=0, metavar="N", help="measure every rule on the whole of shape N, the number in the report (a minute or two, no GPU)")
    parser.add_argument("--through", default="", metavar="COMMAND", help="put this command before every flight, such as a queue for the GPU")
    parser.add_argument("--flight", nargs=2, help=argparse.SUPPRESS)
    given = parser.parse_args(argv)
    if given.flight:
        Path(given.flight[1]).write_text(json.dumps(flight(given.flight[0])))
        return 0
    if not given.file.exists() and not (given.shapes or given.by_hand):
        parser.error(f"{given.file} does not exist; --shapes N starts a search")
    try:
        flying = given.shapes or given.repeats or given.by_hand or given.prove
        with contextlib.ExitStack() as held:
            if flying:
                held.enter_context(alone(given.file))
                held.enter_context(stoppable())
            log = Log(given.file, ready(given.file))
            if flying:
                _go(log, given, lambda *order: fly(*order, through=shlex.split(given.through), file=given.file))
            print(check(log, given.check) if given.check else describe(log))
    except ValueError as problem:
        parser.error(str(problem))
    return 0


@contextlib.contextmanager
def stoppable():
    """Being stopped, or losing the terminal, ends the search like ctrl-C does, so that no flight is left behind. What nohup ignores stays ignored."""
    before = {which: signal.getsignal(which) for which in (signal.SIGTERM, signal.SIGHUP)}
    for which, handler in before.items():
        if handler != signal.SIG_IGN:
            signal.signal(which, lambda which, _: sys.exit(128 + which))
    try:
        yield
    finally:
        for which, handler in before.items():
            signal.signal(which, handler)


def ready(file):
    """The Bend of your own car, kept beside the search file so that it is there in a second."""
    from ..geometry import own
    from ..geometry.bend import Bend
    found = own.own_file().stat()
    bend = Bend.ready(Path(file).with_name("bend.pkl"), own.own_car, (found.st_size, found.st_mtime_ns), DENSITY)
    own.own_car.cache_clear()                               # a second copy of the car would stay in memory during every flight
    return bend


def _go(log, given, flight):
    """Everything that was asked for, in the order that is worth most if the night ends early."""
    try:
        wanted, proven = max(given.shapes, log.flights, bool(given.by_hand)), not given.prove
        while True:
            explore(log, min(wanted, 1), flight)
            repeat(log, given.repeats, flight)
            for text in given.by_hand:
                attempt(log, {name.strip(): float(value) for name, _, value in (one.partition("=") for one in text.split(","))}, flight)
            explore(log, wanted, flight)
            if proven or prove(log, chosen(log, given.prove), flight=flight):
                break
    except Stopped as reason:
        print(f"Stopped: {reason}. The file holds {log.flights} flights; the same command goes on.", flush=True)


if __name__ == "__main__":
    if sys.platform == "darwin" and "MallocLargeCache" not in os.environ:       # or macOS lets a process keep a gigabyte that it has freed
        os.environ["MallocLargeCache"] = "0"
        os.execv(sys.executable, sys.orig_argv)
    sys.exit(main())
