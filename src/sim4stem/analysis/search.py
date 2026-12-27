# © 2026 Ermis Tatsis. All rights reserved.
"""python -m sim4stem.analysis.search [file.json] --shapes 40 --prove 2

A search for a faster shape of your own car. The program bends the car's surface (geometry/bend.py), flies it in the
fine wind tunnel (cfd/sparse.py), learns from all flights so far (surrogate.py) and picks the next shape.

    refused     a shape that folds, or that makes any result of geometry/rules.py worse than its limit or than the
                car has it now. A refused shape is never flown
    learnt      CdA in cells of 1 mm. The variance of a reading is that of a repeated flight plus that of the grid
    mass        that of models/car.py + density * change of volume, never below 48.0 g: a lighter car carries ballast. The densities
                are assumed. The mass is worked out anew each time, so weighing the car again costs no flight
    cost        finish time of the race with  CdA = START_CDA * CdA(shape) / CdA(your car). The solver reads high, so
                only the ratio on the same grid and by the same solver is used. A change of the solver's files starts the
                readings anew: the shapes are kept and flown again
    front lift  a car whose front wheels leave the track is no gain. Every flight keeps the lift and the load on each axle; a
                shape with more lift on the front axle than your car has on the same grid is marked and never called the best
    repeats     your car once more with other small disturbances and the grid moved by half a cell: what a ratio cannot tell
    proof       your car and the best shapes again in cells of 0.5 mm. Only this decides what is a gain

The file is rewritten after every flight, so the program can be stopped at any second and loses at most one flight. A flight that
fails is tried once more after a pause, then its shape is passed over; only FAILURES in a row end the search. Limits of the
sliders may be changed at any time: what was flown stays, unless a slider that it uses now does something else.
It holds shapes of a private car: keep it in out/, which git ignores.
"""

import argparse
import contextlib
from dataclasses import dataclass
import fcntl
import hashlib
import inspect
import json
import os
from pathlib import Path
import resource
import shlex
import signal
import subprocess
import sys
import time

import numpy as np

from ..models.car import CAR, DENSITY, DRAG_AREA_CM2
from . import ensemble
from .explain import shapley
from .improve import MINIMUM_MASS_G
from .surrogate import Search, Surrogate

FILE = Path("out/search/the-car.json")
START_CDA = DRAG_AREA_CM2   # cm2, computed (models/car.py)
COARSE, FINE = 1.0, 0.5     # mm, the finest cells: for the search and for the proof
GRID_ERROR = 0.03           # share of CdA by which 1 mm cells misjudge one shape against another. ASSUMED: what four shapes of another car
                            # scattered against 0.5 mm cells, in an older solver. Counted as four shapes beside those flown here in both cells
LIFT_ERROR = 0.4            # cm2, that of the front axle's lift. ASSUMED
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
    """A short name for the solver as it is now. Readings with different names are not compared."""
    from ..cfd import lattice, sparse, sparse_checks, surface
    words = [Path(sparse.__file__).read_text(), Path(sparse.__file__).with_suffix(".metal").read_text(), Path(surface.__file__).read_text(),
             inspect.getsource(sparse_checks.car_boxes), inspect.getsource(lattice), inspect.getsource(tunnel), str((SETTLE, AVERAGED))]
    return hashlib.sha256("".join(words).encode()).hexdigest()[:10]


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
    from ..cfd.surface import car_body
    from ..geometry.bend import Bend
    began, now, given = time.time(), solver(), json.loads(Path(order).read_text())
    cell_mm, seed, shift = given["cell_mm"], given["seed"], given["shift"]
    body = car_body(Bend.read(given["car"]).shape(given["values"]), SPEED)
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
            "parts": {name: round(float(1e4 * area[0]), 3) for name, area in zip(reading.names, reading.area)},
            "course": [round(float(1e4 * part.mean()), 2) for part in np.array_split(drag, round(lengths[-1]))], "gpu_seconds": round(air.seconds), "seconds": round(time.time() - began),
            "memory_gb": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1e9 if sys.platform == "darwin" else 1e6), 2)}


def fly(bend, values, cell_mm=COARSE, seed=0, shift=0.0, through=(), folder=FILE.parent):
    """flight() in a process of its own, started with the command `through` (a queue, for example). The car is out of this one's memory meanwhile."""
    order, answer = Path(folder) / "search-flight-order.json", Path(folder) / "search-flight-answer.json"      # always the same: a stopped flight leaves no pile
    order.parent.mkdir(parents=True, exist_ok=True)
    if bend.file is None:
        bend.keep(Path(folder) / "bend.pkl")
    answer.unlink(missing_ok=True)
    order.write_text(json.dumps({"car": str(bend.file), "values": values, "cell_mm": cell_mm, "seed": seed, "shift": shift}))
    try:
        with bend.aside():
            job = subprocess.Popen([*through, sys.executable, "-m", "sim4stem.analysis.search", "--flight", str(order), str(answer)], start_new_session=True)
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
        self.data = {"limits": {}, "sliders": {}, "cell_mm": COARSE, "solver": tag, "start": start, "seed": seed, "refused": [], "shapes": [], "rooms": {}, "set_aside": []}
        if self.path.exists():
            self.data.update(json.loads(self.path.read_text()))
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
        """Lift of the front axle over the dynamic pressure, cm2, more than the car itself has on that grid. Above zero the shape is marked."""
        cell_mm = cell_mm or self.data["cell_mm"]
        return float(np.subtract(*(np.mean([run["front_lift"] for run in self.runs(one, cell_mm)]) for one in (shape, self.shapes[0]))))

    @property
    def flown(self):
        """The shapes with a reading in the search's cells, or none as long as the car itself has none to compare them with."""
        return [shape for shape in self.shapes if self.runs(shape)] if self.shapes and self.runs(self.shapes[0]) else []

    @property
    def repeat_error(self):
        """Share of CdA by which flights of the car itself scatter with other disturbances and a moved grid."""
        return pooled(REPEAT_ERROR, 3, [np.log(run["cda"]) for run in self.runs(self.shapes[0])] if self.shapes else [])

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
                        refused=[bend.place(values) for values in self.data["refused"]])
        for shape in self.flown:
            cda, error = self.drag(shape)
            search.tell(bend.place(shape["values"]), cda, error ** 2 + (self.grid_error * cda) ** 2, (-self.front_lift(shape), LIFT_ERROR ** 2))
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
    """Fly one shape after another until the file holds this many with a reading by the solver of the file."""
    while len(log.flown) < shapes:
        shape = next((one for one in log.shapes if not log.runs(one) and not log.given_up(one)), None)
        if shape is None:
            search = log.search()
            place, model = search.ask()
            log.data["refused"] = [log.bend.values(away) for away in search.refused]
            values, expected = log.bend.values(place), None
            if model is not None:
                expected = [round(float(v[0]), 4) for v in model.predict(log.bend.place(values)[None])]
            shape = _added(log, "start" if not log.shapes else "spread" if model is None else "search", values, expected)
        _fly(log, shape, flight, say)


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
            + f"  {log.mass(shape):.2f} g  by the air {found.air:+.1f}, by mass {found.weight:+.1f}, together {found.total:+.1f} ms  front lift {log.front_lift(shape):+.2f} cm2{' MARKED' * (log.front_lift(shape) > 0)}"
            + f"  {reading.get('seconds', 0)} s  " + (", ".join(f"{name} {value:g}" for name, value in shape["values"].items() if value) or "your car"), flush=True)


def repeat(log, times, flight=fly, say=print):
    """Fly the car itself until it has this many readings, each with other disturbances and the grid moved by half a cell every second time."""
    while log.shapes and len(log.runs(log.shapes[0])) < times:
        first, count = log.shapes[0], len(log.runs(log.shapes[0]))
        if asked(log, first, log.data["cell_mm"], count, 0.5 * (count % 2), flight, say):
            reading = log.runs(first)[-1]
            say(f"your car again, disturbance {count}, grid moved by {reading.get('shift', 0):g} cells: CdA {reading['cda']:.2f} cm2", flush=True)


def chosen(log, best=2, apart=0.15):
    """The car itself, and the `best` fastest shapes that really differ and do not lift the front axle more than it. One whose proof was cut short comes first."""
    picked = []
    for shape in sorted(log.ranking(), key=lambda shape: len(log.runs(shape, FINE)) != 1):
        place = log.bend.place(shape["values"])
        if shape is not log.shapes[0] and log.front_lift(shape) <= 0 and len(picked) < best and all(np.abs(place - log.bend.place(other["values"])).max() > apart for other in picked):
            picked.append(shape)
    return [log.shapes[0], *picked]


def prove(log, which, seeds=(0, 1), flight=fly, say=print):
    """Fly these shapes again in the fine cells, every one with the first disturbance before any with the second. False if the solver changed on the way."""
    for seed in seeds:
        for shape in which:
            if any(run["seed"] == seed for run in log.runs(shape, FINE)):
                continue
            if log.given_up(shape, FINE):
                continue
            solver_before = log.data["solver"]
            if asked(log, shape, FINE, seed, 0.0, flight, say):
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
    ratio_error: float          # standard error of the ratio: repeats, and in the search's cells the grid. That of the fine cells' grid is not known
    air: float                  # ms, by the new drag alone
    weight: float               # ms, by the mass
    error: float                # ms, that of the ratio

    @property
    def total(self):
        return self.air + self.weight

    @property
    def sure(self):
        """Whether it is more than twice its error."""
        return abs(self.total) > 2 * self.error


def gain(log, shape, cell_mm=None):
    cell_mm = cell_mm or log.data["cell_mm"]
    (old, old_error), (new, new_error) = log.drag(log.shapes[0], cell_mm), log.drag(shape, cell_mm)
    ratio, grid = new / old, log.grid_error if cell_mm == log.data["cell_mm"] else 0.0
    error = 0.0 if shape is log.shapes[0] else ratio * float(np.linalg.norm([old_error / old, new_error / new, grid]))
    before, middle, after, more = 1e3 * seconds([CAR.mass_g] * 2 + [log.mass(shape)] * 2, START_CDA * np.array([1.0, ratio, ratio, ratio + error]))
    return Gain(ratio, error, float(middle - before), float(after - middle), float(more - after))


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
             "Front lift is that of the front axle against your car, cm2 on the same grid. A MARKED shape has more of it and does not count as a gain, because the front wheels leave the track sooner.",
             f"A repeated flight scatters by {100 * log.repeat_error:.1f} % (assumed {100 * REPEAT_ERROR:g} %, and {len(log.runs(log.shapes[0]))} flights of your car); "
             f"1 mm cells misjudge a shape by {100 * log.grid_error:.1f} % (assumed {100 * GRID_ERROR:g} %, and {len(log.both)} shapes flown in both cells).", ""]
    proven = log.both if log.runs(log.shapes[0], FINE) else []
    head = f"{'shape':>6s}  {'found by':9s}{'CdA cm2':>9s}{'ratio':>8s}{'mass g':>8s}{'by air':>8s}{'by mass':>8s}{'all, ms':>8s}{'':9s}{'front lift':>11s}"
    for title, size, which in ((f"Fastest in {cell:g} mm cells, in the model's order", cell, log.ranking()[:6]), (f"Flown again in {FINE:g} mm cells", FINE, proven)):
        if which:
            lines += [title, head]
            for shape in which:
                found = gain(log, shape, size)
                lines.append(f"{log.shapes.index(shape) + 1:6d}  {shape['how']:9s}{log.drag(shape, size)[0]:9.2f}{found.ratio:8.3f}{log.mass(shape):8.2f}{found.air:+8.1f}{found.weight:+8.1f}{found.total:+8.1f}"
                             + f"{f' +- {found.error:.1f}' if shape is not log.shapes[0] else '':9s}{log.front_lift(shape, size):+11.2f}" + " MARKED" * (log.front_lift(shape, size) > 0))
            lines.append("")
    best = min((shape for shape in proven if shape is not log.shapes[0] and log.front_lift(shape, FINE) <= 0), key=lambda shape: gain(log, shape, FINE).total, default=None)
    if best is None:
        lines.append(f"No shape without extra front lift has been flown in {FINE:g} mm cells, so nothing here is a proven gain.")
        return "\n".join(lines)
    found, worth = gain(log, best, FINE), changes(log, best)
    lines.append(f"Shape {log.shapes.index(best) + 1} in {FINE:g} mm cells: {found.total:+.1f} +- {found.error:.1f} ms, of which {found.air:+.1f} by the air and {found.weight:+.1f} by mass. " + (
        "A gain that is more than twice its error." if found.sure and found.total < 0 else "Not a gain: it is within twice the error, or slower.")
        + (" By the air alone it is not." if found.sure and found.total < 0 and not (found.air < 0 and abs(found.air) > 2 * found.error) else ""))
    lines.append(f"  {'slider':14s}{'mm':>7s}   what the model makes of it in {cell:g} mm cells, air and mass together, ms")
    lines += [f"  {name:14s}{value:7.2f}{worth[name]:+8.1f}   {log.bend.sliders[name].words}" for name, value in best["values"].items()]
    return "\n".join(lines)


def main(argv=None):
    parser = argparse.ArgumentParser(prog="python -m sim4stem.analysis.search", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("file", nargs="?", type=Path, default=FILE, help=f"the search file, made if it is missing (default {FILE})")
    parser.add_argument("--shapes", type=int, default=0, metavar="N", help="fly until the file holds N shapes, your car included (needs a Mac's GPU)")
    parser.add_argument("--repeats", type=int, default=0, metavar="N", help="fly your car itself until it has N readings")
    parser.add_argument("--try", dest="by_hand", action="append", default=[], metavar="NAME=MM,...", help="fly your car with these sliders only; may be given many times")
    parser.add_argument("--prove", type=int, default=0, metavar="N", help=f"then fly your car and the best N shapes again in {FINE:g} mm cells, twice each")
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
        with alone(given.file) if flying else contextlib.nullcontext():
            log = Log(given.file, ready(given.file))
            if flying:
                _go(log, given, lambda *order: fly(*order, through=shlex.split(given.through), folder=given.file.parent))
            print(describe(log))
    except ValueError as problem:
        parser.error(str(problem))
    return 0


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
        wanted, proven = max(given.shapes, len(log.flown), bool(given.by_hand)), not given.prove
        while True:
            explore(log, min(wanted, 1), flight)
            repeat(log, given.repeats, flight)
            for text in given.by_hand:
                attempt(log, {name.strip(): float(value) for name, _, value in (one.partition("=") for one in text.split(","))}, flight)
            explore(log, wanted, flight)
            if proven or prove(log, chosen(log, given.prove), flight=flight):
                break
    except Stopped as reason:
        print(f"Stopped: {reason}. The file holds {len(log.flown)} shapes; the same command goes on.", flush=True)


if __name__ == "__main__":
    if sys.platform == "darwin" and "MallocLargeCache" not in os.environ:       # or macOS lets a process keep a gigabyte that it has freed
        os.environ["MallocLargeCache"] = "0"
        os.execv(sys.executable, sys.orig_argv)
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))             # so that a flight is not left behind
    sys.exit(main())
