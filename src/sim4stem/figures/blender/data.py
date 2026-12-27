# © 2026 Ermis Tatsis. All rights reserved.
"""The files between the solver and the pictures, so that one can be run again without the other.

    flow_<tag>.npz      a uniform box in the car's frame: low (m), cell (m), velocity / U [x, y, z, 3], pressure (Cp),
                        solid; optional velocity_now, pressure_now (one instant), rms, speed (m/s), solver_cell (m)
    surface_<tag>.npz   the car: vertices (m), faces, cp, friction [n, 3] over the dynamic pressure, yplus, part (index
                        per face), names; optional drag_area [parts, 2], pressure and friction (m2)
    along_<tag>.npz     optional: x (m) and drag [place, part, 2], the drag area (m2) ahead of each place by pressure and
                        friction, names with `contact`, the patches under the wheels, as the last, lengths of the average
    film_<tag>/         one file per instant: low, cell, `loss` in bytes (pack) or velocity and pressure as in flow, and
                        `apart`, the time in s between two instants

The total pressure and its loss are in units of the dynamic pressure:

    Cp0 = Cp + |u|^2 / U^2,    loss = 1 - Cp0
"""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.ndimage import map_coordinates

SPEED = 20.0            # m/s, of a file that does not say
MOST_LOSS = 1.5         # the largest loss that a film keeps


@dataclass
class Box:
    """Air on a uniform grid; the centre of cell (i, j, k) is at low + cell * (i + 0.5, j + 0.5, k + 0.5)."""

    velocity: np.ndarray        # / U, [x, y, z, 3]
    pressure: np.ndarray        # Cp
    solid: np.ndarray
    low: np.ndarray             # m, car's frame
    cell: float                 # m
    speed: float = SPEED        # m/s, of the car
    solver_cell: float = 0.0    # m, the smallest cell of the simulation

    @property
    def high(self):
        return self.low + self.cell * np.array(self.solid.shape)

    @property
    def loss(self):
        """1 - Cp0, zero inside solids."""
        total = self.pressure + np.einsum("...i,...i->...", self.velocity, self.velocity)
        return np.where(self.solid, 0, 1 - total).astype(np.float32)

    def cut(self, low, high):
        """The part of the box between two corners in metres."""
        start = np.clip(np.floor((np.asarray(low) - self.low) / self.cell).astype(int), 0, None)
        stop = np.minimum(np.ceil((np.asarray(high) - self.low) / self.cell).astype(int), self.solid.shape)
        held = tuple(slice(a, b) for a, b in zip(start, stop))
        return Box(self.velocity[held], self.pressure[held], self.solid[held], self.low + start * self.cell, self.cell, self.speed, self.solver_cell)


@dataclass
class Car:
    vertices: np.ndarray        # m, x downstream from the front axle, z up from the road
    faces: np.ndarray
    part: np.ndarray            # index into names, per face
    names: tuple
    cp: np.ndarray              # per vertex; nan where no air touches it
    friction: np.ndarray        # wall shear stress over the dynamic pressure, per vertex
    drag_area: np.ndarray | None = None     # m2, [part, (pressure, friction)]
    contact: float = 0.0        # m2, drag area of the patches under the wheels, which belong to no part

    @property
    def length(self):
        return float(np.ptp(self.vertices[:, 0]))


def flow(folder, tag, now=False, place=""):
    """The Box of flow_<tag>.npz: the mean, or one instant if `now` and the file has one. `place` names a finer box beside it, as `_wing`."""
    with np.load(Path(folder) / f"flow_{tag}{place}.npz") as held:
        end = "_now" if now and "velocity_now" in held else ""
        cell = float(held["cell"])
        return Box(held["velocity" + end].astype(np.float32), held["pressure" + end].astype(np.float32), held["solid"].astype(bool),
                   np.asarray(held["low"], float), cell, float(held["speed"]) if "speed" in held else SPEED,
                   float(held["solver_cell"]) if "solver_cell" in held else cell)


def only(folder, tag, name, default=None):
    """One array of flow_<tag>.npz, without reading the large ones."""
    with np.load(Path(folder) / f"flow_{tag}.npz") as held:
        return held[name] if name in held or default is None else default


def car(folder, tag):
    """The Car of surface_<tag>.npz."""
    with np.load(Path(folder) / f"surface_{tag}.npz") as held:
        found = {name: held[name] for name in ("vertices", "faces", "part", "cp", "friction")}
        names = tuple(str(name) for name in held["names"])
        drag = held["drag_area"] if "drag_area" in held else None
        contact = float(np.ravel(held["contact"])[0]) if "contact" in held else 0.0
    return Car(names=names, drag_area=drag, contact=contact, **found)


def pack(loss):
    """The loss of total pressure in bytes, in steps of 1/63 of its range, so that quiet air takes no room on the disk."""
    return {"loss": (4 * np.round(63 * np.clip(loss / MOST_LOSS, 0, 1))).astype(np.uint8)}


@dataclass
class Along:
    """Drag area ahead of each place on the car, from the nose on, added up over the wall cells."""

    x: np.ndarray               # m, car's frame
    drag: np.ndarray            # m2, [place, (pressure, friction)], without the patches where the wheels touch the road
    contact: float              # m2, of those patches
    lengths: float              # car lengths of air in the average


def along(folder, tag):
    """The Along of along_<tag>.npz. The maps of surface_<tag>.npz cannot stand in for it: they lose a tenth of the drag on thin edges."""
    with np.load(Path(folder) / f"along_{tag}.npz") as held:
        names, drag = [str(n) for n in held["names"]], held["drag"].astype(float)
        if names[-1] != "contact" or drag.shape[1] != len(names):
            raise ValueError(f"along_{tag}.npz: the last of the {drag.shape[1]} parts must be the contact patches; the names are {names}.")
        return Along(held["x"].astype(float), drag[:, :-1].sum(axis=1), float(drag[-1, -1].sum()), float(held["lengths"]) if "lengths" in held else 0.0)


def unpack(loss):
    return loss / np.float32(252) * np.float32(MOST_LOSS)


def instants(folder, tag):
    """The files of a film, in order."""
    return sorted((Path(folder) / f"film_{tag}").glob("*.npz"))


def beside(box, points, *fields):
    """Fields at points from the air cells round each, nan where there is none."""
    index = ((points - box.low) / box.cell - 0.5).T
    air = (~box.solid).astype(np.float32)
    share = map_coordinates(air, index, order=1, mode="nearest")
    with np.errstate(invalid="ignore", divide="ignore"):
        return [np.where(share > 0.2, map_coordinates(np.where(box.solid, 0, f), index, order=1, mode="nearest") / share, np.nan) for f in fields]
