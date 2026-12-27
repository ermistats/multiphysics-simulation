# © 2026 Ermis Tatsis. All rights reserved.
"""Smooth changes of a real car's own surface: eight sliders, each in millimetres, that bend the mesh.

    map         every point of space moves by  d(x) = sum p_k F_k(x) e_k.  Slider k has one direction e_k (along,
                across or up) and a share F_k between 0 and 1: products of ramps in x, |y| and z, so the car stays
                symmetric. All parts of the car go through the same map
    one piece   the map is one to one if its Jacobian I + sum p_k e_k grad F_k keeps det > 0 everywhere and it is
                the identity far away. Then nothing that was apart can touch, no surface can cut itself, and a
                closed surface stays closed, because its triangles keep their corners. LEAST keeps clear of the limit
    kept        wheels, axles, halo, helmet, line guides, cartridge and all within 3.2 mm of its chamber: every F_k is
                exactly 0 there, which is checked when the car is loaded
    fine enough a flat face in CAD can be one long triangle, which cannot bend. Edges are halved until the slider at
                its limit leaves a straight edge by less than TOLERANCE; neighbours share the new corner
    volume      V = sum over faces  X . (Y x Z) / 6  is linear in the x, in the y and in the z of the corners, and each
                slider moves only one of them. So V(p) is a sum of a few products of sliders, exact, with no mesh needed
    ready       finding and cutting the long triangles takes a minute, so the result is kept in a file (`Bend.ready`) and is out
                of memory while the wind tunnel runs (`aside`)
    rules       geometry/rules.py measures what moved. No result may leave its limits, and one that is outside
                already may not get worse

The places of the ramps follow the car: its wheels, its nose, its halo and its chamber. The limits of the sliders are
how far the rules and one another let them go on the car they were made for; `room` decides for any other.
"""

from contextlib import contextmanager
from dataclasses import dataclass, replace
from functools import cached_property
import hashlib
from pathlib import Path
import pickle

import numpy as np

from . import measure, rules
from .car import CARTRIDGE_LENGTH
from .mesh import Mesh, merged

KEPT = ("wheel", "axle", "halo", "helmet")      # words in the names of parts that never change; line guides and the cartridge are found by shape
WALL = 3.2                  # mm round the chamber that stay as they are: the rule asks for 3
LEAST = 0.2                 # smallest det of the Jacobian: no place on or near the car is squeezed to less than a fifth
TOLERANCE = 0.02            # mm between a bent edge and the straight one that stands for it
PIECE = 200_000             # edges or faces worked on at once, for the sake of memory


def _up(v, a, b, round_=0.2):
    """0 before a, 1 after b, between them a straight ramp whose ends are rounded, 1.25 times as steep as a plain one."""
    t, steep = np.clip((v - a) / (b - a), 0, 1), 1 / (1 - round_)
    return np.where(t < round_, steep * t * t / (2 * round_), np.where(t > 1 - round_, 1 - steep * (1 - t) ** 2 / (2 * round_), steep * (t - round_ / 2)))


def _hill(v, a, b, c, d):
    """0 before a, 1 between b and c, 0 after d."""
    return _up(v, a, b) * (1 - _up(v, c, d))


@dataclass(frozen=True)
class Marks:
    """Places on the car that the ramps are tied to, mm."""

    nose: float                 # foremost point
    radius: float               # of a wheel
    base: float                 # wheelbase
    seat: float                 # rear end of the halo, or of whatever else is kept between the axles
    closed: float               # closed end of the chamber
    inner: float                # inner face of the rear wheels, from the middle

    @classmethod
    def of(cls, car):
        between = [1e3 * b.mesh.bounds[1][0] for b in car.bodies if b.role == "part" and _kept(b)]
        base, radius = 1e3 * car.wheelbase, 1e3 * max(w.radius for w in car.wheels)
        return cls(1e3 * car.mesh.bounds[0][0], radius, base, max([radius + 10, *(x for x in between if x < base / 2)]), 1e3 * car.chamber.closed[0],
                   1e3 * min(w.inner_face for w in car.wheels if w.axle == "rear"))


@dataclass(frozen=True)
class Slider:
    words: str                  # what it changes, for a reader who has the car before them
    axis: int                   # 0 along the car to the rear, 1 outwards, 2 up
    low: float                  # mm
    high: float
    share: object               # (marks, x, |y|, z) in mm -> 0 to 1


# R is the wheel's radius: x = -R is where a front wheel begins, x = base - R where a rear one does. The limits are for a car that is
# too heavy: a slider that takes material away goes as far as the squeeze allows, one that adds some only a little way.
SLIDERS = {
    "front_ramp": Slider("rear edge of the ramps ahead of the front wheels, up", 2, -5.0, 2.5, lambda m, x, y, z:
                         _hill(x, -m.radius - 25, -m.radius - 5, -m.radius - 4, -m.radius - 0.5) * _up(y, 15.2, 17.2) * _hill(z, 3, 12, 14.5, 19.2)),
    "nose": Slider("tip of the nose, up", 2, -2.5, 0.5, lambda m, x, y, z:
                   (1 - _up(x, m.nose + 12, -m.radius - 4)) * (1 - _up(y, 15.4, 17)) * _hill(z, 14, 18.5, 27, 40)),
    "side_width": Slider("sides of the body at their widest, outwards", 1, 0.0, 3.0, lambda m, x, y, z:
                         _hill(x, m.radius + 10, m.radius + 36, m.base - m.radius - 20, m.base - m.radius - 4) * _hill(y, m.inner - 2.3, m.inner + 8.2, 45, 65)),
    "side_floor": Slider("underside of the sides, up", 2, 0.0, 8.0, lambda m, x, y, z:
                         _hill(x, m.radius + 0.5, m.radius + 16, m.base - m.radius - 14, m.base - m.radius - 0.5) * (1 - _up(z, 2.5, 1.3 * m.radius))),
    "side_tail": Slider("where the sides close in ahead of the rear wheels, to the rear", 0, -14.0, 2.5, lambda m, x, y, z:
                        _hill(x, m.base - m.radius - 50, m.base - m.radius - 22, m.base - m.radius - 12, m.base - m.radius - 2) * _up(y, m.inner - 3.3, m.inner)),
    "back_height": Slider("body behind the driver, up", 2, -9.0, 2.0, lambda m, x, y, z:
                          _hill(x, m.seat + 0.5, m.seat + 16, min(m.base - m.radius - 20, m.closed - 31), min(m.base - m.radius + 1, m.closed - 10))
                          * _hill(z, 2 * m.radius + 1.5, 2 * m.radius + 17.5, 70, 90)),
    "tail_length": Slider("bodies behind the rear wheels, longer", 0, -10.0, 4.0, lambda m, x, y, z:
                          _hill(x, m.base + m.radius + 6, m.base + m.radius + 35, m.base + m.radius + 60, m.base + m.radius + 90) * _up(y, 14.5, 16) * (1 - _up(z, 22, 38))),
    "tail_width": Slider("outer sides of the bodies behind the rear wheels, outwards", 1, -5.0, 1.5, lambda m, x, y, z:
                         _hill(x, m.base + m.radius + 1, m.base + m.radius + 5.5, m.base + m.radius + 60, m.base + m.radius + 90) * _hill(y, m.inner + 9, m.inner + 19, 50, 70) * (1 - _up(z, 24, 34))),
}


def _kept(body):
    if body.role in ("wheel", "axle", "cartridge") or any(word in body.name for word in KEPT):
        return True
    (_, left, low), (_, right, _) = body.mesh.bounds            # a line guide: narrow, on the middle line, near the track
    return body.role == "part" and right - left < 8e-3 and abs(left + right) < 1e-3 and low < 12e-3


def refined(mesh, share, reach, tolerance=TOLERANCE, longest=8.0):
    """(mesh, the old face of each new one): edges halved where a move by reach * share(points), mm, would leave them.

    share(points) gives (sliders, points). An edge longer than `longest` mm that ends or passes where something moves is halved unseen.
    A face with a halved edge has its longest one halved too (Rivara 1984): without that, slivers can be cut for ever.
    """
    vertices, faces, own = mesh.vertices, mesh.faces, np.arange(len(mesh.faces))
    fine = np.zeros(0, np.int64)
    while True:
        low, high = np.sort(np.stack([faces, np.roll(faces, -1, axis=1)]), axis=0).reshape(2, -1)
        keys, place = np.unique(low << 32 | high, return_inverse=True)
        place = place.reshape(-1, 3)
        length = 1e3 * np.linalg.norm(vertices[keys >> 32] - vertices[keys & 0xFFFFFFFF], axis=1)
        asked = np.flatnonzero(~np.isin(keys, fine, assume_unique=True))
        bent, stirred = np.zeros(len(asked)), np.zeros(len(asked), bool)
        for first in range(0, len(asked), PIECE):
            own_ = slice(first, first + PIECE)
            bent[own_], stirred[own_] = _strayed(vertices[keys[asked[own_]] >> 32], vertices[keys[asked[own_]] & 0xFFFFFFFF], share, reach)
        halved = np.zeros(len(keys), bool)
        halved[asked] = (bent > tolerance) | stirred & (length[asked] > longest)
        fine = np.union1d(fine, keys[asked[~halved[asked]]])
        if not halved.any():
            return Mesh(vertices, faces, mesh.labels[own], mesh.names), own
        lead = np.argmax(length[place], axis=1)
        widest, count = place[np.arange(len(faces)), lead], 0
        while halved.sum() > count:
            count = halved.sum()
            halved[widest[halved[place].any(axis=1)]] = True
        new = np.full(len(keys), -1)
        new[halved] = len(vertices) + np.arange(count)
        vertices = np.concatenate([vertices, (vertices[keys[halved] >> 32] + vertices[keys[halved] & 0xFFFFFFFF]) / 2])
        faces, parent = _halved(faces, new[place], lead)
        own = own[parent]


def _strayed(a, b, share, reach):
    """(how far the middle and the quarters of edges a to b stray from a straight line, mm, whether anything moves there)."""
    ends = share(np.concatenate([a, b])).reshape(len(reach), 2, -1)
    bent, stirred = np.zeros(len(a)), ends.any(axis=(0, 1))
    for step in (0.25, 0.5, 0.75):
        there = share(a + step * (b - a))
        bent = np.maximum(bent, (np.abs(there - (1 - step) * ends[:, 0] - step * ends[:, 1]) * reach[:, None]).max(axis=0))
        stirred |= there.any(axis=0)
    return bent, stirred


def _halved(faces, middle, lead):
    """Faces cut at the new corners in the middle of their edges (-1: none), all from that of edge `lead`: (faces, the old face of each)."""
    turn = (lead[:, None] + np.arange(3)) % 3
    a, b, c = np.take_along_axis(faces, turn, axis=1).T
    p, q, r = np.take_along_axis(middle, turn, axis=1).T                    # of ab, bc and ca
    whole, right, left = p < 0, q >= 0, r >= 0
    rows = ((whole, a, b, c), (~whole & ~right, p, b, c), (~whole & right, p, b, q), (~whole & right, p, q, c),
            (~whole & ~left, a, p, c), (~whole & left, a, p, r), (~whole & left, p, c, r))
    return np.concatenate([np.column_stack(corners)[kept] for kept, *corners in rows]), np.concatenate([np.flatnonzero(kept) for kept, *_ in rows])


class Bend:
    """A car (geometry.car.CarGeometry) that can be bent. Values are {slider: mm}; all zero is the car itself."""

    def __init__(self, car, sliders=SLIDERS, density=None, tolerance=TOLERANCE):
        self.sliders, self.marks = sliders, Marks.of(car)
        self.identity = hashlib.sha256(b"".join(body.mesh.vertices.tobytes() for body in car.bodies)).hexdigest()[:12]
        self.limits = {name: (one.low, one.high) for name, one in sliders.items()}
        self.first = dict.fromkeys(sliders, 0.0)
        self._axis = np.array([one.axis for one in sliders.values()])
        reach = np.array([max(-one.low, one.high) for one in sliders.values()])
        bodies, faces, before = [], [], 0
        for body in car.bodies:
            old = len(body.mesh.faces)
            if _kept(body):
                bodies.append(body)
                own = np.arange(old)
            else:
                mesh, own = refined(body.mesh, self.shares, reach, tolerance)
                bodies.append(replace(body, mesh=mesh))
            if body.role not in ("wheel", "cartridge"):             # as in CarGeometry.fixed, which the chamber's faces count in
                faces.append(before + own)
                before += old
        self.car = replace(car, bodies=bodies, chamber=replace(car.chamber, faces=np.flatnonzero(np.isin(np.concatenate(faces), car.chamber.faces))))
        self._stays()
        self.moved = [k for k, body in enumerate(bodies) if not _kept(body)]
        self.file = None
        self._volumes = {k: self._volume(k) for k in self.moved}
        self._weigh(density)
        self._start = self._measured(self.first)

    def _weigh(self, density):
        """Densities in g/cm3 by body name or role, "*" for the rest. They play no part in anything but the mass."""
        self._names = {k: (self.car.bodies[k].name, self.car.bodies[k].role) for k in self.moved}
        self._grams = self._table(density or {})

    def _table(self, density):
        return sum(next((density[word] for word in (*names, "*") if word in density), 0.0) * self._volumes[k] for k, names in self._names.items())

    # --- a file to be ready, and out of memory ------------------------------------------------

    @classmethod
    def ready(cls, file, car, stamp="", density=None, sliders=SLIDERS):
        """The Bend kept in `file` if it was made by this code from the same car, whose `stamp` says which. Else it is made of `car()` and kept."""
        file = Path(file)
        own = hashlib.sha256("".join([str(stamp), *(Path(which).read_text() for which in (__file__, rules.__file__))]).encode()).hexdigest()
        if file.exists():
            with file.open("rb") as kept:                       # written below into the user's own folder
                if pickle.load(kept) == own:
                    return cls.read(file, density, sliders)
        bend = cls(car(), sliders, density)
        bend.keep(file, own)
        return bend

    def keep(self, file, stamp=""):
        """Write everything but the sliders themselves, with small integers: a detailed car takes about 150 MB."""
        held = {name: value for name, value in self.__dict__.items() if name not in ("sliders", "_shares", "_slopes", "file", "car")}
        bodies = [replace(body, mesh=Mesh(body.mesh.vertices, body.mesh.faces.astype(np.int32), body.mesh.labels.astype(np.min_scalar_type(len(body.mesh.names))), body.mesh.names)) for body in self.car.bodies]
        fresh = Path(file).with_suffix(".part")
        fresh.parent.mkdir(parents=True, exist_ok=True)
        with fresh.open("wb") as out:
            pickle.dump(stamp, out)
            pickle.dump({**held, "car": replace(self.car, bodies=bodies)}, out)
        fresh.replace(file)
        self.file = Path(file)

    @classmethod
    def read(cls, file, density=None, sliders=SLIDERS):
        bend = cls.__new__(cls)
        bend.sliders, bend.file = sliders, Path(file)
        with bend.file.open("rb") as kept:                      # written by keep()
            pickle.load(kept)
            bend.__dict__.update(pickle.load(kept))
        for body in bend.car.bodies:
            body.mesh = Mesh(body.mesh.vertices, body.mesh.faces.astype(np.int64), body.mesh.labels.astype(np.int64), body.mesh.names)
        if density is not None:
            bend._weigh(density)
        return bend

    @cached_property
    def _shares(self):
        return {k: self.shares(self.car.bodies[k].mesh.vertices) for k in self.moved}

    @contextmanager
    def aside(self):
        """The car is out of memory, half a gigabyte for a detailed one, while something else needs the room, if it is kept in a file."""
        if self.file is None:
            yield
            return
        for name in ("car", "_shares", "_slopes"):
            self.__dict__.pop(name, None)
        try:
            yield
        finally:
            self.car = self.read(self.file, sliders=self.sliders).car

    # --- the map ----------------------------------------------------------------------------

    def shares(self, points):
        """(sliders, points): how much of each slider a point in m goes along with."""
        x, y, z = 1e3 * np.asarray(points, float).T
        return np.stack([one.share(self.marks, x, np.abs(y), z) for one in self.sliders.values()])

    def _stays(self):
        """Refuse sliders that move a part that must keep its shape, or anything within WALL of the chamber: places 0.5 mm apart are asked."""
        chamber, across = self.car.chamber, np.array([0.0, 1.0, 0.0])
        up, reach = np.cross(chamber.direction, across), 1e3 * chamber.diameter / 2 + WALL
        along, out, turn = np.meshgrid(np.arange(-WALL, 1e3 * chamber.depth, 0.5), np.linspace(0, reach, 26), np.arange(96) * np.pi / 48, indexing="ij")
        round_it = 1e-3 * (along[..., None] * chamber.direction + (out * np.cos(turn))[..., None] * across + (out * np.sin(turn))[..., None] * up)
        for name, points in (("the chamber", chamber.closed + round_it.reshape(-1, 3)), *((b.name, b.mesh.vertices) for b in self.car.bodies if _kept(b))):
            stirred = self.shares(points).any(axis=1)
            if stirred.any():
                raise ValueError(f"{', '.join(np.array(list(self.sliders))[stirred])} would change {name}, which must keep its shape.")

    def marks_of(self, name):
        """A short name for what a slider does to space. Two sliders with the same one bend a car in the same way, whatever their limits."""
        points = np.random.default_rng(0).uniform((-80, 0, 0), (220, 60, 70), (4000, 3)).T
        one = self.sliders[name]
        return hashlib.sha256((np.round(one.share(self.marks, *points), 5) + 0.0).tobytes() + bytes([one.axis])).hexdigest()[:12]

    def _numbers(self, values):
        return np.array([values[name] for name in self.sliders], float)

    def values(self, place):
        """The sliders at a place of the unit cube, rounded so that a file holds exactly what was flown."""
        return {name: round(float(low + u * (high - low)), 2) for u, (name, (low, high)) in zip(place, self.limits.items())}

    def place(self, values):
        return np.array([(values[name] - low) / (high - low) for name, (low, high) in self.limits.items()])

    def shape(self, values):
        """The CarGeometry of the bent car. Its frontal area is not measured again and is nan."""
        numbers, bodies = self._numbers(values), list(self.car.bodies)
        for k in self.moved:
            mesh, share = bodies[k].mesh, self._shares[k]
            points = mesh.vertices.copy()
            for axis in range(3):
                own = self._axis == axis
                points[:, axis] += 1e-3 * (numbers[own] @ share[own]) * (np.sign(points[:, 1]) if axis == 1 else 1)
            mesh = Mesh(points, mesh.faces, mesh.labels, mesh.names)
            bodies[k] = replace(bodies[k], mesh=mesh, moments=measure.moments(mesh), area=measure.area(mesh))
        return replace(self.car, bodies=bodies, frontal_area=np.nan, frontal_area_change=np.nan)

    @cached_property
    def _slopes(self):
        """[slider, axis, point]: slopes of every share, per mm, on points 1 mm apart round one half of the car."""
        low, high = 1e3 * np.array(self.car.mesh.bounds)
        lines = [np.arange(np.floor(a), np.ceil(b) + 1) for a, b in ((low[0], high[0] + 5), (0, max(-low[1], high[1]) + 5), (0, high[2] + 10))]
        x, y, z = np.meshgrid(*lines, indexing="ij", sparse=True)
        full = tuple(len(line) for line in lines)
        return np.stack([np.stack(np.gradient(np.broadcast_to(one.share(self.marks, x, y, z), full).astype(np.float32))).reshape(3, -1) for one in self.sliders.values()])

    def squeeze(self, values):
        """The smallest det of the Jacobian, up to 5 mm beside and 10 mm above the car: how much of its volume the most squeezed place keeps."""
        numbers = self._numbers(values).astype(np.float32)
        jacobian = np.stack([np.tensordot(numbers[self._axis == axis], self._slopes[self._axis == axis], 1) for axis in range(3)])
        jacobian += np.eye(3, dtype=np.float32)[:, :, None]
        a, b, c = jacobian
        return float((a[0] * (b[1] * c[2] - b[2] * c[1]) - a[1] * (b[0] * c[2] - b[2] * c[0]) + a[2] * (b[0] * c[1] - b[1] * c[0])).min())

    # --- what is known without a flight -----------------------------------------------------

    def _volume(self, k):
        """[1 + sliders along x, 1 + across, 1 + up]: the volume of a body in cm3 as a sum of products of sliders in mm."""
        mesh, share = self.car.bodies[k].mesh, self.shares(self.car.bodies[k].mesh.vertices)
        middle, side = mesh.vertices.mean(axis=0), np.sign(mesh.vertices[:, 1])
        columns = [[1e2 * (mesh.vertices - middle)[:, axis], *(0.1 * one * (side if axis == 1 else 1) for one in share[self._axis == axis])] for axis in range(3)]
        table = np.zeros([len(column) for column in columns])
        for first in range(0, len(mesh.faces), PIECE):
            corners = [[column[mesh.faces[first:first + PIECE]] for column in along] for along in columns]
            for j, y in enumerate(corners[1]):
                for i, z in enumerate(corners[2]):
                    turned = np.cross(y, z)
                    table[:, j, i] += [np.einsum("ij,ij->", x, turned) / 6 for x in corners[0]]
        return table

    def grams(self, values, density=None):
        """What the bent parts gain in mass, g, with their densities or with others. `values` may hold arrays."""
        table = self._grams if density is None else self._table(density)
        numbers = [np.stack([np.ones_like(np.asarray(next(iter(values.values())), float)),
                             *(np.asarray(values[name], float) for name, axis in zip(self.sliders, self._axis) if axis == wanted)]) for wanted in range(3)]
        return np.einsum("i...,j...,k...,ijk->...", *numbers, table) - table[0, 0, 0]

    def _measured(self, values):
        """{rule: how far inside its limits, in its own unit} for what moved and the wheels. The chamber cannot change, so it is left out."""
        car = self.shape(values)
        parts = [body for body in car.bodies if body.role in ("wheel", "body")]
        for k in self.moved:                                    # of the others only the faces that a slider can move, for the sake of memory
            body, stirred = car.bodies[k], self._shares[k].any(axis=0)
            faces = body.mesh.faces[stirred[body.mesh.faces].any(axis=1)]
            if body.role != "body" and len(faces):
                parts.append(replace(body, mesh=Mesh(body.mesh.vertices, faces, None, body.mesh.names[:1])))
        found = {f"{one.article} {one.title}": _left(one) for one in rules.check(replace(car, bodies=parts, chamber=None)) if one.value is not None}
        low, high = merged([car.bodies[k].mesh for k in self.moved]).bounds
        found["T5.6 cartridge beyond the rear of the car"] = 1e3 * float((car.chamber.closed + CARTRIDGE_LENGTH * car.chamber.direction - high)[0]) - 5.5
        return found

    def room(self, values):
        """{what limits a shape: how much room it leaves}. Below zero the shape must not be flown.

        A result that was outside its limits before anything moved has room for as long as it does not get worse.
        """
        spare = self.squeeze(values) - LEAST
        if spare < 0:
            return {"the surface would fold": spare}
        found = {"the surface would fold": spare}
        for name, left in self._measured(values).items():
            found[name] = left if self._start[name] >= 0 else left - self._start[name] + 1e-3
        return found


def _left(one):
    ends = [end for end in (None if one.low is None else one.value - one.low, None if one.high is None else one.high - one.value) if end is not None]
    left = min(ends) - one.tolerance
    return 0.0 if -1e-3 <= left < 0 else left


def worse(before, after):
    """The articles of rules.check that a change broke, or that were broken already and got worse."""
    return [f"{a.article} {a.title}: {a.value:.3f} -> {b.value:.3f} {b.unit}" for a, b in zip(before, after)
            if b.value is not None and b.inside is not True and _left(b) < _left(a) - 1e-3]
