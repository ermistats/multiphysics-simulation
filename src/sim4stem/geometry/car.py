# © 2026 Ermis Tatsis. All rights reserved.
"""From a car's mesh to the engine's inputs, and what the shape says on its own.

    unit        the regulations allow cars of 148-252 mm, so the longest side fixes mm, cm, inches or m
    wheels      bodies that are round about a common axis: the outline seen along that axis
                has the same half-width in every direction; the running radius is a circle fit
    frame       x downstream from the front axle, y across, z up from the track. The wheels'
                axis is y; the wheels' common tangent plane is the track; the cartridge
                chamber opens to the rear
    wheel I     I = rho int r^2 dV about the fitted axis, summed over the bodies of the wheel
    axle load   N_rear = (N a - M) / L,  N_front = N - N_rear at launch, before there is drag, with
                N = W + T sin(chamber angle),  M = T e + m_rot A (h - r),  A = T cos(angle) / (m + m_rot)
                a: centre of mass behind the front axle, h: its height, e: distance at which the
                thrust line passes above it; the second term of M is the wheels' own spin-up

A mesh has no unit, no density, no drag and no friction. Nothing here fills those in: a mass
without a density is None, and engine_car() refuses to build a car from missing numbers.
"""

from dataclasses import dataclass, field

import numpy as np
from scipy.ndimage import uniform_filter

from ..dynamics.trajectory import GRAVITY, Car
from ..mechanics.body import Shape
from ..mechanics.vehicle import Chassis
from . import measure
from .distance import Surface, patches
from .mesh import Health, Mesh, inside, merged, read, split
from .voxel import voxelise

UNITS = {"mm": 1e-3, "cm": 1e-2, "in": 0.0254, "m": 1.0}
CAR_LENGTH = (0.14, 0.27)           # m; wheelbase 120-140, wheels 28, overhangs up to 56 mm (T7.3, T7.5, T8.2, T9.4.2) and a cartridge
CARTRIDGE_LENGTH = 65e-3            # m, 65.0 +- 0.5 mm: WF 2026 Technical Regulations, appendix vi
ROLES = ("wheel", "axle", "body", "part", "cartridge")     # a density for a role that this file lacks is harmless
ROUND = 0.02                        # largest relative change of half-width; a 24-gon has 0.9 %


@dataclass
class Body:
    name: str
    role: str                       # wheel, axle, cartridge, body (the largest one) or part
    mesh: Mesh
    closed: bool
    moments: measure.Moments        # m, car frame
    area: float                     # m2
    density: float | None = None    # kg/m3

    @property
    def mass(self):
        return None if self.density is None else self.density * self.moments.volume


@dataclass
class Wheel:
    axle: str                       # front or rear
    side: str                       # left or right, seen from behind
    bodies: list
    centre: np.ndarray              # m, on the axle line, mid tread
    axis: np.ndarray
    radius: float                   # m, of the running surface
    contact_width: float            # m, where the radius is within 0.05 mm of the largest
    inner_face: float               # m, |y| of the innermost point
    facets: int                     # corners round the running surface

    @property
    def mass(self):
        return _total(b.mass for b in self.bodies)

    @property
    def inertia(self):
        """kg m2 about the axle."""
        return _total(None if b.density is None else b.density * b.moments.about(self.axis, self.centre) for b in self.bodies)

    @property
    def inertia_factor(self):
        """k in I = k m r^2. With one material it needs no density, so I follows from the weighed mass."""
        weights = [1.0 if len(self.bodies) == 1 else b.density for b in self.bodies]
        if None in weights:
            return None
        second = sum(w * b.moments.about(self.axis, self.centre) for w, b in zip(weights, self.bodies))
        return second / sum(w * b.moments.volume for w, b in zip(weights, self.bodies)) / self.radius ** 2

    @property
    def run_out(self):
        """m, distance of the centre of mass from the axle line."""
        weights = np.array([b.moments.volume * (b.density or 1.0) for b in self.bodies])
        arm = weights @ np.array([b.moments.centre for b in self.bodies]) / weights.sum() - self.centre
        return float(np.linalg.norm(arm - (arm @ self.axis) * self.axis))

    @property
    def chord_error(self):
        """m, how far the flat facets cut inside the true circle."""
        return self.radius * (1 - np.cos(np.pi / self.facets))


@dataclass
class Chamber:
    """The cartridge chamber, from the walls of the hole."""

    diameter: float                 # m
    closed: np.ndarray              # centre of the closed end, m
    opening: np.ndarray             # centre of the open end, m
    faces: np.ndarray               # wall faces, indices into the mesh it was found in

    @property
    def depth(self):
        return float(np.linalg.norm(self.opening - self.closed))

    @property
    def direction(self):
        return (self.opening - self.closed) / self.depth

    @property
    def cartridge_end(self):
        """Rear centre of a fully inserted cartridge: where the thrust acts."""
        return self.closed + CARTRIDGE_LENGTH * self.direction

    @property
    def angle_deg(self):
        return float(np.degrees(np.arcsin(self.direction[2])))


@dataclass
class CarGeometry:
    unit: str
    health: Health
    bodies: list
    wheels: list
    chamber: Chamber | None
    frontal_area: float             # m2
    frontal_area_change: float      # m2, against twice the resolution
    warnings: list = field(default_factory=list)

    @property
    def mesh(self):
        """The whole car without a modelled cartridge, m, car frame."""
        return merged([b.mesh for b in self.bodies if b.role != "cartridge"])

    @property
    def fixed(self):
        """Everything that does not turn with the wheels."""
        return merged([b.mesh for b in self.bodies if b.role not in ("wheel", "cartridge")])

    @property
    def wheelbase(self):
        x = {axle: np.mean([w.centre[0] for w in self.wheels if w.axle == axle]) for axle in ("front", "rear")}
        return float(x["rear"] - x["front"])

    @property
    def wetted_area(self):
        """m2 of surface without the cartridge chamber. Faces where two bodies touch are still counted."""
        hidden = 0.0 if self.chamber is None else np.pi * self.chamber.diameter * (self.chamber.depth + self.chamber.diameter / 4)
        return sum(b.area for b in self.bodies if b.role != "cartridge") - hidden

    @property
    def mass_properties(self):
        """(mass, centre of mass, inertia tensor about it) without a cartridge, or None if a density is missing."""
        own = [b for b in self.bodies if b.role != "cartridge"]
        if any(b.density is None for b in own):
            return None
        return measure.inertia([(b.mass, b.moments.centre, b.density * b.moments.second) for b in own])

    @property
    def rotational_mass(self):
        """sum I / r^2, kg."""
        return _total(None if w.inertia is None else w.inertia / w.radius ** 2 for w in self.wheels)

    def flow_grid(self, cell, cartridge=True):
        """(voxels, wheels) for the flow solver: layer 0 stands on the track and the grid is symmetric about y = 0.

        Each wheel is a dict of x, y, z, radius and width in m from the corner of the grid.
        A loaded cartridge is filled in as a plain 18 mm cylinder; its narrow neck is left out.
        A cell whose centre lies exactly on a side face is solid on both sides of the car.
        """
        mesh = self.mesh
        low, high = mesh.bounds
        end = max(high[0], self.chamber.cartridge_end[0]) if cartridge and self.chamber else high[0]
        half = int(np.ceil(max(-low[1], high[1]) / cell))
        origin = np.array([low[0], -half * cell, 0.0])
        shape = (int(np.ceil((end - low[0]) / cell)), 2 * half, int(np.ceil(high[2] / cell)))
        voxels = voxelise(mesh, cell, origin, shape)
        mirrored = Mesh(mesh.vertices * (1, -1, 1), mesh.faces[:, ::-1])        # the ray decides ties to one side
        voxels.solid[:] |= voxelise(mirrored, cell, origin, shape).solid[:, ::-1]
        if cartridge and self.chamber:
            x, y, z = np.meshgrid(*(voxels.centres(k) for k in range(3)), indexing="ij", sparse=True)
            along = (x - self.chamber.closed[0]) / self.chamber.direction[0]
            line = [self.chamber.closed[k] + along * self.chamber.direction[k] for k in (1, 2)]
            voxels.solid[(np.hypot(y - line[0], z - line[1]) < max(9e-3, self.chamber.diameter / 2)) & (along > 0) & (along < CARTRIDGE_LENGTH)] = True
        wheels = []
        for w in self.wheels:
            sides = np.array([b.mesh.bounds for b in w.bodies])[:, :, 1]
            x, y, z = np.array([w.centre[0], (sides.min() + sides.max()) / 2, w.centre[2]]) - origin
            wheels.append({"x": float(x), "y": float(y), "z": float(z), "radius": w.radius, "width": float(np.ptp(sides))})
        return voxels, wheels

    def axle_loads(self, thrust=0.0, cartridge_mass=29.588889e-3):
        """(front, rear) load in N at launch with this thrust. A negative rear load means the wheels lift.

        The cartridge's own centre of mass is assumed to be half-way along it.
        """
        mass, centre, _ = self.mass_properties
        pack = self.chamber.closed + CARTRIDGE_LENGTH / 2 * self.chamber.direction
        total = mass + cartridge_mass
        g = (mass * centre + cartridge_mass * pack) / total
        spin = self.rotational_mass
        radius = np.mean([w.radius for w in self.wheels])
        push = -thrust * self.chamber.direction             # the gas leaves along the chamber, to the rear
        arm = self.chamber.cartridge_end - g
        turning = push[2] * arm[0] - push[0] * arm[2] - spin * push[0] / (total + spin) * (g[2] - radius)
        load = total * GRAVITY - push[2]
        rear = (load * (g[0] - min(w.centre[0] for w in self.wheels)) - turning) / self.wheelbase
        return float(load - rear), float(rear)

    def lifting_thrust(self):
        """(axle, thrust in N) at which that axle would leave the track at launch, the tether line apart."""
        rest, pushed = self.axle_loads(), self.axle_loads(1.0)
        axle = 0 if pushed[0] < rest[0] else 1
        return ("front", "rear")[axle], rest[axle] / (rest[axle] - pushed[axle])


def _total(values):
    values = list(values)
    return None if None in values else sum(values)


# --- wheels and axes ----------------------------------------------------------------------

@dataclass
class _Round:
    """A body that is round about an axis."""

    axis: np.ndarray
    centre: np.ndarray
    radius: float
    low: float                      # extent along the axis
    high: float


def _around(axis):
    """Two unit vectors perpendicular to the axis."""
    first = np.cross(axis, np.eye(3)[np.argmin(np.abs(axis))])
    first /= np.linalg.norm(first)
    return first, np.cross(axis, first)


def _circle(points):
    """Least-squares circle through points of a plane: (centre, radius)."""
    middle = points.mean(axis=0)
    q = points - middle
    x, y, c = np.linalg.lstsq(np.column_stack([2 * q, np.ones(len(q))]), (q * q).sum(axis=1), rcond=None)[0]
    return middle + (x, y), float(np.sqrt(c + x * x + y * y))


def _roundness(mesh, moments):
    """The axis the body is round about, if any: a principal axis or an axis of the file."""
    angles = np.arange(90) * np.pi / 90
    vertices = mesh.vertices
    best = None
    for axis in np.concatenate([np.eye(3), np.linalg.eigh(moments.second)[1].T]):
        first, second = _around(axis)
        flat = np.column_stack([vertices @ first, vertices @ second])
        across = flat @ np.array([np.cos(angles), np.sin(angles)])
        width = across.max(axis=0) - across.min(axis=0)
        spread = np.ptp(width) / width.max()
        if spread < ROUND and (best is None or spread < best[0] - 1e-6):
            best = spread, axis, first, second, flat
    if best is None:
        return None
    _, axis, first, second, flat = best
    middle = np.array([moments.centre @ first, moments.centre @ second])
    for _ in range(2):
        reach = np.linalg.norm(flat - middle, axis=1)
        middle, radius = _circle(flat[reach > 0.995 * reach.max()])
    along = vertices @ axis
    return _Round(axis, middle[0] * first + middle[1] * second, radius, along.min(), along.max())


def _find_wheels(shells, rounds):
    """Groups of shells, one per wheel, and their common axis."""
    big = [i for i, r in enumerate(rounds) if r and 0.020 < 2 * r.radius < 0.045 and r.high - r.low < 2 * r.radius]
    if not big:
        return [], None
    axis = max((rounds[i].axis for i in big), key=lambda a: sum(abs(a @ rounds[j].axis) > 0.999 for j in big))
    big = [i for i in big if abs(rounds[i].axis @ axis) > 0.999]
    big.sort(key=lambda i: -rounds[i].radius)
    groups = []
    for i in big + [i for i, r in enumerate(rounds) if r and i not in big and abs(r.axis @ axis) > 0.999]:
        r = rounds[i]
        low, high = sorted((r.low * np.sign(r.axis @ axis), r.high * np.sign(r.axis @ axis)))
        for group in groups:
            arm = r.centre - group["centre"]
            coaxial = np.linalg.norm(arm - (arm @ axis) * axis) < 5e-4
            if coaxial and (low + high) / 2 > group["low"] and (low + high) / 2 < group["high"] \
                    and low > group["low"] - 2e-3 and high < group["high"] + 2e-3:
                group["members"].append(i)
                break
        else:
            if i in big:
                groups.append({"members": [i], "centre": r.centre, "low": low, "high": high, "radius": r.radius})
    return groups, axis


def _join_namesakes(shells, groups, axis):
    """A wheel drawn in several pieces: a piece with a wheel's own name that fits inside that wheel turns with it."""
    taken = {i for g in groups for i in g["members"]}
    for i, shell in enumerate(shells):
        if i in taken or not shell.name:
            continue
        for g in groups:
            if shell.name not in {shells[k].name for k in g["members"]}:
                continue
            arm = shell.mesh.vertices - g["centre"]
            along = arm @ axis
            if along.min() > g["low"] - 2e-3 and along.max() < g["high"] + 2e-3 \
                    and np.linalg.norm(arm - np.outer(along, axis), axis=1).max() <= g["radius"] + 1e-5:
                g["members"].append(i)
                break


def _frame(groups, axis, points):
    """Rotation (rows are the car's x, y, z in file axes) with x and z known only up to a half turn about y and z."""
    centres = np.array([g["centre"] + (g["low"] + g["high"]) / 2 * axis for g in groups])
    flat = centres - np.outer(centres @ axis, axis)
    along = np.linalg.svd(flat - flat.mean(axis=0))[2][0]
    along /= np.linalg.norm(along)
    up = np.cross(along, axis)
    height = (points - flat.mean(axis=0)) @ up
    if height.max() < -height.min():        # the body reaches far above the axles and only just below them
        up = -up
    return np.array([along, np.cross(up, along), up])


def _seat(rotation, groups, axis):
    """Tilt the frame so that front and rear wheels touch z = 0, and move x = 0 to the front axle."""
    centres = np.array([g["centre"] + (g["low"] + g["high"]) / 2 * axis for g in groups]) @ rotation.T
    radii = np.array([g["radius"] for g in groups])
    front = centres[:, 0] < centres[:, 0].mean()
    f, r = centres[front].mean(axis=0), centres[~front].mean(axis=0)
    base = np.hypot(r[0] - f[0], r[2] - f[2])
    tilt = np.arcsin((radii[~front].mean() - radii[front].mean()) / base) - np.arctan2(r[2] - f[2], r[0] - f[0])
    c, s = np.cos(tilt), np.sin(tilt)
    rotation = np.array([[c, 0, -s], [0, 1, 0], [s, 0, c]]) @ rotation
    centres = np.array([g["centre"] + (g["low"] + g["high"]) / 2 * axis for g in groups]) @ rotation.T
    offset = -np.array([centres[front, 0].mean(), (centres[front, 1].mean() + centres[~front, 1].mean()) / 2, (centres[:, 2] - radii).mean()])
    return rotation, offset


# --- cartridge chamber --------------------------------------------------------------------

def find_chamber(mesh, middle=0.0):
    """The round hole of 17-20 mm that runs along x near the centre plane y = middle.

    From every wall facet, one radius along its outward normal leads to the axis of the hole,
    so the wall facets of a chamber all vote for the same point.
    """
    vectors = mesh.area_vectors
    size = np.linalg.norm(vectors, axis=1)
    normal = vectors / np.where(size > 0, size, 1)[:, None]
    centre = mesh.triangles.mean(axis=1)
    radius = 9.1e-3
    vote = centre[:, 1:] + radius * normal[:, 1:]
    wall = np.flatnonzero((np.abs(normal[:, 0]) < 0.08) & (size > 0) & (np.abs(vote[:, 0] - middle) < 4e-3))
    if not len(wall):
        return None
    cell = 1e-3
    index = np.floor((vote[wall] - vote[wall].min(axis=0)) / cell).astype(int)
    votes = np.zeros(index.max(axis=0) + 1)
    np.add.at(votes, tuple(index.T), size[wall])
    peak = np.unravel_index(np.argmax(uniform_filter(votes, 3, mode="constant")), votes.shape)
    axis_point = np.array([0.0, *(vote[wall].min(axis=0) + (np.array(peak) + 0.5) * cell)])
    wall = wall[np.linalg.norm(vote[wall] - axis_point[1:], axis=1) < 2.5e-3]
    if size[wall].sum() < 0.6 * 2 * np.pi * radius * 0.030:
        return None
    for keep in (1e-3, 0.3e-3, 0.1e-3, None):       # curved bodywork near the hole votes too: drop what is off the common circle
        direction = np.linalg.eigh(np.einsum("i,ij,ik->jk", size[wall], normal[wall], normal[wall]))[1][:, 0]
        direction *= np.sign(direction[0])
        first, second = _around(direction)
        if keep is None:
            break
        # By area, because a finely meshed corner of the bodywork has more triangles than the whole hole.
        across = np.column_stack([centre[wall] @ first, centre[wall] @ second])
        inward = np.column_stack([normal[wall] @ first, normal[wall] @ second])
        fitted = np.array([_middle(across[:, k] + radius * inward[:, k], size[wall]) for k in (0, 1)])
        corners = mesh.triangles[wall]
        reach = np.hypot(corners @ first - fitted[0], corners @ second - fitted[1])
        radius = _middle(reach.max(axis=1), size[wall])
        wall = wall[np.abs(reach - radius).max(axis=1) < keep]
        if size[wall].sum() < 0.6 * 2 * np.pi * radius * 0.030:
            return None
    wall = _one_run(mesh, wall, direction, size)
    if size[wall].sum() < 0.6 * 2 * np.pi * radius * 0.030:
        return None
    points = mesh.vertices[np.unique(mesh.faces[wall])]
    flat = np.column_stack([points @ first, points @ second])
    fitted, radius = _circle(flat)
    if np.abs(np.linalg.norm(flat - fitted, axis=1) - radius).max() > 0.3e-3 or not 8.5e-3 < radius < 10e-3:
        return None
    along = points @ direction
    ends = [fitted[0] * first + fitted[1] * second + t * direction for t in (along.min(), along.max())]
    for step in (0.5e-3, 3e-3, 6e-3):       # a drill's tip leaves a cone beyond the wall: 5.5 mm deep at 118 degrees
        beyond = inside(mesh, [ends[0] - step * direction, ends[1] + step * direction]) > 0.5
        if beyond.any():
            break
    if beyond[0] == beyond[1]:
        return None                 # a hole through the body, or a cavity: not a cartridge chamber
    closed, opening = ends if beyond[0] else ends[::-1]
    return Chamber(2 * radius, closed, opening, wall)


def _one_run(mesh, wall, direction, size, gap=1e-3):
    """The stretch of wall with the most area: a rounding elsewhere on the car can lie on the same cylinder."""
    along = mesh.triangles[wall] @ direction
    order = np.argsort(along.min(axis=1))
    reached = np.maximum.accumulate(along.max(axis=1)[order])
    run = np.concatenate([[0], np.cumsum(along.min(axis=1)[order][1:] > reached[:-1] + gap)])
    return np.sort(wall[order[run == np.bincount(run, size[wall[order]]).argmax()]])


def _middle(values, weights):
    """The weighted median."""
    order = np.argsort(values)
    total = np.cumsum(weights[order])
    return float(values[order[np.searchsorted(total, total[-1] / 2)]])


def chamber_wall(mesh, chamber, depth=45e-3, step=1e-3):
    """Least thickness of material round the first `depth` of the chamber from its opening, in planes across the car."""
    ends = sorted((chamber.opening[0], chamber.opening[0] - min(depth, chamber.depth) * chamber.direction[0]))
    stations = np.arange(ends[0] + step / 2, ends[1], step)
    station, face, p, q = measure.cut(mesh, stations)
    other = ~np.isin(face, chamber.faces)
    station, p, q = station[other], p[other], q[other]
    share = (stations[station] - chamber.closed[0]) / (chamber.opening[0] - chamber.closed[0])
    middle = chamber.closed[1:] + share[:, None] * (chamber.opening - chamber.closed)[1:]
    side = q - p
    t = np.clip(((middle - p) * side).sum(axis=1) / np.maximum((side * side).sum(axis=1), 1e-30), 0, 1)
    return float(np.linalg.norm(p + t[:, None] * side - middle, axis=1).min() - chamber.diameter / 2)


def chamber_end(mesh, chamber):
    """Least thickness of material behind the closed end of the chamber, flat or not. None if the end was not found."""
    back = chamber.opening - chamber.closed
    back = back / np.linalg.norm(back)
    arm = mesh.triangles - chamber.closed
    along = arm @ back
    away = np.linalg.norm(arm - along[..., None] * back, axis=2)
    facing = (mesh.area_vectors @ back > 0) & (away.max(axis=1) < 0.52 * chamber.diameter) & (along.max(axis=1) < 1e-3)
    end, size = np.isin(np.arange(len(arm)), chamber.faces), -1
    while end.sum() > size:             # from the wall across shared corners: a cavity further on is not the end
        size = end.sum()
        end |= facing & np.isin(mesh.faces, mesh.faces[end]).any(axis=1)
    bottom = end & ~np.isin(np.arange(len(arm)), chamber.faces)
    near = ~end & ((arm.min(axis=1) < 20e-3) & (arm.max(axis=1) > -20e-3)).all(axis=1)
    if not bottom.any() or not near.any():
        return None
    points = np.unique(patches(mesh.part(bottom), 1e-3).corners.reshape(-1, 3), axis=0)
    return float(np.abs(Surface(mesh.part(near)).nearest(points)[0]).min())


# --- the whole analysis -------------------------------------------------------------------

def find_unit(mesh):
    """(unit, note for the reader) from the longest side of the car."""
    longest = float(np.ptp(np.array(mesh.bounds), axis=0).max())
    for unit, scale in UNITS.items():
        if CAR_LENGTH[0] <= longest * scale <= CAR_LENGTH[1]:
            return unit, f"The file does not state its unit. Its longest side is {longest:.4g}, so it was read in {unit} ({longest * scale * 1e3:.1f} mm)."
    return "mm", (f"The unit is unknown: the longest side is {longest:.4g}, which is not the length of a car in mm, cm, inches or m. "
                  "It was read in mm; every length, mass and inertia is wrong if that is wrong. Give unit=... to settle it.")


def analyse(source, unit=None, density=None, weighed=None, resolution=1e-4):
    """Everything the shape of a car tells. `source` is a file path or a Mesh.

    density: g/cm3 by body name or role ("wheel", "axle", "body", "part"); "*" for the rest.
    weighed: g of one body, by name or role; it overrides the density, because the mass on the
             scales is worth more than a density from the CAD library.
    """
    raw = source if isinstance(source, Mesh) else read(source)
    warnings = []
    if unit is None:
        unit, note = find_unit(raw)
        warnings.append(note)
    shells, health = split(raw.placed(scale=UNITS[unit]))
    warnings += health.notes
    if health.open_edges:
        warnings.append(f"The surface has {health.open_edges} open edges: volumes, masses and inertias of open bodies are not reliable.")
    if health.reversed_bodies:
        warnings.append(f"{health.reversed_bodies} bodies were wound inside out and have been turned.")

    volumes = [measure.moments(s.mesh) for s in shells]
    rounds = [_roundness(s.mesh, m) if s.closed and m.volume > 0 else None for s, m in zip(shells, volumes)]
    groups, axis = _find_wheels(shells, rounds)
    _join_namesakes(shells, groups, axis)
    turning = {i for g in groups for i in g["members"]}
    rest = [i for i in range(len(shells)) if i not in turning]
    if len(groups) != 4 or not rest:
        raise ValueError(f"{len(groups)} wheels were found as separate round bodies, and four are needed to place the car on the track. "
                         f"Export the assembly with the wheels as their own closed bodies, not united with the car, and check the unit: it was read in {unit}.")
    rotation, offset = _seat(_frame(groups, axis, np.concatenate([shells[i].mesh.vertices for i in rest])), groups, axis)
    roles = ["wheel" if i in turning else _role(r, rotation) for i, r in enumerate(rounds)]
    roles[roles.index("part")] = "body"             # shells are sorted by volume
    still = merged([shells[i].mesh for i in rest if roles[i] != "cartridge"])
    chamber = find_chamber(still.placed(rotation, offset))
    placed = still.placed(rotation, offset).vertices
    base = np.ptp([(rotation @ g["centre"])[0] for g in groups])
    ahead, behind = placed[placed[:, 0] < 0, 2], placed[placed[:, 0] > base, 2]
    low_nose = max(ahead, default=0) <= max(behind, default=0)
    chamber_behind = None if chamber is None else chamber.direction[0] > 0
    if chamber_behind is None:
        warnings.append("No cartridge chamber was found. The lower end was taken as the front of the car.")
    elif chamber_behind != low_nose:
        warnings.append("The chamber opens at the lower end of the car. The chamber was believed; check that the front is right.")
    if not (low_nose if chamber_behind is None else chamber_behind):
        rotation, offset = _seat(np.diag([-1.0, -1.0, 1.0]) @ rotation, groups, axis)
        chamber = find_chamber(still.placed(rotation, offset))

    density, weighed = density or {}, weighed or {}
    impossible = [f"{name}={value:g}" for name, value in density.items() if not 0 < value < 23]      # osmium is 22.6
    if impossible:
        raise ValueError(f"Densities are in g/cm3 (water is 1), so these cannot be right: {', '.join(impossible)}.")
    names = [s.name or (r if r == "body" else f"{r} {roles[:i + 1].count(r)}") for i, (s, r) in enumerate(zip(shells, roles))]
    known = {*names, *roles, "*"}
    strangers = [name for name in {**density, **weighed} if name not in known and (name in weighed or name not in ROLES)]
    if strangers or "*" in weighed:
        raise ValueError(f"No body is called {', '.join(strangers) or '*'}. This model has: {', '.join(sorted({*names, *roles}))}.")
    for name, grams in weighed.items():
        count = names.count(name) or roles.count(name)
        if count > 1:
            warnings.append(f"The weighed {grams:g} g was given to each of the {count} bodies called {name}, not to all of them together.")
    bodies = []
    for i, shell in enumerate(shells):
        mesh = shell.mesh.placed(rotation, offset)
        moments = measure.moments(mesh)
        name = names[i]
        grams = weighed.get(name, weighed.get(roles[i]))
        given = density.get(name, density.get(roles[i], density.get("*")))
        value = grams * 1e-3 / moments.volume if grams is not None else None if given is None else given * 1e3
        if grams is not None and not 0 < value < 23e3:
            raise ValueError(f"{name} cannot weigh {grams:g} g: with its {moments.volume * 1e6:.2f} cm3 that is {value * 1e-3:.3g} g/cm3. "
                             "Masses are in grams, for one body.")
        bodies.append(Body(name, roles[i], mesh, shell.closed, moments, measure.area(mesh), value))
    wheels = [_wheel(g, [bodies[i] for i in g["members"]], rotation, offset, axis) for g in groups]
    wheels.sort(key=lambda w: (w.axle, w.side))
    if any(b.role == "axle" for b in bodies):
        warnings.append("Axles were found as bodies of their own and are not counted in the wheels' inertia. An axle that turns with its wheels must be added.")
    if any(b.role == "cartridge" for b in bodies):
        warnings.append("The file contains a cartridge. It is left out of the car's mass, because the engine adds it.")
    coarse = min(w.facets for w in wheels)
    if coarse < 48:
        warnings.append(f"A wheel is drawn with {coarse} facets, which loses {100 * (2 * np.pi / coarse) ** 2 / 6:.1f} % of its volume "
                        "and about twice that of its inertia. Export the STL with a finer tolerance.")
    result = CarGeometry(unit, health, bodies, wheels, chamber, 0.0, 0.0, warnings)
    result.frontal_area = measure.silhouette(result.mesh, resolution)
    result.frontal_area_change = abs(result.frontal_area - measure.silhouette(result.mesh, 2 * resolution))
    return result


def _role(shape, rotation):
    if shape is None:
        return "part"
    direction, length = np.abs(rotation @ shape.axis), shape.high - shape.low
    if direction[1] > 0.999 and shape.radius < 5e-3 and length > 4 * shape.radius:
        return "axle"
    if direction[0] > 0.99 and 8.5e-3 < shape.radius < 9.5e-3 and 0.055 < length < 0.070:
        return "cartridge"
    return "part"


def _wheel(group, bodies, rotation, offset, axis):
    middle = rotation @ (group["centre"] + (group["low"] + group["high"]) / 2 * axis) + offset
    axis = rotation @ axis
    axis = axis * np.sign(axis[1])
    first, second = _around(axis)
    arm = bodies[0].mesh.vertices - middle
    across, up = arm @ first, arm @ second
    reach = np.hypot(across, up)
    tread = reach > reach.max() - 5e-5
    along = arm[tread] @ axis
    turn = np.sort(np.arctan2(up[tread], across[tread]))
    facets = 1 + int((np.diff(turn) > 1e-3).sum()) - int(turn[-1] - turn[0] > 2 * np.pi - 1e-3)
    inner = min(np.abs(b.mesh.vertices[:, 1]).min() for b in bodies)
    return Wheel("front" if abs(middle[0]) < 0.02 else "rear", "left" if middle[1] < 0 else "right", bodies,
                 middle, axis, group["radius"], float(np.ptp(along)), float(inner), facets)


# --- into the engine ----------------------------------------------------------------------

def missing(geometry):
    """What the engine still needs and a mesh cannot give, with the measurement that gives it."""
    needs = ["Drag force at a known speed and air density: CFD of this mesh, a wind tunnel or a coast-down test.",
             "Start-of-motion incline in percent: tilt the loaded car on the track until it rolls. Friction is not in the shape.",
             "The cartridge: its filled mass and temperature. The engine's defaults are the paper's."]
    unknown = sorted({b.name for b in geometry.bodies if b.density is None and b.role != "cartridge"})
    if unknown:
        needs.insert(0, "Mass or density of: " + ", ".join(unknown) + ". Weigh each part, or at least one wheel and the whole car.")
    return needs


def engine_car(geometry, drag_ref_n, incline_percent, mass_g=None, name="mesh", **changes):
    """The engine's Car. Drag and incline have no default: a mesh does not contain them.

    mass_g is the weighed car without its cartridge; without it the bodies' masses are summed.
    Wheels of different size enter as four equal ones with the same sum of I / r^2.
    """
    if geometry.rotational_mass is None:
        raise ValueError("The wheels have no density or weighed mass, so their inertia is unknown.")
    if mass_g is None:
        properties = geometry.mass_properties
        if properties is None:
            raise ValueError("Give mass_g, or a density for every body. " + missing(geometry)[0])
        mass_g = properties[0] * 1e3
    radius = float(np.mean([w.radius for w in geometry.wheels]))
    return Car(mass_g=mass_g, drag_ref_n=drag_ref_n, incline_percent=incline_percent, wheel_diameter_mm=2e3 * radius,
               wheel_inertia_g_cm2=geometry.rotational_mass / 4 * radius ** 2 * 1e7, name=name, **changes)


def vehicle_chassis(geometry, **changes):
    """The mechanics module's Chassis from this mesh: balance, pitch inertia, wheelbase and the thrust line.

    Not in a mesh, so left at Chassis's assumed values unless given in `changes`: the height of the drag
    force, aerodynamic lift and the guides.
    """
    properties = geometry.mass_properties
    if properties is None or geometry.chamber is None:
        raise ValueError("The chassis needs a mass or density for every body, and a cartridge chamber.")
    mass, centre, tensor = properties
    front = np.mean([w.centre[0] for w in geometry.wheels if w.axle == "front"])
    pack = geometry.chamber.closed + CARTRIDGE_LENGTH / 2 * geometry.chamber.direction
    found = {"wheelbase_mm": 1e3 * geometry.wheelbase, "body_com_behind_mm": 1e3 * (centre[0] - front),
             "body_com_height_mm": 1e3 * centre[2], "cartridge_behind_mm": 1e3 * (pack[0] - front),
             "thrust_height_mm": 1e3 * pack[2], "thrust_up_deg": -geometry.chamber.angle_deg,
             "body_gyration_mm": 1e3 * np.sqrt(tensor[1, 1] / mass)}
    return Chassis(**{**{name: float(value) for name, value in found.items()}, **changes})


def body_shape(geometry, **changes):
    """The rest of what mechanics/body.py needs: track widths, and the inertia in roll and yaw of the car without its cartridge."""
    properties = geometry.mass_properties
    if properties is None:
        raise ValueError("The shape needs a mass or density for every body.")
    mass, _, tensor = properties
    middle = {axle: [abs(w.centre[1]) for w in geometry.wheels if w.axle == axle] for axle in ("front", "rear")}
    found = {"front_track_mm": 2e3 * np.mean(middle["front"]), "rear_track_mm": 2e3 * np.mean(middle["rear"]),
             "roll_gyration_mm": 1e3 * np.sqrt(tensor[0, 0] / mass), "yaw_gyration_mm": 1e3 * np.sqrt(tensor[2, 2] / mass)}
    return Shape(**{**{name: float(value) for name, value in found.items()}, **changes})
