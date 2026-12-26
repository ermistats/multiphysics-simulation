# © 2026 Ermis Tatsis. All rights reserved.
"""What a change of the shape is worth, and what the cutter leaves behind.

    skin        moving a face inwards by dn removes  dm = rho A dn; on a wheel it also takes
                dm_rot = rho int r^2 dA / R^2 dn  off the equivalent rotating mass. Times the
                engine's slopes (ms per gram), every face gets a value in ms per millimetre
    cutter      seen from one side the part is a height map H. A ball of radius r can go no
                lower than the grey-scale closing of H by the ball, so a cell of air is
                cleared only if it lies above that surface from at least one side

Both leave the flow out: a new shape also has a new drag, and only a flow calculation or a
measurement gives that.
"""

from dataclasses import dataclass

import numpy as np
from scipy.ndimage import grey_closing

from ..dynamics.trajectory import race
from .voxel import Voxels, grid, height_map, voxelise

SIDES = {"left": (1, -1), "right": (1, 1), "bottom": (2, -1), "top": (2, 1), "front": (0, -1), "rear": (0, 1)}


@dataclass(frozen=True)
class Slopes:
    """Change of the finish time of one car, by central differences of the engine."""

    finish_time: float          # s
    mass: float                 # ms per g of the car
    rotating: float             # ms per g of sum I / r^2, at constant mass
    drag: float                 # ms per N of the reference drag force
    incline: float              # ms per 0.1 % of the start-of-motion incline


def slopes(car, cartridge):
    def change(field, step):
        value = getattr(car, field)
        times = [race(car.with_(**{field: value + s * step}), cartridge, step=5e-3, rtol=1e-7).finish_time for s in (1, -1)]
        return (times[0] - times[1]) / 2 * 1e3 / step
    per_gram = 1e-3 * (car.wheel_diameter_mm * 0.5e-3) ** 2 / car.wheels / 1e-7     # g cm2 per wheel
    return Slopes(race(car, cartridge).finish_time, change("mass_g", 1.0), change("wheel_inertia_g_cm2", 0.3) * per_gram,
                  change("drag_ref_n", 0.05), change("incline_percent", 0.1) * 0.1)


@dataclass(frozen=True)
class Skin:
    """Value of moving the surface of one body inwards by one millimetre, face by face."""

    name: str
    mass: np.ndarray            # g per mm
    time: np.ndarray            # ms per mm; positive means faster


def skin(geometry, slope):
    """One Skin per body that has a density. The running surface of a wheel is included as if its radius stayed."""
    result = []
    wheel_of = {id(b): w for w in geometry.wheels for b in w.bodies}
    for body in geometry.bodies:
        if body.density is None or body.role == "cartridge":
            continue
        area = np.linalg.norm(body.mesh.area_vectors, axis=1)
        mass = body.density * area                          # kg per m is g per mm
        time = mass * slope.mass
        wheel = wheel_of.get(id(body))
        if wheel is not None:
            corners = body.mesh.triangles - wheel.centre
            corners = corners - (corners @ wheel.axis)[:, :, None] * wheel.axis
            total = corners.sum(axis=1)
            polar = area / 12 * ((corners ** 2).sum(axis=(1, 2)) + (total ** 2).sum(axis=1))
            time = time + body.density * polar / wheel.radius ** 2 * slope.rotating
        result.append(Skin(body.name, mass, time))
    return result


def paint(geometry, thickness, density=1200.0):
    """(m2 of the body outside its chamber, kg of a coat this thick in m). The paint's density is assumed; foam soaks up more."""
    body, chamber = next(b for b in geometry.bodies if b.role == "body"), geometry.chamber
    hidden = 0.0 if chamber is None else np.pi * chamber.diameter * (chamber.depth + chamber.diameter / 4)
    return body.area - hidden, density * thickness * (body.area - hidden)


def closing(height, radius, cell):
    """The lowest surface a ball of this radius can leave on a height map (both in metres)."""
    reach = int(np.ceil(radius / cell))
    steps = np.arange(-reach, reach + 1) * cell
    square = steps[:, None] ** 2 + steps[None, :] ** 2
    ball = np.sqrt(np.maximum(radius ** 2 - square, 0)) - radius
    padded = np.pad(height, 2 * reach, mode="edge")
    closed = grey_closing(padded, footprint=square < radius ** 2, structure=ball, mode="nearest")
    return closed[2 * reach:-2 * reach, 2 * reach:-2 * reach]


def uncut(mesh, cell, diameter=6.35e-3, sides=("left", "right")):
    """Air cells of the mesh's own box that a ball-nose cutter cannot clear from these sides.

    The cutter is taken as long enough and its shank as no wider than its ball. A wall is only
    known to the nearest cell, which makes the corners left behind too small by about
    cell / (0.43 radius) of their volume: 0.25 mm cells and a 6.35 mm cutter lose 18 %.
    """
    origin, shape = grid(mesh, cell, (0, 0, 0), (0, 0, 0))
    left = ~voxelise(mesh, cell, origin, shape).solid
    for side in sides:
        axis, sign = SIDES[side]
        height = height_map(mesh, cell, origin, shape, axis, sign)
        surface = closing(np.maximum(height, -diameter), diameter / 2, cell)        # beside the part the ball may pass right through
        depth = ((np.arange(shape[axis]) + 0.5) * cell)[::sign]
        left &= depth.reshape([-1 if k == axis else 1 for k in range(3)]) <= np.expand_dims(surface, axis) + 1e-6 * cell
    return Voxels(left, origin, cell)


def machining(geometry, cell=0.25e-3, diameter=6.35e-3, sides=("left", "right")):
    """(cells the cutter leaves on the body, their mass in g or None). The official block is already bored."""
    body = next(b for b in geometry.bodies if b.role == "body")
    left = uncut(body.mesh, cell, diameter, sides)
    chamber = geometry.chamber
    if chamber is not None:
        x, y, z = np.meshgrid(*(left.centres(k) for k in range(3)), indexing="ij", sparse=True)
        share = (x - chamber.closed[0]) / (chamber.opening[0] - chamber.closed[0])
        line = [chamber.closed[k] + share * (chamber.opening - chamber.closed)[k] for k in (1, 2)]
        left.solid[(np.hypot(y - line[0], z - line[1]) < chamber.diameter / 2) & (share > 0)] = False
    return left, None if body.density is None else left.volume * body.density * 1e3
