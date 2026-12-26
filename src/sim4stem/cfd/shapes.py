# © 2026 Ermis Tatsis. All rights reserved.
"""Simple test bodies as voxel masks solid[x, y, z]: x downstream, y across, z up.

A cell is solid when its centre is inside the body. Lengths are in the unit of `cell`.
None of these is a team's car; `block_car` is an original plain shape with four wheels.
"""

from dataclasses import dataclass

import numpy as np

ROUNDING = 1e-9     # keeps both sides alike when a face passes through cell centres


@dataclass(frozen=True)
class Wheel:
    """An upright disc on an axle along y; coordinates from the corner of the mask."""

    x: float
    y: float
    z: float
    radius: float
    width: float

    def mask(self, x, y, z, margin=ROUNDING):
        """Points inside the disc, or within `margin` of it."""
        return ((x - self.x) ** 2 + (z - self.z) ** 2 <= (self.radius + margin) ** 2) & (np.abs(y - self.y) <= self.width / 2 + margin)


def _centres(size, cell):
    counts = [max(1, int(round(s / cell))) for s in size]
    return np.meshgrid(*[(np.arange(n) + 0.5) * cell for n in counts], indexing="ij", sparse=True)


def sphere(diameter, cell):
    x, y, z = _centres((diameter,) * 3, cell)
    r = diameter / 2
    return (x - r) ** 2 + (y - r) ** 2 + (z - r) ** 2 <= r * r


def box(size, cell):
    return np.ones([max(1, int(round(s / cell))) for s in size], bool)


def ahmed(length, cell, clearance=50 / 1044, leg=0.0, cavity=0.0):
    """The generic car of Ahmed, Ramm & Faltin (1984) with a square back; the mask starts at the road.

    Proportions of the 1044 mm original: 389 wide, 288 high, front edges rounded at 100.
    `clearance` under the floor and the diameter of the four `leg`s are fractions of the length;
    `cavity` is the depth, in heights, of a hollow base behind walls 0.05 heights thick.
    """
    k = length / 1044
    width, height, gap, edge = 389 * k, 288 * k, clearance * length, 100 * k
    x, y, z = _centres((length, width, gap + height), cell)
    z = z - gap
    nose = np.maximum(edge - x, 0)          # distances past the start of each front rounding
    side = np.maximum(np.maximum(edge - y, y - (width - edge)), 0)
    rise = np.maximum(np.maximum(edge - z, z - (height - edge)), 0)
    round_front = (nose == 0) | ((nose ** 2 + side ** 2 <= edge ** 2) & (nose ** 2 + rise ** 2 <= edge ** 2))
    wall = 0.05 * height
    mask = (z >= 0) & round_front & ~((x > length - cavity * height) & (y > wall) & (y < width - wall) & (z > wall) & (z < height - wall))
    for along in (0.2, 0.7):
        for across in (0.2, 0.8):
            mask = mask | ((z < 0) & ((x - along * length) ** 2 + (y - across * width) ** 2 < (leg * length / 2) ** 2))
    return mask


def block_car(cell, nose_drop=0.0, tail=0.0, wheels=True, length=0.200, width=0.050, deck=0.030, housing=0.045,
              gap=0.005, wheel_diameter=0.028, wheel_width=0.015, track=0.068, wheelbase=0.125):
    """An original block car in metres: (mask, wheels).

    A flat-sided body with a wedge nose, a flat deck and a raised cartridge housing at the back.
    `nose_drop` (0-1) lowers the front face from the deck to the floor along the first 35 % of the
    length; `tail` (0-1) tapers the housing's rear 25 % in height.
    """
    wide = max(width, track + wheel_width)
    x, y, z = _centres((length, wide, housing), cell)
    ramp = np.clip(1 - x / (0.35 * length), 0, 1)
    top = np.where(x < 0.62 * length, deck - nose_drop * ramp * (deck - gap - 0.004), housing)
    top = top - tail * np.clip((x - 0.75 * length) / (0.25 * length), 0, 1) * (housing - gap - 0.018)
    half = np.where(z > deck, 0.011, width / 2)          # the housing is a 22 mm wide rib
    mask = (z > gap) & (z <= top) & (np.abs(y - wide / 2) <= half + ROUNDING)
    r = wheel_diameter / 2
    front = 0.5 * (length - wheelbase)
    discs = tuple(Wheel(front + i * wheelbase, wide / 2 + s * track / 2, r, r, wheel_width)
                  for i in (0, 1) for s in (-1, 1)) if wheels else ()
    for wheel in discs:
        mask = mask | wheel.mask(x, y, z)
    return mask, discs
