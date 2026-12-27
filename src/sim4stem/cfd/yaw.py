# © 2026 Ermis Tatsis. All rights reserved.
"""The air on a car whose nose points off its path, as mechanics/body.py wants it.

    across the path     S = q A_s psi               to the side the nose is on
    yaw moment          N = q V psi                 turns the nose further when V > 0
    along the path      D = q CdA (1 + k psi^2)     q = rho v^2 / 2, psi in radians

V belongs to a point on the centre line, `ABOUT_MM` behind the front axle. About another point, d further back,

    N' = N + d (S cos psi + D sin psi)

because the drag of a turned car also pushes across it.

A car that turns at the rate r meets the air at another angle at each station, psi - r l / v at l ahead of the
point, and that resists the turning:

    N = - q W r / v

The tunnel has no turning air, so the car is bent instead: a parabola gives every station in straight air the angle
that it has while the straight car turns (`bent`). Left out are the pull of the air's own curved path on the body,
about a twentieth of W, and the side force of turning, worth less than 0.1 ms.

The readings are computed in the nested tunnel on a generated car that is no longer used, so for any real
car the numbers are borrowed until its own runs replace them.
"""

from dataclasses import replace
import math

import numpy as np

from ..mechanics.body import Shape

ABOUT_MM = 75.0         # near the loaded car's centre of mass

# (yaw deg, CdA and its error in cm2, side area and its error in cm2, yaw volume and its error in cm3): 1 mm cells
# near the car, 9 car lengths averaged. The errors are those of the time average.
READINGS = ((0, 24.15, 0.09, 0.26, 0.21, 1.3, 0.7),
            (3, 24.35, 0.07, 2.27, 0.09, 13.7, 0.4),
            (-3, 24.56, 0.08, -2.21, 0.23, -13.5, 0.9),
            (6, 25.07, 0.08, 5.29, 0.14, 25.0, 0.5),
            (-6, 25.24, 0.05, -4.55, 0.10, -26.4, 0.5))
# (r / v in 1/m, yaw volume and its error in cm3) of the bent car, the same cells
TURNING = ((0.6, -19.5, 0.5), (-0.6, 19.9, 0.3))


def _line(x, y, error):
    """(constant, slope, their standard errors) of the weighted straight line."""
    rows = np.column_stack([np.ones_like(x), x]) / error[:, None]
    cover = np.linalg.inv(rows.T @ rows)
    return *(cover @ rows.T @ (y / error)), *np.sqrt(np.diag(cover))


def fit(readings):
    """({coefficient of Shape: value}, {the same: standard error}) by weighted least squares.

    Every column may have a constant of its own. For side force and moment it is what the tunnel shows at zero
    yaw and should not; it is returned as "side_zero_cm2" and "yaw_zero_cm3" and is not a coefficient.
    """
    psi, drag, drag_error, side, side_error, volume, volume_error = np.array(readings, float).T
    psi = np.radians(psi)
    a0, a2, a0_error, a2_error = _line(psi ** 2, drag, drag_error)
    s0, s1, s0_error, s1_error = _line(psi, side, side_error)
    v0, v1, v0_error, v1_error = _line(psi, volume, volume_error)
    values = {"side_area_cm2": s1, "yaw_volume_cm3": v1, "yaw_drag": a2 / a0, "side_zero_cm2": s0, "yaw_zero_cm3": v0}
    errors = {"side_area_cm2": s1_error, "yaw_volume_cm3": v1_error, "yaw_drag": math.hypot(a2_error, a2 / a0 * a0_error) / a0,
              "side_zero_cm2": s0_error, "yaw_zero_cm3": v0_error}
    return tuple({name: float(value) for name, value in found.items()} for found in (values, errors))


def damping(turning):
    """(W in cm4, its standard error) from the yaw volumes of the bent car."""
    _, slope, _, error = _line(*np.array(turning, float).T)
    return -100 * float(slope), 100 * float(error)


def in_yaw(shape=Shape()):
    """This Shape with that air on it."""
    found = fit(READINGS)[0]
    return replace(shape, yaw_about_mm=ABOUT_MM, yaw_damping_cm4=damping(TURNING)[0],
                   **{name: found[name] for name in ("side_area_cm2", "yaw_volume_cm3", "yaw_drag")})


def bent(solid, cell, wheels, rate, about):
    """(mask, wheels) of the car bent for turning to the left at `rate` = r / v (1/m) about the station x = `about` (m).

    Each slice across the car moves aside by a whole number of cells, so take a mask 4 times finer than the lattice.
    """
    aside = np.rint(0.5 * rate * ((np.arange(len(solid)) + 0.5) * cell - about) ** 2 / cell).astype(int)
    room = -(-int(np.abs(aside).max()) // 4) * 4
    wide = np.pad(solid, ((0, 0), (room, room), (0, 0)))
    wide = np.stack([np.roll(piece, step, axis=0) for piece, step in zip(wide, aside)])
    return wide, [replace(wheel, y=wheel.y + room * cell + 0.5 * rate * (wheel.x - about) ** 2, toe=rate * (wheel.x - about),
                          width=wheel.width + 4 * cell) for wheel in wheels]
