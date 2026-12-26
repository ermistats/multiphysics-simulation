# © 2026 Ermis Tatsis. All rights reserved.
"""Exact sensitivities of the finish time, by two independent routes.

State y = (x, v, m_g) of the paper's race, dy/dt = f(y, p):

    dx/dt = v,   dv/dt = [T(m_g) - c v^2 - R] / M,   dm_g/dt = -mdot(m_g),   M = m_0 - m_g0 + m_g + m_rot

Forward (variational):  dS/dt = f_y S + f_p,  S(0) = dy_0/dp,  integrated with the state. The finish
moves by dt_f, and x(t_f) = L stays true, so

    dt_f/dp = -S_x(t_f) / v(t_f)          (and dt_f/dL = 1 / v(t_f))

Backward (adjoint):  dw/dt = -f_y^T w,  w(t_f) = (-1/v_f, 0, 0),  and then for every p at once

    dt_f/dp = w(0) . dy_0/dp + integral of w . f_p dt

w_v(t)/M is the finish time gained by one newton-second at time t: it says where a force matters.

f is continuous where the last liquid evaporates (only its slope jumps), so S needs no jump
condition there. Partials of the discharge with respect to hole area and volume are exact
(mdot, T scale with area and depend on m_g/V only); those with respect to temperature and ambient
pressure are central differences of the property table, taken at a fixed place between its
corners (empty, last liquid, full), so the corners may move. Everything else is analytic.
"""

from dataclasses import dataclass
import math

import numpy as np
from scipy.integrate import solve_ivp
from scipy.interpolate import PchipInterpolator

from ..dynamics.trajectory import GRAVITY
from . import ensemble

# The quantities the equations see, in the order used by the columns of S.
PHYSICAL = ("loaded", "rotational", "drag_factor", "force", "gas", "area", "volume", "temperature_c", "ambient_pa")
STEPS = {"temperature_c": 0.05, "ambient_pa": 200.0}
CAR_INPUTS = ("mass_g", "drag_ref_n", "incline_percent", "wheel_diameter_mm", "wheel_inertia_g_cm2")


class DischargeSlopes:
    """mdot, T and all their partial derivatives at a remaining gas mass."""

    def __init__(self, flat, nodes=150):
        hem = ensemble.cartridge_of(flat, nodes)
        self.gas_kg, self.knee_kg, self.empty_kg = hem.gas_kg, hem.knee_kg, hem.empty_kg
        self.area, self.volume = hem.area_m2, hem.volume_m3
        grid, columns = hem.grid, [hem.table[:, :2]]
        for name, h in STEPS.items():
            low, high = (ensemble.cartridge_of({**flat, name: flat[name] + sign * h}, nodes) for sign in (-1, 1))
            columns += [(high.table[:, :2] - low.table[:, :2]) / (2 * h), (high.grid - low.grid)[:, None] / (2 * h)]
        rows = np.hstack(columns)
        k = int(np.searchsorted(grid, hem.knee_kg))
        self.pieces = [PchipInterpolator(grid[:k + 1], rows[:k + 1]), PchipInterpolator(grid[k:], rows[k:])]
        self.slopes = [piece.derivative() for piece in self.pieces]

    def __call__(self, gas):
        """(mdot, T), their slopes in m_g, and the (2, 4) partials for area, volume, temperature, pressure."""
        if gas <= self.empty_kg:
            return np.zeros(2), np.zeros(2), np.zeros((2, 4))
        gas = min(gas, self.gas_kg)
        side = int(gas > self.knee_kg)
        row, slope = self.pieces[side](gas), self.slopes[side](gas)[:2]
        value = row[:2]
        return value, slope, np.column_stack([value / self.area, -gas / self.volume * slope,
                                              row[2:4] - slope * row[4], row[5:7] - slope * row[7]])


def _chain(flat):
    """d(physical)/d(input) as {input: {physical: slope}}; the track length is added by the caller."""
    f = flat
    loaded, rotational, drag_factor, force, area, volume, gas = (float(q) for q in ensemble.physical(f))
    angle = math.atan(f["incline_percent"] / 100)
    mass = {"loaded": 1e-3, "force": 1e-3 * force / loaded}
    return {
        "mass_g": mass, "cartridge_filled_g": mass,
        "drag_ref_n": {"drag_factor": drag_factor / f["drag_ref_n"]},
        "incline_percent": {"force": loaded * GRAVITY * math.cos(angle) ** 3 / 100},
        "wheel_diameter_mm": {"rotational": -2 * rotational / f["wheel_diameter_mm"]},
        "wheel_inertia_g_cm2": {"rotational": rotational / f["wheel_inertia_g_cm2"]},
        "gas_g": {"gas": 1e-3}, "volume_ml": {"volume": 1e-6},
        "opening_mm": {"area": 2 * area / f["opening_mm"]}, "area_fraction": {"area": area / f["area_fraction"]},
        "temperature_c": {"temperature_c": 1.0}, "ambient_pa": {"ambient_pa": 1.0},
        "air_density": {"drag_factor": drag_factor / f["air_density"]},
    }


@dataclass
class Sensitivity:
    """Finish time and its slopes in every input, with where they arise along the track."""

    flat: dict
    finish_time: float
    finish_speed: float
    slopes: dict            # {input: d t_f / d input}, s per input unit
    adjoint: dict           # the same numbers by the backward route
    marks: np.ndarray       # m
    gap: dict               # {input: d t(x) / d input at each mark}: the time gap as a car-side observer sees it
    push_value: np.ndarray  # s per (N m) in each interval between marks: worth of a constant extra newton there

    def per_step(self):
        """{input: (ms, "per ...")} in the units people use: ms per gram, per 1 %, per 0.1 mm, per degree."""
        out = {}
        for name, (_, unit, step) in ensemble.INPUTS.items():
            if step is None:
                out[name] = (self.slopes[name] * self.flat[name] * 0.01 * 1e3, "per 1 %")
            else:
                out[name] = (self.slopes[name] * step * 1e3, f"per {step:g} {unit}")
        return out

    def sentences(self):
        """What the car's own inputs are worth, and where a force counts, in plain words."""
        rows = sorted(((abs(ms), ms, name, per) for name, (ms, per) in self.per_step().items() if name in CAR_INPUTS), reverse=True)
        out = [f"{per[4:]} {'less' if ms > 0 else 'more'} {ensemble.INPUTS[name][0]} saves {size:.1f} ms."
               for size, ms, name, per in rows if size >= 0.05]
        first, last = -self.push_value[0] * 1e3, -self.push_value[-1] * 1e3
        return out + [f"One newton more push over the first {self.marks[1]:g} m saves {first:.0f} ms; "
                      f"over the last {self.marks[-1] - self.marks[-2]:g} m it saves {last:.1f} ms."]


def sensitivities(flat, marks=None, rtol=1e-10, atol=1e-13):
    """All slopes of the finish time at one car and cartridge (a flat dictionary, ensemble.inputs)."""
    discharge = DischargeSlopes(flat)
    loaded, rotational, drag, force, area, volume, gas0 = (float(q) for q in ensemble.physical(flat))
    track, n = flat["track_m"], len(PHYSICAL)
    marks = np.linspace(0, track, 21) if marks is None else np.asarray(marks, float)

    def parts(y):
        """f, f_y's non-zero entries and f_p at a state."""
        v, gas = y[1], y[2]
        (flow, thrust), (flow_m, thrust_m), partial = discharge(gas)
        mass = loaded - gas0 + gas + rotational
        a = (thrust - drag * v * v - force) / mass
        fp = np.zeros((3, n))
        fp[1, :5] = -a / mass, -a / mass, -v * v / mass, -1 / mass, a / mass
        fp[1, 5:], fp[2, 5:] = partial[1] / mass, -partial[0]
        return (v, a, -flow), (-2 * drag * v / mass, (thrust_m - a) / mass, -flow_m), fp

    def forward(_, z):
        f, (vv, vm, mm), fp = parts(z)
        s = z[3:].reshape(3, n)
        return np.concatenate([f, s[1], vv * s[1] + vm * s[2] + fp[1], mm * s[2] + fp[2]])

    def finish(_, z):
        return z[0] - track
    finish.terminal, finish.direction = True, 1
    start = np.zeros((3, n))
    start[2, PHYSICAL.index("gas")] = 1.0
    options = dict(method="DOP853", dense_output=True, max_step=5e-3, rtol=rtol)
    # The sensitivities are large numbers in SI (s per m2 of hole): scale their tolerance.
    scale = np.array([loaded, loaded, drag, force, gas0, area, volume, 1.0, 1e5])
    tolerance = np.concatenate([np.full(3, atol), np.tile(1e-10 / scale, 3)])
    run = solve_ivp(forward, (0, 10), np.concatenate([[0, 0, gas0], start.ravel()]), events=finish, atol=tolerance, **options)
    if not len(run.t_events[0]):
        raise ValueError("The car does not reach the finish line.")
    end, last = float(run.t_events[0][0]), run.y_events[0][0]
    forward_slope = -last[3:3 + n] / last[1]

    def backward(t, w):
        """The adjoint, then the running integrals of w . f_p and of the worth of a push."""
        y = run.sol(t)[:3]
        _, (vv, vm, mm), fp = parts(y)
        push = w[0] / (loaded - gas0 + y[2] + rotational)
        return np.concatenate([[1 / last[1] - vv * w[0], -vm * w[0] - mm * w[1]], -w[0] * fp[1] - w[1] * fp[2], [-push]])
    adjoint = solve_ivp(backward, (end, 0), np.zeros(n + 3), atol=np.concatenate([[1e-13] * 2, 1e-12 / scale, [1e-13]]),
                        **options)
    backward_slope = adjoint.y[2:2 + n, -1] + adjoint.y[1, -1] * start[2]
    arrival = np.array([_time_at(run, mark, end) for mark in marks])
    push_value = -np.diff(adjoint.sol(arrival)[-1])

    with np.errstate(invalid="ignore", divide="ignore"):
        table = np.array([-run.sol(t)[3:3 + n] / run.sol(t)[1] if t > 0 else np.zeros(n) for t in arrival])
    chain = _chain(flat)

    def to_inputs(values):
        return {name: sum(slope * values[..., PHYSICAL.index(q)] for q, slope in row.items()) for name, row in chain.items()}
    slopes, back, gap = to_inputs(forward_slope), to_inputs(backward_slope), to_inputs(table)
    slopes["track_m"] = back["track_m"] = 1 / last[1]
    gap["track_m"] = np.where(marks >= track, 1 / last[1], 0.0)
    slopes, back = ({name: float(d[name]) for name in ensemble.INPUTS} for d in (slopes, back))
    return Sensitivity(dict(flat), end, float(last[1]), slopes, back, marks, gap, push_value)


def _time_at(run, distance, end):
    """Time at which the car passes a distance (0 at the start, the event time at the finish)."""
    if distance <= 0:
        return 0.0
    low, high = 0.0, end
    if run.sol(end)[0] <= distance:
        return end
    while high - low > 1e-13:
        middle = (low + high) / 2
        low, high = (middle, high) if run.sol(middle)[0] < distance else (low, middle)
    return (low + high) / 2
