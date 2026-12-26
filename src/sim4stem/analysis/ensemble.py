# © 2026 Ermis Tatsis. All rights reserved.
"""The paper's model for many cars at once: thousands of races per second, no ODE solver call.

The isothermal cartridge does not feel the car, and its flow depends on the gas density only:

    d(rho)/ds = -G(rho),   s = A t / V,   mdot = A G(rho),   T = A phi(rho)

so every hole size A, volume V and fill is the same curve, entered at a different density and
stretched in time. One curve per cartridge temperature and ambient pressure serves all races.
Each race is then stepped with RK4 on a grid that has the liquid run-out and the end of the
flow as nodes, and the coast after the flow ends is exact:

    v_d^2 = v_0^2 - q (v_0^2 + F/c),   q = 1 - exp(-2 c d / M)
    t     = M / sqrt(c F) atan2(sqrt(F/c) (v_0 - v_d), F/c + v_0 v_d)

A race is described by a flat dictionary of the inputs a team or a paper would state (INPUTS),
so that analyses can vary, swap or perturb any of them by name.
"""

from functools import lru_cache
import math

import numpy as np
from scipy.integrate import solve_ivp

from ..cartridge.blowdown import saturation_state
from ..cartridge.hem import P_ATM, IsothermalHEM
from ..dynamics.trajectory import GRAVITY, Car
from ..models import paper

# name: (label, unit, sensible step for reports). The drag force is at 20 m/s and 1.22 kg/m3
# and the inertia is for one of four equal wheels.
INPUTS = {
    "mass_g": ("car mass", "g", 1.0),
    "drag_ref_n": ("air drag", "N", None),                  # None: reported per 1 %
    "incline_percent": ("running resistance (start grade)", "%", 0.1),
    "wheel_diameter_mm": ("wheel diameter", "mm", 0.1),
    "wheel_inertia_g_cm2": ("wheel inertia", "g cm2", None),
    "cartridge_filled_g": ("filled cartridge mass", "g", 0.1),
    "gas_g": ("CO2 fill", "g", 0.1),
    "volume_ml": ("cartridge volume", "mL", 0.1),
    "temperature_c": ("cartridge temperature", "°C", 1.0),
    "opening_mm": ("opening diameter", "mm", 0.01),
    "area_fraction": ("effective area fraction", "", None),
    "ambient_pa": ("ambient pressure", "Pa", 100.0),
    "air_density": ("air density", "kg/m3", None),
    "track_m": ("track length", "m", 0.01),
}
CARTRIDGE_DEFAULTS = {"gas_g": 8.038889, "volume_ml": 10.4, "temperature_c": 18.0, "opening_mm": 1.01,
                      "area_fraction": 1.0, "ambient_pa": P_ATM, "air_density": 1.22, "track_m": 20.0}


def inputs(car=paper.CAR_A, **changes):
    """The flat input dictionary of a car with the paper's cartridge, then `changes`."""
    flat = {"mass_g": car.mass_g, "drag_ref_n": 0.5 * 1.22 * 20.0 ** 2 * car.drag_area_m2,
            "incline_percent": car.incline_percent, "wheel_diameter_mm": car.wheel_diameter_mm,
            "wheel_inertia_g_cm2": car.wheel_inertia_g_cm2 * car.wheels / 4,
            "cartridge_filled_g": car.cartridge_filled_g, **CARTRIDGE_DEFAULTS}
    unknown = set(changes) - set(INPUTS)
    if unknown:
        raise KeyError(f"Unknown inputs: {sorted(unknown)}")
    return {**flat, **changes}


def car_of(flat):
    """The trajectory module's Car for a flat dictionary."""
    return Car(flat["mass_g"], flat["drag_ref_n"], flat["incline_percent"], flat["wheel_diameter_mm"],
               flat["wheel_inertia_g_cm2"], cartridge_filled_g=flat["cartridge_filled_g"])


@lru_cache(maxsize=32)
def _hem(gas_g, volume_ml, temperature_c, opening_mm, area_fraction, ambient_pa, nodes):
    return IsothermalHEM(gas_g, volume_ml, temperature_c + 273.15, opening_mm, area_fraction, ambient_pa, nodes)


def cartridge_of(flat, nodes=150):
    """The tabulated cartridge for a flat dictionary (cached)."""
    return _hem(*(float(flat[k]) for k in ("gas_g", "volume_ml", "temperature_c", "opening_mm",
                                           "area_fraction", "ambient_pa")), nodes)


class Discharge:
    """The universal emptying curve at one cartridge temperature and ambient pressure."""

    def __init__(self, temperature_c, ambient_pa, top_density, samples=3000, vapour_steps=160, nodes=150):
        volume = 10.4e-6
        self.top_density = top_density
        hem = _hem(self.top_density * volume * 1e3, 10.4, temperature_c, 1.0, 1.0, ambient_pa, nodes)
        area = hem.area_m2
        self.knee_density, self.empty_density = hem.knee_kg / volume, hem.empty_kg / volume

        def flux(_, rho):
            return [-hem(rho[0] * volume)[0] / area]

        def curve(solution, s):
            rho = solution.sol(s)[0]
            return rho, np.array([hem(r * volume)[1] / area for r in rho])

        def at_knee(_, rho):
            return rho[0] - self.knee_density

        def nearly_empty(_, rho):
            return rho[0] - self.empty_density * (1 + 1e-6)
        at_knee.terminal = nearly_empty.terminal = True
        options = dict(method="DOP853", dense_output=True, rtol=1e-11, atol=1e-11)
        mixture = solve_ivp(flux, (0, 1), [self.top_density], events=at_knee, max_step=1e-4, **options)
        self.s_knee = mixture.t[-1]
        self.s_mix = np.linspace(0, self.s_knee, samples)
        self.rho_mix, self.phi_mix = curve(mixture, self.s_mix)
        # The vapour part is the same for every race, so its RK4 nodes and midpoints are tabulated.
        vapour = solve_ivp(flux, (0, 1), [self.knee_density], events=nearly_empty, max_step=1e-4, **options)
        self.s_vapour = vapour.t[-1]
        self.rho_vap, self.phi_vap = curve(vapour, np.linspace(0, self.s_vapour, 2 * vapour_steps + 1))
        self.vapour_steps = vapour_steps

    def entry(self, density):
        """s on the curve where the contents have this density."""
        if np.any(density > self.top_density) or np.any(density <= self.knee_density):
            raise ValueError(f"This curve covers fills between {self.knee_density:.0f} and {self.top_density:.0f} kg/m3.")
        s = np.interp(-density, -self.rho_mix, self.s_mix)
        for _ in range(3):              # Newton on the local cubic
            rho, slope = self._cubic(self.rho_mix, s, True)
            s = np.clip(s - (rho - density) / slope, 0, self.s_knee)
        return s

    def _cubic(self, values, s, slope=False):
        """Four-point Lagrange interpolation on the uniform s grid."""
        h = self.s_mix[1]
        k = np.clip((s / h).astype(int) - 1, 0, len(values) - 4)
        u = s / h - k
        a, b, c, d = values[k], values[k + 1], values[k + 2], values[k + 3]
        d1, d2, d3 = b - a, c - 2 * b + a, d - 3 * c + 3 * b - a
        value = a + u * (d1 + (u - 1) / 2 * (d2 + (u - 2) / 3 * d3))
        if not slope:
            return value
        return value, (d1 + (2 * u - 1) / 2 * d2 + (3 * u * u - 6 * u + 2) / 6 * d3) / h

    def mixture(self, s):
        return self._cubic(self.rho_mix, s), self._cubic(self.phi_mix, s)


_curve = lru_cache(maxsize=16)(Discharge)


def discharge(flat):
    """The curve for a flat dictionary with one temperature and one ambient pressure.

    It starts at the saturated liquid, or at the fill if that is denser (a liquid-full cartridge).
    """
    temperature_c, ambient_pa = float(flat["temperature_c"]), float(flat["ambient_pa"])
    fill = float(np.max(np.asarray(flat["gas_g"], float) / np.asarray(flat["volume_ml"], float))) * 1e3
    return _curve(temperature_c, ambient_pa, max(saturation_state(temperature_c + 273.15)[0], fill))


def coast(distance, speed, mass, drag_factor, force):
    """Exact (time, speed) after `distance` without thrust, for arrays; nan where the car stops first."""
    c, f = np.maximum(drag_factor, 1e-13), np.maximum(force, 1e-13)
    a2 = f / c
    lost = -np.expm1(-2 * c * distance / mass) * (speed ** 2 + a2)
    with np.errstate(invalid="ignore"):
        final = np.sqrt(speed ** 2 - lost)
    return mass / np.sqrt(c * f) * np.arctan2(np.sqrt(a2) * lost / (speed + final), a2 + speed * final), final


def _cross(x0, x1, v0, v1, a0, a1, h, target):
    """Fraction of a step at which the quintic Hermite position reaches the target."""
    u = (target - x0) / (x1 - x0)
    d, p0, p1, q0, q1 = x1 - x0, h * v0, h * v1, h * h * a0 / 2, h * h * a1 / 2
    c3 = 10 * d - 6 * p0 - 4 * p1 - 3 * q0 + q1
    c4 = -15 * d + 8 * p0 + 7 * p1 + 3 * q0 - 2 * q1
    c5 = 6 * d - 3 * p0 - 3 * p1 - q0 + q1
    for _ in range(6):
        value = x0 + u * (p0 + u * (q0 + u * (c3 + u * (c4 + u * c5)))) - target
        slope = p0 + u * (2 * q0 + u * (3 * c3 + u * (4 * c4 + u * 5 * c5)))
        u = np.clip(u - value / slope, 1e-9, 1)
    return u, slope / h


def drive(curve, loaded, rotational, drag_factor, force, area, volume, gas, marks, thrust_scale=1.0, mixture_steps=40):
    """(times, speeds) at the distances `marks` (n_marks, ...) for arrays of SI inputs.

    nan where a car does not reach the mark. `thrust_scale` multiplies the thrust and leaves the
    flow alone: the paper's model has 1, and only studies of what could be wrong with it change it.
    """
    loaded, rotational, drag_factor, force, area, volume, gas, thrust_scale = np.broadcast_arrays(
        loaded, rotational, drag_factor, force, area, volume, gas, thrust_scale)
    s0 = curve.entry(gas / volume)
    stretch = volume / area
    shell = loaded - gas + rotational           # inertia without the remaining gas
    h1 = (curve.s_knee - s0) * stretch / mixture_steps
    h2 = np.full_like(h1, curve.s_vapour / curve.vapour_steps) * stretch
    x, v, t = np.zeros_like(h1), np.zeros_like(h1), np.zeros_like(h1)

    def acceleration(speed, density, phi):
        speed = np.maximum(speed, 0)
        a = (thrust_scale * area * phi - drag_factor * speed ** 2 - force) / (shell + volume * density)
        return np.where((speed <= 0) & (a < 0), 0.0, a)

    a = acceleration(v, *curve.mixture(s0))
    history = [(t, x, v, a)]
    for k in range(mixture_steps + curve.vapour_steps):
        if k < mixture_steps:
            h, ds = h1, (curve.s_knee - s0) / mixture_steps
            middle, after = curve.mixture(s0 + (k + 0.5) * ds), curve.mixture(s0 + (k + 1) * ds)
        else:
            j = 2 * (k - mixture_steps)
            h, middle, after = h2, (curve.rho_vap[j + 1], curve.phi_vap[j + 1]), (curve.rho_vap[j + 2], curve.phi_vap[j + 2])
        a2 = acceleration(v + h * a / 2, *middle)
        a3 = acceleration(v + h * a2 / 2, *middle)
        a4 = acceleration(v + h * a3, *after)
        x = x + h * v + h * h * (a + a2 + a3) / 6
        v = np.maximum(v + h * (a + 2 * a2 + 2 * a3 + a4) / 6, 0)
        t, a = t + h, acceleration(v, *after)
        history.append((t, x, v, a))
    ts, xs, vs, accs = (np.array(column) for column in zip(*history))
    marks = np.asarray(marks, float)
    times, speeds = np.empty((len(marks),) + h1.shape), np.empty((len(marks),) + h1.shape)
    columns = np.arange(h1.size)
    for i, mark in enumerate(marks):
        if mark <= 0:
            times[i] = speeds[i] = 0.0
            continue
        k = np.minimum((xs < mark).sum(axis=0), len(xs) - 1)        # first node at or past the mark
        steps = [column.reshape(len(xs), -1)[row, columns].reshape(h1.shape) for column in (ts, xs, vs, accs)
                 for row in ((k - 1).ravel(), k.ravel())]
        t0, t1, x0, x1, v0, v1, b0, b1 = steps
        with np.errstate(invalid="ignore", divide="ignore"):
            u, speed = _cross(x0, x1, v0, v1, b0, b1, t1 - t0, mark)
            late, slow = coast(np.maximum(mark - x, 0), v, shell + volume * curve.empty_density, drag_factor, force)
        powered = xs[-1] >= mark
        times[i], speeds[i] = np.where(powered, t0 + u * (t1 - t0), t + late), np.where(powered, speed, slow)
    return times, speeds


def physical(flat):
    """SI arrays (loaded, rotational, drag factor, force, area, volume, gas) from the flat inputs."""
    f = {key: np.asarray(value, float) for key, value in flat.items()}
    loaded = (f["mass_g"] + f["cartridge_filled_g"]) * 1e-3
    rotational = 4 * f["wheel_inertia_g_cm2"] * 1e-7 / (f["wheel_diameter_mm"] * 0.5e-3) ** 2
    drag_factor = f["air_density"] * f["drag_ref_n"] / (1.22 * 20.0 ** 2)
    force = loaded * GRAVITY * np.sin(np.arctan(f["incline_percent"] / 100))
    area = f["area_fraction"] * math.pi * (f["opening_mm"] * 1e-3) ** 2 / 4
    return loaded, rotational, drag_factor, force, area, f["volume_ml"] * 1e-6, f["gas_g"] * 1e-3


def race_many(flat, marks=None, chunk=4096):
    """(times, speeds) for a dictionary whose values are numbers or equally long arrays.

    Without `marks`: at the finish line, one value per race. With `marks` (metres): (races, marks).
    """
    columns = np.broadcast_arrays(*(np.atleast_1d(np.asarray(flat[key], float)) for key in INPUTS))
    n = columns[0].size
    table = dict(zip(INPUTS, columns))
    finish = marks is None
    width = 1 if finish else len(marks)
    times, speeds = np.empty((n, width)), np.empty((n, width))
    keys = np.stack([table["temperature_c"], table["ambient_pa"]] + ([table["track_m"]] if finish else []), axis=1)
    for key in np.unique(keys, axis=0):
        rows = np.flatnonzero((keys == key).all(axis=1))
        curve = discharge({"temperature_c": key[0], "ambient_pa": key[1], "gas_g": table["gas_g"][rows],
                           "volume_ml": table["volume_ml"][rows]})
        for start in range(0, len(rows), chunk):
            part = rows[start:start + chunk]
            t, v = drive(curve, *physical({k: c[part] for k, c in table.items()}), [key[2]] if finish else marks)
            times[part], speeds[part] = t.T, v.T
    return (times[:, 0], speeds[:, 0]) if finish else (times, speeds)
