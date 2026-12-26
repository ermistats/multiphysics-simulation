# © 2026 Ermis Tatsis. All rights reserved.
"""The paper's coupled translation and wheel rotation (sections 3.1-3.7 and 4.2).

    [m(t) + m_rot] a = T - D - R,   dx/dt = v,   dm_g/dt = -mdot
    m_rot = sum I_i / r_i^2,   D = 1/2 rho CdA v^2,   R = m_0 g sin(atan(q / 100))

Integrated in time with DOP853 and a finish-line event. Every quantity is SI.
"""

from dataclasses import dataclass, replace
import math

import numpy as np
from scipy.integrate import solve_ivp

GRAVITY = 9.81


@dataclass(frozen=True)
class Car:
    """Measured inputs of one car. Nothing is tuned."""

    mass_g: float                   # assembled car without its cartridge
    drag_ref_n: float               # external CFD drag force ...
    incline_percent: float          # grade at which the loaded car starts to roll
    wheel_diameter_mm: float
    wheel_inertia_g_cm2: float      # one wheel about its axle, from CAD
    drag_ref_speed: float = 20.0    # ... at this speed (m/s)
    drag_ref_density: float = 1.22  # ... and this air density (kg/m3)
    wheels: int = 4
    cartridge_filled_g: float = 29.588889
    name: str = "car"

    @property
    def drag_area_m2(self):
        return 2 * self.drag_ref_n / (self.drag_ref_density * self.drag_ref_speed ** 2)

    @property
    def loaded_kg(self):
        return (self.mass_g + self.cartridge_filled_g) * 1e-3

    @property
    def rotational_kg(self):
        return self.wheels * self.wheel_inertia_g_cm2 * 1e-7 / (self.wheel_diameter_mm * 0.5e-3) ** 2

    @property
    def resistance_n(self):
        return self.loaded_kg * GRAVITY * math.sin(math.atan(self.incline_percent / 100))

    def with_(self, **changes):
        return replace(self, **changes)


@dataclass
class Run:
    """One race: the scalar results and the histories they came from."""

    finish_time: float
    finish_speed: float
    peak_speed: float
    peak_speed_at: float
    t: np.ndarray
    x: np.ndarray
    v: np.ndarray
    a: np.ndarray
    thrust: np.ndarray
    drag: np.ndarray
    rotational: np.ndarray
    resistance: float
    gas: np.ndarray
    mass: np.ndarray
    knee_time: float | None = None
    knee_at: float | None = None


def race(car, cartridge, track_m=20.0, air_density=1.22, step=1e-3, rtol=1e-9, atol=1e-11, samples=2400):
    """Integrate one car from rest to the finish line."""
    loaded, rotational, resistance = car.loaded_kg, car.rotational_kg, car.resistance_n
    drag_factor = 0.5 * air_density * car.drag_area_m2
    gas0 = cartridge.gas_kg

    def rates(_, y):
        _, v, gas = y
        flow, thrust = cartridge(gas)[:2]
        v = max(v, 0.0)
        acceleration = (thrust - drag_factor * v * v - resistance) / (loaded - (gas0 - gas) + rotational)
        if v <= 0.0 and acceleration < 0.0:
            acceleration = 0.0
        return [v, acceleration, -flow]

    def finish(_, y):
        return y[0] - track_m
    finish.terminal, finish.direction = True, 1

    def knee(_, y):
        return y[2] - cartridge.knee_kg

    solution = solve_ivp(rates, (0.0, 10.0), (0.0, 0.0, gas0), method="DOP853", events=(finish, knee),
                         dense_output=True, max_step=step, rtol=rtol, atol=atol)
    if not len(solution.t_events[0]):
        raise ValueError(f"{car.name} does not reach {track_m:g} m.")
    end = float(solution.t_events[0][0])
    t = np.linspace(0.0, end, samples)
    x, v, gas = solution.sol(t)
    rows = np.array([cartridge(g)[:2] for g in gas])
    thrust = rows[:, 1]
    drag = drag_factor * v * v
    mass = loaded - (gas0 - gas)
    a = (thrust - drag - resistance) / (mass + rotational)
    top = int(np.argmax(v))
    crossed = len(solution.t_events[1]) > 0
    return Run(end, float(v[-1]), float(v[top]), float(x[top]), t, x, v, a, thrust, drag, rotational * a,
               resistance, gas, mass, float(solution.t_events[1][0]) if crossed else None,
               float(solution.y_events[1][0][0]) if crossed else None)
