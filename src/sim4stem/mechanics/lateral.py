# © 2026 Ermis Tatsis. All rights reserved.
"""Sideways motion of a guided car: drift, yaw and the weave between line and wheels.

y is the centre of mass to the left of the line, psi the heading (nose to the left), both
small. The forward motion x(t), v(t), the wheel slip and the axle loads come from vehicle.race;
the drag found here goes back to it as `side_drag`.

    m y''     = F_f + F_r - P_f - P_r + T_y
    J psi''   = l_f F_f - l_r F_r - g_f P_f + g_r P_r + M_T
    sideways slip of an axle    u = y' +- l psi' - v (psi + toe)
    its force                   F = -mu N u / sqrt(u^2 + (v - s)^2 + (v d)^2 + u0^2)

The slip v - s of a sliding wheel takes its share of the friction, so it barely steers. A wheel
that rolls has no such slip, but the track force X that spins it up uses friction as well, and only

    sqrt((mu N)^2 - X^2)

is left for steering. d is the creep limit: a hard wheel grips fully below about 0.001 rad.
P comes from the taut line (tether.py), T_y and M_T from a cartridge that does not push
straight. What the forward motion pays is

    drag = mu_g (|P_f| + |P_r|) + F_f (psi + toe_f) + F_r (psi + toe_r)

where the last two terms can be negative: a wheel also turns sideways motion back into
forward motion. Side wind, and the drag that a yawed body adds, are not here.
"""

from dataclasses import dataclass
import math

import numpy as np
from scipy.integrate import solve_ivp

from .tether import Line


@dataclass(frozen=True)
class Alignment:
    """How crooked the car is. All assumed: nobody has measured it on a car."""

    front_toe_deg: float = 0.0          # whole axle turned to the left
    rear_toe_deg: float = 0.0
    start_heading_deg: float = 0.0
    thrust_side_deg: float = 0.0        # cartridge axis turned to the left
    thrust_offset_mm: float = 0.0       # its line of action to the left of the centre of mass


@dataclass
class SideRun:
    t: np.ndarray
    x: np.ndarray
    y: np.ndarray           # centre of mass, m
    heading: np.ndarray     # rad
    rear_guide: np.ndarray  # N
    front_guide: np.ndarray
    drag: np.ndarray        # N, on the forward motion

    @property
    def guide_load(self):
        return np.abs(self.rear_guide) + np.abs(self.front_guide)

    def side_drag(self):
        """The drag as a function of x, for vehicle.race."""
        return lambda x: float(np.interp(x, self.x, self.drag))


def weave(run, alignment=Alignment(), line=Line(), friction=0.3, com_to_front_m=0.075,
          com_to_rear_m=0.055, com_to_rear_guide_m=0.055, gyration_m=0.055, creep_limit=1e-3, creep_speed=1e-3):
    """Sideways motion along a race, a vehicle.PlanarRun."""
    front_toe, rear_toe = math.radians(alignment.front_toe_deg), math.radians(alignment.rear_toe_deg)
    side = math.sin(math.radians(alignment.thrust_side_deg))
    to_front_guide = line.guide_spacing_m - com_to_rear_guide_m
    slips = np.array([run.v - run.front_rim, run.v - run.rear_rim])
    loads, spinning = np.array([run.front_load, run.rear_load]), np.array([run.front_track, run.rear_track])
    rolls = np.abs(slips) <= 1e-6 * np.maximum(run.v, 1e-3)
    limits = np.where(rolls, np.sqrt(np.maximum((friction * loads) ** 2 - spinning ** 2, 0.0)), friction * loads)
    columns = np.array([run.x, run.v, *slips, *limits, run.mass, run.thrust])

    def along(t):
        position = np.searchsorted(run.t, t, side="right") - 1
        k = min(max(int(position), 0), len(run.t) - 2)
        part = (t - run.t[k]) / (run.t[k + 1] - run.t[k])
        return columns[:, k] + part * (columns[:, k + 1] - columns[:, k])

    def forces(t, state):
        y, psi, speed, turn = state
        x, v, slip_f, slip_r, limit_f, limit_r, mass, thrust = along(t)
        push = []
        for arm, toe, slip, limit in ((com_to_front_m, front_toe, slip_f, limit_f), (-com_to_rear_m, rear_toe, slip_r, limit_r)):
            u = speed + arm * turn - v * (psi + toe)
            push.append(-limit * u / math.sqrt(u * u + slip * slip + (v * creep_limit) ** 2 + creep_speed ** 2))
        rear, front = line.pull(x, y - com_to_rear_guide_m * psi, y + to_front_guide * psi)
        return push, rear, front, mass, thrust

    def rates(t, state):
        (f_front, f_rear), rear, front, mass, thrust = forces(t, state)
        across = f_front + f_rear - rear - front + thrust * (side + state[1])
        moment = (com_to_front_m * f_front - com_to_rear_m * f_rear - to_front_guide * front + com_to_rear_guide_m * rear
                  - thrust * alignment.thrust_offset_mm * 1e-3)
        return [state[2], state[3], across / mass, moment / (mass * gyration_m ** 2)]

    start = [0.0, math.radians(alignment.start_heading_deg), 0.0, 0.0]
    solution = solve_ivp(rates, (run.t[0], run.t[-1]), start, method="LSODA", t_eval=run.t, max_step=2e-3,
                         rtol=1e-7, atol=1e-10)
    if not solution.success:
        raise ValueError(solution.message)
    rear, front, drag = [], [], []
    for t, state in zip(solution.t, solution.y.T):
        push, p_rear, p_front, *_ = forces(t, state)
        rear.append(p_rear)
        front.append(p_front)
        drag.append(line.friction * (abs(p_rear) + abs(p_front))
                    + push[0] * (state[1] + front_toe) + push[1] * (state[1] + rear_toe))
    return SideRun(solution.t, run.x, solution.y[0], solution.y[1], np.array(rear), np.array(front), np.array(drag))
