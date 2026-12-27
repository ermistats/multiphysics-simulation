# © 2026 Ermis Tatsis. All rights reserved.
"""A planar car: forward motion, two spinning axles and pitch, with hard contact at both axles.

Lengths are measured backwards from the front axle and upwards from the track; pitch theta is
positive nose down. m_i = 2 I / r^2 is one axle's rotating mass, s_i its rim speed, F_i the
force of the track on it and B_i = c_i N_i + q_i its running resistance (resistance.py).

    forward     m a = T cos(beta) - D - R - G - F_f - F_r,        dm/dt = -mdot
    axles       m_i ds_i/dt = F_i - B_i
                rolling   s_i = v     while |F_i| <= mu_s N_i
                sliding   F_i = mu_k N_i sign(v - s_i)
    vertical    N_f + N_r = m g - lift + line - T sin(beta)
    pitch about the front axle, all four wheels down (h' = h - r and so on)
                L N_r = m g b + m a h' + D h_D' + G h_g' - T (h_T' cos(beta) + l_T sin(beta))
                        - L lift_r + (line) - r (B_f + B_r)
    rear axle in the air (N_r = 0), A = b sin(theta) + h' cos(theta), X = b cos(theta) - h' sin(theta)
                m (a + A theta'' + X theta'^2) = sum of the forward forces
                m A a + (J + m (A^2 + X^2)) theta'' = moments about the front axle
                it comes down without a bounce: v rises by m h' theta' / (m + m_f)

The centre of mass moves as the gas leaves, because the cartridge sits on the thrust line and
not at the car's own centre of mass. R is the constant force of the paper. The line's pull on
the guides and their friction G come from tether.py.

With no chassis, no grip limit, no laws and no line this is dynamics/trajectory.race, equation
for equation. The parts are integrated separately between the moments when an axle starts or
stops sliding, leaves the track or lands, so no contact stiffness or smoothing is needed.
"""

from dataclasses import dataclass, field, replace
import math
from typing import NamedTuple

import numpy as np
from scipy.integrate import solve_ivp

from ..dynamics.trajectory import GRAVITY

EDGE = 1e-9     # N, round-off allowed when a contact is tested against its limit
AHEAD = 1e-9    # s, contacts are judged just after a change, so a thrust that jumps is seen on its new side


@dataclass(frozen=True)
class Chassis:
    """Where the masses and forces act. The defaults are assumed, inside the competition's limits; ours is models/car.py."""

    wheelbase_mm: float = 130.0
    body_com_behind_mm: float = 62.0    # car without its cartridge, behind the front axle
    body_com_height_mm: float = 20.0
    cartridge_behind_mm: float = 100.0
    thrust_height_mm: float = 35.0      # the cartridge's axis at cartridge_behind_mm
    thrust_up_deg: float = 0.0
    body_gyration_mm: float = 50.0
    drag_height_mm: float = 25.0
    lift_area_front_cm2: float = 0.0    # C_L A at each axle, positive up
    lift_area_rear_cm2: float = 0.0
    guide_height_mm: float = 6.0
    rear_guide_behind_mm: float = 130.0
    guide_rise_mm: float = 0.0          # how far the guides hold the line above its own height

    def with_(self, **changes):
        return replace(self, **changes)

    def balance(self, car_kg, cartridge_kg, radius):
        """(centre of mass behind the front axle, above the axle, pitch inertia about it)."""
        total = car_kg + cartridge_kg
        body = (self.body_com_behind_mm * 1e-3, self.body_com_height_mm * 1e-3 - radius)
        tank = (self.cartridge_behind_mm * 1e-3, self.thrust_height_mm * 1e-3 - radius)
        behind = (car_kg * body[0] + cartridge_kg * tank[0]) / total
        height = (car_kg * body[1] + cartridge_kg * tank[1]) / total
        inertia = car_kg * (self.body_gyration_mm * 1e-3) ** 2 + car_kg * cartridge_kg / total * (
            (body[0] - tank[0]) ** 2 + (body[1] - tank[1]) ** 2)
        return behind, height, inertia


@dataclass
class PlanarRun:
    finish_time: float
    finish_speed: float
    t: np.ndarray
    x: np.ndarray
    v: np.ndarray
    front_rim: np.ndarray       # m/s
    rear_rim: np.ndarray
    pitch: np.ndarray           # rad, nose down
    mass: np.ndarray            # kg
    thrust: np.ndarray          # N
    front_load: np.ndarray      # N
    rear_load: np.ndarray
    front_track: np.ndarray     # N, force of the track that spins the axle up
    rear_track: np.ndarray
    resisting: np.ndarray       # N, everything that is neither thrust, air drag nor spin-up
    guide_load: np.ndarray      # N, vertical, both guides
    phases: list = field(default_factory=list)  # (start time, front rolls, rear rolls, rear in the air)

    def sliding_until(self, axle="front"):
        """Time at which this axle first rolls without sliding (0 when it always did)."""
        rim = self.front_rim if axle == "front" else self.rear_rim
        slides = np.nonzero(self.v - rim > 1e-6 * np.maximum(self.v, 1e-3))[0]
        return float(self.t[slides[-1]]) if len(slides) else 0.0

    @property
    def lifted_time(self):
        ends = [phase[0] for phase in self.phases[1:]] + [self.finish_time]
        return sum(end - phase[0] for phase, end in zip(self.phases, ends) if phase[3])


class TimedThrust:
    """A thrust known against time (cartridge/table.Profile) in the place of a cartridge model."""

    def __init__(self, profile):
        self.gas_kg = profile.propellant_kg
        self._step = profile.knots[0]
        self._thrust, self._share = np.array(profile.thrust), np.array(profile.expelled)

    def at(self, t, _gas):
        """(mass flow kg/s, thrust N) at this time."""
        k = int(t / self._step)
        if k >= len(self._thrust) - 1:
            return 0.0, 0.0
        part = t / self._step - k
        flow = (self._share[k + 1] - self._share[k]) * self.gas_kg / self._step
        return flow, self._thrust[k] + part * (self._thrust[k + 1] - self._thrust[k])


class _Contact(NamedTuple):
    """How the axles touch the track. A sliding axle keeps the direction it started with: +1 the
    wheel lags the car, -1 it runs ahead; when the two speeds meet, the phase ends."""

    front_rolls: bool = True
    rear_rolls: bool = True
    airborne: bool = False
    front_slip: float = 1.0
    rear_slip: float = 1.0

    @property
    def rolls(self):
        return self[:2]

    @property
    def slips(self):
        return self[3:]

    def slide(self, axle, direction):
        return self._replace(**({"front_rolls": False, "front_slip": direction} if axle == 0
                                else {"rear_rolls": False, "rear_slip": direction}))

    def roll(self, axle):
        return self._replace(**({"front_rolls": True} if axle == 0 else {"rear_rolls": True}))


class _Instant(NamedTuple):
    a: float            # m/s2
    spin: list          # rim accelerations, front and rear
    turn: float         # pitch acceleration, rad/s2
    flow: float         # kg/s
    loads: tuple        # N_f, N_r
    track: list         # F_f, F_r
    rub: float          # G
    rows: list          # (c, q) of each axle's resistance
    pull: float         # vertical force of the line


class _Equations:
    def __init__(self, car, cartridge, chassis, grip, front, rear, line, side_drag, air_density):
        self.car, self.chassis, self.grip = car, chassis, grip
        self.laws, self.line, self.side_drag = (front, rear), line, side_drag
        self.radius = 0.5e-3 * car.wheel_diameter_mm
        self.axle_kg = 0.5 * car.rotational_kg
        self.rest_kg = car.loaded_kg - cartridge.gas_kg
        self.car_kg = car.mass_g * 1e-3
        self.pressure = 0.5 * air_density
        self.supply = getattr(cartridge, "at", None) or (lambda t, gas: cartridge(gas)[:2])

    def mass_and_thrust(self, t, state):
        return self.rest_kg + state[6], self.supply(t, state[6])[1]

    def loads(self, x, theta, v):
        """(line pull on the rear guide, on the front guide, drag of the guides)."""
        rear = front = rub = 0.0
        if self.line is not None and self.chassis is not None:
            rise, back = self.chassis.guide_rise_mm * 1e-3, self.chassis.rear_guide_behind_mm * 1e-3
            ahead = self.line.guide_spacing_m - back
            rear, front = self.line.pull(x, rise + theta * back, rise - theta * ahead)
            rub = self.line.friction * (abs(rear) + abs(front))
        if self.side_drag is not None:
            rub += self.side_drag(x)
        return rear, front, rub if v > 0 else 0.0

    def solve(self, t, y, mode):
        """Accelerations and contact forces in one contact state."""
        x, v, *rims, theta, rate, gas = y
        rolls, slips = mode.rolls, mode.slips
        v = max(v, 0.0)
        flow, thrust = self.supply(t, gas)
        mass = self.rest_kg + gas
        r, axle = self.radius, self.axle_kg
        q = self.pressure * v * v
        drag = q * self.car.drag_area_m2
        pull_r, pull_f, rub = self.loads(x, theta, v)
        rows = [law.terms(max(rim, 0.0)) if law else (0.0, 0.0) for law, rim in zip(self.laws, rims)]
        (c_f, q_f), (c_r, q_r) = rows
        push = thrust - drag - self.car.resistance_n - rub
        body = self.chassis
        if body is None:
            load = 0.5 * (mass * GRAVITY + pull_r + pull_f)
            n0, n1, m0, m1 = load, 0.0, load, 0.0       # N_f = n0 + n1 a, N_r = m0 + m1 a
        else:
            beta = math.radians(body.thrust_up_deg) - theta
            along, up = thrust * math.cos(beta), thrust * math.sin(beta)
            push += along - thrust
            behind, height, inertia = body.balance(self.car_kg, mass - self.car_kg, r)
            lift_f, lift_r = q * body.lift_area_front_cm2 * 1e-4, q * body.lift_area_rear_cm2 * 1e-4
            down = mass * GRAVITY - lift_f - lift_r + pull_r + pull_f - up
            base, back = body.wheelbase_mm * 1e-3, body.rear_guide_behind_mm * 1e-3
            ahead = (self.line.guide_spacing_m - back) if self.line else 0.0
            tilt = math.radians(body.thrust_up_deg)
            # Nose-down moment about the front axle, without weight, inertia and wheels.
            moment = (thrust * ((body.thrust_height_mm * 1e-3 - r) * math.cos(tilt)
                                + body.cartridge_behind_mm * 1e-3 * math.sin(tilt))
                      - drag * (body.drag_height_mm * 1e-3 - r) - rub * (body.guide_height_mm * 1e-3 - r)
                      + base * lift_r * math.cos(theta) - back * pull_r + ahead * pull_f)
            if mode.airborne:
                return self._airborne(mass, behind, height, inertia, theta, rate, push, down, moment, rows, rims,
                                      mode, flow, rub, pull_r + pull_f)
            known = mass * GRAVITY * behind - moment - r * (q_f + q_r) - r * c_f * down
            m0, m1 = known / (base + r * (c_r - c_f)), mass * height / (base + r * (c_r - c_f))
            n0, n1 = down - m0, -m1
        known, factor = 0.0, mass
        forces = []
        for (c, constant), a0, a1, roll, slip in zip(rows, (n0, m0), (n1, m1), rolls, slips):
            if roll:
                f0, f1 = c * a0 + constant, axle + c * a1
            else:
                f0, f1 = slip * self.grip[1] * a0, slip * self.grip[1] * a1
            known += f0
            factor += f1
            forces.append((f0, f1))
        a = (push - known) / factor
        if v <= 0.0 and a < 0.0:
            a = 0.0
        loads = (n0 + n1 * a, m0 + m1 * a)
        track = [f0 + f1 * a for f0, f1 in forces]
        return _Instant(a, self.spin(a, rolls, track, rows, loads, rims), 0.0, flow, loads, track, rub, rows, pull_r + pull_f)

    def _airborne(self, mass, behind, height, inertia, theta, rate, push, down, moment, rows, rims, mode, flow, rub, pull):
        reach = behind * math.cos(theta) - height * math.sin(theta)
        rise = behind * math.sin(theta) + height * math.cos(theta)
        (c_f, q_f), (_, q_r) = rows
        n0, n1 = down - mass * rise * rate * rate, mass * reach      # N_f = n0 + n1 theta''
        if mode.front_rolls:
            f0, fa, f1 = c_f * n0 + q_f, self.axle_kg, c_f * n1
        else:
            grip = mode.front_slip * self.grip[1]
            f0, fa, f1 = grip * n0, 0.0, grip * n1
        m11, m12 = mass + fa, mass * rise + f1
        m21, m22 = mass * rise, inertia + mass * (rise ** 2 + reach ** 2) - self.radius * c_f * n1
        r1 = push - f0 - mass * reach * rate * rate
        r2 = moment - mass * GRAVITY * reach + self.radius * (c_f * n0 + q_f + q_r)
        det = m11 * m22 - m12 * m21
        a, turn = (r1 * m22 - m12 * r2) / det, (m11 * r2 - m21 * r1) / det
        loads = (n0 + n1 * turn, 0.0)
        track = [f0 + fa * a + f1 * turn, 0.0]
        return _Instant(a, self.spin(a, mode.rolls, track, rows, loads, rims), turn, flow, loads, track, rub, rows, pull)

    def spin(self, a, rolls, track, rows, loads, rims):
        """ds_i/dt; a wheel at rest stays there until the track overcomes its own resistance."""
        rates = []
        for roll, force, (c, constant), load, rim in zip(rolls, track, rows, loads, rims):
            rate = a if roll else (force - c * load - constant) / self.axle_kg
            rates.append(0.0 if rim <= 0.0 and rate < 0.0 else rate)
        return rates


def race(car, cartridge, chassis=None, grip=None, front=None, rear=None, line=None, side_drag=None,
         track_m=20.0, air_density=1.22, step=1e-3, rtol=1e-9, atol=1e-11, samples=2400):
    """Race the planar car.

    grip        (static, sliding) friction of wheel on track; None never slides
    front, rear resistance laws of the axles, on top of the car's constant force
    line        tether.Line pulling on the guides in the vertical plane; needs a chassis
    side_drag   drag of the sideways motion (N) as a function of x, from lateral.weave
    """
    if grip is not None and car.rotational_kg <= 0:
        raise ValueError("Wheel slip needs wheels with inertia.")
    if (line is not None and chassis is None) or (chassis is not None and chassis.guide_rise_mm and line is None):
        raise ValueError("The line and the chassis that it pulls on go together.")
    eq = _Equations(car, cartridge, chassis, grip, front, rear, line, side_drag, air_density)
    y = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, cartridge.gas_kg])
    t, mode, segments = 0.0, _Contact(), []

    def rates(time, state):
        now = eq.solve(time, state, mode)
        return [max(state[1], 0.0), now.a, *now.spin, state[5], now.turn, -now.flow]

    def finish(_, state):
        return state[0] - track_m
    finish.terminal, finish.direction = True, 1

    def watch(kind, axle=0):
        def margin(time, state):
            if kind == "grips":
                now = eq.solve(time, state, mode)
                return grip[0] * now.loads[axle] - abs(now.track[axle])
            if kind == "slides":
                return mode.slips[axle] * (state[1] - state[2 + axle])
            if kind == "stands":
                return eq.solve(time, state, mode).loads[axle]
            return state[4]                     # "flies"
        margin.terminal, margin.direction = True, -1
        return margin

    def front_leaves():
        raise ValueError(f"The front axle leaves the track at {t:.3f} s: this model only lets the rear axle rise. mechanics/body.py lets both.")

    def lift(contact):
        if grip is None:
            raise ValueError(f"The rear axle leaves the track at {t:.3f} s: a wheel without load needs a grip limit.")
        return contact._replace(rear_rolls=False, airborne=True)

    def settle(contact):
        """The contact that the forces allow at this instant."""
        for _ in range(4):
            now = eq.solve(t + AHEAD, y, contact)
            if now.loads[0] < 0.0:
                front_leaves()
            if chassis is not None and not contact.airborne and now.loads[1] < -EDGE:
                contact = lift(contact)
                continue
            over = [k for k in (0, 1) if grip is not None and contact.rolls[k]
                    and abs(now.track[k]) > grip[0] * now.loads[k] + EDGE]
            if not over:
                break
            for axle in over:
                contact = contact.slide(axle, math.copysign(1.0, now.track[axle]))
        return contact

    mode = settle(mode)
    for _ in range(400):
        kinds = []
        if grip is not None:
            kinds += [("grips" if mode.rolls[k] else "slides", k) for k in (0, 1) if not (mode.airborne and k)]
        if chassis is not None:
            kinds += [("stands", 0), ("flies" if mode.airborne else "stands", 1)]     # the front whatever its wheels do, and with no grip limit too
        solution = solve_ivp(rates, (t, 10.0), y, method="DOP853", events=[finish, *(watch(*kind) for kind in kinds)],
                             dense_output=True, max_step=step, rtol=rtol, atol=atol)
        segments.append((t, float(solution.t[-1]), solution.sol, mode))
        t, y = float(solution.t[-1]), solution.y[:, -1].copy()
        if len(solution.t_events[0]):
            break
        if solution.status == 0:
            raise ValueError(f"{car.name} does not reach {track_m:g} m.")
        ended, axle = next(kind for kind, times in zip(kinds, solution.t_events[1:]) if len(times))
        if ended == "grips":
            mode = mode.slide(axle, math.copysign(1.0, eq.solve(t + AHEAD, y, mode).track[axle]))
        elif ended == "slides":
            for k in (0, 1):        # equal axles catch up together
                if k == axle or (not mode.rolls[k] and not (mode.airborne and k) and abs(y[1] - y[2 + k]) < 1e-9):
                    y[2 + k], mode = y[1], mode.roll(k)
        elif ended == "stands" and axle == 0:
            front_leaves()
        elif ended == "stands":
            mode = lift(mode)
        else:
            mass = eq.rest_kg + y[6]
            height = chassis.balance(eq.car_kg, mass - eq.car_kg, eq.radius)[1]
            y[1] += mass * height * y[5] / (mass + (eq.axle_kg if mode.front_rolls else 0.0))
            if mode.front_rolls:
                y[2] = y[1]
            y[4] = y[5] = 0.0
            mode = mode._replace(airborne=False, rear_slip=1.0 if y[1] >= y[3] else -1.0)
        mode = settle(mode)
    else:
        raise ValueError("Too many contact changes.")

    grid = np.linspace(0.0, t, samples)
    columns, extra = [], []
    index = 0
    for moment in grid:
        while index < len(segments) - 1 and moment > segments[index][1]:
            index += 1
        state = segments[index][2](moment)
        now = eq.solve(moment, state, segments[index][3])
        rolling = sum(c * load + constant for (c, constant), load in zip(now.rows, now.loads))
        columns.append(state)
        extra.append((*eq.mass_and_thrust(moment, state), *now.loads, *now.track,
                      rolling + now.rub + car.resistance_n, now.pull))
    columns, extra = np.array(columns).T, np.array(extra).T
    return PlanarRun(t, float(y[1]), grid, columns[0], columns[1], columns[2], columns[3], columns[4], *extra,
                     [(start, *contact[:3]) for start, _, _, contact in segments])
