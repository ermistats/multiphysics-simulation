# © 2026 Ermis Tatsis. All rights reserved.
"""The car as one rigid body in space: every motion and every contact in one system of equations.

State, 17 numbers: centre of mass (x forward, y left, z up) and its velocity, roll, pitch (nose down)
and yaw (nose left), the three body rates, the rim speed of each of the four wheels, and the gas left.

    m dv/dt      = sum F
    J dw/dt      = sum M - w x (J w + H),            H = sum of the wheels' own spin, along the axles
    m_w ds/dt    = - F_along - rolling loss          for the rim speed s of each wheel, m_w = I / r^2

Contact of each wheel with the track, from its own hub's motion:

    N            = k d max(0, 1 + b dd/dt)           d: how far the wheel is pressed in (Hunt & Crossley)
    (F_along, F_across) = - mu(|u|) N u / sqrt(|u|^2 + e^2),    u = (v_along - s, v_across)
    mu(|u|)      = mu_slide + (mu_stick - mu_slide) exp(-(|u| / 0.05)^2)

so spinning a wheel up and steering with it share one friction, wheels lift and land by themselves, and the
load moves between left and right. A force along the wheel reaches the body at the hub, because its moment
about the axle goes into the wheel's spin.

vehicle.py (planar, hard contact) and lateral.py (sideways, after the race) are the checks: this model has to
give their answers where they apply. Left out: bending of the car and axles, and the centre of mass moving
inside the car as the gas leaves (its place is updated, its speed of 0.01 m/s is not counted).
"""

from dataclasses import dataclass
import math

import numpy as np
from scipy.integrate import solve_ivp

from ..dynamics.trajectory import GRAVITY
from .lateral import Alignment
from .vehicle import Chassis

STICK_SPEED = 0.05      # m/s, over which friction falls from sticking to sliding (assumed)
# Steps for the solver's slopes, one per state. The library's own choice grows without limit for a state
# that changes nothing, such as the rim speed of a wheel in the air.
NUDGE = np.array([1e-5, 1e-7, 1e-9, 1e-5, 1e-6, 1e-7, 1e-8, 1e-8, 1e-7, 1e-5, 1e-5, 1e-5, 1e-5, 1e-5, 1e-5, 1e-5, 1e-9])


@dataclass(frozen=True)
class Contact:
    """Assumed properties of wheel and track, except where the finish time does not depend on them."""

    stiffness_n_m: float = 1e5      # per wheel; the time does not depend on it (tests/test_body.py)
    damping_ratio: float = 0.4      # of a quarter of the car on one wheel, about its resting load
    creep: float = 1e-3             # slip, as a share of the speed, over which friction builds up
    creep_speed: float = 2e-3       # m/s, the same at rest


@dataclass(frozen=True)
class Shape:
    """What the planar chassis does not know. Assumed; a 3D model gives the first four (geometry/car.py), ours is in models/car.py."""

    front_track_mm: float = 54.0    # between the middles of the left and right wheels
    rear_track_mm: float = 51.5
    roll_gyration_mm: float = 16.0  # both of the car without its cartridge, like the pitch gyration of the Chassis
    yaw_gyration_mm: float = 55.0
    # Of a car whose nose points off its path (cfd/yaw.py). Forces are along the path and across it. All of them, the
    # angle and the speed too, belong to one point of the car: when it turns, every station has a path of its own.
    yaw_about_mm: float | None = None   # that point, behind the front axle; None: the centre of mass
    side_area_cm2: float = 0.0      # aerodynamic side force per radian of yaw, over q; positive to the side the nose is on
    side_height_mm: float | None = None     # where it acts, above the track; None: at the height of the drag
    yaw_volume_cm3: float = 0.0     # aerodynamic yaw moment per radian of yaw, over q; positive turns it further
    yaw_damping_cm4: float = 0.0    # aerodynamic moment against turning at the rate r, over q r / speed
    turn_side_cm3: float = 0.0      # aerodynamic side force of turning at the rate r, over q r / speed; positive to the inside
    yaw_drag: float = 0.0           # drag area grows as 1 + yaw_drag * angle^2 (rad)

    @property
    def without_air(self):
        """The same car in air that only drags."""
        return Shape(self.front_track_mm, self.rear_track_mm, self.roll_gyration_mm, self.yaw_gyration_mm)


@dataclass
class BodyRun:
    finish_time: float
    finish_speed: float
    t: np.ndarray
    x: np.ndarray
    y: np.ndarray               # m, centre of mass to the left of the line
    z: np.ndarray
    velocity: np.ndarray        # [3, n]
    roll: np.ndarray            # rad
    pitch: np.ndarray           # rad, nose down
    yaw: np.ndarray             # rad, nose left
    rims: np.ndarray            # m/s [4, n]: front left, front right, rear left, rear right
    loads: np.ndarray           # N [4, n]
    along: np.ndarray           # N [4, n], friction along each wheel
    across: np.ndarray          # N [4, n]
    guides: np.ndarray          # N [2, n]: rear and front guide, whole pull of the line
    thrust: np.ndarray
    ledger: dict                # J, what became of the thrust's work up to the line

    @property
    def lifted_time(self):
        """Seconds with both rear wheels off the track."""
        up = (self.loads[2:] <= 0).all(axis=0)
        return float(np.trapezoid(up.astype(float), self.t))


class _Body:
    def __init__(self, car, cartridge, chassis, shape, grip, front, rear, line, alignment, contact, air_density, gyro, straight):
        self.straight = straight
        self.car, self.chassis, self.shape, self.line = car, chassis, shape, line
        self.stick, self.slide = grip
        self.radius = 0.5e-3 * car.wheel_diameter_mm
        self.wheel_kg = 0.25 * car.rotational_kg
        self.rest_kg = car.loaded_kg - cartridge.gas_kg
        self.body_kg = car.mass_g * 1e-3
        self.half_rho = 0.5 * air_density
        self.supply = getattr(cartridge, "at", None) or (lambda t, gas: cartridge(gas)[:2])
        self.k = contact.stiffness_n_m
        quarter = car.loaded_kg / 4     # b = c / (k d) at rest, c = 2 zeta sqrt(k m); no force jumps at touch-down
        self.b = 2 * contact.damping_ratio * math.sqrt(self.k * quarter) / (quarter * GRAVITY)
        self.creep, self.creep_speed = contact.creep, contact.creep_speed
        half = (0.5e-3 * shape.front_track_mm, 0.5e-3 * shape.rear_track_mm)
        toes = (math.radians(alignment.front_toe_deg), math.radians(alignment.rear_toe_deg))
        # (behind the front axle, to the left, toe, law) of each wheel
        base = 1e-3 * chassis.wheelbase_mm
        self.wheels = [(0.0, half[0], toes[0], front), (0.0, -half[0], toes[0], front),
                       (base, half[1], toes[1], rear), (base, -half[1], toes[1], rear)]
        up, side = math.radians(chassis.thrust_up_deg), math.radians(alignment.thrust_side_deg)
        self.push = (math.cos(up) * math.cos(side), math.cos(up) * math.sin(side), math.sin(up))
        self.offset, self.side = 1e-3 * alignment.thrust_offset_mm, side
        self.gyro = gyro

    def balance(self, gas):
        """(mass, centre of mass behind the front axle, above the axles, roll / pitch / yaw inertia)."""
        mass = self.rest_kg + gas
        chassis, both = self.chassis, self.body_kg * (mass - self.body_kg) / mass         # two bodies about their common centre
        behind, height, pitch = chassis.balance(self.body_kg, mass - self.body_kg, self.radius)
        roll = self.body_kg * self.shape.roll_gyration_mm ** 2 + both * (chassis.thrust_height_mm - chassis.body_com_height_mm) ** 2
        yaw = self.body_kg * self.shape.yaw_gyration_mm ** 2 + both * (chassis.cartridge_behind_mm - chassis.body_com_behind_mm) ** 2
        return mass, behind, height, (1e-6 * roll, pitch, 1e-6 * yaw)

    def friction(self, speed):
        return self.slide + (self.stick - self.slide) * math.exp(-(speed / STICK_SPEED) ** 2)

    def solve(self, t, y, full=False):
        px, py, pz, vx, vy, vz, phi, theta, psi, p, q, r = y[:12]
        rims, gas = y[12:16], y[16]
        flow, thrust = self.supply(t, gas)
        mass, behind, height, (jx, jy, jz) = self.balance(gas)
        cf, sf, ct, st, cp, sp = math.cos(phi), math.sin(phi), math.cos(theta), math.sin(theta), math.cos(psi), math.sin(psi)
        # Body to world: yaw, then pitch, then roll.
        r00, r01, r02 = cp * ct, cp * st * sf - sp * cf, cp * st * cf + sp * sf
        r10, r11, r12 = sp * ct, sp * st * sf + cp * cf, sp * st * cf - cp * sf
        r20, r21, r22 = -st, ct * sf, ct * cf
        wx, wy, wz = r00 * p + r01 * q + r02 * r, r10 * p + r11 * q + r12 * r, r20 * p + r21 * q + r22 * r
        force = [0.0, 0.0, -mass * GRAVITY]
        moment = [0.0, 0.0, 0.0]            # about the centre of mass, world axes

        def add(point, f):
            force[0] += f[0]
            force[1] += f[1]
            force[2] += f[2]
            moment[0] += point[1] * f[2] - point[2] * f[1]
            moment[1] += point[2] * f[0] - point[0] * f[2]
            moment[2] += point[0] * f[1] - point[1] * f[0]

        def out(a, b, c):
            return (r00 * a + r01 * b + r02 * c, r10 * a + r11 * b + r12 * c, r20 * a + r21 * b + r22 * c)

        moving = math.tanh(vx / 1e-2)
        rates, loads, alongs, acrosses = [], [], [], []
        lost_slip = lost_roll = lost_damp = stored = spin = drag_back = 0.0
        m_w, radius, creep2 = self.wheel_kg, self.radius, (self.creep * vx) ** 2 + self.creep_speed ** 2
        for (station, left, toe, law), rim in zip(self.wheels, rims):
            hub = out(behind - station, left, -height)
            hx, hy, hz = vx + wy * hub[2] - wz * hub[1], vy + wz * hub[0] - wx * hub[2], vz + wx * hub[1] - wy * hub[0]
            pressed = radius - (pz + hub[2])
            load = self.k * pressed * max(1.0 - self.b * hz, 0.0) if pressed > 0 else 0.0
            ca, sa = math.cos(psi + toe), math.sin(psi + toe)
            u_l, u_t = hx * ca + hy * sa - rim, hy * ca - hx * sa + radius * wx
            speed2 = u_l * u_l + u_t * u_t
            grip = self.friction(math.sqrt(speed2)) * load / math.sqrt(speed2 + creep2)
            f_l, f_t = -grip * u_l, -grip * u_t
            add(hub, (f_l * ca, f_l * sa, 0.0))
            add((hub[0], hub[1], hub[2] - radius), (-f_t * sa, f_t * ca, load))
            turning = math.tanh(rim / 1e-2)
            c, constant = law.terms(max(rim, 0.0)) if law else (0.0, 0.0)
            loss = (c * load + 0.5 * constant) * turning
            drag_back += loss * radius
            rates.append((-f_l - loss) / m_w if m_w > 0 else 0.0)
            spin += m_w * radius * rim
            if full:
                loads.append(load), alongs.append(f_l), acrosses.append(f_t)
                lost_slip += grip * speed2
                lost_roll += loss * rim
                lost_damp += (max(self.k * pressed, 0.0) - load) * hz
                stored += 0.5 * self.k * pressed * pressed if pressed > 0 else 0.0

        chassis, shape = self.chassis, self.shape
        off = 0.0 if shape.yaw_about_mm is None else behind - 1e-3 * shape.yaw_about_mm
        ux, uy = vx - wz * off * sp, vy + wz * off * cp         # of the point that the air's coefficients belong to
        q_air, speed = self.half_rho * (ux * ux + uy * uy), math.hypot(ux, uy)
        slant = psi - math.atan2(uy, ux) if ux > 0.1 else 0.0
        air = (0.0, 0.0)
        if speed > 0:
            pull = q_air * self.car.drag_area_m2 * (1 + shape.yaw_drag * slant * slant)
            sideways = q_air * (1e-4 * shape.side_area_cm2 * slant + 1e-6 * shape.turn_side_cm3 * wz / speed)
            along, across = (-pull * ux / speed, -pull * uy / speed), (-sideways * uy / speed, sideways * ux / speed)
            air = (along[0] + across[0], along[1] + across[1])
            above = chassis.drag_height_mm if shape.side_height_mm is None else shape.side_height_mm
            add(out(0.0, 0.0, 1e-3 * chassis.drag_height_mm - radius - height), (*along, 0.0))
            add(out(0.0, 0.0, 1e-3 * above - radius - height), (*across, 0.0))
            moment[2] += q_air * (1e-6 * shape.yaw_volume_cm3 * slant - 1e-8 * shape.yaw_damping_cm4 * wz / speed)
            moment[2] += off * (sideways * math.cos(slant) + pull * math.sin(slant))    # the force across the car, ahead of the centre of mass
            add(out(behind, 0.0, -height), (0.0, 0.0, q_air * 1e-4 * chassis.lift_area_front_cm2))
            add(out(behind - 1e-3 * chassis.wheelbase_mm, 0.0, -height), (0.0, 0.0, q_air * 1e-4 * chassis.lift_area_rear_cm2))
        back = behind - 1e-3 * chassis.cartridge_behind_mm
        jet = out(*(thrust * k for k in self.push))
        add(out(back, self.offset + back * math.tan(self.side), 1e-3 * chassis.thrust_height_mm - radius - height), jet)
        add(out(0.0, 0.0, -height), (-self.car.resistance_n * moving, 0.0, 0.0))
        rub, pulls = 0.0, (0.0, 0.0)
        if self.line is not None:
            guide = 1e-3 * chassis.guide_height_mm
            at = behind - 1e-3 * chassis.rear_guide_behind_mm
            rear, front = (out(place, 0.0, guide - radius - height) for place in (at, at + self.line.guide_spacing_m))
            rise = 1e-3 * chassis.guide_rise_mm - guide + pz
            side_r, side_f = self.line.pull(px, py + rear[1], py + front[1])
            lift_r, lift_f = self.line.pull(px, rise + rear[2], rise + front[2])
            pulls = (math.hypot(side_r, lift_r), math.hypot(side_f, lift_f))
            for point, whole, across, down in ((rear, pulls[0], side_r, lift_r), (front, pulls[1], side_f, lift_f)):
                add(point, (-self.line.friction * whole * moving, -across, -down))
                rub += self.line.friction * whole * moving

        # Moments into body axes; the bearings pass their loss on as a nose-down moment.
        mx = r00 * moment[0] + r10 * moment[1] + r20 * moment[2]
        my = r01 * moment[0] + r11 * moment[1] + r21 * moment[2] + drag_back
        mz = r02 * moment[0] + r12 * moment[1] + r22 * moment[2]
        h = jy * q + (spin if self.gyro else 0.0)
        dp = (mx - (q * jz * r - r * h)) / jx
        dq = (my - (r * jx * p - p * jz * r)) / jy
        dr = (mz - (p * h - q * jx * p)) / jz
        lean = q * sf + r * cf
        d = [vx, vy, vz, force[0] / mass, force[1] / mass, force[2] / mass,
             p + lean * st / ct, q * cf - r * sf, lean / ct, dp, dq, dr, *rates, -flow]
        if self.straight:
            d[1] = d[4] = d[6] = d[8] = d[9] = d[11] = 0.0
        if not full:
            return d
        turn = jet[0] * vx + jet[1] * vy + jet[2] * vz      # and the moment of the thrust on the body's rotation
        arm = out(back, self.offset + back * math.tan(self.side), 1e-3 * chassis.thrust_height_mm - radius - height)
        turn += wx * (arm[1] * jet[2] - arm[2] * jet[1]) + wy * (arm[2] * jet[0] - arm[0] * jet[2]) + wz * (arm[0] * jet[1] - arm[1] * jet[0])
        motion = 0.5 * mass * (vx * vx + vy * vy + vz * vz)
        inside = 0.5 * (jx * p * p + jy * q * q + jz * r * r)
        wheels = 0.5 * m_w * sum(s * s for s in rims)
        return d, loads, alongs, acrosses, pulls, thrust, (turn, -(air[0] * vx + air[1] * vy), lost_slip, lost_roll,
                                                           self.car.resistance_n * moving * vx + rub * vx, lost_damp,
                                                           0.5 * flow * (vx * vx + vy * vy + vz * vz)), \
            (motion, inside, wheels, mass * GRAVITY * pz + stored)


def race(car, cartridge, chassis=Chassis(), shape=Shape(), grip=(0.36, 0.30), front=None, rear=None, line=None,
         alignment=Alignment(), contact=Contact(), track_m=20.0, air_density=1.22, gyro=True, straight=False, samples=4000,
         rtol=1e-6, max_step=1e-3):
    """Race the whole body. grip = (sticking, sliding) friction; front and rear are resistance laws of an axle.

    `straight` allows no sway, yaw or roll. Without it a perfectly straight car does not stay so: while the
    rear wheels carry nothing, any disturbance grows, and a car without a line turns round.
    """
    body = _Body(car, cartridge, chassis, shape, grip, front, rear, line, alignment, contact, air_density, gyro, straight)
    mass, _, height, _ = body.balance(cartridge.gas_kg)
    start = np.zeros(17)
    start[2] = body.radius + height - mass * GRAVITY / 4 / body.k
    start[8] = math.radians(alignment.start_heading_deg)
    start[16] = cartridge.gas_kg

    def finish(_, y):
        return y[0] - track_m
    finish.terminal, finish.direction = True, 1
    atol = np.array([1e-7, 1e-7, 1e-9, 1e-6, 1e-6, 1e-6, 1e-7, 1e-7, 1e-7, 1e-5, 1e-5, 1e-5, 1e-6, 1e-6, 1e-6, 1e-6, 1e-10])

    def slopes(t, y):
        here = np.array(body.solve(t, y))
        columns = []
        for k, step in enumerate(NUDGE):
            moved = y.copy()
            moved[k] += step
            columns.append((np.array(body.solve(t, moved)) - here) / step)
        return np.array(columns).T
    solution = solve_ivp(body.solve, (0.0, 10.0), start, method="BDF", jac=slopes, events=finish, dense_output=True,
                         max_step=max_step, first_step=1e-6, rtol=rtol, atol=atol)
    if not len(solution.t_events[0]):
        raise ValueError(f"{car.name} does not reach {track_m:g} m.")
    end = float(solution.t_events[0][0])
    grid = np.linspace(0.0, end, samples)
    states = solution.sol(grid)
    rows = [body.solve(t, state, full=True) for t, state in zip(grid, states.T)]
    powers = np.array([row[6] for row in rows]).T
    held = np.array([row[7] for row in rows]).T
    names = ("thrust", "drag", "slip", "rolling", "friction", "bouncing", "gas")
    ledger = {name: float(np.trapezoid(power, grid)) for name, power in zip(names, powers)}
    ledger.update(car=float(held[0][-1]), turning=float(held[1][-1]), wheels=float(held[2][-1]),
                  height_and_springs=float(held[3][-1] - held[3][0]))
    return BodyRun(end, float(math.hypot(states[3, -1], states[4, -1])), grid, states[0], states[1], states[2], states[3:6],
                   *states[6:9], states[12:16], *(np.array([row[k] for row in rows]).T for k in (1, 2, 3, 4)),
                   np.array([row[5] for row in rows]), ledger)
