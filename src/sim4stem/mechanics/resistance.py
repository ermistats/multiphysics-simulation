# © 2026 Ermis Tatsis. All rights reserved.
"""Where running resistance comes from: bearings, wheel air drag, the contact with the track.

Every law answers terms(v) = (c, q): the force at the rim of one axle (two wheels) that
carries the load N is c N + q, so the planar vehicle can solve for the axle loads exactly.

    plain bush      M = mu(w) N d/2,  mu(w) = mu_run + (mu_start - mu_run) exp(-(w d / 2 u_s)^2)
    ball bearing    M = M0 + mu N d/2,  mu = 0.0015                                  [ZKL]
                    M0 = f0 (nu n)^(2/3) d_m^3 1e-7 N mm,  nu n >= 2000 mm2/s rpm    [ZKL, exponent]
                    M0 = f0 160 d_m^3 1e-7 N mm,           nu n <  2000              [Stammler 2018, eq. 1]
    tested wheel    M = I (pi/30) (n + 700)^2 / 95000: a published spin-down of a wheel on
                    hybrid ceramic bearings, n(t) = 95000/(t + 8.5) - 700 rpm        [portfolio]
    wheel windage   M = 1.94 rho sqrt(nu) w^1.5 R^4: both faces of a smooth disc, laminar [von Karman]
    hard wheel      Hertz line contact a = sqrt(4 P r / (pi E*)) with a hysteresis loss alpha:
                    C_rr = 2 a alpha / (3 pi r)
    toe             a wheel that points delta away from its path slides sideways at v sin(delta):
                    c = mu sin(delta), less below the creep limit delta_c
    joint in the    a wheel of radius r climbs a step h in tau = sqrt(2 r h)/v. The sprung mass m on
    track           the contact/axle stiffness k keeps the energy E = k |I|^2 / 2 with
                    I = (v^2/r) int_0^tau t exp(i w t) dt,  w^2 = k/m:
                    slow -> m v^2 h / r (rigid wheel), fast -> k h^2 / 2 (the wheel is squeezed)

d is the bearing bore, d_m its mean diameter, n the speed in rpm, P the load per metre width.
Palmgren's M0 was made for larger bearings; for these small ones it is an extrapolation.
Sources and which numbers are published or assumed: docs/ideas/mechanics.md.
"""

from dataclasses import dataclass
import cmath
import math

RPM = 30 / math.pi
AIR_VISCOSITY = 1.5e-5      # m2/s at 18-20 C


@dataclass(frozen=True)
class PlainBush:
    running: float = 0.15
    starting: float = 0.20
    bore_mm: float = 3.0
    wheel_diameter_mm: float = 28.24
    stribeck_speed: float = 0.01    # m/s of sliding at the shaft

    def terms(self, speed):
        ratio = self.bore_mm / self.wheel_diameter_mm
        mu = self.running + (self.starting - self.running) * math.exp(-(speed * ratio / self.stribeck_speed) ** 2)
        return mu * ratio, 0.0


@dataclass(frozen=True)
class BallBearing:
    viscosity_mm2_s: float = 15.0   # of the oil, or of the grease's base oil, at running temperature
    bore_mm: float = 3.0
    outer_mm: float = 7.0
    per_wheel: int = 1
    f0: float = 1.1
    friction: float = 0.0015
    wheel_diameter_mm: float = 28.24

    def idle_torque(self, rpm):
        """M0 of one bearing (N m)."""
        mean = 0.5 * (self.bore_mm + self.outer_mm)
        flow = self.viscosity_mm2_s * abs(rpm)
        return self.f0 * (flow ** (2 / 3) if flow >= 2000 else 160.0) * mean ** 3 * 1e-10

    def terms(self, speed):
        radius = 0.5e-3 * self.wheel_diameter_mm
        return (self.friction * self.bore_mm / self.wheel_diameter_mm,
                2 * self.per_wheel * self.idle_torque(speed / radius * RPM) / radius)


@dataclass(frozen=True)
class TestedWheel:
    """The published spin-down, bearing and wheel windage together. `factor` scales its torque:
    a wheel that takes 1/factor of the time to stop on the same rig."""

    __test__ = False        # not a test class, whatever pytest reads from the name
    factor: float = 1.0
    inertia_kg_m2: float = 402.583e-9
    wheel_diameter_mm: float = 28.4

    def torque(self, rpm):
        return self.factor * self.inertia_kg_m2 / RPM * (rpm + 700) ** 2 / 95000

    def terms(self, speed):
        radius = 0.5e-3 * self.wheel_diameter_mm
        return 0.0, 2 * self.torque(speed / radius * RPM) / radius


@dataclass(frozen=True)
class Windage:
    wheel_diameter_mm: float = 28.24
    air_density: float = 1.22

    def torque(self, omega):
        return 1.94 * self.air_density * math.sqrt(AIR_VISCOSITY) * omega ** 1.5 * (0.5e-3 * self.wheel_diameter_mm) ** 4

    def terms(self, speed):
        radius = 0.5e-3 * self.wheel_diameter_mm
        return 0.0, 2 * self.torque(max(speed, 0.0) / radius) / radius


@dataclass(frozen=True)
class HardWheel:
    """Hysteresis of the contact, with the coefficient taken at the given load per wheel."""

    modulus_pa: float = 2.0e9       # E* of the softer body, E / (1 - nu^2)
    loss: float = 0.1               # share of the elastic energy lost per pass
    width_mm: float = 3.0
    load_n: float = 0.19
    wheel_diameter_mm: float = 28.24

    @property
    def half_width_m(self):
        return math.sqrt(4 * self.load_n / (self.width_mm * 1e-3) * 0.5e-3 * self.wheel_diameter_mm
                         / (math.pi * self.modulus_pa))

    @property
    def coefficient(self):
        return 2 * self.half_width_m * self.loss / (3 * math.pi * 0.5e-3 * self.wheel_diameter_mm)

    def terms(self, speed):
        return self.coefficient, 0.0


@dataclass(frozen=True)
class Toe:
    angle_deg: float = 0.5
    friction: float = 0.3
    creep_limit_rad: float = 1e-3

    def terms(self, speed):
        slope = math.sin(math.radians(abs(self.angle_deg)))
        return self.friction * slope * slope / math.hypot(slope, self.creep_limit_rad), 0.0


@dataclass(frozen=True)
class TrackJoints:
    step_mm: float = 0.2
    spacing_m: float = 2.0
    stiffness_n_m: float = 5e5
    sprung_kg: float = 0.035        # share of the car that one axle must lift
    wheel_diameter_mm: float = 28.24

    def energy(self, speed):
        """Energy one axle takes out of the forward motion at one joint (J)."""
        if speed <= 0:
            return 0.0
        radius, step = 0.5e-3 * self.wheel_diameter_mm, self.step_mm * 1e-3
        climb = math.sqrt(2 * radius * step) / speed
        phase = math.sqrt(self.stiffness_n_m / self.sprung_kg) * climb
        if phase < 1e-3:
            share = 1.0
        else:       # |int_0^1 2 s exp(i phase s) ds|, 1 for a sudden step
            share = abs(2 * (cmath.exp(1j * phase) * (1 - 1j * phase) - 1) / phase ** 2)
        return 0.5 * self.stiffness_n_m * (step * share) ** 2

    def terms(self, speed):
        return 0.0, self.energy(speed) / self.spacing_m


@dataclass(frozen=True)
class Measured:
    """Total resistance of the car found by a coast test, F = c0 + c1 v + c2 v^2, on two axles."""

    c0: float = 0.0
    c1: float = 0.0
    c2: float = 0.0

    def terms(self, speed):
        return 0.0, 0.5 * (self.c0 + self.c1 * speed + self.c2 * speed * speed)


@dataclass(frozen=True)
class Together:
    """Several laws on the same axle."""

    parts: tuple = ()

    def terms(self, speed):
        rows = [part.terms(speed) for part in self.parts]
        return sum(row[0] for row in rows), sum(row[1] for row in rows)
