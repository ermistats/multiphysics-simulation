# © 2026 Ermis Tatsis. All rights reserved.
"""One CO2 cartridge between the isothermal and the adiabatic closure.

Contents of mass m and internal energy U in a rigid volume V, a lumped steel shell, and a hole
that opens in a few milliseconds:

    dm/dt = -w                      w = A(t) G,   A = Cd (pi d^2/4) (1 - exp(-t/tau))
    dU/dt = -w h_out + Q            thrust F = A (F/A)                     (G, F/A: outlet.py)
    dTs/dt = -Q / (m_s c_s)         Q = K (Ts - T), or boiling: min(Cooper, Zuber) x wetted area
    dm_v/dt = m (x_eq - x) / t_b - w x_out           vapour appears with a delay t_b, so the pressure
                                                     first dips below saturation
    dm_c/dt = rho_v S u_b a_b (1 - a_b) - (vapour drawn from the cap)

K -> infinity with an infinitely heavy shell is the paper's isothermal reservoir (hem.py); K = 0 is
the website's adiabatic one (blowdown.py). Both are tests of this module.

The last equation is where the cartridge's attitude enters. Bubbles rise against the apparent
gravity (the car's acceleration and g) at u_b = 1.53 (sigma g_a (rho_l - rho_v) / rho_l^2)^(1/4) and
collect in a vapour cap of mass m_c; the hole draws from the bubbly liquid below it until that layer
no longer covers the hole. A car accelerates away from its hole, which puts the liquid on the hole.
With `drift` = 0 nothing separates and the outflow has the composition of the contents.

Below the triple point the solid stays behind as dry ice and only the fluid leaves.
Nothing here is fitted to race times.

What rests on what (the four trials of closures.STAND_TRIALS, each fitted alone, give the spreads):

    opening_mm      as flow area, with the discharge coefficient folded in: 1.30 +/- 0.03 mm, computed from the
                    published curve. 0.64 to 0.85 of equilibrium flow through 2 and 4 mm holes (published) makes the
                    real hole wider still, 1.4 to 1.6 mm. The paper photographed 1.005 mm
    opening_s       14 +/- 1 ms, the same fit; it includes the lag of the load cell
    boiling         0.08 to 0.18, the same fit. Needs the shell's area (28 cm2) and film (DRYOUT), both assumed
    area_ratio      FREE. It sets the height of the push and nothing else, and the trials want 1.0 to 3.7
    gas_g, temperature_k, volume_ml     measured or published where they are used; the trials' own are unknown
    boiling_s       published: 0.04 to 2.5 ms in CO2 pipes. Worth 1 ms of race time
    land_mm, drift, PULL_THROUGH, bore_mm       assumed. Worth 3 ms, 12 ms and less
"""

from bisect import bisect_left
import math

import numpy as np
from scipy.integrate import solve_ivp

from . import blowdown as eos_
from .hem import P_ATM
from .outlet import discharge, saturated, single_phase, surface_tension

GRAVITY = 9.81
PULL_THROUGH = 5.0              # hole diameters of depth over which the outflow turns from liquid to vapour (assumed)
DRYOUT = 0.1                    # liquid volume fraction below which the wall is no longer fully wetted (assumed)
FIRST_S, SPACING_S = 1e-4, 1e-3  # first sample and spacing of the stored history


def cooper(superheat_k, reduced_pressure, molar_mass_g):
    """Nucleate boiling heat flux (W/m2), Cooper (1984) with a 1 um rough wall."""
    factor = 55 * reduced_pressure ** 0.12 * (-math.log10(reduced_pressure)) ** -0.55 * molar_mass_g ** -0.5
    return (factor * superheat_k) ** (1 / 0.33)


def zuber(tension, latent, rho_l, rho_v, gravity=GRAVITY):
    """Critical heat flux of pool boiling (W/m2): the vapour then keeps the liquid off the wall."""
    return 0.149 * latent * math.sqrt(rho_v) * (tension * gravity * (rho_l - rho_v)) ** 0.25


def boiling_flux(temperature_k, superheat_k):
    """Heat flux (W/m2) from a wall this much warmer than the boiling CO2."""
    if superheat_k <= 0 or temperature_k >= eos_.TC - 0.1:
        return 0.0
    liquid, vapour = saturated(temperature_k, 0.0), saturated(temperature_k, 1.0)
    return min(cooper(superheat_k, liquid.pressure / eos_.PC, eos_.M_CO2 * 1e3),
               zuber(surface_tension(temperature_k), vapour.enthalpy - liquid.enthalpy,
                     1 / liquid.liquid_volume, 1 / vapour.vapour_volume))


class TransientCartridge:
    """Integrated discharge. Called with the gas left, it answers like IsothermalHEM, so race() takes it.

    The state is richer than the gas mass, but along one discharge the gas mass only falls, so every
    quantity is a function of it: the history is integrated once and looked up by mass. The one place
    where that fails is the first instant (a closed hole has zero flow and would never open), so the
    first 0.1 ms uses its mean flow. The look-up is exact for a cartridge whose discharge does not depend
    on the car; `moving_kg` (the mass it pushes, None on a test stand) sets the acceleration.
    """

    def __init__(self, gas_g=8.038889, volume_ml=10.4, temperature_k=291.15, opening_mm=1.01,
                 discharge_coefficient=0.8, land_mm=0.8, area_ratio=1.0, opening_s=2e-3, flashing=1.0,
                 superheat=True, boiling_s=1.75e-3, conductance_w_k=None, boiling=1.0, shell_g=21.55,
                 shell_area_cm2=28.0, drift=1.0, bore_mm=15.5, moving_kg=None, hole_down_deg=0.0, ambient_pa=P_ATM):
        self.gas_kg, self.volume_m3 = gas_g * 1e-3, volume_ml * 1e-6
        self.temperature_k, self.ambient_pa = temperature_k, ambient_pa
        self.area_m2 = discharge_coefficient * math.pi * (opening_mm * 1e-3) ** 2 / 4
        self.diameter_m = opening_mm * 1e-3
        self.outlet = dict(ambient_pa=ambient_pa, flashing=flashing, land_m=land_mm * 1e-3,
                           diameter_m=self.diameter_m, area_ratio=area_ratio, superheat=superheat)
        self.opening_s, self.boiling_s, self.drift = opening_s, boiling_s, drift
        self.conductance_w_k, self.boiling = conductance_w_k, boiling
        self.shell_j_k, self.shell_area_m2 = shell_g * 1e-3 * eos_.STEEL_CP, shell_area_cm2 * 1e-4
        self.moving_kg = moving_kg
        self.tilt = math.radians(hole_down_deg)
        self.plan_axial = math.pi * (bore_mm * 1e-3) ** 2 / 4       # free surface with the cartridge upright ...
        self.plan_side = bore_mm * 1e-3 * self.volume_m3 / self.plan_axial      # ... and lying down
        self._guess = temperature_k
        self._integrate()

    # --- right-hand side -----------------------------------------------------------------------

    def _apparent_gravity(self, pressure, area, gas):
        """(size, cosine of the angle between it and the direction towards the hole)."""
        along = GRAVITY * math.sin(self.tilt)
        if self.moving_kg:      # thrust per area is 1.07-1.19 times the pressure (HEM, -33 to 18 C); 1.1 is enough here
            along += 1.1 * pressure * area / (self.moving_kg - (self.gas_kg - gas))
        size = math.hypot(along, GRAVITY * math.cos(self.tilt))
        return size, along / size

    def _dip(self, state, quality):
        """Pressure at which the vapour made so far, and the stretched liquid, fill the cartridge."""
        s = saturated(state.T, quality)
        p = s.pressure
        for _ in range(12):
            vapour = quality * s.vapour_volume * (s.pressure / p) ** (1 / s.vapour_k)
            gap = (1 - quality) * s.liquid_volume * (1 + s.liquid_beta * (s.pressure - p)) + vapour - state.v
            slope = -(1 - quality) * s.liquid_volume * s.liquid_beta - vapour / (s.vapour_k * p)
            step = gap / slope
            p = min(max(p - step, 0.5 * p), s.pressure)
            if abs(step) < 1.0:
                break
        return max(p, self.ambient_pa)

    def _at(self, t, y):
        """Rates of the five states, and what flows."""
        gas, energy, heat, vapour, cap = max(y[0], 1e-7), y[1], y[2], max(y[3], 0.0), max(y[4], 0.0)
        state = eos_.vessel_state(gas, energy, self.volume_m3, self._guess)
        self._guess = state.T
        area = self.area_m2 * (-math.expm1(-t / self.opening_s) if self.opening_s > 0 else 1.0)
        wetted, quality, pressure = 0.0, state.x, state.p
        rate_v = rate_c = 0.0
        if state.phase in (eos_.LV, eos_.SLV):
            if self.boiling_s > 0:
                if state.phase == eos_.LV and vapour / gas < quality:
                    pressure = self._dip(state, vapour / gas)
                    quality = vapour / gas
                rate_v = (state.x * gas - vapour) / self.boiling_s
            edge = saturated(state.T, 0.0, pressure)
            rho_l, rho_v = 1 / edge.liquid_volume, 1 / edge.vapour_volume
            size, cosine = self._apparent_gravity(pressure, area, gas)
            v_vapour, v_liquid = quality * gas / rho_v, state.liquid_frac * gas / rho_l
            v_cap = min(cap / rho_v, v_vapour)
            layer = max(v_vapour - v_cap + v_liquid, 1e-15)
            void = (v_vapour - v_cap) / layer
            plan = self.plan_axial * abs(cosine) + self.plan_side * math.sqrt(1 - cosine * cosine)
            # The share of cap vapour in the outflow goes from 0 to 1 while the surface falls past the hole.
            window = PULL_THROUGH * self.diameter_m * plan
            uncovered = 0.5 * (1 - cosine) * (self.volume_m3 - window)
            drawn = min(max(1 - (layer - uncovered) / window, 0.0), 1.0)
            drawn *= drawn * (3 - 2 * drawn)
            mixed = (1 - drawn) * (void * rho_v + (1 - void) * rho_l)
            density = mixed + drawn * rho_v
            leaving = ((1 - drawn) * void + drawn) * rho_v / density
            up = saturated(state.T, leaving, pressure)
            wetted = layer / self.volume_m3 * min((1 - void) / DRYOUT, 1.0)
            rise = 1.53 * (surface_tension(state.T) * size * (rho_l - rho_v) / rho_l ** 2) ** 0.25
            rate_c = self.drift * rho_v * plan * rise * void * (1 - void)
            from_cap = drawn * rho_v / density
        else:
            up = single_phase(1 / state.v, state.T)
            leaving = from_cap = 1.0 if state.phase != eos_.LIQ else 0.0
            wetted = 1.0 - leaving
            if self.boiling_s > 0:
                rate_v = (state.x * gas - vapour) / self.boiling_s
        flow = discharge(up, **self.outlet)
        out = area * flow.mass_flux
        shell = self.temperature_k - heat / self.shell_j_k
        if self.conductance_w_k is not None:
            q = self.conductance_w_k * (shell - state.T)
        else:
            q = self.boiling * wetted * self.shell_area_m2 * boiling_flux(state.T, shell - state.T) if wetted else 0.0
        rates = (-out, -out * up.enthalpy + q, q, rate_v - out * leaving, rate_c - out * from_cap)
        return rates, (out, area * flow.thrust_area, up.pressure, flow.pressure, flow.speed, state.T, shell, leaving,
                       state.solid_frac * gas)

    def _integrate(self):
        energy = eos_.initial_internal_energy(self.gas_kg, self.volume_m3, self.temperature_k)
        start = eos_.vessel_state(self.gas_kg, energy, self.volume_m3, self.temperature_k)
        vapour = start.x * self.gas_kg
        first = [self.gas_kg, energy, 0.0, vapour, vapour if self.drift > 0 else 0.0]

        def spent(t, y):
            return self._at(t, y)[1][2] - 1.002 * self.ambient_pa
        spent.terminal = True
        solution = solve_ivp(lambda t, y: self._at(t, y)[0], (0.0, 6.0), first, method="LSODA", events=spent,
                             dense_output=True, first_step=2e-5, max_step=5e-3, rtol=1e-5,
                             atol=(1e-9, 1e-2, 1e-2, 1e-8, 1e-8))
        end = float(solution.t[-1])
        self.t = np.concatenate([[0.0], np.arange(FIRST_S, end, SPACING_S), [end]])
        states = solution.sol(self.t)
        states[:, 0], states[:, -1] = first, solution.y[:, -1]
        rows = np.array([self._at(t, y)[1] for t, y in zip(self.t, states.T)])
        rows[-1, :2] = 0.0
        self.gas = np.minimum.accumulate(states[0])
        self.heat_j = states[2]
        (self.flow, self.thrust, self.pressure, self.exit_pressure, self.exit_speed, self.temperature,
         self.shell_temperature, self.leaving_quality, self.dry_ice) = rows.T
        dry = np.flatnonzero(self.leaving_quality > 0.999)
        self.knee_kg = float(self.gas[dry[0]]) if len(dry) else float(self.gas[-1])
        self.empty_kg = float(self.gas[-1])
        # Look-up by mass: everything is smooth in sqrt(m0 - m), also while the hole opens.
        self._key = np.sqrt(self.gas_kg - self.gas).tolist()
        self._rows = rows[:, :5].copy()
        self._rows[0, :2] = (self.gas_kg - self.gas[1]) / self.t[1], self.thrust[1] / 2

    def __call__(self, gas_kg):
        """(mass flow kg/s, thrust N, reservoir Pa, exit Pa, exit m/s) with this much gas left."""
        key = math.sqrt(max(self.gas_kg - gas_kg, 0.0))
        if key < self._key[1]:
            return self._rows[0]
        i = min(bisect_left(self._key, key), len(self._key) - 1)
        low, high = self._key[i - 1], self._key[i]
        if key >= high or high <= low:
            return self._rows[i]
        return self._rows[i - 1] + (key - low) / (high - low) * (self._rows[i] - self._rows[i - 1])

    # --- results -------------------------------------------------------------------------------

    @property
    def impulse(self):
        return float(np.trapezoid(self.thrust, self.t))

    @property
    def peak_thrust(self):
        return float(self.thrust.max())

    @property
    def peak_time(self):
        return float(self.t[np.argmax(self.thrust)])

    @property
    def burn_time(self):
        """Time until thrust stays below 2 % of its peak (the definition of docs/reference/THRUST-MODEL.md)."""
        return float(self.t[np.flatnonzero(self.thrust > 0.02 * self.peak_thrust)[-1]])

    @property
    def exhaust_velocity(self):
        """Impulse per kilogram expelled (m/s). It does not depend on the size of the hole."""
        return self.impulse / (self.gas_kg - self.empty_kg)

    @property
    def shell_drop_k(self):
        return float(self.temperature_k - self.shell_temperature[-1])
