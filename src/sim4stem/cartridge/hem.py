# © 2026 Ermis Tatsis. All rights reserved.
"""The paper's cartridge: an isothermal, fixed-volume equilibrium reservoir feeding a
homogeneous-equilibrium (HEM), isentropic outlet (sections 3.5-3.6).

    reservoir   rho0 = m_g / V at fixed T0  ->  p0, h0, s0 from Span & Wagner (1996)
    outlet      s_e = s0;  u_e = sqrt(2 (h0 - h_e));  G = rho_e u_e
                the outlet pressure in [p_a, p0) that maximises G (interior = choked)
    flow        mdot = A_e G;  thrust T = mdot u_e + (p_e - p_a) A_e

The outlet search runs along the isentrope with the outlet *temperature* as the
parameter: pressure falls monotonically with it, and at each temperature the state is
either on the saturation line (s_l <= s0 <= s_v: two-phase, pressure = p_sat) or
single-phase gas (density solved from the entropy). Properties come from the pure
Python reference equation of state in blowdown.py, so CoolProp is not needed.

Nothing here is fitted to race times.
"""

from dataclasses import dataclass
from functools import lru_cache
import math

import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.optimize import brentq

from . import blowdown as eos_

P_ATM = 101325.0


@lru_cache(maxsize=4096)
def _saturation(temperature_k):
    """(p, rho_l, rho_v, h_l, h_v, s_l, s_v) at T, solved from the EOS."""
    rho_l, rho_v, pressure = eos_.saturation_state(temperature_k)
    liquid, vapour = eos_.eos(rho_l, temperature_k), eos_.eos(rho_v, temperature_k)
    return pressure, rho_l, rho_v, liquid["h"], vapour["h"], liquid["s"], vapour["s"]


@dataclass(frozen=True)
class Reservoir:
    pressure: float
    enthalpy: float
    entropy: float
    quality: float      # vapour mass fraction (1 = vapour only)


def reservoir(mass_kg, volume_m3, temperature_k):
    """Equilibrium state of the contents at a fixed temperature."""
    rho = mass_kg / volume_m3
    if eos_.TT <= temperature_k < eos_.TC:
        p, rho_l, rho_v, h_l, h_v, s_l, s_v = _saturation(temperature_k)
        if rho_v < rho < rho_l:
            x = (1 / rho - 1 / rho_l) / (1 / rho_v - 1 / rho_l)
            return Reservoir(p, h_l + x * (h_v - h_l), s_l + x * (s_v - s_l), x)
    state = eos_.eos(rho, temperature_k)
    return Reservoir(state["p"], state["h"], state["s"], 1.0 if rho < eos_.RHOC else 0.0)


def saturated_vapour_mass(volume_m3, temperature_k):
    """Mass left when the last liquid evaporates: the knee in the thrust."""
    return _saturation(temperature_k)[2] * volume_m3


def _on_isentrope(temperature_k, entropy, rho_guess):
    """(p, rho, h) at this temperature and entropy: compressed liquid, mixture or gas."""
    if temperature_k < eos_.TC:
        p, rho_l, rho_v, h_l, h_v, s_l, s_v = _saturation(temperature_k)
        if entropy < s_l:
            # Liquid-full cartridge (above about 23.5 C at the nominal fill): denser than saturated liquid.
            rho = brentq(lambda r: eos_.eos(r, temperature_k)["s"] - entropy, rho_l * (1 - 1e-9), 1400.0, xtol=1e-9)
            state = eos_.eos(rho, temperature_k)
            return state["p"], rho, state["h"]
        if entropy <= s_v:
            x = (entropy - s_l) / (s_v - s_l)
            v = 1 / rho_l + x * (1 / rho_v - 1 / rho_l)
            return p, 1 / v, h_l + x * (h_v - h_l)
        high = rho_v
    else:
        high = max(rho_guess * 1.5, 1.0)
    low = min(rho_guess, high) * 1e-4 + 1e-9
    rho = brentq(lambda r: eos_.eos(r, temperature_k)["s"] - entropy, low, high, xtol=1e-12, rtol=1e-13)
    state = eos_.eos(rho, temperature_k)
    return state["p"], rho, state["h"]


@dataclass(frozen=True)
class Outlet:
    mass_flux: float    # kg/(m2 s)
    speed: float        # m/s
    pressure: float     # Pa
    choked: bool

    def thrust_per_area(self, ambient_pa=P_ATM):
        return self.mass_flux * self.speed + self.pressure - ambient_pa


def outlet(state, temperature_k, rho0, ambient_pa=P_ATM):
    """The isentropic outlet state with the largest mass flux."""
    if state.pressure <= ambient_pa * (1 + 1e-9):
        return Outlet(0.0, 0.0, ambient_pa, False)

    def at(t):
        p, rho, h = _on_isentrope(t, state.entropy, rho0)
        speed = math.sqrt(max(2 * (state.enthalpy - h), 0.0))
        return p, rho * speed, speed

    lowest = eos_.TT + 1e-6
    # The outlet cannot be below ambient pressure: find where the isentrope meets it.
    floor = at(lowest)
    if floor[0] < ambient_pa:
        lowest = brentq(lambda t: at(t)[0] - ambient_pa, lowest, temperature_k, xtol=1e-10)
    low, high = lowest, temperature_k
    golden = (math.sqrt(5) - 1) / 2
    a, b = high - golden * (high - low), low + golden * (high - low)
    fa, fb = at(a)[1], at(b)[1]
    while high - low > 1e-7:
        if fa >= fb:
            high, b, fb = b, a, fa
            a = high - golden * (high - low)
            fa = at(a)[1]
        else:
            low, a, fa = a, b, fb
            b = low + golden * (high - low)
            fb = at(b)[1]
    best = (low + high) / 2
    p, flux, speed = at(best)
    return Outlet(flux, speed, p, best - lowest > 1e-5)


class IsothermalHEM:
    """Tabulated discharge: mass flow and thrust against the gas still in the cartridge."""

    def __init__(self, gas_g=8.038889, volume_ml=10.4, temperature_k=291.15, opening_mm=1.01,
                 area_fraction=1.0, ambient_pa=P_ATM, nodes=150):
        self.gas_kg, self.volume_m3 = gas_g * 1e-3, volume_ml * 1e-6
        self.temperature_k, self.ambient_pa = temperature_k, ambient_pa
        self.area_m2 = area_fraction * math.pi * (opening_mm * 1e-3) ** 2 / 4
        if temperature_k >= eos_.TC - 0.05:
            raise ValueError("The isothermal model covers reservoirs below CO2's critical temperature (31.0 C).")
        ambient_mass = brentq(lambda m: reservoir(m, self.volume_m3, temperature_k).pressure - ambient_pa,
                              1e-9, saturated_vapour_mass(self.volume_m3, temperature_k), xtol=1e-15)
        self.knee_kg = saturated_vapour_mass(self.volume_m3, temperature_k)
        self.empty_kg = ambient_mass
        # Unchoked flow starts like sqrt(p0 - p_a), so the vapour nodes are packed towards the
        # empty end (cubic spacing); an even grid there leaves too much thrust in the tail
        # (0.35 ms of race time at 320 even nodes). The knee is a node of both pieces.
        top = min(self.knee_kg, self.gas_kg)
        grid = ambient_mass + (top - ambient_mass) * np.linspace(0, 1, nodes * 2 // 3) ** 3
        if self.gas_kg > self.knee_kg:
            grid = np.concatenate([grid, np.linspace(self.knee_kg, self.gas_kg, nodes // 3)[1:]])
        # A warm, liquid-full cartridge drops steeply to its vapour pressure as the first gas leaves.
        full = _saturation(temperature_k)[1] * self.volume_m3
        if full < self.gas_kg:
            grid = np.unique(np.concatenate([grid, np.linspace(full, self.gas_kg, nodes // 6)]))
        rows = []
        for mass in grid:
            state = reservoir(mass, self.volume_m3, temperature_k)
            exit_ = outlet(state, temperature_k, mass / self.volume_m3, ambient_pa)
            rows.append((exit_.mass_flux * self.area_m2, exit_.thrust_per_area(ambient_pa) * self.area_m2,
                         state.pressure, exit_.pressure, exit_.speed))
        self.grid = grid
        self.table = np.array(rows)
        self.table[0, :2] = 0.0         # at ambient pressure nothing flows
        # Two shape-preserving pieces that meet at the knee, so it is not smoothed away.
        k = int(np.searchsorted(grid, self.knee_kg))
        self._vapour = PchipInterpolator(grid[:k + 1], self.table[:k + 1])
        self._mixture = PchipInterpolator(grid[k:], self.table[k:]) if len(grid) - k > 1 else None

    def __call__(self, gas_kg):
        """(mass flow kg/s, thrust N, reservoir Pa, outlet Pa, outlet m/s) with this much gas left."""
        mass = min(max(gas_kg, self.empty_kg), self.gas_kg)
        if self._mixture is None or mass <= self.knee_kg:
            return self._vapour(mass)
        return self._mixture(mass)
