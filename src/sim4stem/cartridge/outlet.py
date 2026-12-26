# © 2026 Ermis Tatsis. All rights reserved.
"""Discharge through a short punctured hole, between frozen and equilibrium flow.

The stream is homogeneous and inviscid, so along it (whatever the phases do)

    d(u^2/2) = -v dp,     G(p) = u / v,     throat = the pressure in [p_a, p0] with the largest G

Only the specific volume v(p) depends on how fast the liquid flashes:

    v(p) = v_F(p) + N(p) [v_E(p) - v_F(p)]
    v_F    composition frozen at the upstream quality (liquid barely expands, vapour isentropic)
    v_E    full equilibrium at the upstream entropy (with dry ice below the triple point)
    N      1 - exp(-t_hole / theta) above the superheat limit p_n, and 1 below it
    t_hole (land + d/2) / sqrt(p0 v0), the time the stream spends accelerating
    theta  1/theta = 1/theta_l + a^0.54 psi^1.76 / theta_0,   psi = (p0 - p) / (p_c - p):
           slow in a clear liquid (theta_l), fast once vapour bubbles (void fraction a) enter with
           it (Downar-Zapolski's correlation, theta_0 = 0.384 us)
    p_n    p_sat - sqrt(16 pi sigma^3 / (3 k T ln(K/J))), classical nucleation theory: no liquid
           survives below it, however short the hole

`flashing` multiplies theta. 0 is the homogeneous equilibrium model (HEM) of hem.py; infinity is the
delayed HEM of Hammer et al. (2022, doi:10.1016/j.ijmultiphaseflow.2022.104201); without p_n as well
it is frozen flow, which for a pure liquid is Bernoulli's G = sqrt(2 rho (p0 - p_a)).

A needle leaves a hole that can widen outwards. With an exit-to-throat area ratio e the stream
goes on expanding from the throat to p_e, where u / v = G / e, and per unit of throat area

    F / A = G u_e + e (p_e - p_a)
"""

from dataclasses import dataclass
from functools import lru_cache
import math
from types import SimpleNamespace

import numpy as np

from . import blowdown as eos_
from .hem import P_ATM

BOLTZMANN = 1.380649e-23
AVOGADRO = 6.02214076e23
NUCLEATION_RATE = 1e12          # bubbles/(m3 s) at which flashing is taken as instantaneous (Hammer et al. 2022)
# Relaxation time of a clear liquid in a hole: least squares over the six CO2 nozzle and orifice fluxes of
# Hammer et al. (2022); 0.5-2 ms stay within one unit of chi-square.
LIQUID_S = 0.8e-3
BUBBLY_S = 3.84e-7              # theta_0, fitted by its authors to water at high pressure; assumed for CO2
_NODES = 48


def _isentropic(rho, temperature_k, state):
    """(compressibility 1/Pa, dT/dp K/Pa) of a liquid at constant entropy, from cp, cv and the speed of sound."""
    beta = 1 / (rho * state["w"] ** 2)
    expansion = math.sqrt(beta * (state["cp"] / state["cv"] - 1) * rho * state["cp"] / temperature_k)
    return beta, expansion * temperature_k / (rho * state["cp"])


@lru_cache(maxsize=1)
def saturation():
    """Saturation properties on fine temperature grids: liquid-vapour and solid-vapour lines."""
    t = np.concatenate([np.arange(eos_.TT, 303.0, 0.1), np.linspace(303.0, 304.1, 45)])
    rows = []
    for k in t:
        rho_l, rho_v, p = eos_.saturation_state(float(k))
        liquid, vapour = eos_.eos(rho_l, float(k)), eos_.eos(rho_v, float(k))
        rows.append((p, 1 / rho_l, 1 / rho_v, liquid["h"], vapour["h"], liquid["s"], vapour["s"],
                     *_isentropic(rho_l, float(k), liquid), vapour["k"]))
    names = ("p", "vl", "vv", "hl", "hv", "sl", "sv", "beta", "cooling", "k")
    lv = SimpleNamespace(t=t, **dict(zip(names, np.array(rows).T)))

    cold = np.linspace(185.0, eos_.TT, 130)
    pressure = np.array([eos_.sublimation_pressure(float(k)) for k in cold])
    rho, vapour = 1 / lv.vv[0], []
    for k, p in zip(cold[::-1], pressure[::-1]):
        rho = eos_._vapour_density_at(float(p), float(k), rho)
        state = eos_.eos(rho, float(k))
        vapour.append((1 / rho, state["s"]))
    volume, entropy = np.array(vapour[::-1]).T
    solid = lv.sl[0] - eos_.H_FUS / eos_.TT - eos_.CP_SOLID * np.log(eos_.TT / cold)
    return SimpleNamespace(lv=lv, sv=SimpleNamespace(t=cold, p=pressure, vv=volume, sv=entropy, ss=solid))


def surface_tension(temperature_k):
    """N/m, Mulero et al. (2012) as distributed in CoolProp."""
    return 0.07863 * max(1 - temperature_k / eos_.TC, 0.0) ** 1.254


def superheat_limit(temperature_k):
    """Lowest pressure (Pa) that liquid CO2 at this temperature can reach before it must boil (can be negative)."""
    lv = saturation().lv
    p, v = np.interp(temperature_k, lv.t, lv.p), np.interp(temperature_k, lv.t, lv.vl)
    sigma = surface_tension(temperature_k)
    if sigma <= 0:
        return float(p)
    molecule = eos_.M_CO2 / AVOGADRO
    prefactor = 1 / (v * molecule) * math.sqrt(2 * sigma / (math.pi * molecule))
    barrier = 3 * BOLTZMANN * temperature_k * math.log(prefactor / NUCLEATION_RATE)
    return float(p - math.sqrt(16 * math.pi * sigma ** 3 / barrier))


@dataclass(frozen=True)
class Upstream:
    """Fluid that reaches the hole. Volumes are per kilogram of each phase."""

    pressure: float
    temperature: float
    quality: float
    liquid_volume: float
    vapour_volume: float
    entropy: float
    enthalpy: float
    liquid_beta: float = 0.0        # isentropic compressibility of the liquid (1/Pa)
    liquid_cooling: float = 0.0     # its dT/dp at constant entropy (K/Pa)
    vapour_k: float = 1.3           # isentropic exponent of the vapour

    @property
    def volume(self):
        return self.liquid_volume + self.quality * (self.vapour_volume - self.liquid_volume)


def saturated(temperature_k, quality, pressure=None):
    """Mixture of saturated liquid and vapour, at a pressure below saturation if one is given."""
    lv = saturation().lv
    i = min(max(int(np.searchsorted(lv.t, temperature_k)) - 1, 0), len(lv.t) - 2)
    f = (temperature_k - lv.t[i]) / (lv.t[i + 1] - lv.t[i])
    p, vl, vv, hl, hv, sl, sv, beta, cooling, k = ((1 - f) * a[i] + f * a[i + 1] for a in (
        lv.p, lv.vl, lv.vv, lv.hl, lv.hv, lv.sl, lv.sv, lv.beta, lv.cooling, lv.k))
    if pressure is not None and pressure < p:
        vv *= (p / pressure) ** (1 / k)
        p = pressure
    return Upstream(p, temperature_k, quality, vl, vv, sl + quality * (sv - sl), hl + quality * (hv - hl),
                    beta, cooling, k)


def single_phase(density, temperature_k):
    """Compressed liquid or gas, straight from the equation of state."""
    state = eos_.eos(density, temperature_k)
    return Upstream(state["p"], temperature_k, 0.0 if density > eos_.RHOC else 1.0, 1 / density, 1 / density,
                    state["s"], state["h"], *_isentropic(density, temperature_k, state), state["k"])


@dataclass(frozen=True)
class Flow:
    mass_flux: float        # kg/(m2 s) through the throat
    thrust_area: float      # N per m2 of throat
    speed: float            # m/s at the exit
    pressure: float         # Pa at the exit
    throat_pressure: float
    choked: bool


NO_FLOW = Flow(0.0, 0.0, 0.0, P_ATM, P_ATM, False)


def _equilibrium_volume(p, entropy, solid):
    """Specific volume on the equilibrium isentrope at the pressures p (one side of the triple point)."""
    table = saturation()
    if solid:
        t = np.interp(p, table.sv.p, table.sv.t)
        low, high = np.interp(t, table.sv.t, table.sv.ss), np.interp(t, table.sv.t, table.sv.sv)
        v_low, v_high = 1 / eos_.RHO_SOLID, np.interp(t, table.sv.t, table.sv.vv)
    else:
        i = np.clip(np.searchsorted(table.lv.p, p) - 1, 0, len(table.lv.p) - 2)
        f = (p - table.lv.p[i]) / (table.lv.p[i + 1] - table.lv.p[i])
        low, high, v_low, v_high = (a[i] + f * (a[i + 1] - a[i]) for a in (
            table.lv.sl, table.lv.sv, table.lv.vl, table.lv.vv))
    x = np.clip((entropy - low) / (high - low), 0.0, 1.0)
    return v_low + x * (v_high - v_low)


def _entry_pressure(up):
    """Pressure at which the isentrope of a single-phase stream meets the two-phase region (0 = never)."""
    table = saturation()
    if up.quality <= 0:
        return float(np.interp(up.entropy, table.lv.sl, table.lv.p))
    if up.entropy <= table.lv.sv[0]:
        return float(np.interp(-up.entropy, -table.lv.sv, table.lv.p))
    return float(np.interp(-up.entropy, -table.sv.sv, table.sv.p, left=0.0))


def discharge(up, ambient_pa=P_ATM, flashing=1.0, land_m=0.8e-3, diameter_m=1.0e-3, area_ratio=1.0,
              superheat=True):
    """Choked or unchoked flow of an upstream state through the hole. `superheat=False` removes p_n."""
    p0 = up.pressure
    if p0 <= ambient_pa * (1 + 1e-6):
        return NO_FLOW
    single = up.quality <= 0 or up.quality >= 1
    cross = min(_entry_pressure(up), p0) if single else p0
    residence = (land_m + diameter_m / 2) / math.sqrt(p0 * up.volume)
    limit = 0.0
    if superheat and up.quality < 1:                    # the liquid cools a little on its way to p_n
        limit = cross
        for _ in range(3):
            limit = superheat_limit(min(up.temperature - up.liquid_cooling * (p0 - max(limit, 0.0)), eos_.TC))

    # A compressed stream first follows its own isentrope to the edge of the two-phase region.
    edge = up.volume
    if 0 < cross < p0:
        edge = float(_equilibrium_volume(np.array([cross]), up.entropy, cross < eos_.PT)[0])
    # Its exponent drifts on the way there: linear in ln p between the local value and the mean one.
    drift, span = 0.0, math.log(p0 / cross) if cross > 0 else 0.0
    if up.quality >= 1 and span > 1e-3:
        drift = (math.log(edge / up.volume) / span - 1 / up.vapour_k) / span
    breaks = sorted({p for p in (cross, limit, eos_.PT) if ambient_pa < p < p0} | {p0, ambient_pa}, reverse=True)
    pressures, volumes = [], []
    for high, low in zip(breaks, breaks[1:]):
        drop = np.linspace(0.0, math.log(high / low), max(int(_NODES * math.log(high / low)), 8))
        p = high * np.exp(-drop)
        p[-1] = low
        if up.quality <= 0 and high > cross:
            v = edge + (up.volume - edge) * (p - cross) / (p0 - cross)
        else:
            liquid_from, liquid = (cross, edge) if cross < p0 and up.quality <= 0 else (p0, up.liquid_volume)
            v = (1 - up.quality) * liquid * (1 + up.liquid_beta * (liquid_from - p))
            fall = np.log(p0 / p)
            v += up.quality * up.vapour_volume * np.exp(fall * (1 / up.vapour_k + drift * np.minimum(fall, span)))
            if high <= cross:
                n = 1.0
                if high > limit and flashing > 0:
                    void = up.quality * up.vapour_volume * np.exp(fall / up.vapour_k) / v
                    rate = 1 / LIQUID_S + void ** 0.54 * ((p0 - p) / (eos_.PC - p)) ** 1.76 / BUBBLY_S
                    n = -np.expm1(-residence * rate / flashing)
                v += n * (_equilibrium_volume(p, up.entropy, high <= eos_.PT) - v)
        pressures.append(p)
        volumes.append(v)
    p, v = np.concatenate(pressures), np.concatenate(volumes)
    work = p * v
    half_square = np.concatenate([[0.0], np.cumsum(0.5 * (work[1:] + work[:-1]) * -np.diff(np.log(p)))])
    u = np.sqrt(2 * half_square)
    flux = u / v
    i = int(np.argmax(flux))
    g, throat, speed = float(flux[i]), float(p[i]), float(u[i])
    choked = i < len(p) - 1
    if choked and p[i - 1] > p[i] > p[i + 1]:           # parabola through the three best nodes
        left, right = math.log(p[i - 1] / p[i]), math.log(p[i + 1] / p[i])
        up_slope, down_slope = (flux[i - 1] - flux[i]) / left, (flux[i + 1] - flux[i]) / right
        curve = (up_slope - down_slope) / (left - right)
        slope = up_slope - curve * left
        if curve < 0:
            shift = min(max(-slope / (2 * curve), right), left)
            g, throat = float(g + shift * (slope + curve * shift)), throat * math.exp(shift)
            speed = float(np.interp(shift, (right, 0.0, left), (u[i + 1], u[i], u[i - 1])))
    if area_ratio <= 1 or not choked:
        return Flow(g, g * speed + throat - ambient_pa, speed, throat, throat, choked)
    ratio = np.maximum.accumulate(g / flux[i:])
    leave = float(np.exp(np.interp(area_ratio, ratio, np.log(p[i:]))))
    speed = float(np.interp(-math.log(leave), -np.log(p[i:]), u[i:]))
    reached = min(area_ratio, float(ratio[-1]))         # a longer cone would only separate from the wall
    return Flow(g, g * speed + reached * (leave - ambient_pa), speed, leave, throat, True)
