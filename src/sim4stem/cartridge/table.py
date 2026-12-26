# © 2026 Ermis Tatsis. All rights reserved.
"""Physics-based thrust of the CO2 cartridges: the 4 g Greek Primary cartridge
(the default) and the optional 8 g cartridge.

The thrust curves come from a lumped blowdown model of the punctured
cartridge (scripts/thrust_model.py): the Span–Wagner reference equation of
state for CO2, well-mixed two-phase outflow through a homogeneous-equilibrium
choked throat (Leung's omega method) and pressure thrust. The cartridge
temperature sets the starting vapour pressure (57 bar at 20 °C, 45 bar at
10 °C), which is why a cold cartridge pushes noticeably less. The hole size and
opening time come from measured 8 g stand curves; the overall efficiency η is
the one number calibrated to the 2025 Greek race times
(scripts/calibrate-primary.py). See docs/THRUST-MODEL.md.

Integrating that physics per request is too slow, so scripts/build-thrust-table.py
stores it per cartridge and cartridge temperature (1 °C steps, 0.25 °C where
the fill leaves the liquid–vapour dome) at 1 ms resolution with η = 1. This
module interpolates in temperature, scales by η and corrects for the ambient
pressure. The correction is exact while the flow is choked (cartridge above
twice ambient pressure); it omits the short unchoked tail, worth at most about
2 ms of race time across 850–1050 hPa. Thrust is piecewise linear on the 1 ms
grid, so the race integrators step exactly onto its corners.

The 4 g table is read at import; the 8 g table only when an 8 g run first asks
for it, so the default never pays for the option.
"""

from array import array
from bisect import bisect_right
from functools import lru_cache
import json
import math
from pathlib import Path

_DATA = Path(__file__).with_name("data")
# Each cartridge's precomputed table (scripts/build-thrust-table.py OUTPUTS).
CARTRIDGES = {"4g": "thrust-primary-4g.json", "8g": "thrust-8g.json"}
DEFAULT_CARTRIDGE = "4g"


class Table:
    """One cartridge's thrust table and the constants derived from it."""

    def __init__(self, data):
        self.data = data
        self.step_s = data["step_s"]
        self.propellant_kg = data["co2_g"] / 1000
        self.reference_pa = data["reference_pressure_kpa"] * 1000
        self.area_m2 = math.pi * (data["d_eff_mm"] / 1000) ** 2 / 4
        self.tau_s = data["tau_open_s"]
        self.curves = data["curves"]
        self.temperatures_c = tuple(curve["temperature_c"] for curve in self.curves)
        self.temperature_range_c = (self.temperatures_c[0], self.temperatures_c[-1])
        if list(self.temperatures_c) != sorted(set(self.temperatures_c)):
            raise RuntimeError("Thrust table temperatures must be strictly increasing.")
        # One shared set of 1 ms step boundaries for every profile.
        self.knots = tuple(k * self.step_s for k in range(1, max(len(curve["thrust_n"]) for curve in self.curves) + 1))
        self.model = {
            "propulsion": "co2_blowdown_span_wagner_homogeneous_omega",
            "cartridge_co2_g": data["co2_g"],
            "cartridge_volume_ml": data["volume_ml"],
            "effective_hole_mm": data["d_eff_mm"],
            "opening_time_constant_s": data["tau_open_s"],
        }


_TABLES = {}


def table(cartridge=DEFAULT_CARTRIDGE):
    """The cartridge's table, read once (KeyError for an unknown cartridge)."""
    loaded = _TABLES.get(cartridge)
    if loaded is None:
        loaded = Table(json.loads((_DATA / CARTRIDGES[cartridge]).read_text()))
        # Profiles step on one shared 1 ms grid (Profile.__call__, the race integrators).
        if cartridge != DEFAULT_CARTRIDGE and loaded.step_s != table(DEFAULT_CARTRIDGE).step_s:
            raise RuntimeError("Every thrust table must use the same time step.")
        _TABLES[cartridge] = loaded
    return loaded


# The 4 g Greek Primary cartridge, as module constants (the default everywhere).
_PRIMARY = table(DEFAULT_CARTRIDGE)
_TABLE = _PRIMARY.data
STEP_S = _PRIMARY.step_s
PROPELLANT_KG = _PRIMARY.propellant_kg
REFERENCE_PA = _PRIMARY.reference_pa
_AREA_M2 = _PRIMARY.area_m2
_TAU_S = _PRIMARY.tau_s
_CURVES = _PRIMARY.curves
TEMPERATURES_C = _PRIMARY.temperatures_c
TEMPERATURE_RANGE_C = _PRIMARY.temperature_range_c
_KNOTS = _PRIMARY.knots
MODEL = _PRIMARY.model


class Profile:
    """Thrust and expelled propellant against time for one cartridge setting."""

    __slots__ = ("thrust", "expelled", "pressure_kpa", "burn_time", "knots", "temperature_c", "efficiency",
                 "cartridge", "propellant_kg")

    def __init__(self, temperature_c, efficiency, ambient_pa, cartridge=DEFAULT_CARTRIDGE):
        source = table(cartridge)
        temperatures, curves = source.temperatures_c, source.curves
        temperature_c = min(max(temperature_c, source.temperature_range_c[0]), source.temperature_range_c[1])
        index = min(max(bisect_right(temperatures, temperature_c) - 1, 0), len(curves) - 2)
        weight = (temperature_c - temperatures[index]) / (temperatures[index + 1] - temperatures[index])
        low, high = curves[index], curves[index + 1]
        size = max(len(low["thrust_n"]), len(high["thrust_n"]))

        def blended(key, after):
            """The two curves' `key` blended at every step (a curve that has
            ended continues with after(values)): a + weight·(b − a)."""
            lows, highs = low[key], high[key]
            low_end, high_end = after(lows), after(highs)
            return [a + weight * (b - a) for a, b in (
                (lows[k] if k < len(lows) else low_end, highs[k] if k < len(highs) else high_end) for k in range(size))]

        initial_g = source.data["co2_g"]
        step_s, tau_s, area_m2, reference_pa = source.step_s, source.tau_s, source.area_m2, source.reference_pa
        thrust, expelled, pressure = [], [], []
        forces = blended("thrust_n", lambda values: 0.0)
        pressures = blended("pressure_kpa", lambda values: values[-1])
        fills = blended("co2_g", lambda values: values[-1])
        choked_ambient = 2 * ambient_pa
        for k in range(size):
            force, kpa = forces[k], pressures[k]
            if force > 0 and kpa * 1000 > choked_ambient:
                # Choked flow: thrust per unit area is exactly linear in ambient pressure.
                force += area_m2 * (1 - math.exp(-k * step_s / tau_s)) * (reference_pa - ambient_pa)
            thrust.append(max(0.0, force * efficiency))
            expelled.append((initial_g - fills[k]) / initial_g)
            pressure.append(kpa)
        # End with exactly one zero-thrust point (the end of the flow).
        thrust[-1] = 0.0
        while len(thrust) > 2 and thrust[-2] == 0.0:
            thrust.pop()
            expelled.pop()
            pressure.pop()
        size = len(thrust)
        self.thrust, self.expelled, self.pressure_kpa = array("d", thrust), array("d", expelled), array("d", pressure)
        self.burn_time = (size - 1) * step_s
        self.knots = source.knots[:size - 1]
        self.temperature_c, self.efficiency = temperature_c, efficiency
        self.cartridge, self.propellant_kg = cartridge, source.propellant_kg

    def __call__(self, time_s):
        """(thrust N, expelled share of the cartridge's CO2 fill) at time_s, linear on the 1 ms grid."""
        if time_s <= 0:
            return 0.0, 0.0
        if time_s >= self.burn_time:
            return 0.0, self.expelled[-1]
        position = time_s / STEP_S
        k = min(int(position), len(self.thrust) - 2)
        fraction = position - k
        return (self.thrust[k] + fraction * (self.thrust[k + 1] - self.thrust[k]),
                self.expelled[k] + fraction * (self.expelled[k + 1] - self.expelled[k]))

    def impulse(self):
        """Total impulse (N·s), exact for the piecewise-linear thrust."""
        return sum((a + b) / 2 for a, b in zip(self.thrust, self.thrust[1:])) * STEP_S

    def peak(self):
        force = max(self.thrust)
        return force, list(self.thrust).index(force) * STEP_S


# Profiles cost about 0.5 ms to build and about 10 kB to keep; a small cache
# covers the detailed run, what-ifs and sweeps of recent requests.
@lru_cache(maxsize=256)
def _cached(temperature_key, efficiency, ambient_key, cartridge=DEFAULT_CARTRIDGE):
    return Profile(temperature_key / 100, efficiency, ambient_key, cartridge)


def profile(temperature_c, efficiency, ambient_pa, cartridge=DEFAULT_CARTRIDGE):
    """Shared profile for a cartridge, its temperature (to 0.01 °C) and the ambient pressure (to 1 Pa)."""
    return _cached(round(temperature_c * 100), efficiency, round(ambient_pa), cartridge)
