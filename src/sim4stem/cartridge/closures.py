# © 2026 Ermis Tatsis. All rights reserved.
"""Which cartridge assumption moves the race time? Closures, plausible ranges, a ranked sensitivity, and a blind race.

    python -m sim4stem.cartridge.closures

Every setting is an argument of TransientCartridge (transient.py). A race uses the car's own mass for
the apparent gravity inside the cartridge; a test stand uses none. Race times are never fitted: the only
calibration is STAND_FIT, to a published thrust curve.
"""

import argparse

import numpy as np
from scipy.interpolate import PchipInterpolator

from ..dynamics.trajectory import race
from ..models import paper
from ..models.car import CAR
from .transient import TransientCartridge

# Published 8 g stand curve, mean of four trials whose peaks span 7.7-9.9 N (s, N). Digitised from the chart
# listed in docs/reference/THRUST-MODEL.md; good to about 0.1 N. Cartridge temperature and hole are not given.
STAND_CURVE = ((0, 0), (0.005, 3.3), (0.01, 4.9), (0.015, 6.9), (0.02, 7.6), (0.03, 8.5), (0.04, 8.9), (0.06, 9.1),
               (0.08, 8.9), (0.10, 8.5), (0.12, 8.0), (0.15, 7.15), (0.20, 5.7), (0.25, 4.2), (0.30, 2.8),
               (0.35, 1.65), (0.40, 0.9), (0.45, 0.4), (0.50, 0.1))

# Least-squares fit of four settings to that curve (8.0 g, 20 C and a cartridge lying down assumed).
# No thrust scale, no race time. The contraction is folded into the hole diameter.
STAND_FIT = dict(discharge_coefficient=1.0, opening_mm=1.29, area_ratio=2.0, opening_s=0.0142, boiling=0.1)

# The four trials behind that mean, each read off the same chart and fitted alone in the same way: impulse (N s,
# published, our reading) and settings (computed). Hole, opening and heat agree; only the height does not, and here
# the cone has to carry it. Cartridges that differed so much would spread race times ten times wider than they are.
STAND_TRIALS = {
    "T1": (2.12, dict(discharge_coefficient=1.0, opening_mm=1.281, area_ratio=1.77, opening_s=0.0150, boiling=0.18)),
    "T2": (2.18, dict(discharge_coefficient=1.0, opening_mm=1.311, area_ratio=2.14, opening_s=0.0139, boiling=0.08)),
    "T3": (2.44, dict(discharge_coefficient=1.0, opening_mm=1.264, area_ratio=3.67, opening_s=0.0141, boiling=0.15)),
    "T4": (1.74, dict(discharge_coefficient=1.0, opening_mm=1.331, area_ratio=1.02, opening_s=0.0135, boiling=0.10)),
}

# The World Finals of 2026. 21 C and 28.9 to 29.4 g filled: published (regulations). The gas in a cartridge of 29.15 g:
# computed, if its steel weighs the 21.55 g that the paper measured on others (assumed).
SHELL_G = 21.55
EVENT = dict(temperature_k=294.15, gas_g=7.60)
# Medians of the fastest-car winner's eight time trials (s): start to the sector gate, gate to the line. Published by an
# unofficial site. The gate at 5.996 m is inferred from its printed speeds. Shown beside the model, never fitted.
GATE_M, WINNER = 5.996, (0.417, 0.656)
# A car at the least weight. Published drag of the class is 8 to 13 cm2, mostly computed; wheels as the paper's cars.
LIGHT = CAR.with_(mass_g=48.0, drag_ref_n=0.5 * 1.22 * 20.0 ** 2 * 10e-4, wheel_inertia_g_cm2=2.75, name="48 g, 10 cm2")

_EQUILIBRIUM = dict(discharge_coefficient=1.0, opening_s=0.0, flashing=0.0, boiling_s=0.0, drift=0.0)

STEPS = (
    ("isothermal, equilibrium outlet (the paper)", dict(_EQUILIBRIUM, conductance_w_k=2e4, shell_g=1e9)),
    ("same, but heat only from the 21.6 g shell", dict(_EQUILIBRIUM, conductance_w_k=2e4)),
    ("boiling at the critical heat flux", dict(_EQUILIBRIUM)),
    ("adiabatic", dict(_EQUILIBRIUM, conductance_w_k=0.0)),
    ("adiabatic, finite flashing, vapour separates", dict(discharge_coefficient=1.0, boiling=0.0)),
    ("1.01 mm hole, Cd 0.85, no cone, little heat", dict(discharge_coefficient=0.85, boiling=0.1)),
    ("1.01 mm hole, Cd 0.85, the stand's cone and heat", dict(STAND_FIT, opening_mm=1.01, discharge_coefficient=0.85)),
    ("cartridge fitted to the stand curve, in the car", STAND_FIT),
    ("the same on a stand", dict(STAND_FIT, moving=False)),
)

# (setting, low, high, what the range rests on), around STAND_FIT
RANGES = (
    ("opening_mm", 0.93, 1.40, "1.005 mm photographed with Cd 0.85, to the stand value + 8 %"),
    ("area_ratio", 1.0, 2.6, "assumed: straight hole to a 26 degree taper through 0.8 mm"),
    ("flashing", 0.0, 3.0, "assumed: equilibrium to three times the relaxation time"),
    ("boiling", 0.0, 1.0, "bounds: adiabatic to the critical heat flux everywhere"),
    ("temperature_k", 288.15, 294.15, "assumed: +/- 3 K around 18 C"),
    ("gas_g", 7.80, 8.28, "measured: +/- 2 standard uncertainties of the mean fill"),
    ("drift", 0.0, 2.0, "assumed: well mixed to twice the bubble-rise velocity"),
    ("volume_ml", 10.25, 10.57, "published: two water-fill measurements"),
    ("opening_s", 0.005, 0.02, "assumed"),
    ("boiling_s", 0.0, 3e-3, "published: 0 to the coldest CO2 pipe tests"),
    ("land_mm", 0.5, 1.2, "assumed: thickness of the pierced cap"),
)


def cartridge(car=CAR, moving=True, **settings):
    """The cartridge as it empties behind this car (or, not moving, on a stand)."""
    return TransientCartridge(moving_kg=car.loaded_kg + car.rotational_kg if moving else None, **settings)


def finish_time(car=CAR, **settings):
    return race(car, cartridge(car, **settings)).finish_time


def compare(car=CAR, steps=STEPS):
    """[(name, cartridge, finish time)] for each closure."""
    found = []
    for name, settings in steps:
        c = cartridge(car, **settings)
        found.append((name, c, race(car, c).finish_time))
    return found


def sensitivity(car=CAR, baseline=STAND_FIT, ranges=RANGES):
    """(baseline time, [(setting, low, high, time change at low, at high, basis)]), the widest first. Seconds."""
    centre = finish_time(car, **baseline)
    rows = [(key, low, high, *(finish_time(car, **{**baseline, key: value}) - centre for value in (low, high)), basis)
            for key, low, high, basis in ranges]
    return centre, sorted(rows, key=lambda row: -(max(row[3], row[4], 0) - min(row[3], row[4], 0)))


def ceiling(gas_g=8.0, temperature_k=293.15):
    """The most impulse (N s) this filling can give: no losses, expansion down to the air's pressure, all the shell's heat."""
    return TransientCartridge(gas_g=gas_g, temperature_k=temperature_k, opening_mm=1.29, area_ratio=1e3, conductance_w_k=2e4,
                              **_EQUILIBRIUM).impulse


def splits(run, gate_m=GATE_M):
    """(start to the gate, gate to the line) in seconds."""
    gate = float(PchipInterpolator(run.x, run.t)(gate_m))
    return gate, run.finish_time - gate


def at_event(car=CAR, settings=STAND_FIT, air_density=1.20):
    """Race with the event's cartridge: these settings, or the paper's cartridge if there are none."""
    car = car.with_(cartridge_filled_g=SHELL_G + EVENT["gas_g"])
    gas = paper.cartridge(EVENT["temperature_k"] - 273.15, EVENT["gas_g"]) if settings is None else cartridge(car, **settings | EVENT)
    return race(car, gas, air_density=air_density)


def main(argv=None):
    argparse.ArgumentParser(prog="python -m sim4stem.cartridge.closures", description="The car with every cartridge model.").parse_args(argv)
    print(f"{'closure':49s} {'N s':>6} {'peak N':>7} {'burn s':>7} {'m/s':>5} {'heat J':>7} {'shell K':>8} race s")
    for name, c, time in compare():
        print(f"{name:49s} {c.impulse:6.3f} {c.peak_thrust:7.2f} {c.burn_time:7.3f} {c.exhaust_velocity:5.0f} "
              f"{c.heat_j[-1]:7.0f} {-c.shell_drop_k:8.1f} {time:.4f}")
    centre, rows = sensitivity()
    print(f"\nbaseline {centre:.4f} s\n{'setting':22s} {'low':>8} {'high':>8} {'ms at low':>10} {'ms at high':>10}")
    for key, low, high, at_low, at_high, basis in rows:
        print(f"{key:22s} {low:8g} {high:8g} {at_low * 1e3:10.1f} {at_high * 1e3:10.1f}  {basis}")
    print(f"\nat the event (21 C, {EVENT['gas_g']} g), nothing fitted to it{'first 6 m':>16} {'last 14 m':>10} {'all':>7}")
    for car in (CAR, LIGHT):
        for name, settings in (("the paper's", None), ("stand's mean", STAND_FIT), ("a hole without a cone", STAND_FIT | {"area_ratio": 1.0})):
            first, last = splits(at_event(car, settings))
            print(f"{car.name:14s} {name:40s} {first:8.3f} {last:10.3f} {first + last:7.3f}")
    print(f"{'published: the winner, median of 8 runs':55s} {WINNER[0]:8.3f} {WINNER[1]:10.3f} {np.sum(WINNER):7.3f}")


if __name__ == "__main__":
    main()
