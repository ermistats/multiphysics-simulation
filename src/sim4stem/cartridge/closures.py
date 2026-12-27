# © 2026 Ermis Tatsis. All rights reserved.
"""Which cartridge assumption moves the race time? Closures, plausible ranges and a ranked sensitivity.

    python -m sim4stem.cartridge.closures

Every setting is an argument of TransientCartridge (transient.py). A race uses the car's own mass for
the apparent gravity inside the cartridge; a test stand uses none. Race times are never fitted: the only
calibration is STAND_FIT, to a published thrust curve.
"""

import argparse

from ..dynamics.trajectory import race
from ..models.paper import CAR_A
from .transient import TransientCartridge

# Published 8 g stand curve, mean of four trials whose peaks span 7.7-9.9 N (s, N). Digitised from the chart
# listed in docs/reference/THRUST-MODEL.md; good to about 0.1 N. Cartridge temperature and hole are not given.
STAND_CURVE = ((0, 0), (0.005, 3.3), (0.01, 4.9), (0.015, 6.9), (0.02, 7.6), (0.03, 8.5), (0.04, 8.9), (0.06, 9.1),
               (0.08, 8.9), (0.10, 8.5), (0.12, 8.0), (0.15, 7.15), (0.20, 5.7), (0.25, 4.2), (0.30, 2.8),
               (0.35, 1.65), (0.40, 0.9), (0.45, 0.4), (0.50, 0.1))

# Least-squares fit of four settings to that curve (8.0 g, 20 C and a cartridge lying down assumed).
# No thrust scale, no race time. The contraction is folded into the hole diameter.
STAND_FIT = dict(discharge_coefficient=1.0, opening_mm=1.29, area_ratio=2.0, opening_s=0.0142, boiling=0.1)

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


def cartridge(car=CAR_A, moving=True, **settings):
    """The cartridge as it empties behind this car (or, not moving, on a stand)."""
    return TransientCartridge(moving_kg=car.loaded_kg + car.rotational_kg if moving else None, **settings)


def finish_time(car=CAR_A, **settings):
    return race(car, cartridge(car, **settings)).finish_time


def compare(car=CAR_A, steps=STEPS):
    """[(name, cartridge, finish time)] for each closure."""
    found = []
    for name, settings in steps:
        c = cartridge(car, **settings)
        found.append((name, c, race(car, c).finish_time))
    return found


def sensitivity(car=CAR_A, baseline=STAND_FIT, ranges=RANGES):
    """(baseline time, [(setting, low, high, time change at low, at high, basis)]), the widest first. Seconds."""
    centre = finish_time(car, **baseline)
    rows = [(key, low, high, *(finish_time(car, **{**baseline, key: value}) - centre for value in (low, high)), basis)
            for key, low, high, basis in ranges]
    return centre, sorted(rows, key=lambda row: -(max(row[3], row[4], 0) - min(row[3], row[4], 0)))


def main(argv=None):
    argparse.ArgumentParser(prog="python -m sim4stem.cartridge.closures", description="The car with every cartridge model.").parse_args(argv)
    from ..models.car import CAR
    print(f"{'closure':49s} {'N s':>6} {'peak N':>7} {'burn s':>7} {'m/s':>5} {'heat J':>7} {'shell K':>8} race s")
    for name, c, time in compare(CAR):
        print(f"{name:49s} {c.impulse:6.3f} {c.peak_thrust:7.2f} {c.burn_time:7.3f} {c.exhaust_velocity:5.0f} "
              f"{c.heat_j[-1]:7.0f} {-c.shell_drop_k:8.1f} {time:.4f}")
    centre, rows = sensitivity(CAR)
    print(f"\nbaseline {centre:.4f} s\n{'setting':22s} {'low':>8} {'high':>8} {'ms at low':>10} {'ms at high':>10}")
    for key, low, high, at_low, at_high, basis in rows:
        print(f"{key:22s} {low:8g} {high:8g} {at_low * 1e3:10.1f} {at_high * 1e3:10.1f}  {basis}")


if __name__ == "__main__":
    main()
