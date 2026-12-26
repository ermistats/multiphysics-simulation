# © 2026 Ermis Tatsis. All rights reserved.
"""How doubt in the inputs becomes doubt in the time, and how many runs settle an order.

First-order propagation (GUM, JCGM 100:2008, section 5.1) with the exact slopes of sensitivity.py.
Each independent source k may move several inputs together (weighing a filled cartridge moves both
the car's start mass and the CO2 inferred from it), which keeps the covariances the paper asks for:

    u_k = |sum_i (dt_f/dp_i) (dp_i/ds_k)| u(s_k),      u^2 = sum_k u_k^2,      share = u_k^2 / u^2

A shared source moves all cars of an event together: it cannot change their order.

These numbers are for the technical output. The answer to a user stays one time.
"""

from dataclasses import dataclass
import math

import numpy as np
from scipy.special import ndtr, ndtri


@dataclass(frozen=True)
class Source:
    label: str
    size: float             # one standard uncertainty, in the unit of the inputs below
    moves: tuple            # ((input, d input / d source), ...)
    shared: bool            # the same error for every car of the event
    basis: str              # published (where) or assumed (why)
    relative: bool = False  # size is a fraction of the input


TABLE_1 = "published: manuscript Table 1"
# The mean cartridge and the mean opening: what the nominal prediction rests on.
MEAN_SOURCES = (
    Source("filled cartridge mass", 0.099, (("cartridge_filled_g", 1.0), ("gas_g", 1.0)), True, TABLE_1),
    Source("empty cartridge mass", 0.068, (("gas_g", -1.0),), True, TABLE_1),
    Source("opening diameter", 0.014, (("opening_mm", 1.0),), True, TABLE_1),
    Source("cartridge volume", 0.1, (("volume_ml", 1.0),), True, "assumed: 10.25-10.57 mL measured on two shells (THRUST-MODEL.md)"),
    Source("cartridge temperature", 1.0, (("temperature_c", 1.0),), True, "assumed: room thermometer against the gas"),
    Source("air density", 0.01, (("air_density", 1.0),), True, "assumed: pressure of the day not recorded", True),
    Source("air drag (CFD)", 0.10, (("drag_ref_n", 1.0),), False, "assumed: no wind-tunnel check of these cars", True),
    Source("start grade", 0.2, (("incline_percent", 1.0),), False, "assumed: reading of a slowly tilted board"),
    Source("car mass", 0.05, (("mass_g", 1.0),), False, "assumed: school scale"),
    Source("wheel inertia (CAD)", 0.05, (("wheel_inertia_g_cm2", 1.0),), False, "assumed: CAD density against the real wheel", True),
    Source("wheel diameter", 0.05, (("wheel_diameter_mm", 1.0),), False, "assumed: caliper on a printed tyre"),
)
# One cartridge instead of the mean: the scatter it puts between runs of one car. The gas of a single
# cartridge is taken as independent of its shell, so s_gas^2 = s_filled^2 - s_empty^2.
CARTRIDGE_SOURCES = (
    Source("opening of one cartridge", 0.086, (("opening_mm", 1.0),), False, TABLE_1 + " (s; includes the photograph's own error)"),
    Source("gas in one cartridge", math.sqrt(0.298 ** 2 - 0.193 ** 2), (("cartridge_filled_g", 1.0), ("gas_g", 1.0)), False,
           "derived from Table 1: s_filled, s_empty"),
    Source("shell of one cartridge", 0.193, (("cartridge_filled_g", 1.0),), False, TABLE_1 + " (s)"),
)


@dataclass(frozen=True)
class Doubt:
    total: float            # s, one standard uncertainty
    shared: float           # s, the part common to all cars
    per_car: float          # s, the part that differs between cars
    rows: tuple             # (label, contribution in s, share of the variance, shared, basis), largest first


def propagate(slopes, flat, sources=MEAN_SOURCES):
    """Finish-time doubt from the slopes of a Sensitivity (s per input unit) at a flat dictionary."""
    rows = []
    for source in sources:
        effect = sum(slopes[name] * rate * (flat[name] if source.relative else 1.0) for name, rate in source.moves)
        rows.append((source.label, abs(effect) * source.size, source.shared, source.basis))
    variance = sum(size ** 2 for _, size, _, _ in rows)
    common = sum(size ** 2 for _, size, shared, _ in rows if shared)
    ordered = sorted(rows, key=lambda row: -row[1])
    return Doubt(math.sqrt(variance), math.sqrt(common), math.sqrt(variance - common),
                 tuple((label, size, size ** 2 / variance, shared, basis) for label, size, shared, basis in ordered))


def expected_miss(doubts):
    """Mean absolute miss a perfect model would show when car i's error is normal with sd doubts[i]."""
    return math.sqrt(2 / math.pi) * float(np.mean(doubts))


def runs_needed(gap, scatter, confidence=0.95):
    """Runs of each car until the faster of two has the smaller mean with this probability.

    The difference of two means of n runs has sd scatter sqrt(2/n), so n = 2 (z scatter / gap)^2.
    """
    return math.ceil(2 * (ndtri(confidence) * scatter / gap) ** 2 - 1e-9)


def pair_confidence(gap, scatter, runs):
    """Probability that the truly faster car has the smaller mean of `runs` runs."""
    return float(ndtr(abs(gap) / (scatter * math.sqrt(2 / runs))))


def order_confidence(times, scatter, runs, trials=200_000, seed=1):
    """(probability of the whole true order, of the true winner, expected share of pairs in order)."""
    times = np.sort(np.asarray(times, float))
    means = times + np.random.default_rng(seed).normal(0, scatter / math.sqrt(runs), (trials, len(times)))
    pairs = [(means[:, i] < means[:, j]).mean() for i in range(len(times)) for j in range(i + 1, len(times))]
    return (float((np.diff(means, axis=1) > 0).all(axis=1).mean()), float((means.argmin(axis=1) == 0).mean()),
            float(np.mean(pairs)))
