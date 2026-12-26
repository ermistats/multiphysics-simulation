# © 2026 Ermis Tatsis. All rights reserved.
"""Which allowed changes buy the most time.

A change is something a team does (lighter wheels, a smoother nose): it moves one or more inputs
together and costs some effort. With k candidate changes all 2^k plans are raced, so the best plan
for every effort is the true optimum of the model, interactions included, not a local one:

    minimise t_f(p + sum of the chosen changes)   subject to  effort <= budget  and the rules

A car taken under the minimum mass is raced at the minimum (ballast), as the rules require.
"""

from dataclasses import dataclass

import numpy as np

from . import ensemble
from .explain import _listed, _ms, _start, shapley

# STEM Racing World Finals Technical Regulations 2026, as quoted in docs/reference/SECONDARY-MODEL.md.
MINIMUM_MASS_G = 48.0               # T3.6, without cartridge
WHEEL_DIAMETER_MM = (28.0, 32.0)    # T7.5


@dataclass(frozen=True)
class Change:
    label: str
    moves: dict             # {input: change in its unit}
    effort: float           # any one unit, for example hours


@dataclass
class Plan:
    chosen: tuple           # labels
    effort: float
    time: float             # s
    saved: float            # s
    parts: dict             # {label: s saved}; Shapley shares inside the plan, adding up to `saved`


@dataclass
class Improvement:
    time: float             # s, the car as it is
    best: Plan              # within the budget
    ladder: tuple           # the best plan at every effort where a better one becomes possible
    alone: dict             # {label: s saved by this change only}
    sentence: str


def improve(flat, changes, budget=float("inf")):
    """The best plan within the budget, and the ladder of best plans below it."""
    k = len(changes)
    bits = (np.arange(2 ** k)[:, None] >> np.arange(k)) & 1
    table = {name: np.full(2 ** k, float(value)) for name, value in flat.items()}
    for i, change in enumerate(changes):
        for name, step in change.moves.items():
            table[name] += bits[:, i] * step
    table["mass_g"] = np.maximum(table["mass_g"], min(MINIMUM_MASS_G, flat["mass_g"]))
    low, high = WHEEL_DIAMETER_MM
    allowed = (table["wheel_diameter_mm"] >= low) & (table["wheel_diameter_mm"] <= high)
    for name in flat:                       # a change cannot take more away than there is
        if name not in ("incline_percent", "temperature_c"):
            allowed &= table[name] > 0
    allowed &= table["incline_percent"] >= 0
    allowed[0] = True
    effort = bits @ np.array([change.effort for change in changes], float)
    times = np.full(2 ** k, np.nan)
    times[allowed] = ensemble.race_many({name: column[allowed] for name, column in table.items()})[0]
    times[np.isnan(times)] = np.inf

    def plan(index):
        chosen = np.flatnonzero(bits[index])
        inner = [sum(1 << int(chosen[j]) for j in range(len(chosen)) if (s >> j) & 1) for s in range(2 ** len(chosen))]
        parts = -shapley(times[inner]) if len(chosen) and np.isfinite(times[inner]).all() else np.array([])
        return Plan(tuple(changes[i].label for i in chosen), float(effort[index]), float(times[index]),
                    float(times[0] - times[index]), {changes[i].label: float(p) for i, p in zip(chosen, parts)})
    ladder, best = [], np.inf
    for index in np.lexsort((times, effort)):
        if effort[index] <= budget and times[index] < best - 1e-9:
            best = times[index]
            ladder.append(plan(index))
    top = ladder[-1]
    if not top.chosen:
        sentence = "None of these changes makes the car faster within the budget."
    else:
        order = sorted(top.parts.items(), key=lambda item: -item[1])
        sentence = (f"The best plan saves {_ms(top.saved)} ({times[0]:.3f} s to {top.time:.3f} s): "
                    + _start(_listed([f"{label} {_ms(value)}" for label, value in order])) + ".")
    alone = {change.label: float(times[0] - times[1 << i]) for i, change in enumerate(changes)}
    return Improvement(float(times[0]), top, tuple(ladder), alone, sentence)
