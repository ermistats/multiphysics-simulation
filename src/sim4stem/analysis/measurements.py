# © 2026 Ermis Tatsis. All rights reserved.
"""What a measurement would teach before it is made.

Finish times fix one combination of thrust, burn length, drag and friction. Here those four are
left open together, as factors on the paper's model:

    thrust x k_T,   hole area x k_A (burn length ~ 1/k_A, same impulse),   drag x k_D,   extra constant force F

Many cars are drawn from the ranges PRIOR (assumed, uniform) and raced; each draw i gets the weight
of the finish time already known, w_i ~ exp(-(t_i - t)^2 / 2 s^2). A planned measurement with
prediction y_i and noise s_y is then judged by simulation: draw a truth k from the weights, add
noise, reweight, and average the spread of a wanted quantity q that is left

    left(q) = sqrt( mean over k of var(q | y_k + noise) )

The wanted quantities are the advice itself (ms per gram, ms per 1 % drag): it differs between
cars that finish at the same time. No linearisation is made.
"""

from dataclasses import dataclass

import numpy as np

from . import ensemble

# On our car the drag range is 6.3 to 40 cm2: from the least published for a World Finals car to the paper's car A.
PRIOR = {"thrust": (0.8, 1.3), "area": (0.8, 1.7), "drag": (0.38, 2.44), "force": (0.0, 0.7)}
WANTED = ("ms_per_gram", "ms_per_percent_drag")


@dataclass(frozen=True)
class Measurement:
    label: str
    reads: tuple            # names of Study.predicted
    noise: tuple            # one standard deviation of each reading, same units
    effort: float           # hours, an estimate


class Study:
    """The open questions about one car whose finish time is known to within `spread` (s)."""

    def __init__(self, flat, known_time, spread, draws=20_000, seed=1, ballast_g=20.0, plate_cm2=10.0, coast_speed=4.0):
        rng = np.random.default_rng(seed)
        self.draws = {name: rng.uniform(low, high, draws) for name, (low, high) in PRIOR.items()}
        loaded, rotational, drag, force, area, volume, gas = (float(q) for q in ensemble.physical(flat))
        curve = ensemble.discharge(flat)
        open_, track = self.draws, flat["track_m"]

        def race(marks=(track,), extra_kg=0.0, drag_scale=1.0, extra_area_m2=0.0):
            c = drag * open_["drag"] * drag_scale + 0.5 * flat["air_density"] * extra_area_m2
            return ensemble.drive(curve, loaded + extra_kg, rotational, c, force + open_["force"], area * open_["area"],
                                  volume, gas, marks, thrust_scale=open_["thrust"], mixture_steps=25)
        times, speeds = race((0.25 * track, 0.7 * track, track))
        base = times[-1]
        impulse = np.trapezoid(curve.phi_mix, curve.s_mix) + np.trapezoid(curve.phi_vap, np.linspace(0, curve.s_vapour, len(curve.phi_vap)))
        self.predicted = {
            "finish_time": base, "quarter_time": times[0], "finish_speed": speeds[2],
            "late_speed_loss": speeds[1] - speeds[2],
            "ballast_time": race(extra_kg=ballast_g * 1e-3)[0][0] - base,
            "plate_time": race(extra_area_m2=plate_cm2 * 1e-4)[0][0] - base,
            "coast_force": force + open_["force"] + drag * open_["drag"] * coast_speed ** 2,
            "impulse": open_["thrust"] * impulse * volume,
            "burn_time": (curve.s_knee - curve.entry(gas / volume) + curve.s_vapour) * volume / (area * open_["area"]),
            "drag": open_["drag"],
        }
        self.wanted = {"ms_per_gram": (race(extra_kg=1e-3)[0][0] - base) * 1e3,
                       "ms_per_percent_drag": (race(drag_scale=1.01)[0][0] - base) * 1e3, **self.draws}
        fine = np.all([np.isfinite(v) for v in (*self.predicted.values(), *self.wanted.values())], axis=0)
        weight = np.where(fine, np.exp(-0.5 * ((np.where(fine, base, 0) - known_time) / spread) ** 2), 0.0)
        self.keep = np.flatnonzero(weight > weight.max() * 1e-6)
        self.weight = weight[self.keep] / weight[self.keep].sum()
        self.seed = seed

    def summary(self, values):
        """(mean, standard deviation) of an array over the draws that fit the known time."""
        kept = values[self.keep]
        mean = np.average(kept, weights=self.weight)
        return float(mean), float(np.sqrt(np.average((kept - mean) ** 2, weights=self.weight)))

    def left(self, *measurements, wanted=WANTED, truths=300):
        """Expected standard deviation left in each wanted quantity after these measurements together.

        `wanted` may also name the open factors themselves: thrust, area, drag, force.
        """
        rng = np.random.default_rng(self.seed + 1)
        picks = rng.choice(len(self.keep), truths, p=self.weight)
        misfit = np.zeros((truths, len(self.keep)))
        for measurement in measurements:
            for name, noise in zip(measurement.reads, measurement.noise):
                y = self.predicted[name][self.keep]
                misfit += ((y[picks] + rng.normal(0, noise, truths))[:, None] - y) ** 2 / noise ** 2
        weight = np.exp(-0.5 * (misfit - misfit.min(axis=1, keepdims=True))) * self.weight
        weight /= weight.sum(axis=1, keepdims=True)
        out = {}
        for name in wanted:
            q = self.wanted[name][self.keep]
            mean = weight @ q
            out[name] = float(np.sqrt(np.mean(weight @ q ** 2 - mean ** 2)))
        return out

    def rank(self, candidates):
        """[(label, left, doubt removed per hour)], best first; doubt is the mean over WANTED of sd / present sd."""
        now = {name: self.summary(self.wanted[name])[1] for name in WANTED}
        rows = []
        for candidate in candidates:
            left = self.left(candidate)
            removed = 1 - np.mean([left[name] / now[name] for name in WANTED])
            rows.append((candidate.label, left, float(removed / candidate.effort)))
        return sorted(rows, key=lambda row: -row[2])
