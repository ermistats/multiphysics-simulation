# © 2026 Ermis Tatsis. All rights reserved.
"""Why a car needs the time it needs, and why two cars differ, in parts that add up.

One run
    energy   W_thrust = K_car + K_wheels + W_drag + W_resistance + E_gas
             K_car = m_f v_f^2 / 2 (car, shell, gas still on board),  K_wheels = m_rot v_f^2 / 2,
             E_gas = integral of mdot v^2 / 2 dt: motion given to gas that then left the car.
             All works are integrated as extra states, so the balance tests the integration.
    pace     t_f = L / v_top + integral of (1/v - 1/v_top) dx, split at the point of top speed
             into getting up to speed and slowing down
    losses   t_f = t(same thrust and mass only) + drag + resistance + wheel spin, as Shapley values

Two cars
    Let N be the inputs that differ and t(S) the time of the first car with the inputs in S
    replaced by the second car's. The share of input i is its Shapley value

        phi_i = sum over S without i of |S|! (|N|-|S|-1)! / |N|! [t(S + i) - t(S)]

    the average effect of switching i over every order of switching. The shares add up to the
    whole difference exactly, whatever the interactions, and equal cars get zero. Because the
    value is linear in t, the same holds for the time to every point of the track.

Every number in the sentences is taken from the run. They describe the model, not a measurement.
"""

from dataclasses import dataclass, field
import math

import numpy as np
from scipy.integrate import solve_ivp

from . import ensemble

LOSSES = {"drag": "air drag", "resistance": "running resistance", "wheel_spin": "spinning up the wheels"}


def shapley(values):
    """Shapley values from a table over all 2^k subsets (bit i set: input i switched), axis 0."""
    values = np.asarray(values, float)
    k = int(math.log2(len(values)))
    masks = np.arange(len(values))
    size = np.array([bin(m).count("1") for m in masks])
    parts = np.empty((k,) + values.shape[1:])
    for i in range(k):
        without = masks[masks & (1 << i) == 0]
        weight = np.array([math.factorial(s) * math.factorial(k - s - 1) for s in size[without]]) / math.factorial(k)
        parts[i] = np.tensordot(weight, values[without | (1 << i)] - values[without], axes=1)
    return parts


@dataclass
class RunExplanation:
    finish_time: float
    finish_speed: float
    top_speed: float
    top_speed_at: float
    energy: dict            # J; thrust = car + wheels + drag + resistance + gas
    energy_residual: float  # J, what the balance fails to close by
    jet_energy: float       # J, integral of mdot u_e^2 / 2
    pace: dict              # s; at_top_speed + getting_up_to_speed + slowing_down = finish time
    losses: dict            # s; thrust_and_mass_only + drag + resistance + wheel_spin = finish time
    marks: np.ndarray       # m
    times: np.ndarray       # s, arrival at each mark
    energy_along: dict      # J, each entry of `energy` up to each mark
    losses_along: dict      # s, each entry of `losses` up to each mark
    sentences: list = field(default_factory=list)


def _energy_run(flat, marks):
    """The race with its works as extra states: (event time, end state, states at the marks, top speed)."""
    cartridge = ensemble.cartridge_of(flat)
    loaded, rotational, drag, force, _, _, gas0 = (float(q) for q in ensemble.physical(flat))
    track = flat["track_m"]

    def rates(_, y):
        v = y[1]
        flow, thrust, _, _, exhaust = cartridge(y[2])
        a = (thrust - drag * v * v - force) / (loaded - gas0 + y[2] + rotational)
        return [v, a, -flow, thrust * v, drag * v ** 3, force * v, flow * v * v / 2, flow * exhaust ** 2 / 2]

    def finish(_, y):
        return y[0] - track

    def top(_, y):
        return rates(0, y)[1]
    finish.terminal, finish.direction, top.direction = True, 1, -1
    run = solve_ivp(rates, (0, 10), [0, 0, gas0, 0, 0, 0, 0, 0], method="DOP853", events=(finish, top),
                    dense_output=True, max_step=2e-3, rtol=1e-11, atol=1e-13)
    if not len(run.t_events[0]):
        raise ValueError("The car does not reach the finish line.")
    end, last = float(run.t_events[0][0]), run.y_events[0][0]
    peak = run.y_events[1][np.argmax(run.y_events[1][:, 1])] if len(run.t_events[1]) else last
    t = run.t
    arrival = np.interp(marks, run.y[0], t)
    for _ in range(4):                      # Newton on the dense position
        x, v = run.sol(arrival)[:2]
        arrival = np.where(marks > 0, np.clip(arrival - (x - marks) / np.where(v > 0, v, 1), 0, end), 0.0)
    return end, last, run.sol(arrival), arrival, peak, loaded - gas0, rotational


def explain_run(flat, marks=None):
    """The full account of one race (a flat dictionary, ensemble.inputs)."""
    track = flat["track_m"]
    marks = np.linspace(0, track, 21) if marks is None else np.asarray(marks, float)
    end, last, along, arrival, peak, shell, rotational = _energy_run(flat, marks)

    def entries(y):
        return {"thrust": y[3], "car": (shell + y[2]) * y[1] ** 2 / 2, "wheels": rotational * y[1] ** 2 / 2,
                "drag": y[4], "resistance": y[5], "gas": y[6]}
    energy = {name: float(value) for name, value in entries(last).items()}
    residual = energy["thrust"] - sum(value for name, value in energy.items() if name != "thrust")
    top_speed, top_at = float(peak[1]), float(peak[0])
    top_time = end if top_at >= track else float(ensemble.race_many(flat, [top_at])[0][0, 0])
    pace = {"at_top_speed": track / top_speed, "getting_up_to_speed": top_time - top_at / top_speed,
            "slowing_down": end - top_time - (track - top_at) / top_speed}

    # The loss budget: every combination of drag, resistance and wheel spin switched on.
    loaded, spin, drag, force, area, volume, gas = ensemble.physical(flat)
    bits = (np.arange(8)[:, None] >> np.arange(3)) & 1
    curve = ensemble.discharge(flat)
    stations = np.append(marks, track)
    table = ensemble.drive(curve, loaded, spin * bits[:, 2], drag * bits[:, 0], force * bits[:, 1],
                           area, volume, gas, stations)[0].T
    parts = shapley(table)
    losses_along = {"thrust_and_mass_only": table[0, :-1], **dict(zip(LOSSES, parts[:, :-1]))}
    losses = {"thrust_and_mass_only": float(table[0, -1]), **{k: float(p) for k, p in zip(LOSSES, parts[:, -1])}}
    result = RunExplanation(end, float(last[1]), top_speed, top_at, energy, residual, float(last[7]), pace, losses,
                            marks, arrival, entries(along), losses_along)
    result.sentences = _run_sentences(result, track)
    return result


def _ms(seconds):
    return f"{abs(seconds) * 1e3:.1f} ms"


def _start(text):
    """The text with a capital first letter, the rest as given."""
    return text[0].upper() + text[1:]


def _listed(items):
    return items[0] if len(items) == 1 else ", ".join(items[:-1]) + " and " + items[-1]


def _run_sentences(r, track):
    out = [f"The car needs {r.finish_time:.3f} s for {track:g} m and crosses the line at {r.finish_speed:.1f} m/s."]
    text = (f"Its top speed is {r.top_speed:.1f} m/s, at {r.top_speed_at:.1f} m. Held all the way, that speed would give "
            f"{r.pace['at_top_speed']:.3f} s: getting up to speed costs {_ms(r.pace['getting_up_to_speed'])}")
    slowing = r.pace["slowing_down"]
    out.append(text + (f" and slowing down after the top speed costs {_ms(slowing)}." if slowing > 5e-5 else
                       ", and the car does not slow down before the line."))
    lost = sorted(((name, r.losses[name]) for name in LOSSES), key=lambda item: -item[1])
    out.append(f"With this thrust and mass alone the time would be {r.losses['thrust_and_mass_only']:.3f} s. "
               + _start(_listed([f"{LOSSES[name]} costs {_ms(value)}" for name, value in lost])) + ".")
    work = r.energy["thrust"]
    places = {"car": "is still in the motion of the car at the line", "drag": "goes into the air as drag",
              "resistance": "goes into running resistance", "wheels": "is in the spinning wheels at the line",
              "gas": "left with the gas, which had been brought up to speed on board"}
    shares = sorted(places, key=lambda name: -r.energy[name])
    out.append(f"The thrust does {work:.1f} J of work on the car: "
               + _listed([f"{100 * r.energy[name] / work:.0f} % {places[name]}" for name in shares]) + ".")
    out.append(f"The jet itself carries {r.jet_energy:.0f} J, so {100 * work / r.jet_energy:.0f} % of it becomes work on the car.")
    return out


@dataclass
class Difference:
    first_time: float
    second_time: float
    parts: dict             # {input: s}; adds up to second_time - first_time
    alone: dict             # {input: s} switching this input only: does not add up when inputs interact
    values: dict            # {input: (first, second)}
    marks: np.ndarray
    along: dict             # {input: s at each mark}; adds up to the gap at every mark
    gap: np.ndarray         # s, second minus first at each mark
    sentences: list = field(default_factory=list)

    @property
    def total(self):
        return self.second_time - self.first_time


def explain_difference(first, second, marks=None, names=("the first car", "the second car")):
    """Attribute the time difference of two flat dictionaries to the inputs that differ."""
    if first["track_m"] != second["track_m"]:
        raise ValueError("Compare two cars over the same distance.")
    track = first["track_m"]
    marks = np.linspace(0, track, 21) if marks is None else np.asarray(marks, float)
    differing = [name for name in ensemble.INPUTS if first[name] != second[name]]
    k = len(differing)
    bits = (np.arange(2 ** k)[:, None] >> np.arange(k)) & 1
    table = dict(first)
    for i, name in enumerate(differing):
        table[name] = np.where(bits[:, i] == 1, second[name], first[name])
    times = ensemble.race_many(table, np.append(marks, track))[0]
    if np.isnan(times).any():
        raise ValueError("A car made of mixed inputs does not reach the finish line, so no fair split exists.")
    parts = shapley(times) if k else np.empty((0, len(marks) + 1))
    result = Difference(float(times[0, -1]), float(times[-1, -1]),
                        {name: float(p) for name, p in zip(differing, parts[:, -1])},
                        {name: float(times[1 << i, -1] - times[0, -1]) for i, name in enumerate(differing)},
                        {name: (first[name], second[name]) for name in differing},
                        marks, dict(zip(differing, parts[:, :-1])), times[-1, :-1] - times[0, :-1])
    result.sentences = _difference_sentences(result, names)
    return result


def _reached(marks, curve, share):
    """First distance at which a curve reaches a share of its final value (linear between marks)."""
    final = curve[-1] * share
    k = int(np.argmax(np.abs(curve) >= abs(final) * (1 - 1e-12)))
    if k == 0:
        return float(marks[0])
    return float(np.interp(abs(final), sorted(np.abs(curve[k - 1:k + 1])), marks[k - 1:k + 1]))


def _difference_sentences(d, names):
    first, second = names
    if abs(d.total) < 5e-6:
        out = [f"{_start(second)} and {first} need the same time to 0.01 ms, {d.second_time:.4f} s."]
    else:
        out = [f"{_start(second)} is {_ms(d.total)} {'faster' if d.total < 0 else 'slower'} than {first}: "
               f"{d.second_time:.4f} s against {d.first_time:.4f} s."]
    for name, part in sorted(d.parts.items(), key=lambda item: -abs(item[1])):
        label, unit, _ = ensemble.INPUTS[name]
        before, after = d.values[name]
        effect = "makes no difference to 0.1 ms" if abs(part) < 5e-5 else (
            f"makes it {_ms(part)} {'faster' if part < 0 else 'slower'}")
        text = f"{_start(label)} of {after:.4g} instead of {before:.4g} {unit}".rstrip() + f" {effect}"
        if abs(part) >= 5e-5:
            text += f"; half of that has built up by {_reached(d.marks, d.along[name], 0.5):.0f} m"
        out.append(text + ".")
    if len(d.parts) > 1:
        together, alone = (f"{sum(shares.values()) * 1e3:+.1f} ms" for shares in (d.parts, d.alone))
        out.append(f"The parts add up to {together}" + ("." if alone == together else
                   f"; switched one at a time they would give {alone}, because the inputs affect each other."))
    widest = int(np.argmax(np.abs(d.gap)))
    if abs(d.gap[widest]) > abs(d.gap[-1]) + 5e-5:
        out.append(f"The gap was wider earlier: {_ms(d.gap[widest])} at {d.marks[widest]:.0f} m.")
    return out
