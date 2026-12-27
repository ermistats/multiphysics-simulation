# © 2026 Ermis Tatsis. All rights reserved.
"""The shape search: the model against brute force, the search against known minima, the loop with a formula in place of the wind tunnel.

The car of the loop is the measuring piece of known_solids.py, and its drag is made up: it has a known best shape.
"""

import contextlib
import copy
from dataclasses import replace
from functools import partial
import json
import os
import signal
import subprocess
import sys
import threading
import time

import numpy as np
import pytest
from scipy.integrate import quad
from scipy.optimize import minimize
from scipy.stats import multivariate_normal

import known_solids
from sim4stem.analysis import ensemble, search as shape_search
from sim4stem.analysis.search import FINE, Log
from sim4stem.analysis.surrogate import Search, Surrogate, expected_gain, matern
from sim4stem.dynamics.trajectory import race
from sim4stem.geometry.bend import SLIDERS, Bend
from sim4stem.geometry.car import analyse
from sim4stem.models.car import CAR


# --- the model ----------------------------------------------------------------------------

@pytest.fixture(scope="module")
def small():
    """Nine noisy readings in three dimensions, with lengths and scale given."""
    rng = np.random.default_rng(3)
    x, variance = rng.random((9, 3)), rng.uniform(0.01, 0.3, 9)
    return x, 5 + 3 * x[:, 0] - x[:, 1] ** 2 + rng.normal(0, variance ** 0.5), variance, np.array([0.5, 0.9, 3.0]), 1.7


def test_prediction_is_the_conditional_normal(small):
    """Against the joint normal law of readings and new values, with a constant that is almost free."""
    x, y, variance, lengths, scale = small
    new, wide = np.random.default_rng(4).random((5, 3)), 1e5
    joint = scale ** 2 * matern(np.concatenate([x, new]), np.concatenate([x, new]), lengths) + wide
    own, cross, there = joint[:9, :9] + np.diag(variance), joint[9:, :9], joint[9:, 9:]
    mean = cross @ np.linalg.solve(own, y)
    spread = np.sqrt(np.diag(there - cross @ np.linalg.solve(own, cross.T)))
    found = Surrogate(x, y, variance, lengths, scale).predict(new)
    assert found[0] == pytest.approx(mean, rel=1e-4) and found[1] == pytest.approx(spread, rel=1e-4)


def test_the_covariance_is_matern(small):
    """Written out for one pair, and 1 at the same place."""
    a, b, lengths = np.array([[0.1, 0.2, 0.3]]), np.array([[0.4, 0.1, 0.9]]), small[3]
    far = 5 ** 0.5 * ((0.3 / 0.5) ** 2 + (0.1 / 0.9) ** 2 + (0.6 / 3.0) ** 2) ** 0.5
    assert matern(a, b, lengths)[0, 0] == pytest.approx((1 + far + far ** 2 / 3) * np.exp(-far)) and matern(a, a, lengths)[0, 0] == 1


def test_likelihood_is_the_integral_over_the_constant(small):
    x, y, variance, lengths, scale = small
    law = multivariate_normal(np.zeros(9), scale ** 2 * matern(x, x, lengths) + np.diag(variance))
    whole = quad(lambda c: law.pdf(y - c), y.mean() - 15, y.mean() + 15, epsabs=0, epsrel=1e-9)[0]
    assert Surrogate(x, y, variance, lengths, scale)._solve(lengths, scale) == pytest.approx(np.log(whole), abs=1e-6)


def test_left_out_readings_are_foretold_by_the_others(small):
    x, y, variance, lengths, scale = small
    mean, spread = Surrogate(x, y, variance, lengths, scale).left_out()
    for k in range(9):
        rest = np.arange(9) != k
        there, wide = Surrogate(x[rest], y[rest], variance[rest], lengths, scale).predict(x[k])
        assert mean[k] == pytest.approx(there[0]) and spread[k] == pytest.approx((wide[0] ** 2 + variance[k]) ** 0.5)


def test_expected_gain_is_the_mean_of_the_gains():
    for mean, spread, best in ((1.0, 0.5, 1.2), (3.0, 1.0, 1.0), (0.0, 0.1, 1.0)):
        whole = quad(lambda f: (best - f) * np.exp(-0.5 * ((f - mean) / spread) ** 2) / spread / (2 * np.pi) ** 0.5, mean - 12 * spread, min(best, mean + 12 * spread))[0]
        assert expected_gain(mean, spread, best) == pytest.approx(whole, rel=1e-6)
    assert expected_gain(1.0, 0.0, 2.0) == pytest.approx(1.0) and expected_gain(2.0, 0.0, 1.0) == 0


def test_the_stated_noise_is_believed():
    """The same place read 16 times is known four times better, and noise as large as the signal is not taken for shape."""
    x = np.zeros((16, 2))
    assert Surrogate(np.concatenate([x, np.ones((1, 2))]), np.zeros(17), 0.04, 1.0, 100.0).predict(x[:1])[1][0] == pytest.approx(0.05, rel=1e-3)
    rng = np.random.default_rng(1)
    x, y = rng.random((40, 3)), rng.standard_normal(40)
    mean, _ = Surrogate(x, y, 1.0).predict(rng.random((200, 3)))
    assert mean.std() < 0.35
    assert Surrogate(x, y, 1e-4).left_out()[1].mean() > 0.6             # called exact, the same readings must be rough


def test_flat_directions_are_found():
    x = np.random.default_rng(2).random((40, 4))
    lengths = Surrogate(x, np.sin(5 * x[:, 1]), 1e-4).lengths
    assert lengths[1] < 1 and np.delete(lengths, 1).min() > 5 * lengths[1]


# --- the search alone, on functions with a known minimum ----------------------------------

def branin(place):
    """Minimum 0.397887, at three places."""
    a, b = 15 * np.asarray(place).T[0] - 5, 15 * np.asarray(place).T[1]
    return (b - 5.1 / (4 * np.pi ** 2) * a * a + 5 / np.pi * a - 6) ** 2 + 10 * (1 - 1 / (8 * np.pi)) * np.cos(a) + 10


def hartmann(place):
    """Minimum -3.32237 in six dimensions."""
    a = np.array([[10, 3, 17, 3.5, 1.7, 8], [0.05, 10, 17, 0.1, 8, 14], [3, 3.5, 1.7, 10, 17, 8], [17, 8, 0.05, 10, 0.1, 14]])
    p = 1e-4 * np.array([[1312, 1696, 5569, 124, 8283, 5886], [2329, 4135, 8307, 3736, 1004, 9991],
                         [2348, 1451, 3522, 2883, 3047, 6650], [4047, 8828, 8732, 5743, 1091, 381]])
    return -(np.array([1, 1.2, 3, 3.2]) * np.exp(-(a * (np.asarray(place)[..., None, :] - p) ** 2).sum(axis=-1))).sum(axis=-1)


def hunt(function, dimensions, start, readings, noise=0.0, seed=0, **settings):
    """The Search after so many readings, and the place it calls the best."""
    search, random = Search(dimensions, start, seed=seed, **settings), np.random.default_rng(100 + seed)
    while len(search.y) < readings:
        place, _ = search.ask()
        search.tell(place, function(place) + noise * random.standard_normal(), max(noise, 1e-3) ** 2)
    return search, search.best(Surrogate(search.x, search.y, search.variance))[0]


def at_random(function, dimensions, readings, noise, tries=60):
    """Median of what the luckiest of as many random readings is really worth."""
    random = np.random.default_rng(0)
    places = random.random((tries, readings, dimensions))
    seen = function(places.reshape(-1, dimensions)).reshape(tries, readings)
    return np.median(seen[np.arange(tries), np.argmin(seen + noise * random.standard_normal(seen.shape), axis=1)])


def test_a_known_minimum_is_found():
    for seed in range(3):
        assert branin(hunt(branin, 2, 6, 25, seed=seed)[1]) < 0.45                   # of a function that reaches 308


def test_a_known_minimum_is_found_through_noise():
    """Noise of 2 on a function whose lowest tenth of places lies below 6.6."""
    found = [branin(hunt(branin, 2, 6, 30, 2.0, seed)[1]) for seed in range(5)]
    assert np.median(found) < 1.3 and max(found) < 3.5 and np.median(found) < 0.5 * at_random(branin, 2, 30, 2.0)


@pytest.mark.slow
def test_six_dimensions_with_noise():
    found = [hartmann(hunt(hartmann, 6, 12, 45, 0.1, seed)[1]) for seed in range(12)]
    assert np.median(found) < -2.9 and at_random(hartmann, 6, 45, 0.1) > -2.0


def test_a_known_part_of_the_cost_is_not_learnt():
    """The learnt part pulls to 0.2 and the known part to 0.8, five times as hard: the best place is 0.7."""
    search, best = hunt(lambda place: (place[0] - 0.2) ** 2, 1, 4, 12, 0.003, cost=lambda places, f: f + 5 * (places[:, 0] - 0.8) ** 2)
    assert best[0] == pytest.approx(0.7, abs=0.02)


def test_refused_places_are_never_chosen():
    """The minimum at (0.3, 0.3) is not allowed. The best allowed value is 0.02 at (0.4, 0.4)."""
    asked = []

    def limits(place):
        asked.append(tuple(place))
        return {"sum": place.sum() - 0.8, "never broken": 1.0}
    search, best = hunt(lambda place: ((place - 0.3) ** 2).sum(), 2, 5, 14, limits=limits)
    assert np.array(search.x).sum(axis=1).min() >= 0.8 and ((best - 0.3) ** 2).sum() < 0.0205
    assert len(set(asked)) < 60
    with pytest.raises(ValueError, match="allowed"):
        Search(2, 5, limits=lambda place: {"none": -1.0}).ask()


def test_the_start_is_spread_and_begins_where_it_is_told():
    search, _ = hunt(lambda place: 0.0, 2, 16, 17, first=np.array([0.11, 0.22]))
    assert search.x[0].tolist() == [0.11, 0.22]
    quarters = np.floor(np.array(search.x[1:]) * 4).astype(int)
    assert len(np.unique(quarters, axis=0)) == 16                       # one in each of 4 x 4 squares


def test_room_that_only_a_reading_shows_is_learnt():
    """The bottom at 0.2 has no room: what is told with each reading falls below zero left of 0.5. The best place left is 0.5."""
    search = Search(1, 4, seed=2)
    while len(search.y) < 16:
        place, _ = search.ask()
        search.tell(place, (place[0] - 0.2) ** 2, 1e-6, (place[0] - 0.5, 1e-4))
    best = search.best(Surrogate(search.x, search.y, search.variance))[0]
    assert 0.48 <= best[0] < 0.52                                       # less room than none by no more than twice its error, 0.01
    assert sum(x[0] < 0.45 for x in search.x[5:]) <= 2                  # it stops asking where there is none


# --- the loop, with a formula for the drag -------------------------------------------------

BEST = {"front_ramp": 1.5, "nose": -0.5, "side_width": 1.0, "side_floor": 5.0, "side_tail": -6.0, "back_height": -3.0, "tail_length": -2.0, "tail_width": -1.0}


class Quick(Bend):
    """A car whose rules take no time: those of the real check are in test_bend.py. This one allows BEST and refuses about a sixth."""

    def room(self, values):
        return {"made up": 8.0 + values["side_tail"], "never broken": 1.0}


@pytest.fixture(scope="module")
def bent():
    return Quick(analyse(known_solids.build().mesh, unit="m"), density={"body": 0.2, "*": 0.5}, tolerance=0.5)


@pytest.fixture
def loose(bent):
    """The same car, not yet kept in any file."""
    return copy.copy(bent)


def formula(bend, values, cell_mm, seed=0, shift=0.0):
    """Drag of 15 cm2 at BEST and more elsewhere, 24 for the car itself. Fine cells read 5 % less; a lower nose lifts the front axle less."""
    away = ((bend.place(values) - bend.place(BEST)) ** 2).sum()
    cda = (15 + 15 * away) * (0.95 if cell_mm < 1 else 1) * (1 + 0.004 * seed)
    return {"cell_mm": cell_mm, "seed": seed, "shift": shift, "cda": cda, "error": 0.05, "front_lift": 9 + 1.5 * values["nose"], "seconds": 0}


def quiet(*words, **settings):
    pass


@pytest.fixture(scope="module", autouse=True)
def fewer_places():
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(shape_search, "Search", partial(Search, pool=300))
        yield


@pytest.fixture(scope="module")
def flown(bent, tmp_path_factory):
    log = Log(tmp_path_factory.mktemp("search") / "file.json", bent, start=8, tag="one")
    shape_search.explore(log, 18, formula, quiet)
    shape_search.prove(log, shape_search.chosen(log), flight=formula, say=quiet)
    return log


def away(bent, shape):
    return ((bent.place(shape["values"]) - bent.place(BEST)) ** 2).sum()


def true_time(bent, place, start=None):
    """ms: the race with the formula's drag and the exact mass, no reading in it."""
    low, high = np.array(list(bent.limits.values())).T
    drag = [15 + 15 * ((bent.place(one) - place_) ** 2).sum() for one, place_ in ((BEST, place), (BEST, bent.place(bent.first)))]
    return 1e3 * float(shape_search.seconds(CAR.mass_g + bent.grams(dict(zip(bent.limits, low + place * (high - low)))), shape_search.START_CDA * drag[0] / drag[1]))


def test_the_known_best_shape_is_approached(bent, tmp_path):
    """The best shape is some 67 ms faster than the car, by the air and by its mass. The flights of a night, 40 with 16 of them spread
    evenly, find at least 0.9 of that (0.97 to 0.98 for four seeds); the spread start finds 0.58 to 0.83 of it."""
    log = Log(tmp_path / "best.json", bent, start=16, tag="one")
    shape_search.explore(log, 40, formula, quiet)
    first = true_time(bent, bent.place(bent.first))
    possible = first - minimize(lambda place: true_time(bent, place), bent.place(BEST), method="Nelder-Mead", bounds=[(0, 1)] * 8, options={"maxfev": 1500}).fun
    found = [first - true_time(bent, bent.place(shape["values"])) for shape in log.shapes]
    chosen = found[log.shapes.index(shape_search.chosen(log)[1])]
    assert possible > 60 and max(found[:17]) < 0.85 * possible and chosen > 0.9 * possible
    assert [shape["how"] for shape in log.shapes[:17]] == ["start"] + ["spread"] * 16 and {shape["how"] for shape in log.shapes[17:]} == {"search"} and log.shapes[0]["values"] == bent.first


def test_every_flown_shape_had_room(bent, flown):
    assert all(min(bent.room(shape["values"]).values()) >= 0 for shape in flown.shapes)
    assert all(min(bent.room(values).values()) < 0 for values in flown.data["refused"])


def test_a_stopped_search_goes_on_as_if_it_had_not_been(bent, flown, tmp_path):
    """Stopped after 3 and 10 shapes, and once in the middle of a flight."""
    path, calls = tmp_path / "again.json", []

    def failing(*order):
        calls.append(order)
        if len(calls) == 6:
            raise shape_search.Stopped("the power went")
        return formula(*order)
    shape_search.explore(Log(path, bent, start=8, tag="one"), 3, failing, quiet)
    with pytest.raises(shape_search.Stopped):
        shape_search.explore(Log(path, bent), 14, failing, quiet)
    held = json.loads(path.read_text())["shapes"]
    assert len(held) == 6 and [len(shape["readings"]) for shape in held] == [1, 1, 1, 1, 1, 0]
    for until in (10, 14):
        shape_search.explore(Log(path, bent), until, failing, quiet)
    again = json.loads(path.read_text())
    assert [one["values"] for one in again["shapes"]] == [one["values"] for one in flown.shapes[:14]]
    assert again["refused"] == flown.data["refused"][:len(again["refused"])]
    away_ = bent.values(np.full(8, 0.3))
    path.write_text(json.dumps({**again, "refused": [away_]}))
    assert Log(path, bent).search().refused[0] == pytest.approx(bent.place(away_)) and set(again["rooms"][",".join(f"{name}={v:g}" for name, v in again["shapes"][1]["values"].items() if v)]) <= {"made up", "never broken"}


def test_shapes_by_hand_are_flown_once_and_learnt_from(bent, tmp_path):
    log, asked = Log(tmp_path / "hand.json", bent, start=8, tag="one"), []

    def counted(bend, values, *rest):
        asked.append(values)
        return formula(bend, values, *rest)
    shape_search.explore(log, 1, counted, quiet)
    for _ in range(2):
        shape_search.attempt(log, {"nose": -0.5, "side_width": 1.0}, counted, quiet)
    assert asked == [bent.first, {**bent.first, "nose": -0.5, "side_width": 1.0}] and log.shapes[1]["how"] == "by hand"
    assert len(log.search().y) == 2 and "and 1 by hand" in shape_search.describe(log)
    with pytest.raises(ValueError, match="refused: made up"):
        shape_search.attempt(log, {"side_tail": -9.0}, counted, quiet)
    with pytest.raises(ValueError, match="The sliders are front_ramp"):
        shape_search.attempt(log, {"noze": 1.0}, counted, quiet)
    shape_search.explore(log, 3, counted, quiet)
    assert [shape["how"] for shape in log.shapes] == ["start", "by hand", "spread"] and len(asked) == 3


def test_no_place_is_flown_twice_alike_nor_three_times(tmp_path):
    """The drag falls towards a corner of the limits of two sliders, where the model wants to go again and again."""
    pair = Quick(analyse(known_solids.build().mesh, unit="m"), {name: SLIDERS[name] for name in ("side_floor", "side_tail")}, {"*": 0.0}, 0.5)
    seen = []

    def corner(bend, values, cell_mm, seed, shift):
        seen.append((tuple(values.values()), seed, shift))
        return {"cell_mm": cell_mm, "seed": seed, "shift": shift, "cda": 15 + 3 * float(np.abs(bend.place(values) - (0, 1)).sum()), "error": 0.05, "front_lift": 9.0, "seconds": 0}
    log = Log(tmp_path / "corner.json", pair, start=4, tag="one")
    shape_search.explore(log, 16, corner, quiet)
    assert len(seen) == 16 == log.flights and len(set(seen)) == 16
    places = np.array([pair.place(shape["values"]) for shape in log.shapes])
    apart = np.abs(places[:, None] - places[None]).max(axis=2) + np.eye(len(places))
    assert apart[5:].min() >= shape_search.APART and max(len(shape["readings"]) for shape in log.shapes) == 2
    again = [entry for entry in seen if entry[1] == 1]
    assert again and all(shift == 0.5 for _, _, shift in again)
    log.shapes[-1]["failed"] = {"1 one": 2}                             # a shape whose flights fail is not asked for again either
    assert log.search().looks[-1] == 2


def test_a_new_solver_starts_the_readings_anew(bent, flown, tmp_path):
    """Readings of two solvers are never mixed: the shapes stay, and the car itself is flown first."""
    path, order = tmp_path / "two.json", []
    path.write_text(json.dumps(flown.data))
    log = Log(path, bent)

    def other(bend, values, *rest):
        order.append(values)
        return {**formula(bend, values, *rest), "cda": 2 * formula(bend, values, *rest)["cda"], "solver": "two"}
    assert not log.take(log.shapes[2], {**other(bent, log.shapes[2]["values"], 1.0)}, quiet)
    assert log.flown == [] and shape_search.describe(log).startswith("Nothing")     # one new reading, and nothing to compare it with
    order.clear()
    shape_search.repeat(log, 2, other, quiet)
    assert len(log.flown) == 2 and len(log.both) == 0 and log.data["solver"] == "two"
    shape_search.explore(log, 4, other, quiet)
    assert order == [shape["values"] for shape in (flown.shapes[0], flown.shapes[0], flown.shapes[1], flown.shapes[3])] and len(log.shapes) == 18
    assert log.drag(log.shapes[1])[0] == pytest.approx(2 * flown.drag(flown.shapes[1])[0])


def test_a_solver_that_changes_during_the_proof_starts_everything_anew(bent, tmp_path, monkeypatch):
    """Through main(): six shapes, and the wind tunnel changes at the second fine flight. In the end all that counts was flown by the new one."""
    calls = []

    def changing(bend, values, cell_mm, seed, shift, **settings):
        calls.append(cell_mm)
        return {**formula(bend, values, cell_mm, seed, shift), "solver": "old" if calls.count(FINE) < 2 else "new"}
    monkeypatch.setattr(shape_search, "fly", changing)
    monkeypatch.setattr(shape_search, "ready", lambda file: bent)
    assert shape_search.main([str(tmp_path / "main.json"), "--shapes", "6", "--repeats", "2", "--prove", "1"]) == 0
    log = Log(tmp_path / "main.json", bent)
    assert log.data["solver"] == "new" and len(log.flown) == 6 and [len(log.runs(shape, FINE)) for shape in log.both] == [2, 2]
    assert calls == [1.0] * 7 + [FINE] * 2 + [1.0] * 7 + [FINE] * (calls.count(FINE) - 2)


def test_repeats_differ_even_when_the_solver_changes_between_them(bent, tmp_path):
    """The third flight of the car is the first of a new solver. Those that follow have the disturbances that it has not had."""
    log, looks = Log(tmp_path / "new.json", bent, start=4, tag="one"), []

    def changing(bend, values, cell_mm, seed, shift):
        looks.append((seed, shift))
        return {**formula(bend, values, cell_mm, seed, shift), "solver": "one" if len(looks) < 3 else "two"}
    shape_search.explore(log, 1, changing, quiet)
    shape_search.repeat(log, 3, changing, quiet)
    assert looks == [(0, 0.0), (1, 0.5), (2, 0.0), (0, 0.0), (1, 0.5)] and sorted(run["seed"] for run in log.runs(log.shapes[0])) == [0, 1, 2]


def test_other_limits_or_sliders_keep_every_shape_that_still_means_the_same(bent, flown, tmp_path):
    """A file whose nose had other limits, whose tail_width did something else and that knew one slider more, which only one shape used."""
    data = json.loads(json.dumps(flown.data))
    data["limits"]["nose"], data["sliders"]["tail_width"], data["sliders"]["gone"] = [-9, 9], "other", "x"
    for k, shape in enumerate(data["shapes"]):
        shape["values"] = {**{name: value for name, value in shape["values"].items() if name != "tail_length"}, "gone": float(k == 3), "tail_width": 0.0 if k < 5 else 1.0}
    path = tmp_path / "other.json"
    path.write_text(json.dumps(data))
    log = Log(path, bent)
    assert [shape["readings"][0]["cda"] for shape in log.shapes] == [flown.shapes[k]["readings"][0]["cda"] for k in (0, 1, 2, 4)] and len(log.data["set_aside"]) == len(flown.shapes) - 4
    assert all(list(shape["values"]) == list(bent.limits) and shape["values"]["tail_length"] == 0 for shape in log.shapes)
    assert log.data["limits"]["nose"] == [-2.5, 0.5] and log.data["rooms"] == {}
    asked = []
    shape_search.explore(log, 5, lambda bend, values, *rest: asked.append(values) or formula(bend, values, *rest), quiet)
    assert len(asked) == 1 and len(Log(path, bent).data["set_aside"]) == len(flown.shapes) - 4


def test_a_new_weight_changes_the_time_and_no_flight(bent, flown, tmp_path, monkeypatch):
    """The file of a car of 48 g, opened when it weighs 51: the same readings, and what a shape loses is worth something."""
    path = tmp_path / "weight.json"
    path.write_text(json.dumps(flown.data))
    lighter = next(shape for shape in flown.shapes if bent.grams(shape["values"]) < -1)
    k = flown.shapes.index(lighter)
    found = {}
    for grams in (48.0, 51.0):
        monkeypatch.setattr(shape_search, "CAR", replace(CAR, mass_g=grams))
        log = Log(path, bent)
        found[grams] = shape_search.gain(log, log.shapes[k])
        assert len(log.flown) == len(flown.flown) and log.search().y == pytest.approx(flown.search().y)
    assert found[48.0].weight == 0 and found[51.0].weight == pytest.approx(9.2 * max(bent.grams(lighter["values"]), -3), rel=0.05)
    assert found[48.0].ratio == found[51.0].ratio and found[48.0].air == pytest.approx(found[51.0].air, rel=0.1)
    line = next(line for line in shape_search.describe(log).splitlines() if line.startswith(f"{k + 1:6d} ")) if f"\n{k + 1:6d} " in shape_search.describe(log) else None
    assert line is None or f"{found[51.0].weight:+8.1f}" in line


def test_only_the_ratio_to_the_car_itself_counts(bent, flown):
    """Fine cells read 5 % less for every shape, and the gain is the same."""
    best = flown.both[1]
    coarse, fine = shape_search.gain(flown, best), shape_search.gain(flown, best, FINE)
    assert coarse.ratio == pytest.approx(fine.ratio) and coarse.ratio == pytest.approx((15 + 15 * away(bent, best)) / (15 + 15 * away(bent, flown.shapes[0])))
    assert shape_search.gain(flown, flown.shapes[0]).total == 0 and coarse.air < -1
    assert coarse.error > 1.4 * fine.error                              # the coarse one has the larger error of the grid, and one flight instead of two


def test_time_is_that_of_the_race_with_ballast():
    assert shape_search.seconds(CAR.mass_g, 1e4 * CAR.drag_area_m2) == pytest.approx(race(CAR, ensemble.cartridge_of(ensemble.inputs(CAR))).finish_time, abs=2e-5)
    assert shape_search.seconds(45.0, 16.0) == shape_search.seconds(48.0, 16.0) < shape_search.seconds(48.2, 16.0) < shape_search.seconds(48.2, 16.5)


def lifted(flown, tmp_path, more, fine_more=None):
    """A copy of the finished search in which every bent shape lifts the front axle by so many cm2 more than the car does, with the drag's share taken out."""
    data = json.loads(json.dumps(flown.data))
    car = data["shapes"][0]["readings"][0]
    for shape in data["shapes"][1:]:
        for run in shape["readings"]:
            base = next(one for one in data["shapes"][0]["readings"] if one["cell_mm"] == run["cell_mm"])
            extra = more if fine_more is None or run["cell_mm"] == car["cell_mm"] else fine_more
            run["front_lift"] = base["front_lift"] + shape_search.drag_lever() * (run["cda"] - base["cda"]) + extra
    path = tmp_path / f"lift {more} {fine_more}.json"
    path.write_text(json.dumps(data))
    return Log(path, flown.bend)


def test_front_lift_is_judged_with_its_error(flown, tmp_path):
    """One flight of the car is known to 0.4 cm2 and so is one of a shape: 1.13 cm2 are twice the error of the difference."""
    log = lifted(flown, tmp_path, 1.05)
    shape = next(one for one in log.shapes[1:] if len(log.runs(one)) == 1)
    assert log.front_lift(shape) == pytest.approx((1.05, 0.4 * 2 ** 0.5)) and log.front_lift(log.shapes[0]) == (0, 0)
    assert not log.lifts_more(shape) and log.lift_word(shape) == "the same or cannot tell" and len(shape_search.chosen(log)) == 3
    assert log.search().best(Surrogate([[0.0] * 8, [1.0] * 8], [1.0, 2.0], 1.0))[0].tolist() != log.search().x[0].tolist()
    log = lifted(flown, tmp_path, 1.3)
    assert all(log.lifts_more(one) for one in log.shapes[1:]) and shape_search.chosen(log) == log.shapes[:1]
    text = shape_search.describe(log)
    assert "MORE" in text and "nothing here is a proven gain" in text
    log = lifted(flown, tmp_path, -1.3)
    assert log.lift_word(log.shapes[1]) == "less" and not log.lifts_more(log.shapes[1])
    # Marked in the fine cells only: the proof decides again.
    log = lifted(flown, tmp_path, 0.0, 3.0)
    assert len(shape_search.chosen(log)) == 3 and "nothing here is a proven gain" in shape_search.describe(log)


def test_a_coasting_car_presses_its_nose_down():
    """Moments about the rear contact patches, written out: the car slows by D / (m + 4 I / r2), and its wheels slow with it. For the car
    of models/car.py the share is 0.177, as the review of 27 December found by itself."""
    drag, m, tank, h, tank_h = 1.0, 51.0, 29.588889 - ensemble.inputs(CAR)["gas_g"], 21.1, 34.0
    spin, r = 4 * 1.657 / 1.425 ** 2, 14.25                             # g and mm
    slowing = drag / (m + tank + spin)
    pressed = slowing * (m * h + tank * tank_h + spin * r) / 138.0
    assert shape_search.drag_lever() == pytest.approx(pressed, rel=1e-6) and pressed == pytest.approx(0.177, abs=0.001)


def test_less_drag_gives_the_nose_less_help(flown, tmp_path):
    """The reviewer's example: 1.5 cm2 less drag and 0.2 cm2 less lift in the tunnel are 0.07 cm2 more lift on the track."""
    log = lifted(flown, tmp_path, 0.0)
    car, shape = log.shapes[0]["readings"][0], next(one for one in log.shapes[1:] if len(log.runs(one)) == 1)
    shape["readings"][0].update(cda=car["cda"] - 1.5, front_lift=car["front_lift"] - 0.2)
    assert log.front_lift(shape)[0] == pytest.approx(0.066, abs=0.001)


def test_scatter_begins_with_an_assumption_and_learns_from_repeats(bent, tmp_path):
    log = Log(tmp_path / "repeats.json", bent, start=8, tag="one")
    shape_search.repeat(log, 3, formula, quiet)                         # nothing to repeat yet
    assert log.shapes == [] and shape_search.describe(log) == "Nothing has been flown yet."
    shape_search.explore(log, 1, formula, quiet)
    assert log.repeat_error == shape_search.REPEAT_ERROR == 0.01
    shape_search.repeat(log, 3, formula, quiet)
    runs = log.shapes[0]["readings"]
    assert [(run["seed"], run["shift"]) for run in runs] == [(0, 0.0), (1, 0.5), (2, 0.0)]
    # Three flights 0.4 % apart, and the assumed 1 % counted as three more.
    assert log.repeat_error == pytest.approx(((3 * 0.01 ** 2 + 2 * 0.004 ** 2) / 5) ** 0.5, rel=2e-3) and "and 3 flights of your car" in shape_search.describe(log)
    assert log.drag(log.shapes[0])[0] == pytest.approx(1.004 * runs[0]["cda"])


def test_the_model_is_told_the_scatter_of_a_repeat(flown):
    """Not the error of the grid: with that as noise, drags 7 % apart look alike to it, and it proposes shapes that are worse than one made by hand."""
    search = flown.search()
    assert search.variance == pytest.approx([flown.drag(shape)[1] ** 2 for shape in flown.flown])
    single = next(k for k, shape in enumerate(flown.flown) if len(flown.runs(shape)) == 1)
    assert search.variance[single] == pytest.approx((flown.repeat_error * search.y[single]) ** 2)


def test_weak_drag_is_told_from_noise(bent, tmp_path):
    """The best shape has 10 % less drag than the car, a flight scatters by 0.8 %, and the 1 mm cells misjudge smoothly by up to 2 %.
    Both shapes that the search would prove have at least 2 % less drag than the car."""
    random, tilt = np.random.default_rng(12), np.random.default_rng(2).normal(size=8)

    def true(place):
        return 18.6 + 1.6 * float(((place - bent.place(BEST)) ** 2).sum()) * 1.5

    def weak(bend, values, cell_mm, seed, shift):
        place = bend.place(values)
        wrong = 1 + 0.02 * np.sin(3 * (place - 0.5) @ tilt / np.linalg.norm(tilt)) if cell_mm == 1 else 1
        return {**formula(bend, values, cell_mm, seed, shift), "cda": true(place) * wrong * (1 + 0.008 * random.standard_normal()), "front_lift": 9.0}
    log = Log(tmp_path / "weak.json", bent, start=10, tag="one")
    shape_search.explore(log, 24, weak, quiet)
    worst = max(true(bent.place(shape["values"])) / true(bent.place(bent.first)) for shape in shape_search.chosen(log)[1:])
    assert worst < 0.98


def report_with(flown, tmp_path, ratio, name):
    """The report when the best shape has this share of the car's drag in the fine cells."""
    data = json.loads(json.dumps(flown.data))
    fine = [[run for run in shape["readings"] if run["cell_mm"] == FINE] for shape in data["shapes"]]
    for runs in fine[1:]:
        for run, base in zip(runs, fine[0]):
            run["cda"], run["front_lift"] = ratio * base["cda"], base["front_lift"]
    for shape in data["shapes"][1:]:
        shape["readings"][0]["cda"] = ratio * data["shapes"][0]["readings"][0]["cda"]        # both cells agree
    path = tmp_path / name
    path.write_text(json.dumps(data))
    log = Log(path, flown.bend)
    return log, shape_search.gain(log, log.both[1], FINE), shape_search.describe(log)


def test_a_gain_by_the_air_has_to_beat_the_error_of_the_fine_cells(flown, tmp_path):
    """Two flights of each and 0.5 mm cells that may be wrong by half of what 1 mm cells are: 2 % less drag proves nothing, 6 % do."""
    log, found, text = report_with(flown, tmp_path, 0.98, "small.json")
    assert found.ratio_error == pytest.approx(0.98 * (log.repeat_error ** 2 + (0.5 * log.grid_error) ** 2) ** 0.5, rel=1e-6)
    assert not found.by_air and "Not proven" in text and "PROVEN:" not in text and f"0.5 mm cells by {50 * log.grid_error:.1f} % (assumed" in text
    log, found, text = report_with(flown, tmp_path, 0.94, "large.json")
    assert found.by_air and "PROVEN:" in text


def test_the_mass_is_given_for_light_parts_too(bent, flown, tmp_path):
    """The body has 0.2 g/cm3 here and the rest 0.5: at 0.16 a shape loses less. The verdict on both together holds for either."""
    log, found, text = report_with(flown, tmp_path, 1.0, "mass.json")
    shape = log.both[1]
    assert bent.grams(shape["values"], {"*": 0.16}) == pytest.approx(0.8 * bent.grams(shape["values"], {"body": 0.2, "*": 0.0}) + 0.32 * bent.grams(shape["values"], {"body": 0.0, "*": 0.5}))
    lost = bent.grams(shape["values"]), bent.grams(shape["values"], shape_search.LIGHT)
    assert lost[0] < lost[1] < 0 and found.weight == pytest.approx(9.2 * max(lost[0], -3), rel=0.05) and found.light == pytest.approx(9.2 * max(lost[1], -3), rel=0.05)
    assert f"{found.weight:+.1f} ms with the assumed densities, {found.light:+.1f} ms if" in text and "Scales decide this" in text
    heavy, sure = (shape_search.Gain(1.0, 0.01, 2.0, 1.0, -27.0, light) for light in (-3.0, -5.0))
    assert not heavy.whatever_the_densities and sure.whatever_the_densities and heavy.total == -25.0         # 2 ms lost by the air, error 1 ms
    parts = shape_search.changes(flown, flown.both[1])
    assert set(parts) == set(BEST) and sum(parts.values()) < -1


def flights(tmp_path, body):
    """A command to put before a flight that does not fly: a small program with `order`, `answer` and what is asked in `given`."""
    program = tmp_path / "queue.py"
    program.write_text("import json, os, pathlib, signal, sys, time\norder, answer = map(pathlib.Path, sys.argv[-2:])\ngiven = json.loads(order.read_text())\n"
                       "reading = {'values': given['values'], 'cell_mm': given['cell_mm'], 'seed': given['seed'], 'shift': given['shift'], 'cda': 20.0, 'error': 0.05, 'front_lift': 8.0}\n" + body)
    return [sys.executable, str(program)]


def test_a_flight_is_a_process_that_gets_a_small_order(loose, tmp_path):
    reading = shape_search.fly(loose, loose.first, 1.0, 3, 0.5, flights(tmp_path, "assert order.stat().st_size < 2000 and pathlib.Path(given['car']).exists()\nanswer.write_text(json.dumps(reading))"), tmp_path / "f" / "one.json")
    assert reading == {"cell_mm": 1.0, "seed": 3, "shift": 0.5, "cda": 20.0, "error": 0.05, "front_lift": 8.0} and [path.name for path in (tmp_path / "f").iterdir()] == ["one.bend.pkl"]


def test_flights_that_end_badly_are_told_apart(loose, tmp_path):
    """The queue is closed; the flight crashes; it ends well without an answer; it answers for another shape."""
    for body, wanted, words in (("sys.exit(75)", shape_search.Stopped, "no more jobs"), ("sys.exit(3)", shape_search.Failed, "code 3"), ("os.kill(os.getpid(), signal.SIGKILL)", shape_search.Failed, "code -9"),
                                ("pass", shape_search.Failed, "code 0"), ("reading['values'] = {}\nanswer.write_text(json.dumps(reading))", shape_search.Failed, "another shape")):
        with pytest.raises(wanted, match=words):
            shape_search.fly(loose, loose.first, through=flights(tmp_path, body), file=tmp_path / "f" / "one.json")
        assert [path.name for path in (tmp_path / "f").iterdir()] == ["one.bend.pkl"]


def test_a_held_flight_goes_on(loose, tmp_path):
    """The queue holds a flight still when the battery is low. The search waits, however long it takes."""
    body = "import subprocess\nsubprocess.Popen(['sh', '-c', f'sleep 2; kill -CONT {os.getpid()}'], start_new_session=True)\nos.kill(os.getpid(), signal.SIGSTOP)\nanswer.write_text(json.dumps(reading))"
    began = time.monotonic()
    assert shape_search.fly(loose, loose.first, through=flights(tmp_path, body), file=tmp_path / "f" / "one.json")["cda"] == 20.0 and time.monotonic() - began > 2


def test_a_failed_flight_is_tried_again_and_a_bad_shape_passed_over(bent, tmp_path, monkeypatch):
    """The third shape fails for good and the fifth once. The search goes on without the third, waits longer after the second failure, and never asks for it again."""
    waits, calls, said = [], [], []
    monkeypatch.setattr(shape_search.time, "sleep", waits.append)

    def shaky(bend, values, *rest):
        calls.append(values)
        third = len(log.shapes) == 3
        if third or len(log.shapes) == 5 and sum(values == one for one in calls) == 1:
            raise shape_search.Failed("code 1")
        return formula(bend, values, *rest)
    path = tmp_path / "shaky.json"
    log = Log(path, bent, start=4, tag="one")
    shape_search.explore(log, 5, shaky, lambda text, **_: said.append(text))
    bad = log.shapes[2]
    assert len(log.shapes) == 6 and len(log.flown) == 5 and bad["readings"] == [] and log.failed(bad) == 2 and calls.count(bad["values"]) == 2
    assert waits == [60, 240, 60] and sum("failed" in text for text in said) == 3
    again = Log(path, bent)
    shape_search.explore(again, 7, formula, quiet)
    assert again.shapes[2]["readings"] == [] and all(shape["values"] != bad["values"] for shape in again.shapes[3:]) and shape_search.describe(again)


def test_when_every_flight_fails_the_search_ends(bent, tmp_path, monkeypatch):
    monkeypatch.setattr(shape_search.time, "sleep", lambda _: None)
    log, calls = Log(tmp_path / "broken.json", bent, start=4, tag="one"), []

    def broken(*order):
        calls.append(order)
        raise shape_search.Failed("code 1")
    with pytest.raises(shape_search.Stopped, match="4 flights in a row"):
        shape_search.explore(log, 5, broken, quiet)
    assert len(calls) == 4 and len(log.shapes) == 1                     # the car itself is never passed over
    log.in_a_row = 0
    shape_search.explore(log, 2, formula, quiet)
    assert len(log.flown) == 2


def test_two_searches_do_not_share_a_file(tmp_path):
    with shape_search.alone(tmp_path / "one.json"):
        with pytest.raises(ValueError, match="Another search"), shape_search.alone(tmp_path / "one.json"):
            pass
    with shape_search.alone(tmp_path / "one.json"):
        pass


def test_who_stops_the_search_stops_the_flight(loose, tmp_path):
    """The queue is a process that sleeps and says who it is. The search is interrupted, and nobody is left."""
    queue = [sys.executable, "-c", f"import os, time, pathlib; pathlib.Path({str(tmp_path / 'pid')!r}).write_text(str(os.getpid())); time.sleep(60)"]

    def interrupt(*_):
        raise KeyboardInterrupt
    before = signal.signal(signal.SIGALRM, interrupt)
    signal.setitimer(signal.ITIMER_REAL, 3)
    try:
        with pytest.raises(KeyboardInterrupt):
            shape_search.fly(loose, loose.first, through=queue, file=tmp_path / "flight" / "one.json")
    finally:
        signal.signal(signal.SIGALRM, before)
    pid, began = int((tmp_path / "pid").read_text()), time.monotonic()
    with contextlib.suppress(ChildProcessError):                        # Python may have cleaned up after it already
        os.waitpid(pid, 0)
    with pytest.raises(ProcessLookupError):
        os.kill(pid, 0)
    assert time.monotonic() - began < 20 and [path.name for path in (tmp_path / "flight").iterdir()] == ["one.bend.pkl"]


@pytest.mark.parametrize("which", [signal.SIGTERM, signal.SIGHUP])
def test_a_signal_ends_the_search_and_its_flight(which, tmp_path):
    """main() as `sim4stem search` calls it, in a process of its own, with a car that is ready and a queue that sleeps. The terminal closes, or somebody ends it."""
    program = tmp_path / "program.py"
    program.write_text(f"""import signal, sys
signal.signal(signal.SIGHUP, signal.SIG_DFL)                            # the tests themselves may run under nohup
sys.path.insert(0, {str(__import__('pathlib').Path(__file__).parent)!r})
import known_solids
from sim4stem.analysis import search
from sim4stem.geometry.bend import Bend
from sim4stem.geometry.car import analyse
class Quick(Bend):
    def room(self, values): return {{}}
search.ready = lambda file: Quick(analyse(known_solids.build().mesh, unit="m"), tolerance=0.5)
search.main([{str(tmp_path / 'one.json')!r}, "--shapes", "2", "--through", "{sys.executable} {tmp_path / 'sleep.py'}"])
""")
    (tmp_path / "sleep.py").write_text(f"import os, pathlib, time\npathlib.Path({str(tmp_path / 'pid')!r}).write_text(str(os.getpid()))\ntime.sleep(60)")
    job = subprocess.Popen([sys.executable, str(program)], env={**os.environ, "PYTHONPATH": os.pathsep.join(sys.path)})
    until = time.monotonic() + 60
    while not (tmp_path / "pid").exists() or not (tmp_path / "pid").read_text():
        assert job.poll() is None and time.monotonic() < until
        time.sleep(0.1)
    job.send_signal(which)
    assert job.wait(20) == 128 + which
    time.sleep(0.3)
    with pytest.raises(ProcessLookupError):
        os.kill(int((tmp_path / "pid").read_text()), 0)
    assert not list(tmp_path.glob("one.order*")) and not list(tmp_path.glob("one.answer*"))


def test_signals_are_put_back_and_what_nohup_ignores_stays_ignored():
    before = signal.signal(signal.SIGHUP, signal.SIG_IGN), signal.getsignal(signal.SIGTERM)
    try:
        with shape_search.stoppable():
            assert signal.getsignal(signal.SIGHUP) == signal.SIG_IGN and signal.getsignal(signal.SIGTERM) != before[1]
        assert signal.getsignal(signal.SIGTERM) == before[1]
    finally:
        signal.signal(signal.SIGHUP, before[0])


def test_the_tag_knows_everything_that_changes_a_reading(monkeypatch):
    """Constants, the setting of a flight and every file that the solver runs through; but not a word of explanation."""
    from sim4stem.cfd import sparse, sparse_checks, tunnel
    first, read = shape_search.solver(), shape_search.Path.read_text
    for module, name in ((sparse_checks, "TRAIL"), (sparse_checks, "WHEELBASE"), (tunnel, "AIR_VISCOSITY"), (shape_search, "SPEED"), (shape_search, "SETTLE"), (shape_search, "AVERAGED")):
        with monkeypatch.context() as patch:
            patch.setattr(module, name, 1.01 * getattr(module, name))
            assert shape_search.solver() != first
    for name in ("sparse.py", "sparse.metal", "kernels.metal", "lattice.py", "surface.py"):
        comment, code = ("// a word\n", "float extra;\n") if name.endswith("metal") else ("# a word\n", "extra = 1\n")
        for added, same in ((comment, True), (code, False)):
            with monkeypatch.context() as patch:
                patch.setattr(shape_search.Path, "read_text", lambda path, *rest: read(path, *rest) + (added if path.name == name else ""))
                assert (shape_search.solver() == first) == same
    assert "kernels.metal" in shape_search.Path(sparse.__file__).read_text()                    # the file that was once forgotten


def test_another_car_needs_another_file(bent, flown, tmp_path):
    path = tmp_path / "car.json"
    path.write_text(json.dumps(flown.data))
    other = copy.copy(bent)
    other.identity = "another"
    with pytest.raises(ValueError, match="another car"):
        Log(path, other)


def test_two_searches_in_one_folder_do_not_meet(loose, tmp_path):
    """The first waits in its queue while the second flies another shape: each gets its own answer."""
    copy_, slow = copy.copy(loose), flights(tmp_path, "time.sleep(1.5)\nassert json.loads(order.read_text()) == given\nanswer.write_text(json.dumps(reading))")
    found = {}

    def one(name, bend, values):
        found[name] = shape_search.fly(bend, values, through=slow, file=tmp_path / "f" / f"{name}.json")
    other = {**loose.first, "nose": -1.0}
    threads = [threading.Thread(target=one, args=row) for row in (("a", loose, loose.first), ("b", copy_, other))]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert set(found) == {"a", "b"} and sorted(path.name for path in (tmp_path / "f").iterdir()) == ["a.bend.pkl", "b.bend.pkl"]


def test_the_whole_car_is_checked_against_the_rules(bent, tmp_path):
    """A higher underside is allowed, and the report shows the clearance that it changes. Sides 3 mm wider come too close to the rear wheels of this car."""
    log = Log(tmp_path / "check.json", bent, start=4, tag="one")
    shape_search.explore(log, 1, formula, quiet)
    shape_search.attempt(log, {"side_floor": 4.0}, formula, quiet)
    text = shape_search.check(log, 2)
    assert "No rule that is measured is worse" in text and "T5.3" not in text
    log.shapes[1]["values"] = {**bent.first, "side_width": 3.0}
    assert "WORSE THAN YOUR CAR: T7.9.3" in shape_search.check(log, 2) and "outside" in shape_search.check(log, 2)
    with pytest.raises(ValueError, match="shapes 1 to 2"):
        shape_search.check(log, 3)


def test_a_search_needs_a_number_of_shapes(tmp_path):
    done = subprocess.run([sys.executable, "-m", "sim4stem.analysis.search", str(tmp_path / "none.json")], capture_output=True, text=True)
    assert done.returncode == 2 and "--shapes N starts a search" in done.stderr
