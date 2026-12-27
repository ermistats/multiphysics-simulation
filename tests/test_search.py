# © 2026 Ermis Tatsis. All rights reserved.
"""The shape search: the model against brute force, the search against known minima, the loop with a formula in place of the wind tunnel.

The car of the loop is the measuring piece of known_solids.py, and its drag is made up: it has a known best shape.
"""

import contextlib
from functools import cache, partial
import json
import os
import signal
import subprocess
import sys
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
from sim4stem.geometry.bend import Bend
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
    assert 0.5 <= best[0] < 0.52
    assert sum(x[0] < 0.45 for x in search.x[5:]) <= 2                  # it stops asking where there is none


# --- the loop, with a formula for the drag -------------------------------------------------

BEST = {"front_ramp": 1.5, "front_ends": -1.5, "wing_angle": 0.5, "nose": -0.5, "side_width": 1.0, "side_tail": -6.0, "back_height": -3.0, "tail_length": 3.0}


class Quick(Bend):
    """A car whose rules take no time: those of the real check are in test_bend.py. This one allows BEST and refuses about a sixth."""

    def room(self, values):
        return {"made up": 8.0 + values["side_tail"], "never broken": 1.0}


@pytest.fixture(scope="module")
def bent():
    return Quick(analyse(known_solids.build().mesh, unit="m"), density={"body": 0.2, "*": 0.5}, tolerance=0.5)


def formula(bend, values, cell_mm, seed=0, shift=0.0):
    """Drag of 15 cm2 at BEST and more elsewhere, 24 for the car itself. Fine cells read 5 % less; raising the wing's rear edge lifts the front axle less."""
    away = ((bend.place(values) - bend.place(BEST)) ** 2).sum()
    cda = (15 + 15 * away) * (0.95 if cell_mm < 1 else 1) * (1 + 0.004 * seed)
    return {"cell_mm": cell_mm, "seed": seed, "shift": shift, "cda": cda, "error": 0.05, "front_lift": 9 - 1.5 * values["wing_angle"], "seconds": 0}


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


def test_the_known_best_shape_is_approached(bent, tmp_path, monkeypatch):
    """The best shape is some 34 ms faster than the car, counting its mass. With readings called as exact as they are,
    13 choices of the model find at least 0.7 of that (0.76 to 0.89 for five seeds), and the spread start 1 ms."""
    monkeypatch.setattr(shape_search, "GRID_ERROR", 0.005)
    monkeypatch.setattr(shape_search, "REPEAT_ERROR", 0.002)
    log = Log(tmp_path / "best.json", bent, start=8, tag="one")
    shape_search.explore(log, 22, formula, quiet)
    first = true_time(bent, bent.place(bent.first))
    possible = first - minimize(lambda place: true_time(bent, place), bent.place(BEST), method="Nelder-Mead", bounds=[(0, 1)] * 8, options={"maxfev": 1500}).fun
    found = [first - true_time(bent, bent.place(shape["values"])) for shape in log.shapes]
    chosen = found[log.shapes.index(shape_search.chosen(log)[1])]
    assert possible > 30 and max(found[:9]) < 0.1 * possible and chosen > 0.7 * possible
    assert [shape["how"] for shape in log.shapes] == ["start"] + ["spread"] * 8 + ["search"] * 13 and log.shapes[0]["values"] == bent.first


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
    assert len(json.loads(path.read_text())["shapes"]) == 5
    for until in (10, 14):
        shape_search.explore(Log(path, bent), until, failing, quiet)
    again = json.loads(path.read_text())
    assert [one["values"] for one in again["shapes"]] == [one["values"] for one in flown.shapes[:14]]
    assert again["refused"] == flown.data["refused"][:len(again["refused"])]
    away_ = bent.values(np.full(8, 0.3))
    path.write_text(json.dumps({**again, "refused": [away_]}))
    assert Log(path, bent).search().refused[0] == pytest.approx(bent.place(away_)) and set(again["rooms"][",".join(f"{v:g}" for v in bent.first.values())]) == {"never broken"}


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
    monkeypatch.setattr("sim4stem.geometry.own.own_car", cache(lambda: None))
    monkeypatch.setattr("sim4stem.geometry.bend.Bend", lambda car, density: bent)
    assert shape_search.main([str(tmp_path / "main.json"), "--shapes", "6", "--repeats", "2", "--prove", "1"]) == 0
    log = Log(tmp_path / "main.json", bent)
    assert log.data["solver"] == "new" and len(log.flown) == 6 and [len(log.runs(shape, FINE)) for shape in log.both] == [2, 2]
    assert calls == [1.0] * 7 + [FINE] * 2 + [1.0] * 7 + [FINE] * (calls.count(FINE) - 2)


def test_a_file_with_other_limits_is_refused(bent, flown, tmp_path):
    path = tmp_path / "other.json"
    path.write_text(json.dumps({**flown.data, "limits": {**flown.data["limits"], "nose": [-1, 1]}}))
    with pytest.raises(ValueError, match="other sliders"):
        Log(path, bent)


def test_only_the_ratio_to_the_car_itself_counts(bent, flown):
    """Fine cells read 5 % less for every shape, and the gain is the same."""
    best = flown.both[1]
    coarse, fine = shape_search.gain(flown, best), shape_search.gain(flown, best, FINE)
    assert coarse.ratio == pytest.approx(fine.ratio) and coarse.ratio == pytest.approx((15 + 15 * away(bent, best)) / (15 + 15 * away(bent, flown.shapes[0])))
    assert shape_search.gain(flown, flown.shapes[0]).total == 0 and coarse.air < -1
    assert coarse.error > 2 * fine.error                                # the grid's error is in the coarse one only


def test_time_is_that_of_the_race_with_ballast():
    assert shape_search.seconds(CAR.mass_g, 1e4 * CAR.drag_area_m2) == pytest.approx(race(CAR, ensemble.cartridge_of(ensemble.inputs(CAR))).finish_time, abs=2e-5)
    assert shape_search.seconds(45.0, 16.0) == shape_search.seconds(48.0, 16.0) < shape_search.seconds(48.2, 16.0) < shape_search.seconds(48.2, 16.5)


def test_a_shape_with_more_front_lift_is_marked_and_never_the_best(bent, flown):
    marked = [shape for shape in flown.shapes if flown.front_lift(shape) > 0]
    assert marked and all(shape["values"]["wing_angle"] < 0 for shape in marked)
    assert all(shape["values"]["wing_angle"] >= 0 for shape in shape_search.chosen(flown, 5))
    text = shape_search.describe(flown)
    assert "MARKED" in text and all(("MARKED" in line) == (float(line.split()[-1 - ("MARKED" in line)]) > 0) for line in text.splitlines() if line[:6].strip().isdigit())
    for shape in flown.shapes:
        for run in shape["readings"]:
            run["front_lift"] += 5 * (shape is not flown.shapes[0])     # now every shape lifts more
    try:
        assert shape_search.chosen(flown) == flown.shapes[:1] and "nothing here is a proven gain" in shape_search.describe(flown)
    finally:
        for shape in flown.shapes[1:]:
            for run in shape["readings"]:
                run["front_lift"] -= 5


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


def test_the_model_is_told_the_error_of_the_grid_too(flown):
    search = flown.search()
    assert search.variance == pytest.approx([(flown.repeat_error ** 2 + flown.grid_error ** 2) * cda ** 2 for cda in search.y])


def test_the_report_says_what_is_proven(flown):
    text = shape_search.describe(flown)
    assert "more than twice its error" in text and "misjudge a shape by 2.4 % (assumed 3 %, and 3 shapes flown in both cells)" in text
    parts = shape_search.changes(flown, flown.both[1])
    assert set(parts) == set(BEST) and sum(parts.values()) < -1


def test_a_flight_that_the_queue_refuses_stops_the_search_and_leaves_no_file(bent, tmp_path):
    refuse = [sys.executable, "-c", "raise SystemExit(75)"]
    with pytest.raises(shape_search.Stopped, match="no more jobs"):
        shape_search.fly(bent, bent.first, through=refuse, folder=tmp_path)
    assert list(tmp_path.iterdir()) == []


def test_who_stops_the_search_stops_the_flight(bent, tmp_path):
    """The queue is a process that sleeps and says who it is. The search is interrupted, and nobody is left."""
    queue = [sys.executable, "-c", f"import os, time, pathlib; pathlib.Path({str(tmp_path / 'pid')!r}).write_text(str(os.getpid())); time.sleep(60)"]

    def interrupt(*_):
        raise KeyboardInterrupt
    before = signal.signal(signal.SIGALRM, interrupt)
    signal.setitimer(signal.ITIMER_REAL, 3)
    try:
        with pytest.raises(KeyboardInterrupt):
            shape_search.fly(bent, bent.first, through=queue, folder=tmp_path / "flight")
    finally:
        signal.signal(signal.SIGALRM, before)
    pid, began = int((tmp_path / "pid").read_text()), time.monotonic()
    with contextlib.suppress(ChildProcessError):                        # Python may have cleaned up after it already
        os.waitpid(pid, 0)
    with pytest.raises(ProcessLookupError):
        os.kill(pid, 0)
    assert time.monotonic() - began < 20 and list((tmp_path / "flight").iterdir()) == []


def test_a_search_needs_a_number_of_shapes(tmp_path):
    done = subprocess.run([sys.executable, "-m", "sim4stem.analysis.search", str(tmp_path / "none.json")], capture_output=True, text=True)
    assert done.returncode == 2 and "--shapes N starts a search" in done.stderr
