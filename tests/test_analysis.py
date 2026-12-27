"""Sensitivities, explanations, doubt and improvement, against closed forms and known results."""

import math

import numpy as np
import pytest

from sim4stem.analysis import ensemble, explain, improve, measurements, sensitivity, uncertainty
from sim4stem.dynamics import fastrace
from sim4stem.dynamics.trajectory import race
from sim4stem.models import paper

A, B = ensemble.inputs(paper.CAR_A), ensemble.inputs(paper.CAR_B)


@pytest.fixture(scope="module")
def slopes_a():
    return sensitivity.sensitivities(A)


@pytest.fixture(scope="module")
def run_a():
    return explain.explain_run(A)


def finish(flat):
    return ensemble.race_many(flat)[0][0]


# ---- many races at once -------------------------------------------------------------------

@pytest.mark.parametrize("flat", [A, B, {**A, "opening_mm": 1.1, "gas_g": 7.6, "air_density": 1.15}])
def test_ensemble_agrees_with_the_ode_solver(flat):
    run = race(ensemble.car_of(flat), ensemble.cartridge_of(flat), flat["track_m"], flat["air_density"])
    marks = np.array([1.0, 7.0, 15.0, 20.0])
    times, speeds = ensemble.race_many(flat, marks)
    assert times[0, -1] == pytest.approx(run.finish_time, abs=2e-7)
    assert speeds[0, -1] == pytest.approx(run.finish_speed, abs=2e-5)
    assert times[0] == pytest.approx(np.interp(marks, run.x, run.t), abs=2e-6)


def test_coast_agrees_with_the_scalar_closed_form():
    for case in ((13.0, 20.0, 0.055, 1.3e-3, 0.02), (4.0, 9.0, 0.055, 0.0, 0.5), (8.0, 12.0, 0.055, 1e-3, 0.0)):
        assert np.array(ensemble.coast(*case)) == pytest.approx(fastrace.coast(*case), rel=1e-9)
    assert math.isnan(ensemble.coast(5.0, 2.0, 0.055, 1e-3, 0.5)[0])        # stops on the way


# ---- sensitivities --------------------------------------------------------------------------

def test_slopes_against_a_closed_form(monkeypatch):
    """Constant thrust, no gas flow: x = (M/c) ln cosh(t sqrt(c F) / M), so t_f and its slopes are known."""
    thrust, area = 4.0, float(ensemble.physical(A)[4])

    class Constant:
        knee_kg = 0.0

        def __init__(self, flat):
            pass

        def __call__(self, gas):
            partial = np.zeros((2, 4))
            partial[1, 0] = thrust / area
            return np.array([0.0, thrust]), np.zeros(2), partial
    monkeypatch.setattr(sensitivity, "DischargeSlopes", Constant)
    result = sensitivity.sensitivities(A)

    def exact(flat):
        loaded, rotational, c, force, hole, _, _ = (float(q) for q in ensemble.physical(flat))
        mass, net = loaded + rotational, thrust * hole / area - force
        return mass / math.sqrt(c * net) * math.acosh(math.exp(c * flat["track_m"] / mass))
    assert result.finish_time == pytest.approx(exact(A), rel=1e-10)
    for name in (*sensitivity.CAR_INPUTS, "opening_mm", "air_density", "track_m"):
        h = 1e-4 * A[name]
        central = (exact({**A, name: A[name] + h}) - exact({**A, name: A[name] - h})) / (2 * h)
        assert result.slopes[name] == pytest.approx(central, rel=2e-7), name
        assert result.adjoint[name] == pytest.approx(central, rel=2e-7), name


def test_forward_and_adjoint_routes_agree(slopes_a):
    for name, slope in slopes_a.slopes.items():
        assert slopes_a.adjoint[name] == pytest.approx(slope, rel=1e-5), name


@pytest.mark.parametrize("name, step", [("mass_g", 0.2), ("drag_ref_n", 0.01), ("incline_percent", 0.05), ("wheel_diameter_mm", 0.2),
                                        ("wheel_inertia_g_cm2", 0.05), ("cartridge_filled_g", 0.2), ("gas_g", 0.02),
                                        ("volume_ml", 0.03), ("opening_mm", 0.005), ("air_density", 0.02), ("track_m", 0.05)])
def test_slopes_against_central_differences(slopes_a, name, step):
    """Differences of the ensemble solver, which shares no integration code with the sensitivities.

    Its property table has other nodes, which limits the agreement for the fill and the volume.
    Whole races with rebuilt cartridges agree to 2e-7 (docs/ideas/analysis.md), too slow to repeat here.
    """
    t = ensemble.race_many({**A, name: A[name] + step * np.array([-2, -1, 1, 2])})[0]
    central = (t[0] - 8 * t[1] + 8 * t[2] - t[3]) / (12 * step)
    assert slopes_a.slopes[name] == pytest.approx(central, rel=1e-4 if name in ("gas_g", "volume_ml") else 2e-5)


@pytest.mark.slow
@pytest.mark.parametrize("name, step", [("temperature_c", 0.2), ("ambient_pa", 1000.0)])
def test_property_slopes_against_rebuilt_cartridges(slopes_a, name, step):
    t = [race(ensemble.car_of(A), ensemble.cartridge_of({**A, name: A[name] + s * step})).finish_time for s in (-1, 1)]
    assert slopes_a.slopes[name] == pytest.approx((t[1] - t[0]) / (2 * step), rel=2e-3 if name == "ambient_pa" else 2e-4)


def test_push_value_is_the_effect_of_a_real_push(slopes_a):
    """A constant extra newton over the whole track, from the adjoint and from two races."""
    physical = [float(q) for q in ensemble.physical(A)]
    curve = ensemble.discharge(A)
    times = [ensemble.drive(curve, *physical[:3], physical[3] - push, *physical[4:], [20.0])[0][0] for push in (-1e-3, 1e-3)]
    assert slopes_a.push_value.sum() == pytest.approx((times[1] - times[0]) / 2e-3, rel=1e-5)


# ---- explanations ---------------------------------------------------------------------------

def test_energy_ledger_closes(run_a):
    e = run_a.energy
    assert abs(run_a.energy_residual) < 1e-10 * e["thrust"]
    # The same works from the independently integrated histories of trajectory.race.
    r = paper.simulate(paper.CAR_A)
    assert e["drag"] == pytest.approx(np.trapezoid(r.drag * r.v, r.t), rel=1e-5)
    assert e["thrust"] == pytest.approx(np.trapezoid(r.thrust * r.v, r.t), rel=1e-5)
    assert e["resistance"] == pytest.approx(r.resistance * 20.0, rel=1e-9)
    along = run_a.energy_along
    balance = along["thrust"] - sum(value for name, value in along.items() if name != "thrust")
    assert np.abs(balance).max() < 1e-8


def test_time_budgets_add_up(run_a):
    assert sum(run_a.pace.values()) == pytest.approx(run_a.finish_time, abs=1e-12)
    assert sum(run_a.losses.values()) == pytest.approx(run_a.finish_time, abs=2e-7)
    assert min(run_a.losses.values()) > 0


def test_shapley_of_the_glove_game():
    """One left and two right gloves, a pair is worth 1: the published value is (2/3, 1/6, 1/6)."""
    values = [1.0 if s & 1 and s & 6 else 0.0 for s in range(8)]
    assert explain.shapley(values) == pytest.approx([2 / 3, 1 / 6, 1 / 6])


def test_difference_adds_up_everywhere_and_reverses():
    there, back = explain.explain_difference(A, B), explain.explain_difference(B, A)
    assert sum(there.parts.values()) == pytest.approx(there.total, abs=1e-14)
    assert sum(there.along.values()) == pytest.approx(there.gap, abs=1e-14)
    assert there.total == pytest.approx(1.0904 - 1.1936, abs=1e-4)          # both printed in the manuscript
    for name, part in there.parts.items():
        assert back.parts[name] == pytest.approx(-part, abs=1e-14)
    # One at a time the parts miss the total, which is why Shapley values are used.
    assert abs(sum(there.alone.values()) - there.total) > 1e-5


def test_sentences_follow_the_numbers(run_a):
    there = explain.explain_difference(A, B, names=("car A", "car B")).sentences
    back = explain.explain_difference(B, A, names=("car B", "car A")).sentences
    assert there[0].startswith("Car B is 103.2 ms faster than car A")
    assert back[0].startswith("Car A is 103.2 ms slower than car B")
    assert "Air drag" in there[1] and "faster" in there[1] and "slower" in back[1]
    # A and B: -103.2 ms together, -103.3 one at a time. Two small changes do not affect each other to 0.1 ms.
    slight = explain.explain_difference(A, {**A, "mass_g": A["mass_g"] + 0.5, "incline_percent": 2.5}).sentences
    assert there[-1].endswith("because the inputs affect each other.") and slight[-1].endswith(" ms.") and "affect" not in slight[-1]
    same = explain.explain_difference(A, dict(A))
    assert same.parts == {} and "same time" in same.sentences[0] and len(same.sentences) == 1
    # A car that never slows down is not told that it does.
    short = explain.explain_run({**A, "track_m": 3.0})
    assert "does not slow down" in short.sentences[1] and "slowing down" in run_a.sentences[1]


# ---- doubt and number of runs ---------------------------------------------------------------

def test_propagation_agrees_with_sampling(slopes_a):
    """First order against 20 000 full races, for the published uncertainties with their covariance."""
    table1 = [s for s in uncertainty.MEAN_SOURCES if s.basis == uncertainty.TABLE_1]
    doubt = uncertainty.propagate(slopes_a.slopes, A, table1)
    rng = np.random.default_rng(5)
    filled, empty, opening = (rng.normal(0, s.size, 20_000) for s in table1)
    gas = np.minimum(A["gas_g"] + filled - empty, 8.40)                     # the solver's liquid-full limit
    times = ensemble.race_many({**A, "cartridge_filled_g": A["cartridge_filled_g"] + filled, "gas_g": gas,
                                "opening_mm": A["opening_mm"] + opening})[0]
    assert doubt.total == pytest.approx(times.std(), rel=0.03)
    assert sum(row[2] for row in doubt.rows) == pytest.approx(1)
    assert doubt.per_car == 0 and doubt.shared == doubt.total


def test_runs_needed_against_simulation():
    n = uncertainty.runs_needed(10.0, 20.0)
    assert n == math.ceil(2 * (1.6449 * 2) ** 2) == 22
    rng = np.random.default_rng(2)
    right = [(rng.normal(0, 20, (40_000, k)).mean(axis=1) < rng.normal(10, 20, (40_000, k)).mean(axis=1)).mean() for k in (n - 2, n)]
    assert right[0] < 0.95 < right[1] + 0.003
    pair = uncertainty.order_confidence([1.0, 1.01], 0.02, 8)
    assert pair[0] == pytest.approx(uncertainty.pair_confidence(0.01, 0.02, 8), abs=0.005)


# ---- what to change, what to measure --------------------------------------------------------

def test_best_plan_is_the_best_of_all_plans():
    changes = [improve.Change("lighter body", {"mass_g": -1.0}, 3), improve.Change("less drag", {"drag_ref_n": -0.05}, 8),
               improve.Change("lighter wheels", {"wheel_inertia_g_cm2": -0.5, "mass_g": -0.6}, 6),
               improve.Change("wheels too small", {"wheel_diameter_mm": -0.5, "wheel_inertia_g_cm2": -2.0}, 0)]
    result = improve.improve(A, changes, budget=11)
    # Fastest pair within 11 units, checked by racing the rivals one by one; T7.5 forbids the last change.
    rivals = {"body + drag": {"mass_g": 48.26, "drag_ref_n": 0.935},
              "body + wheels": {"mass_g": 48.0, "wheel_inertia_g_cm2": 2.316},      # ballast up to T3.6's 48 g
              "drag": {"drag_ref_n": 0.935}}
    times = {name: finish({**A, **change}) for name, change in rivals.items()}
    assert result.best.time == pytest.approx(min(times.values()), abs=1e-12)
    assert set(result.best.chosen) == {"lighter body", "less drag"} and min(times, key=times.get) == "body + drag"
    assert sum(result.best.parts.values()) == pytest.approx(result.best.saved, abs=1e-14)
    assert [p.time for p in result.ladder] == sorted((p.time for p in result.ladder), reverse=True)


def test_measurements_reduce_doubt_only_where_they_look():
    study = measurements.Study(A, 1.167, 0.0125, draws=6000)
    now = {name: study.summary(study.wanted[name])[1] for name in ("drag", "force", "ms_per_percent_drag")}
    friction = measurements.Measurement("push and coast", ("coast_force",), (0.03,), 1.0)
    tunnel = measurements.Measurement("wind tunnel", ("drag",), (0.05,), 16.0)
    again = measurements.Measurement("the same time again", ("finish_time",), (0.0125,), 1.0)
    after = study.left(friction, wanted=tuple(now))
    assert after["force"] < 0.25 * now["force"] and after["drag"] > 0.8 * now["drag"]
    both = study.left(friction, tunnel, wanted=tuple(now))
    assert both["ms_per_percent_drag"] < after["ms_per_percent_drag"] < 1.1 * now["ms_per_percent_drag"]
    assert study.left(again, wanted=("drag",))["drag"] > 0.9 * now["drag"]  # times cannot tell drag from friction
    assert study.rank([again, friction])[0][0] == "push and coast"


def test_the_doubts_quoted_in_the_report(slopes_a):
    """docs/ideas/analysis.md: CFD drag of 10 % is 28 ms, and one cartridge instead of the mean is 35 ms."""
    flat = ensemble.inputs(paper.CAR_A)
    rows = {label: size for label, size, *_ in uncertainty.propagate(slopes_a.slopes, flat).rows}
    assert 1e3 * rows["air drag (CFD)"] == pytest.approx(28.2, abs=0.2)
    one = uncertainty.propagate(slopes_a.slopes, flat, uncertainty.CARTRIDGE_SOURCES)
    parts = {label: 1e3 * size for label, size, *_ in one.rows}
    assert parts["opening of one cartridge"] == pytest.approx(31, abs=1) and 1e3 * one.total == pytest.approx(35, abs=1)
