"""Known forces in, noisy track tests made from them, the same forces out."""

from dataclasses import replace

import numpy as np
import pytest

from sim4stem.mechanics import bench, track
from sim4stem.models import paper

CAR = track.Tests(paper.CAR_A.mass_g * 1e-3 + 0.02155, paper.CAR_A.rotational_kg, 1.22, (), ())
SIGMA = bench.frame_error(240)


def made(truth, rng, coasts=(12.0, 12.0, 4.0, 4.0), races=4, curve="stand", speed=True, noise=1.0):
    thrust, area, friction = truth
    mass, runs = CAR.body_kg + CAR.rotational_kg, []
    for start in coasts:
        marks = np.arange(0.0, 13.0)
        while True:
            try:
                times = bench.coast_times(marks[1:], start, friction, 0.0, 0.61 * area * 1e-4, mass)
                break
            except ValueError:
                marks = marks[:-1]
        if len(marks) > 2:
            runs.append(track.Coast(tuple(marks), tuple(np.concatenate([[0.0], times]) + noise * rng.normal(0, SIGMA, len(marks))), SIGMA))
    raced = []
    for _ in range(races):
        time, end, _ = track.run_race(CAR, track.Race(), thrust * (1 + noise * rng.normal(0, 0.03)), area, friction, track.curve(curve))
        raced.append(track.Race(time + noise * rng.normal(0, 2e-3), end + noise * rng.normal(0, 0.1) if speed else None))
    return replace(CAR, coasts=tuple(runs), races=tuple(raced))


def test_the_race_inside_the_fit_is_the_papers_race():
    car, sure = paper.CAR_A, track.Race(gas_g=8.038889, marks=(5.0, 20.0))
    time, speed, passed = track.run_race(CAR, sure, 1.0, 1e4 * car.drag_area_m2, car.resistance_n, track.curve("paper"))
    run = paper.simulate()
    assert (time, speed) == pytest.approx((run.finish_time, run.finish_speed), abs=2e-4)
    assert passed == pytest.approx([np.interp(5.0, run.x, run.t), run.finish_time], abs=2e-4)


@pytest.mark.parametrize("truth", [(1.0, 40.4, 0.017), (1.1, 10.6, 0.4)])
def test_both_stories_are_told_apart(truth):
    """High drag with little friction, and low drag with much: the case that finish times cannot decide."""
    found = track.fit(made(truth, np.random.default_rng(5)))
    off = (np.array([found.thrust, found.drag_area_cm2, found.friction_n]) - truth) / found.errors
    assert np.abs(off).max() < 3.5 and 0.3 < found.misfit < 2.5
    assert found.errors[1] < 2.0 and found.errors[2] < 0.01


def test_the_errors_it_states_are_the_errors_it_makes():
    """Twelve sessions with other noise: the spread of the answers against the stated error."""
    truth = (1.0, 25.0, 0.10)
    fits = [track.fit(made(truth, np.random.default_rng(seed), coasts=(12.0, 4.0), races=1)) for seed in range(12)]
    pulls = np.array([[(f.drag_area_cm2 - 25.0) / f.errors[1], (f.friction_n - 0.10) / f.errors[2]] for f in fits])
    assert np.abs(pulls.mean(axis=0)).max() < 0.9 and (0.5 < pulls.std(axis=0)).all() and (pulls.std(axis=0) < 1.6).all()


def test_the_plan_sees_that_slow_coasts_decide():
    rng = np.random.default_rng(1)
    both = track.plan(made((1.0, 25.0, 0.1), rng, coasts=(12.0, 4.0), races=0))
    fast = track.plan(made((1.0, 25.0, 0.1), rng, coasts=(12.0, 12.0), races=0))
    assert fast[2] > 5 * both[2]


def test_finish_times_alone_are_refused():
    with pytest.raises(ValueError, match="Finish times alone"):
        track.fit(made((1.0, 25.0, 0.1), np.random.default_rng(1), coasts=(), speed=False))


def test_the_example_file_gives_the_forces_it_was_made_from(tmp_path, capsys):
    path = tmp_path / "tests.toml"
    path.write_text(track.EXAMPLE)
    tests = track.read(path)
    assert tests.density == pytest.approx(1.1985, abs=1e-3)         # 20 C, 1013 hPa, half humid
    found = track.fit(tests)
    assert found.drag_area_cm2 == pytest.approx(24.0, abs=3 * found.errors[1]) and found.friction_n == pytest.approx(0.09, abs=3 * found.errors[2])
    assert track.main([str(path), "--picture", str(tmp_path / "fit.png")]) == 0
    said = capsys.readouterr().out
    assert "Drag area" in said and "does not fit" in said and (tmp_path / "fit.png").stat().st_size > 20000


@pytest.mark.parametrize("wrong, says", [("filled_cartridge_g = 26.0", "cannot hold"), ("times_s = [0.0, 0.2592]", "as many times")])
def test_wrong_files_are_refused(tmp_path, wrong, says):
    right = "filled_cartridge_g = 29.6" if "filled" in wrong else "times_s = [0.0, 0.2592, 0.5462, 0.8756, 1.2655, 1.7618]"
    path = tmp_path / "tests.toml"
    path.write_text(track.EXAMPLE.replace(right, wrong))
    with pytest.raises(ValueError, match=says):
        track.read(path)


def test_coasts_without_a_race_give_drag_and_friction_but_no_thrust():
    found = track.fit(made((1.0, 25.0, 0.1), np.random.default_rng(3), races=0))
    assert np.isnan(found.thrust) and np.isnan(found.errors[0])
    assert found.drag_area_cm2 == pytest.approx(25.0, abs=4 * found.errors[1]) and found.friction_n == pytest.approx(0.1, abs=4 * found.errors[2])


def test_badly_placed_tape_counts_most_for_a_slow_car():
    slow, fast = (track.passing_error([0, 1, 2], [0, 1 / v, 2 / v], 240)[1] for v in (4.0, 12.0))
    assert slow == pytest.approx(np.hypot(bench.frame_error(240), 0.005 / 4.0)) and fast < slow
