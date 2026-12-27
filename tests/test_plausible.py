"""Mixed-up units must never give a normal-looking time without a word."""

import pytest

from sim4stem import plausible
from sim4stem.analysis import ensemble
from sim4stem.analysis.improve import Change, improve
from sim4stem.cli import main
from sim4stem.geometry import car as cars
import known_solids
from sim4stem.models import paper


@pytest.mark.parametrize("car", [paper.CAR_A, paper.CAR_B])
def test_the_papers_cars_pass_without_a_note(car):
    assert plausible.check(ensemble.inputs(car)) == []


@pytest.mark.parametrize("words", [["--mass", "0.04926"], ["--mass", "nan"], ["--drag", "-0.985"], ["--drag", "0"], ["--wheel", "2.8"],
                                   ["--temperature", "291"], ["--incline", "-2"]])
def test_impossible_inputs_are_refused(words, capsys):
    with pytest.raises(SystemExit) as stop:
        main(["race", *words])
    assert stop.value.code == 2 and "not possible" in capsys.readouterr().err


@pytest.mark.parametrize("words", [["--mass", "78.85"], ["--inertia", "11.264"], ["--wheel", "14.12"]])
def test_unusual_inputs_get_a_note(words, capsys):
    assert main(["race", *words]) == 0
    assert "Check this:" in capsys.readouterr().out


def analyse(**given):
    return cars.analyse(known_solids.build().mesh, unit="m", **given)


def test_weighed_parts_are_checked():
    with pytest.raises(ValueError, match="No body is called bdy"):
        analyse(density={"*": 1.0, "bdy": 0.19})
    with pytest.raises(ValueError, match="cannot weigh"):
        analyse(density={"*": 1.0}, weighed={"wheel": -1.83})
    with pytest.raises(ValueError, match="cannot weigh"):
        analyse(density={"*": 1.0}, weighed={"part": 9.6})
    each = analyse(density={"*": 1.0, "body": 0.19}, weighed={"wheel": 1.75})
    assert any("each of the 4 bodies" in w for w in each.warnings)
    assert sum(b.mass for b in each.bodies if b.role == "wheel") == pytest.approx(4 * 1.75e-3)


def test_a_change_cannot_remove_more_than_there_is():
    flat = ensemble.inputs(paper.CAR_A)
    out = improve(flat, [Change("less than no drag", {"drag_ref_n": -1.2}, 1.0), Change("1 g lighter", {"mass_g": -1.0}, 1.0)])
    assert out.best.chosen == ("1 g lighter",)
