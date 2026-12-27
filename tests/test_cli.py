"""One command line for every module."""

import pytest

from sim4stem.cli import main
from sim4stem.models import car, paper


def said(capsys, *words):
    assert main(list(words)) == 0
    return capsys.readouterr().out


PAPER = "--mass 49.26 --drag 0.985 --incline 2.25 --wheel 28.24 --inertia 2.816".split()


def test_race_prints_the_papers_time(capsys):
    assert "finish      1.1936 s at 15.41 m/s" in said(capsys, "race", *PAPER)


def test_race_without_options_is_our_car(capsys):
    assert f"finish      {paper.simulate(car.CAR).finish_time:.4f} s" in said(capsys, "race")


def test_explain_starts_from_the_same_time(capsys):
    text = said(capsys, "explain", *PAPER)
    assert text.startswith("The car needs 1.194 s for 20 m") and "1 g less car mass saves" in text


def test_compare_only_changes_what_was_asked(capsys):
    text = said(capsys, "compare", *PAPER, "--with", "drag=0.648", "--with", "mass=48.38")
    changed = paper.simulate(paper.CAR_A.with_(drag_ref_n=0.648, mass_g=48.38)).finish_time
    assert f"{changed:.4f} s against 1.1936 s" in text
    assert "Air drag of 0.648 instead of 0.985 N" in text and "wheel" not in text.lower()


@pytest.mark.parametrize("words", [["compare"], ["compare", "--with", "colour=2"], ["compare", "--with", "drag=low"],
                                   ["race", "--with", "drag=1"], ["effects", "nothing"]])
def test_wrong_words_are_refused(words, capsys):
    with pytest.raises(SystemExit) as stop:
        main(words)
    assert stop.value.code == 2


@pytest.mark.parametrize("module", ["mesh", "versions", "lightest", "cartridge", "effects", "full", "track", "pictures"])
def test_other_modules_answer_for_themselves(module, capsys):
    with pytest.raises(SystemExit) as stop:
        main([module, "--help"])
    assert stop.value.code == 0 and "sim4stem" in capsys.readouterr().out
