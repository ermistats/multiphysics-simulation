"""The fully coupled race: it must fall back to the paper's model, and its feedback loop must settle."""

import pytest

from sim4stem.cartridge import closures
from sim4stem.mechanics.lateral import Alignment
from sim4stem.mechanics.tether import Line
from sim4stem.mechanics.vehicle import Chassis
from sim4stem.models import full, paper


def test_without_the_extras_it_is_the_papers_model():
    isothermal = {**dict(closures.STEPS)["isothermal, equilibrium outlet (the paper)"], "conductance_w_k": 2e5}    # 2e4 lets the gas cool by 0.3 K, 1.1 ms
    gentle = Chassis(thrust_height_mm=22.0, drag_height_mm=14.12, guide_height_mm=14.12)     # keeps the rear wheels down
    out = full.simulate(chassis=gentle, grip=(9.0, 9.0), wheels=None, line=Line(friction=0.0), alignment=Alignment(), cartridge=isothermal)
    times = [time for _, time in out.layers]
    assert out.run.lifted_time == 0
    assert times == pytest.approx([paper.simulate().finish_time] * 5, abs=4e-4)


def test_the_weave_and_the_race_agree_with_each_other():
    """The weave uses the race's speed and the race the weave's drag: more passes must change nothing that matters."""
    usual, strict = (full.simulate(paper.CAR_B, settled=limit).finish_time for limit in (2e-4, 2e-5))
    assert usual == pytest.approx(strict, abs=3e-4)
