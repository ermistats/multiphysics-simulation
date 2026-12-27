"""The fully coupled race: it must fall back to the paper's model, and charge the car for its weave."""

from dataclasses import replace

import numpy as np
import pytest

from sim4stem.cartridge import closures
from sim4stem.cfd.yaw import in_yaw
from sim4stem.mechanics import body
from sim4stem.mechanics.lateral import Alignment
from sim4stem.mechanics.tether import Line
from sim4stem.mechanics.vehicle import Chassis
from sim4stem.models import full, paper


def test_without_the_extras_it_is_the_papers_model():
    isothermal = {**dict(closures.STEPS)["isothermal, equilibrium outlet (the paper)"], "conductance_w_k": 2e5}    # 2e4 lets the gas cool by 0.3 K, 1.1 ms
    gentle = Chassis(thrust_height_mm=22.0, drag_height_mm=14.12, guide_height_mm=14.12)     # keeps the rear wheels down
    out = full.simulate(paper.CAR_A, chassis=gentle, shape=body.Shape(), grip=(9.0, 9.0), wheels=None, crosswise=True, line=Line(friction=0.0), alignment=Alignment(), cartridge=isothermal)
    times = [time for _, time in out.layers]
    assert out.run.lifted_time == 0
    assert times == pytest.approx([paper.simulate().finish_time] * 6, abs=4e-4)


def test_the_weave_is_paid_for_by_the_race():
    smooth, rough = (full.simulate(paper.CAR_B, Chassis(), body.Shape(), line=Line(friction=mu), crosswise=True).layers for mu in (0.0, 0.3))
    costs = [layers[4][1] - layers[3][1] for layers in (smooth, rough)]
    assert abs(costs[0]) < 6e-3 < 12e-3 < costs[1] < 40e-3
    assert smooth[3][1] < rough[3][1]       # even held straight, a car that pitches presses its guides on the line
    assert 0.2e-3 < rough[5][1] - rough[4][1] < 3e-3        # the air on the weaving car: its parts nearly cancel, not quite


def test_the_air_feeds_the_weave_by_its_moment_and_calms_it_by_resisting_the_turning():
    """Each alone moves time and swing one way, the other alone the other way; together they partly cancel."""
    air, gas = in_yaw(), paper.cartridge()
    crooked = Alignment(0.25, -0.10, 0.2, 0.1, 0.3)

    def swing(**kept):
        run = body.race(paper.CAR_A, gas, shape=replace(body.Shape(), **kept), line=Line(), alignment=crooked)
        return run.finish_time, np.sqrt(np.mean(run.yaw ** 2))
    calm, fed, damped, both = (swing(**{name: getattr(air, name) for name in names}) for names in (
        (), ("yaw_volume_cm3", "yaw_about_mm"), ("yaw_damping_cm4",), ("yaw_volume_cm3", "yaw_about_mm", "yaw_damping_cm4")))
    assert fed[0] - calm[0] > 2e-3 and fed[1] > 1.05 * calm[1]
    assert damped[0] - calm[0] < -2e-3 and damped[1] < 0.95 * calm[1]
    assert damped[0] < both[0] < fed[0] and damped[1] < both[1] < fed[1]
