"""A 3D model drives the planar vehicle. The two modules were written apart, so their axle loads check each other."""

from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from sim4stem.geometry import car as cars
import known_solids
from sim4stem.mechanics.vehicle import _Contact, _Equations, race
from sim4stem.models import paper


@pytest.fixture(scope="module")
def analysed():
    return cars.analyse(known_solids.build().mesh, unit="m", density={"body": 0.19, "wheel": 1.15, "axle": 1.6, "*": 1.0})


@pytest.mark.parametrize("angle", [-2, 0, 3])
@pytest.mark.parametrize("thrust", [0.0, 5.2])
def test_both_modules_find_the_same_launch_loads(analysed, angle, thrust):
    c, s = np.cos(np.radians(angle)), np.sin(np.radians(angle))
    old = analysed.chamber
    car = replace(analysed, chamber=replace(old, opening=old.closed + old.depth * np.array([c, 0, s])))
    engine = cars.engine_car(car, 0.985, 0.0)
    still = SimpleNamespace(gas_kg=8e-3, at=lambda t, gas: (0.0, thrust))
    equations = _Equations(engine, still, cars.vehicle_chassis(car), None, None, None, None, None, 1.22)
    now = equations.solve(0.0, [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 8e-3], _Contact())
    assert now.loads == pytest.approx(car.axle_loads(thrust, engine.cartridge_filled_g * 1e-3), abs=2e-4)


def test_a_mesh_races_with_its_own_balance(analysed):
    engine, chassis = cars.engine_car(analysed, 0.985, 2.25), cars.vehicle_chassis(analysed)
    quick = {"step": 5e-3, "rtol": 1e-6, "atol": 1e-8, "samples": 800}
    run = race(engine, paper.cartridge(), chassis=chassis, grip=(9.0, 9.0), **quick)
    _, limit = analysed.lifting_thrust()
    assert (run.lifted_time > 0) == (limit < 5.2)
    assert run.finish_time == pytest.approx(paper.simulate(engine).finish_time, abs=2e-3)


def test_an_unknown_mass_is_refused():
    bare = cars.analyse(known_solids.build().mesh, unit="m")
    with pytest.raises(ValueError, match="mass or density"):
        cars.vehicle_chassis(bare)


@pytest.mark.parametrize("value", [190.0, 0.0, -1.0])
def test_a_density_in_the_wrong_unit_is_refused(value):
    with pytest.raises(ValueError, match="g/cm3"):
        cars.analyse(known_solids.build().mesh, unit="m", density={"body": value})


def test_a_mesh_races_as_a_body_in_space(analysed):
    from sim4stem.mechanics import body
    shape = cars.body_shape(analysed)
    assert (shape.front_track_mm, shape.rear_track_mm) == pytest.approx((54.0, 51.5), abs=0.01)       # known_solids.Shape: 2 x (inner face + half the width)
    assert 10 < shape.roll_gyration_mm < 30 < shape.yaw_gyration_mm < 75
    run = body.race(cars.engine_car(analysed, 0.985, 2.25), paper.cartridge(), cars.vehicle_chassis(analysed), shape, straight=True)
    assert run.lifted_time < 3e-3         # the paper's thrust starts at once, so the contact springs ring for a millisecond
    assert run.finish_time == pytest.approx(paper.simulate(cars.engine_car(analysed, 0.985, 2.25)).finish_time, abs=6e-3)
