# © 2026 Ermis Tatsis. All rights reserved.
"""The car that everything starts from must be the one in the CAD file."""

import inspect

import pytest

from sim4stem.analysis import ensemble
from sim4stem.cartridge import closures
from sim4stem.geometry import car as cars, own
from sim4stem.mechanics import study
from sim4stem.models import car, full, paper


def test_forecast_starts_from_the_papers_model_and_adds_four_layers():
    layers = full.simulate().layers
    assert len(layers) == 5 and layers[0][1] == paper.simulate(car.CAR).finish_time
    assert all(0.98 < time < 1.10 for _, time in layers)


def test_drag_force_belongs_to_the_drag_area():
    assert 1e4 * car.CAR.drag_area_m2 == pytest.approx(car.DRAG_AREA_CM2, rel=1e-3)


def test_whoever_names_no_car_gets_this_one():
    world = study.World()
    assert (world.car, world.chassis, world.line) == (car.CAR, car.CHASSIS, car.LINE)
    assert ensemble.inputs() == ensemble.inputs(car.CAR)
    for study_of in (closures.cartridge, closures.finish_time, closures.compare, closures.sensitivity):
        assert inspect.signature(study_of).parameters["car"].default == car.CAR


@pytest.mark.slow
def test_numbers_are_those_of_the_file():
    """Only where the CAD file is: it stays in private/."""
    try:
        geometry = own.own_car()
    except FileNotFoundError:
        pytest.skip("no car in private/")
    for body in geometry.bodies:
        body.density = 1e3 * car.DENSITY.get(body.name, car.DENSITY.get(body.role, car.DENSITY["*"]))
    made, chassis, shape = cars.engine_car(geometry, 0.544, 2.25), cars.vehicle_chassis(geometry), cars.body_shape(geometry)
    for name in ("mass_g", "wheel_diameter_mm", "wheel_inertia_g_cm2"):
        assert getattr(car.CAR, name) == pytest.approx(getattr(made, name), rel=1e-3)
    for name in ("wheelbase_mm", "body_com_behind_mm", "body_com_height_mm", "cartridge_behind_mm", "thrust_height_mm", "body_gyration_mm"):
        assert getattr(car.CHASSIS, name) == pytest.approx(getattr(chassis, name), abs=0.06)
    for name in ("front_track_mm", "rear_track_mm", "roll_gyration_mm", "yaw_gyration_mm"):
        assert getattr(car.SHAPE, name) == pytest.approx(getattr(shape, name), abs=0.06)
