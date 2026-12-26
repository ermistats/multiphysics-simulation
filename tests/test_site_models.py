"""The website's two models, pinned: these are the times its own tests pin."""

import pytest

from sim4stem.models import site


def test_primary_default():
    assert site.primary()["time_s"] == pytest.approx(1.3403508, abs=2e-7)


@pytest.mark.parametrize("changes, expected", [
    ({}, 1.152033), ({"dry_mass_g": 60}, 1.324241), ({"drag_area_cm2": 14}, 1.185647),
    ({"cartridge_temperature_c": 25}, 1.091035), ({"wheel_inertia_factor": 0.5}, 1.128844),
    ({"rolling_coefficient": 0.02}, 1.15733), ({"force_n": 0.4665}, 1.133915), ({"pressure_hpa": 950}, 1.142459),
])
def test_secondary(changes, expected):
    assert site.secondary(**changes)["time_s"] == pytest.approx(expected, abs=1.5e-6)
