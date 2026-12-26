"""The engine must reproduce the numbers printed in the manuscript (draft v6)."""

import numpy as np
import pytest

from sim4stem.cartridge import blowdown, hem
from sim4stem.models import paper


@pytest.fixture(scope="module")
def cartridge():
    return paper.cartridge()


@pytest.fixture(scope="module")
def run_a():
    return paper.simulate(paper.CAR_A)


def near(value, printed, digits):
    assert round(value, digits) == pytest.approx(printed, abs=0.51 * 10 ** -digits)


def test_car_a_scalars(run_a):
    near(run_a.finish_time, 1.1936, 4)
    near(run_a.peak_speed, 22.67, 2)
    near(run_a.peak_speed_at, 6.57, 2)
    near(run_a.finish_speed, 15.41, 2)
    assert paper.CAR_A.loaded_kg * 1e3 == pytest.approx(78.849, abs=5e-4)
    assert paper.CAR_A.rotational_kg * 1e3 == pytest.approx(5.650, abs=5e-4)


def test_car_a_histories(run_a):
    near(run_a.thrust[0], 4.89, 2)
    near(run_a.thrust.max(), 5.21, 2)
    near(run_a.a[0], 57.69, 2)
    near(run_a.a.max(), 59.44, 2)
    assert run_a.a.min() == pytest.approx(-13.48, abs=0.01)
    near(run_a.drag.max(), 1.266, 3)
    near(run_a.rotational.max(), 0.336, 3)
    near(run_a.rotational.min(), -0.076, 3)
    near(run_a.knee_time, 0.3012, 4)
    near(run_a.knee_at, 2.67, 2)


def test_knee_state(cartridge):
    _, _, reservoir_pa, outlet_pa, _ = cartridge(cartridge.knee_kg)
    near(cartridge.knee_kg * 1e3, 1.868, 3)
    near(reservoir_pa / 1e5, 54.65, 2)
    near(outlet_pa / 1e5, 33.12, 2)


def test_car_b():
    run = paper.simulate(paper.CAR_B)
    near(run.finish_time, 1.0904, 4)
    near(run.peak_speed, 24.17, 2)
    assert run.peak_speed_at == pytest.approx(7.43, abs=0.011)
    near(run.finish_speed, 19.02, 2)


def test_table_is_converged(run_a):
    finer = paper.simulate(paper.CAR_A, nodes=300)
    assert abs(finer.finish_time - run_a.finish_time) < 2e-6


def test_energy_balance(run_a):
    """Work of the net force equals the change in kinetic energy plus what the leaving gas carries off."""
    r = run_a
    power = (r.thrust - r.drag - r.resistance) * r.v
    work = np.trapezoid(power, r.t)
    effective = r.mass + paper.CAR_A.rotational_kg
    kinetic = 0.5 * effective[-1] * r.v[-1] ** 2
    carried = np.trapezoid(-0.5 * np.gradient(r.mass, r.t) * r.v ** 2, r.t)
    assert work == pytest.approx(kinetic + carried, rel=2e-4)


def test_outlet_is_the_flux_maximum():
    """The golden-section optimum beats a brute-force sweep of the isentrope."""
    t0, v = 291.15, 10.4e-6
    for mass in (8e-3, 4e-3, 1.9e-3, 1.0e-3, 2e-4):
        state = hem.reservoir(mass, v, t0)
        best = hem.outlet(state, t0, mass / v)
        for t in np.linspace(t0 - 90 if mass < 1e-3 else t0 - 60, t0 - 0.01, 300):
            if t <= blowdown.TT:
                continue
            found = hem._on_isentrope(float(t), state.entropy, mass / v)
            if found[0] >= hem.P_ATM:
                flux = found[1] * max(2 * (state.enthalpy - found[2]), 0) ** 0.5
                assert flux <= best.mass_flux * (1 + 1e-7)


def test_liquid_full_cartridge():
    """At 26 C the nominal fill has no vapour space: it starts above the vapour pressure as compressed liquid."""
    warm = paper.cartridge(temperature_c=26.0)
    assert warm(warm.gas_kg)[2] > 1.1 * blowdown.saturation_pressure(299.15)
    run, finer = paper.simulate(temperature_c=26.0), paper.simulate(temperature_c=26.0, nodes=300)
    assert abs(run.finish_time - finer.finish_time) < 2e-5
    assert run.finish_time < paper.simulate().finish_time
