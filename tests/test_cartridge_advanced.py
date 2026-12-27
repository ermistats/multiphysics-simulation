# © 2026 Ermis Tatsis. All rights reserved.
"""The advanced cartridge against analytic limits, published CO2 measurements and the two older closures."""

import math

import numpy as np
import pytest
from scipy.optimize import brentq

from sim4stem.cartridge import blowdown, closures, hem, outlet, transient
from sim4stem.cartridge.closures import STAND_CURVE, STAND_FIT, STAND_TRIALS, STEPS, cartridge
from sim4stem.dynamics.trajectory import race
from sim4stem.models import paper

INFINITE = float("inf")
HOMOGENEOUS = dict(discharge_coefficient=1.0, flashing=0.0, boiling_s=0.0, drift=0.0)

# Hammer et al. (2022), doi:10.1016/j.ijmultiphaseflow.2022.104201, tables 1, 3, 4 and D.7:
# bore (mm), straight length (mm), T0 (C), P0, P1 (MPa), contraction, then mass flux in t/(m2 s):
# measured, their HEM, their delayed HEM; last the uncertainty of the measured flux (%).
CO2_FLUXES = (
    (12.7, 0.8, 24.6, 12.77, 9.61, 0.75, 67.8, 63.9, 70.1, 4.5),
    (4.5, 0.8, 24.4, 12.17, 11.58, 0.74, 100.6, 74.8, 79.6, 12.5),
    (4.5, 3.0, 25.2, 12.40, 11.74, 1.0, 113.6, 101.6, 107.7, 13.3),
    (12.7, 5.0, 25.1, 12.41, 8.81, 1.0, 79.5, 76.1, 84.5, 3.3),
    (9.0, 4.0, 22.7, 11.40, 9.40, 1.0, 86.7, 83.7, 92.5, 4.9),
    (9.0, 0.8, 22.0, 11.50, 9.94, 0.74, 66.2, 66.4, 73.0, 6.7),
)


def upstream(t0_c, p0_mpa, p1_mpa):
    """Liquid at P1 on the isentrope through (P0, T0), as the experiments define it."""
    def liquid(p, t):
        return blowdown._vapour_density_at(p * 1e6, t, 900.0)
    t0 = t0_c + 273.15
    s0 = blowdown.eos(liquid(p0_mpa, t0), t0)["s"]
    t1 = brentq(lambda t: blowdown.eos(liquid(p1_mpa, t), t)["s"] - s0, t0 - 14, t0)
    return outlet.single_phase(liquid(p1_mpa, t1), t1)


# --- the hole --------------------------------------------------------------------------------------


def test_frozen_liquid_is_bernoulli():
    up = outlet.Upstream(5e6, 290.0, 0.0, 1 / 800, 1 / 800, 1150.0, 0.0)
    flow = outlet.discharge(up, flashing=INFINITE, superheat=False)
    drop = 5e6 - hem.P_ATM
    assert flow.mass_flux == pytest.approx(math.sqrt(2 * 800 * drop), rel=1e-3)
    assert flow.thrust_area == pytest.approx(2 * drop, rel=2e-3)      # a liquid jet pushes with twice the pressure


@pytest.mark.parametrize("ratio", [1.0, 1.5, 3.0])
def test_dilute_gas_is_the_ideal_nozzle(ratio):
    k, p0, v0 = 1.3, 2e6, 0.0275
    flow = outlet.discharge(outlet.Upstream(p0, 291.0, 1.0, v0, v0, 9e3, 0.0, vapour_k=k), area_ratio=ratio)
    flux = math.sqrt(k * p0 / v0) * (2 / (k + 1)) ** ((k + 1) / (2 * (k - 1)))
    assert flow.mass_flux == pytest.approx(flux, rel=1e-3)
    mach = 1.0 if ratio == 1 else brentq(
        lambda m: (2 / (k + 1) * (1 + (k - 1) / 2 * m * m)) ** ((k + 1) / (2 * (k - 1))) / m - ratio, 1.0001, 9)
    cooling = 1 + (k - 1) / 2 * mach * mach
    speed, leave = mach * math.sqrt(k * p0 * v0 / cooling), p0 * cooling ** (-k / (k - 1))
    assert flow.thrust_area == pytest.approx(flux * speed + ratio * (leave - hem.P_ATM), rel=2e-3)


@pytest.mark.parametrize("temperature_k", [291.15, 265.0, 235.0])
def test_equilibrium_limit_is_the_papers_outlet(temperature_k):
    for quality in (0.0, 0.05, 0.4, 1.0):
        up = outlet.saturated(temperature_k, quality)
        exact = hem.outlet(hem.Reservoir(up.pressure, up.enthalpy, up.entropy, quality), temperature_k, 1 / up.volume)
        flow = outlet.discharge(up, flashing=0.0)
        assert flow.mass_flux == pytest.approx(exact.mass_flux, rel=1e-3)
        assert flow.thrust_area == pytest.approx(exact.thrust_per_area(), rel=1e-3)


def test_published_co2_fluxes():
    """Our HEM and delayed HEM against the authors' own (another equation of state, another code)."""
    chi = {scale: 0.0 for scale in (0.0, 1.0, INFINITE)}
    for bore, straight, t0, p0, p1, contraction, measured, their_hem, their_delayed, uncertainty in CO2_FLUXES:
        up = upstream(t0, p0, p1)
        flux = {scale: contraction * 1e-3 * outlet.discharge(
            up, flashing=scale, land_m=straight * 1e-3, diameter_m=bore * 1e-3).mass_flux for scale in chi}
        assert flux[0.0] == pytest.approx(their_hem, rel=0.005)
        assert flux[INFINITE] == pytest.approx(their_delayed, rel=0.025)
        assert flux[0.0] <= flux[1.0] <= flux[INFINITE]
        for scale in chi:
            chi[scale] += (100 * (flux[scale] / measured - 1) / uncertainty) ** 2
    assert chi[1.0] < 5 and chi[1.0] < chi[INFINITE] < chi[0.0]       # six measurements


def test_exit_cone():
    """It cannot add flow, and at most it turns the whole isentropic enthalpy drop to 1 atm into speed."""
    up = outlet.saturated(280.0, 0.1)
    flows = [outlet.discharge(up, flashing=0.0, area_ratio=e) for e in (1.0, 1.3, 2.0, 4.0, 1e3)]
    assert np.ptp([f.mass_flux for f in flows]) == 0
    assert np.all(np.diff([f.thrust_area for f in flows]) > 0)
    line = outlet.saturation().sv                   # at 1 atm the stream is cold vapour and dry ice
    t, volume, vapour, solid = (float(np.interp(hem.P_ATM, line.p, a)) for a in (line.t, line.vv, line.sv, line.ss))
    dry_ice = (vapour - up.entropy) / (vapour - solid)
    drop = up.enthalpy - (blowdown.eos(1 / volume, t)["h"] - dry_ice * t * (vapour - solid))
    assert flows[-1].speed == pytest.approx(math.sqrt(2 * drop), rel=0.01)
    assert flows[-1].thrust_area == pytest.approx(flows[-1].mass_flux * math.sqrt(2 * drop), rel=0.01)


# --- heat ------------------------------------------------------------------------------------------


def test_boiling_correlations():
    """Worked examples of the documentation of the `ht` library (water, 1 atm; an organic liquid)."""
    assert transient.cooper(4.3, 101325 / 22048321, 18.02) / 4.3 == pytest.approx(1558.14, rel=0.01)
    assert transient.zuber(8.2e-3, 272e3, 567, 18.09) == pytest.approx(444307, rel=1e-3)


# --- the whole cartridge ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def isothermal():
    return transient.TransientCartridge(**HOMOGENEOUS, opening_s=0.0, conductance_w_k=5e4, shell_g=1e9)


@pytest.fixture(scope="module")
def default():
    return cartridge(paper.CAR_A, **STAND_FIT)


def test_isothermal_limit_is_the_papers_model(isothermal):
    run, exact = race(paper.CAR_A, isothermal), paper.simulate()
    assert run.finish_time == pytest.approx(exact.finish_time, abs=1e-3)
    assert run.thrust.max() == pytest.approx(exact.thrust.max(), rel=2e-3)
    assert isothermal.knee_kg == pytest.approx(paper.cartridge().knee_kg, rel=0.01)


def test_isothermal_needs_more_heat_than_the_shell_can_give(isothermal):
    """First law only: U_end - U_0 + the enthalpy carried out. No heat-transfer correlation is involved."""
    c = isothermal
    enthalpy = [hem.reservoir(m, c.volume_m3, c.temperature_k).enthalpy for m in c.gas]
    change = [blowdown.initial_internal_energy(m, c.volume_m3, c.temperature_k) for m in (c.gas[-1], c.gas[0])]
    heat = change[0] - change[1] + np.trapezoid(c.flow * enthalpy, c.t)
    assert c.heat_j[-1] == pytest.approx(heat, rel=0.01)
    assert heat > 0.021550 * blowdown.STEEL_CP * 70         # the 21.55 g shell would have to end below -50 C


def test_adiabatic_limit_is_the_website_model():
    settings = dict(gas_g=8.0, temperature_k=293.15, opening_mm=1.311, opening_s=0.0178)
    ours = transient.TransientCartridge(**HOMOGENEOUS, **settings, conductance_w_k=0.0)
    theirs = blowdown.simulate(m_co2=0.008, T0_C=20.0)      # omega-method throat, stated to 1 %
    assert ours.impulse == pytest.approx(theirs.impulse, rel=0.01)
    burning = np.array(theirs.F) > 1.0                      # below that both meet the triple point, each in its own way
    assert np.interp(theirs.t, ours.t, ours.thrust)[burning] == pytest.approx(np.array(theirs.F)[burning], rel=0.02)


def test_conservation(default):
    c = default
    assert np.trapezoid(c.flow, c.t) == pytest.approx(c.gas_kg - c.empty_kg, rel=2e-3)
    k = int(np.flatnonzero(c.temperature > blowdown.TT + 2)[-1])        # while no dry ice complicates the book-keeping
    enthalpy = [outlet.saturated(t, x).enthalpy for t, x in zip(c.temperature[:k + 1], c.leaving_quality)]
    out = np.trapezoid(c.flow[:k + 1] * enthalpy, c.t[:k + 1])
    energy = [blowdown.initial_internal_energy(c.gas[i], c.volume_m3, c.temperature[i]) for i in (0, k)]
    assert energy[1] - energy[0] == pytest.approx(c.heat_j[k] - out, abs=0.01 * out)
    assert c.heat_j[-1] == pytest.approx(0.02155 * blowdown.STEEL_CP * c.shell_drop_k)


def test_lookup_by_mass_equals_integration_in_time(default):
    """race() only passes the gas mass. Integrating the car against the stored time history must agree."""
    car, c = paper.CAR_A, default
    dt, x, v, t = 2e-4, 0.0, 0.0, 0.0
    drag = 0.5 * 1.22 * car.drag_area_m2

    def rate(t, v):
        thrust, gas = np.interp(t, c.t, c.thrust, right=0.0), np.interp(t, c.t, c.gas)
        a = (thrust - drag * v * v - car.resistance_n) / (car.loaded_kg - c.gas_kg + gas + car.rotational_kg)
        return max(a, 0.0) if v <= 0 else a
    while True:
        k1 = rate(t, v)
        k2 = rate(t + dt / 2, v + dt / 2 * k1)
        new = v + dt * k2
        step = dt * (v + new) / 2
        if x + step >= 20.0:
            break
        x, v, t = x + step, new, t + dt
    assert race(car, c).finish_time == pytest.approx(t + (20.0 - x) / v, abs=5e-4)


def test_liquid_on_the_hole_costs_impulse():
    """Per kilogram a flashing liquid jet pushes less than vapour, so the attitude of a test stand matters."""
    impulse = {angle: transient.TransientCartridge(hole_down_deg=angle).impulse for angle in (-90, 0, 90)}
    mixed = transient.TransientCartridge(drift=0.0).impulse
    assert impulse[90] < impulse[0] < impulse[-90]
    assert impulse[90] < mixed < impulse[-90]


def test_stand_curve_without_a_thrust_scale():
    """Shape and size of the published curve: 2.13 N s, peak at 55-65 ms, empty at about 0.5 s."""
    stand = dict(gas_g=8.0, temperature_k=293.15)
    t, force = np.array(STAND_CURVE).T
    grid = np.arange(0, 0.55, 0.005)
    measured = np.interp(grid, t, force, right=0)

    def miss(**settings):
        c = transient.TransientCartridge(**stand, **settings)
        return c, math.sqrt(np.mean((np.interp(grid, c.t, c.thrust, right=0) - measured) ** 2))
    fitted, error = miss(**STAND_FIT)
    assert error < 0.12
    assert fitted.impulse == pytest.approx(2.13, rel=0.03)
    assert 0.045 < fitted.peak_time < 0.065 and 0.45 < fitted.burn_time < 0.55
    # The isothermal closure cannot take this shape at any hole size: its pressure does not fall while liquid is left.
    flat, _ = miss(**dict(HOMOGENEOUS, opening_mm=1.252, opening_s=0.006, conductance_w_k=2e4, shell_g=1e9))
    curves = (t, force), (fitted.t, fitted.thrust), (flat.t, flat.thrust)
    share = [float(np.interp(0.2, *curve) / max(curve[1])) for curve in curves]
    assert share[0] == pytest.approx(0.626, abs=0.01)
    assert share[1] == pytest.approx(share[0], abs=0.02)
    assert share[2] > 0.95


@pytest.mark.slow
def test_steps_run_and_the_shell_alone_costs_a_tenth_of_a_second():
    times = [race(paper.CAR_A, cartridge(paper.CAR_A, **settings)).finish_time for _, settings in STEPS[:4]]
    assert times == sorted(times)
    assert times[1] - times[0] > 0.1


def test_the_cartridge_feels_the_cars_own_acceleration():
    """In the car the liquid is pressed back with thrust / mass; on a stand it only feels its weight."""
    pushed = transient.TransientCartridge(moving_kg=0.0811)
    k = int(np.argmax(pushed.thrust))
    mass = 0.0811 - (pushed.gas_kg - pushed.gas[k])
    area = pushed.area_m2 * (1 - math.exp(-pushed.t[k] / pushed.opening_s))
    size, _ = pushed._apparent_gravity(pushed.pressure[k], area, pushed.gas[k])
    assert size == pytest.approx(math.hypot(pushed.thrust[k] / mass, 9.81), rel=0.12) and size > 40
    still = transient.TransientCartridge()
    assert still._apparent_gravity(5e6, area, 5e-3)[0] == pytest.approx(9.81, abs=0.01)
    assert abs(pushed.impulse - still.impulse) > 1e-3 * still.impulse


# --- the four trials, and the race --------------------------------------------------------------------


def test_the_trials_agree_on_everything_but_the_height():
    """Refitted from the chart: same hole, opening and burn within a few per cent, and 40 % between the highest and the lowest push."""
    gas = {name: transient.TransientCartridge(gas_g=8.0, temperature_k=293.15, **settings) for name, (_, settings) in STAND_TRIALS.items()}
    for name, (impulse, _) in STAND_TRIALS.items():
        assert gas[name].impulse == pytest.approx(impulse, rel=0.01)
    bore, opening, burn, push = (np.array(v) for v in (
        [s["opening_mm"] for _, s in STAND_TRIALS.values()], [s["opening_s"] for _, s in STAND_TRIALS.values()],
        [c.burn_time for c in gas.values()], [c.impulse for c in gas.values()]))
    assert np.ptp(bore) / bore.mean() < 0.06 and np.ptp(opening) < 2e-3 and np.ptp(burn) / burn.mean() < 0.08
    assert push.max() / push.min() == pytest.approx(1.40, abs=0.02)
    assert push.mean() == pytest.approx(cartridge(moving=False, gas_g=8.0, temperature_k=293.15, **STAND_FIT).impulse, rel=0.02)


def test_no_trial_beats_physics():
    """Every published trial lies between a hole without a cone and a perfect nozzle that also gets the shell's heat."""
    plain = transient.TransientCartridge(gas_g=8.0, temperature_k=293.15, **{**STAND_FIT, "area_ratio": 1.0, "boiling": 0.0}).impulse
    top = closures.ceiling()
    assert all(plain < impulse < top for impulse, _ in STAND_TRIALS.values())
    # Its size by hand: all 8 g at the speed of the first gas, which later gas misses by its cold and gains by the heat.
    start = outlet.discharge(outlet.saturated(293.15, 0.0), flashing=0.0, area_ratio=1e3)
    assert 0.9 * 0.008 * start.speed < top < 1.1 * 0.008 * start.speed


def test_splits_of_a_constant_push():
    class Steady:
        gas_kg, knee_kg = 1e-3, 0.0

        def __call__(self, gas_kg):
            return 0.0, 3.0

    car = closures.LIGHT.with_(drag_ref_n=0.0, incline_percent=0.0)
    first, last = closures.splits(race(car, Steady()))
    half = 0.5 * 3.0 / (car.loaded_kg + car.rotational_kg)
    assert first == pytest.approx(math.sqrt(5.996 / half), rel=1e-6)
    assert first + last == pytest.approx(math.sqrt(20.0 / half), rel=1e-6)


def test_the_event_race_blind():
    """The page's table. The model is NOT expected to meet the published times; this pins by how much it misses."""
    first, last = closures.splits(closures.at_event(closures.LIGHT))
    assert (first, last) == (pytest.approx(0.378, abs=2e-3), pytest.approx(0.592, abs=2e-3))
    assert first + last < sum(closures.WINNER) - 0.08
    # A cartridge without a cone misses on the other side.
    assert closures.splits(closures.at_event(closures.LIGHT, {**STAND_FIT, "area_ratio": 1.0}))[1] > closures.WINNER[1] + 0.05
    # The paper's steady push loses the first part and wins the last one: its shape is wrong at any height.
    steady = closures.splits(closures.at_event(closures.LIGHT, None))
    assert steady[0] > closures.WINNER[0] + 0.01 > first and steady[1] < last - 0.02


def test_the_last_part_weighs_the_push_and_the_first_part_times_it():
    """A narrower hole gives the same push later. The last 14 m hardly notice; the first 6 m do."""
    wide, narrow = (closures.splits(closures.at_event(closures.LIGHT, {**STAND_FIT, "opening_mm": d})) for d in (1.29, 1.10))
    assert abs(narrow[1] - wide[1]) < 0.006
    assert narrow[0] - wide[0] > 0.035
