# © 2026 Ermis Tatsis. All rights reserved.
"""The planar vehicle and its parts against analytic mechanics, energy balances and published data."""

import math
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.integrate import solve_bvp, solve_ivp
from scipy.optimize import minimize

from sim4stem import air
from sim4stem.cartridge import table
from sim4stem.dynamics import fastrace, trajectory
from sim4stem.dynamics.trajectory import GRAVITY, Car
from sim4stem.mechanics import bench, lateral, resistance, vehicle
from sim4stem.mechanics.tether import Line
from sim4stem.models import paper


class Push:
    """A constant thrust for a given time and no loss of mass: the case with a known answer."""

    gas_kg = 1e-12

    def __init__(self, thrust, until=1e9):
        self.thrust, self.until = thrust, until

    def at(self, t, gas):
        return 0.0, self.thrust if t < self.until else 0.0


PLAIN = Car(mass_g=50.0, drag_ref_n=0.0, incline_percent=0.0, wheel_diameter_mm=28.0, wheel_inertia_g_cm2=3.0,
            cartridge_filled_g=30.0)


# --- the existing model is the special case --------------------------------------------------

def test_reduces_to_the_paper_model():
    cartridge = paper.cartridge()
    for car in (paper.CAR_A, paper.CAR_B):
        old, new = trajectory.race(car, cartridge), vehicle.race(car, cartridge)
        assert abs(new.finish_time - old.finish_time) < 2e-9
        assert np.abs(new.v - np.interp(new.t, old.t, old.v)).max() < 1e-6
        np.testing.assert_allclose(new.front_track + new.rear_track, np.interp(new.t, old.t, old.rotational), atol=2e-5)


def test_high_grip_and_a_planted_car_change_nothing():
    """Axle loads alone cost nothing: only sliding, lift-off or load-dependent friction can."""
    cartridge = paper.cartridge()
    old = trajectory.race(paper.CAR_A, cartridge)
    chassis = vehicle.Chassis(thrust_height_mm=30.0, body_com_behind_mm=80.0)
    new = vehicle.race(paper.CAR_A, cartridge, chassis=chassis, grip=(5.0, 5.0), line=Line())
    assert new.lifted_time == 0.0 and new.sliding_until("rear") == 0.0
    assert abs(new.finish_time - old.finish_time) < 2e-9
    np.testing.assert_allclose(new.front_load + new.rear_load, new.mass * GRAVITY, rtol=1e-9)


def test_table_thrust_matches_the_fast_solver():
    profile = table.profile(18.0, 1.2173, 101325, "8g")
    car = Car(mass_g=48.0, drag_ref_n=0.5 * 1.2 * 10.6e-4 * 400, drag_ref_density=1.2, incline_percent=2.0,
              wheel_diameter_mm=28.0, wheel_inertia_g_cm2=2.14, cartridge_filled_g=29.2)
    rho = air.density(18.0)
    fast = fastrace.race_profile(profile, car.loaded_kg, profile.propellant_kg, car.rotational_kg,
                                 0.5 * rho * car.drag_area_m2, 0.0, car.resistance_n, 20.0)
    planar = vehicle.race(car, vehicle.TimedThrust(profile), air_density=rho)
    assert planar.finish_time == pytest.approx(fast[1], abs=2e-6)
    assert planar.finish_speed == pytest.approx(fast[2], abs=2e-4)


# --- wheels that slide -----------------------------------------------------------------------

def test_sliding_launch_against_the_exact_solution():
    """Constant thrust for t1, then coasting: the wheels lag at mu g m / m_rot and catch up at a known time."""
    thrust, t1, mu = 5.0, 0.2, 0.2
    m, spin = PLAIN.loaded_kg, PLAIN.rotational_kg
    assert mu * m * GRAVITY < thrust * spin / (m + spin)        # so the wheels must slide
    v1, s1 = (thrust - mu * m * GRAVITY) / m * t1, mu * m * GRAVITY / spin * t1
    catch = t1 + (v1 - s1) / (mu * GRAVITY * (1 + m / spin))
    run = vehicle.race(PLAIN, Push(thrust, t1), grip=(mu, mu), step=2e-4, track_m=5.0)
    rolling = vehicle.race(PLAIN, Push(thrust, t1), step=2e-4, track_m=5.0)
    assert run.sliding_until("front") == pytest.approx(catch, abs=1e-3)
    at = np.searchsorted(run.t, 0.15)
    assert run.v[at] == pytest.approx((thrust - mu * m * GRAVITY) / m * run.t[at], rel=1e-7)
    assert run.front_rim[at] == pytest.approx(mu * m * GRAVITY / spin * run.t[at], rel=1e-7)
    # Friction with the track only moves momentum between the car and its wheels: once they
    # roll, both launches give v = impulse / (m + m_rot), and the sliding car is ahead.
    assert run.finish_speed == pytest.approx(thrust * t1 / (m + spin), rel=2e-4)
    assert rolling.finish_speed == pytest.approx(run.finish_speed, rel=2e-4)
    assert run.finish_time < rolling.finish_time


def test_braked_car_with_wheels_that_run_ahead():
    """Rolling under thrust, then a braking force beyond the grip: the wheels push the car forward."""
    mu, brake, thrust, t1 = 0.03, 0.6, 0.9, 1.0
    m, spin = PLAIN.loaded_kg, PLAIN.rotational_kg
    car = PLAIN.with_(incline_percent=100 * math.tan(math.asin(brake / (m * GRAVITY))))
    slide = mu * m * GRAVITY
    assert spin * (thrust - brake) / (m + spin) < slide < spin * brake / (m + spin)
    run = vehicle.race(car, Push(thrust, t1), grip=(mu, mu), track_m=2.2, step=2e-4)
    top, later = (thrust - brake) / (m + spin) * t1, run.finish_time - t1
    assert run.finish_speed == pytest.approx(top - (brake - slide) / m * later, rel=1e-4)
    assert run.front_rim[-1] == pytest.approx(top - slide / spin * later, rel=1e-4)
    assert run.front_rim[-1] > run.finish_speed and run.front_track[-1] == pytest.approx(-slide / 2)


def test_grip_needed_to_roll_is_the_wheels_share_of_the_thrust():
    m, spin, thrust = PLAIN.loaded_kg, PLAIN.rotational_kg, 5.0
    needed = thrust * spin / (m + spin) / (m * GRAVITY)
    for factor, slides in ((0.98, True), (1.02, False)):
        run = vehicle.race(PLAIN, Push(thrust), grip=(needed * factor,) * 2, track_m=2.0)
        assert (run.sliding_until("front") > 0) == slides


def test_no_friction_leaves_the_wheels_at_rest():
    run = vehicle.race(PLAIN, Push(4.0), grip=(1e-12, 1e-12), track_m=8.0)
    assert run.finish_time == pytest.approx(math.sqrt(2 * 8.0 * PLAIN.loaded_kg / 4.0), rel=1e-6)
    assert run.front_rim.max() < 1e-6


# --- pitch -----------------------------------------------------------------------------------

def lift_off_thrust(chassis, car=PLAIN):
    """T* = m g b / (h_T' - h' m / (m + m_rot)) for a car without drag or friction."""
    m, r = car.loaded_kg, 0.5e-3 * car.wheel_diameter_mm
    behind, height, _ = chassis.balance(car.mass_g * 1e-3, car.cartridge_filled_g * 1e-3, r)
    return m * GRAVITY * behind / (chassis.thrust_height_mm * 1e-3 - r - height * m / (m + car.rotational_kg))


def test_rear_axle_lifts_at_the_analytic_thrust():
    chassis = vehicle.Chassis()
    limit = lift_off_thrust(chassis)
    below = vehicle.race(PLAIN, Push(limit * 0.99), chassis=chassis, grip=(9.0, 9.0), track_m=0.5)
    assert below.lifted_time == 0.0 and 0 < below.rear_load.min() < 0.02 * PLAIN.loaded_kg * GRAVITY
    # Above it the thin load of the rear wheels lets them slide, so this one has no grip to lose.
    slippery = PLAIN.with_(wheel_inertia_g_cm2=1e-9)
    above = vehicle.race(slippery, Push(lift_off_thrust(chassis, slippery) * 1.01), chassis=chassis, grip=(9.0, 9.0), track_m=0.5)
    assert above.lifted_time == pytest.approx(above.finish_time) and above.pitch[-1] > 0


def test_energy_of_a_car_that_rises_on_its_front_axle():
    """Work of the thrust = kinetic + rotational + potential energy, from the kinematics alone."""
    chassis = vehicle.Chassis(thrust_height_mm=40.0)
    thrust = 8.0
    run = vehicle.race(PLAIN, Push(thrust), chassis=chassis, grip=(9.0, 9.0), track_m=3.0, step=2e-4)
    assert run.lifted_time == pytest.approx(run.finish_time)
    r, m = 0.014, PLAIN.loaded_kg
    behind, height, inertia = chassis.balance(0.05, 0.03, r)
    theta, rate = run.pitch, np.gradient(run.pitch, run.t, edge_order=2)
    com_x = run.v + rate * (behind * np.sin(theta) + height * np.cos(theta))
    com_z = rate * (behind * np.cos(theta) - height * np.sin(theta))
    rise = behind * np.sin(theta) + height * np.cos(theta) - height
    wheels = 0.5 * 0.5 * PLAIN.rotational_kg * (run.front_rim ** 2 + run.rear_rim ** 2)
    energy = 0.5 * m * (com_x ** 2 + com_z ** 2) + 0.5 * inertia * rate ** 2 + wheels + m * GRAVITY * rise
    power = thrust * (np.cos(theta) * run.v + (0.040 - r) * rate)
    work = np.concatenate([[0], np.cumsum(0.5 * (power[1:] + power[:-1]) * np.diff(run.t))])
    assert theta[-1] > math.radians(2.5)
    np.testing.assert_allclose(energy[5:-5], work[5:-5], rtol=2e-4, atol=2e-6)


@pytest.mark.parametrize("grip", [0.15, 0.3, 0.5])
@pytest.mark.parametrize("chassis", [None, vehicle.Chassis(), vehicle.Chassis(thrust_height_mm=39.0)])
def test_contact_laws_hold_at_every_instant(grip, chassis):
    """No load below zero, no rolling wheel beyond its grip, sliding friction against the slip."""
    supply = vehicle.TimedThrust(table.profile(18.0, 1.2173, 101325, "8g"))
    run = vehicle.race(paper.CAR_A, supply, chassis=chassis, grip=(1.2 * grip, grip), line=chassis and Line(),
                       step=5e-3, rtol=1e-6, atol=1e-8, samples=1500)
    for rim, load, track in ((run.front_rim, run.front_load, run.front_track), (run.rear_rim, run.rear_load, run.rear_track)):
        slip = run.v - rim
        slides = np.abs(slip) > 1e-4
        assert load.min() > -1e-6
        assert np.all(np.abs(track[~slides]) <= 1.2 * grip * load[~slides] + 1e-5)
        np.testing.assert_allclose(track[slides], np.sign(slip[slides]) * grip * load[slides], atol=1e-6)


def test_landing_does_not_make_energy_or_rebound():
    run = vehicle.race(paper.CAR_A, paper.cartridge(), chassis=vehicle.Chassis(thrust_height_mm=37.0), grip=(0.36, 0.3))
    assert run.lifted_time > 0.1 and run.pitch[-1] == 0.0
    assert run.pitch.min() > -1e-9 and run.rear_load.min() > -1e-9 and run.front_load.min() > 0
    jumps = np.diff(run.v)[run.t[1:] > 0.4]
    assert jumps.max() < 0.02


# --- resistance laws ------------------------------------------------------------------------

def test_plain_bush_is_coulomb_friction_at_the_shaft():
    bush = resistance.PlainBush(running=0.15, starting=0.2, bore_mm=3.0, wheel_diameter_mm=30.0)
    assert bush.terms(0.0)[0] == pytest.approx(0.02) and bush.terms(5.0)[0] == pytest.approx(0.015)
    force = bush.terms(20.0)[0] * PLAIN.loaded_kg * GRAVITY
    slowed = vehicle.race(PLAIN, Push(4.0), front=resistance.PlainBush(0.15, 0.15, 3.0, 28.0),
                          rear=resistance.PlainBush(0.15, 0.15, 3.0, 28.0), track_m=8.0)
    pull = 0.15 * 3 / 28 * PLAIN.loaded_kg * GRAVITY
    assert force == pytest.approx(0.0118, abs=1e-4)
    assert slowed.finish_time == pytest.approx(math.sqrt(16.0 * (PLAIN.loaded_kg + PLAIN.rotational_kg) / (4.0 - pull)), rel=1e-7)


def test_palmgren_branches_meet():
    bearing = resistance.BallBearing(viscosity_mm2_s=20.0)
    assert bearing.idle_torque(99.99) == pytest.approx(bearing.idle_torque(100.01), rel=0.01)
    assert bearing.idle_torque(8 * 5000) == pytest.approx(4 * bearing.idle_torque(5000))


def test_tested_wheel_returns_the_published_spin_down():
    wheel = resistance.TestedWheel()
    start = 95000 / 8.5 - 700
    times = np.linspace(0, 100, 11)
    solved = solve_ivp(lambda t, n: [-wheel.torque(n[0]) / wheel.inertia_kg_m2 * resistance.RPM], (0, 100), [start],
                       t_eval=times, rtol=1e-9, atol=1e-6)
    np.testing.assert_allclose(solved.y[0], 95000 / (times + 8.5) - 700, rtol=1e-6)


def test_windage_is_von_karmans_disc():
    """Solve the similarity equations; both faces of the disc give pi |G'(0)| R^4 rho sqrt(nu) w^1.5."""
    def flow(z, y):
        f, df, g, dg, h = y
        return [df, f * f - g * g + h * df, dg, 2 * f * g + h * dg, -2 * f]
    z = np.linspace(0, 12, 200)
    guess = np.array([0.18 * z * np.exp(-z), np.zeros_like(z), np.exp(-z), -np.exp(-z), -0.88 * (1 - np.exp(-z))])
    solved = solve_bvp(flow, lambda a, b: [a[0], a[2] - 1, a[4], b[0], b[2]], z, guess, tol=1e-6)
    assert solved.success
    windage = resistance.Windage(wheel_diameter_mm=28.4, air_density=1.2)
    omega = 1000.0
    exact = -math.pi * solved.sol(0)[3] * 1.2 * math.sqrt(resistance.AIR_VISCOSITY) * omega ** 1.5 * 0.0142 ** 4
    assert windage.torque(omega) == pytest.approx(exact, rel=0.01)
    # A smooth disc is the least air drag a wheel can have, so it must stay below the measured total.
    for rpm in (2000, 6000, 12000):
        assert windage.torque(rpm / resistance.RPM) < resistance.TestedWheel().torque(rpm)


def test_hard_wheel_is_the_moment_of_the_leading_half_of_the_contact():
    wheel = resistance.HardWheel()
    a, load = wheel.half_width_m, wheel.load_n
    x = np.linspace(0, a, 200001)
    moment = np.trapezoid(x * 2 * load / (math.pi * a) * np.sqrt(1 - (x / a) ** 2), x)
    assert wheel.coefficient == pytest.approx(wheel.loss * moment / (load * 0.5e-3 * wheel.wheel_diameter_mm), rel=1e-5)
    assert wheel.coefficient < 1e-3


def test_toe_is_sliding_friction_times_the_sideways_slip():
    assert resistance.Toe(90.0, 0.3).terms(1.0)[0] == pytest.approx(0.3, rel=1e-5)        # dragged sideways
    assert resistance.Toe(1.0, 0.3).terms(1.0)[0] == pytest.approx(0.3 * math.radians(1.0), rel=3e-3)
    assert resistance.Toe(0.0).terms(1.0)[0] == 0.0


def test_measured_resistance_acts_like_the_forces_it_replaces():
    cartridge, car = paper.cartridge(), paper.CAR_A
    law = resistance.Together((resistance.Measured(c0=car.resistance_n), resistance.Measured(c2=0.61 * car.drag_area_m2)))
    bare = car.with_(incline_percent=0.0, drag_ref_n=0.0)
    assert vehicle.race(bare, cartridge, front=law, rear=law).finish_time == pytest.approx(
        trajectory.race(car, cartridge).finish_time, abs=1e-7)


def test_track_joint_limits_and_oscillator():
    joint = resistance.TrackJoints(step_mm=0.2, stiffness_n_m=5e5, sprung_kg=0.035)
    h, r, k, m = 0.2e-3, 0.5e-3 * joint.wheel_diameter_mm, 5e5, 0.035
    assert joint.energy(1e5) == pytest.approx(0.5 * k * h * h, rel=1e-3)                  # squeezed
    rigid = resistance.TrackJoints(step_mm=0.2, stiffness_n_m=5e12, sprung_kg=0.035)
    assert rigid.energy(10.0) == pytest.approx(m * 100.0 * h / r, rel=0.02)               # climbed
    v = 12.0
    tau = math.sqrt(2 * r * h) / v
    base = lambda t: h - (v * (tau - t)) ** 2 / (2 * r) if t < tau else h
    solved = solve_ivp(lambda t, y: [y[1], k / m * (base(t) - y[0])], (0, tau), [0.0, 0.0], rtol=1e-10, atol=1e-14)
    z, speed = solved.y[:, -1]
    assert joint.energy(v) == pytest.approx(0.5 * m * speed ** 2 + 0.5 * k * (z - h) ** 2, rel=1e-6)


# --- the line -------------------------------------------------------------------------------

def test_line_pull_is_the_minimum_energy_string():
    line = Line(play_mm=1.0)
    rng = np.random.default_rng(3)
    for _ in range(25):
        x, rear, front = rng.uniform(0, 19), *rng.normal(0, 4e-3, 2)
        a, s = 1.0 + x, line.guide_spacing_m
        b = line.length_m - a - s
        def energy(y):
            return 1e6 * (y[0] ** 2 / a + (y[1] - y[0]) ** 2 / s + y[1] ** 2 / b)
        best = minimize(energy, [rear, front], bounds=[(rear - 1e-3, rear + 1e-3), (front - 1e-3, front + 1e-3)],
                        method="L-BFGS-B", options={"ftol": 1e-15, "gtol": 1e-10})
        y_r, y_f = best.x
        p_r, p_f = line.pull(x, rear, front)
        assert p_r == pytest.approx(9.81 * (y_r / a + (y_r - y_f) / s), abs=2e-4)
        assert p_f == pytest.approx(9.81 * (y_f / b + (y_f - y_r) / s), abs=2e-4)


def test_line_friction_sag_and_lift():
    line = Line(play_mm=0.0)
    assert Line().pull(5.0, 1e-3, -1e-3) == (0.0, 0.0)            # inside the play
    # Two guides 2 mm out of line bend it by 2/130 rad at each: Euler-Eytelwein for small angles.
    bend = 2e-3 / line.guide_spacing_m
    pull = line.pull(10.0, 1e-3, -1e-3)
    capstan = line.tension_n * (math.exp(line.friction * 2 * bend) - 1)
    assert line.friction * (abs(pull[0]) + abs(pull[1])) == pytest.approx(capstan, rel=0.02)
    # The parabola against the exact catenary.
    weight = line.kg_per_m * GRAVITY
    exact = line.tension_n / weight * (math.cosh(weight * line.length_m / 2 / line.tension_n) - 1)
    assert line.sag_m == pytest.approx(exact, rel=1e-4)
    reach = line.lifted_load(3e-3) / 2 / weight
    assert line.tension_n / weight * (math.cosh(weight * reach / line.tension_n) - 1) == pytest.approx(3e-3, rel=1e-3)


# --- sideways motion ------------------------------------------------------------------------

def still(x=9.0, v=0.0, thrust=0.0, seconds=2.0, load=0.4, samples=2000):
    t = np.linspace(0, seconds, samples)
    flat = np.ones_like(t)
    return SimpleNamespace(t=t, x=x + v * t, v=v * flat, front_rim=v * flat, rear_rim=v * flat,
                           front_load=load * flat, rear_load=load * flat,
                           front_track=0 * flat, rear_track=0 * flat, mass=0.08 * flat, thrust=thrust * flat)


def test_car_on_a_string_swings_at_the_analytic_frequency():
    line = Line(play_mm=0.0, behind_start_m=1.0, beyond_finish_m=1.0)
    x = 0.5 * (line.length_m - line.guide_spacing_m) - line.behind_start_m     # both sides equally long
    a = line.behind_start_m + x
    stiffness, mass, push = 2 * line.tension_n / a, 0.08, 0.05
    run = still(x=x, thrust=1.0)
    side = lateral.weave(run, lateral.Alignment(thrust_side_deg=math.degrees(math.asin(push))), line,
                         friction=0.0, com_to_front_m=0.065, com_to_rear_m=0.065, com_to_rear_guide_m=0.065)
    expected = push / stiffness * (1 - np.cos(math.sqrt(stiffness / mass) * run.t))
    np.testing.assert_allclose(side.y, expected, atol=2e-5)
    assert np.abs(side.heading).max() < 1e-6


def test_crooked_axles_without_a_line_drift_at_their_angle():
    run = still(x=0.0, v=10.0, seconds=1.0)
    side = lateral.weave(run, lateral.Alignment(1.0, 1.0), Line(tension_n=1e-9),
                         com_to_front_m=0.065, com_to_rear_m=0.065)
    # Friction 0.3 N first has to bring the car from rest to the sideways speed v delta.
    drift, push = 10.0 * math.radians(1.0), 0.3 * 0.8 / 0.08
    assert side.y[-1] == pytest.approx(drift - drift ** 2 / (2 * push), rel=2e-3)
    assert side.guide_load.max() < 1e-6 and np.abs(side.drag[200:]).max() < 1e-3


def test_sideways_energy_comes_from_the_forward_motion():
    """d/dt (sideways kinetic + line energy) = v x drag - friction losses, with the line's end terms."""
    line = Line(play_mm=0.0, friction=0.0)
    run = still(x=2.0, v=12.0, seconds=0.8, samples=8001)
    mass, gyration, front, rear, guide = 0.08, 0.055, 0.075, 0.055, 0.055
    side = lateral.weave(run, lateral.Alignment(start_heading_deg=2.0), line, friction=0.3,
                         com_to_front_m=front, com_to_rear_m=rear, com_to_rear_guide_m=guide, gyration_m=gyration)
    speed, turn = np.gradient(side.y, side.t), np.gradient(side.heading, side.t)
    y_r, y_f = side.y - guide * side.heading, side.y + (line.guide_spacing_m - guide) * side.heading
    a = line.behind_start_m + run.x
    b = line.length_m - line.guide_spacing_m - a
    stored = 0.5 * line.tension_n * (y_r ** 2 / a + (y_f - y_r) ** 2 / line.guide_spacing_m + y_f ** 2 / b)
    energy = 0.5 * mass * speed ** 2 + 0.5 * mass * gyration ** 2 * turn ** 2 + stored
    moved = 0.5 * line.tension_n * (y_f ** 2 / b ** 2 - y_r ** 2 / a ** 2) * run.v
    lost = 0.0
    for arm in (front, -rear):
        u = speed + arm * turn - run.v * side.heading
        lost = lost + 0.3 * 0.4 * u * u / np.sqrt(u * u + (run.v * 1e-3) ** 2 + 1e-6)
    balance = np.cumsum((run.v * side.drag + moved - lost) * np.gradient(side.t))
    np.testing.assert_allclose((energy - energy[0])[50:-50], (balance - balance[0])[50:-50], atol=0.03 * energy.max())


# --- bench tests ----------------------------------------------------------------------------

def test_coast_times_against_the_closed_form():
    marks = [2.0, 7.0, 15.0]
    times = bench.coast_times(marks, 14.0, 0.05, 0.0, 6e-4, 0.075)
    for mark, t in zip(marks, times):
        assert t == pytest.approx(fastrace.coast(mark, 14.0, 0.075, 6e-4, 0.05)[0], rel=1e-7)


def test_coast_fit_recovers_the_forces_with_an_honest_error():
    marks, mass, sigma = np.arange(0.0, 12.01, 1.0), 0.0765, bench.frame_error(240)
    truth = np.array([0.03, 0.004, 1.5e-3])
    times = np.concatenate([[0.0], bench.coast_times(marks[1:], 12.0, *truth, mass)])
    exact, _ = bench.fit_coast(marks, times, mass, sigma)
    np.testing.assert_allclose(exact, truth, rtol=1e-3)
    rng = np.random.default_rng(5)
    fits = [bench.fit_coast(marks, times + rng.normal(0, sigma, len(marks)), mass, sigma) for _ in range(30)]
    scatter = np.std([fit[0] for fit in fits], axis=0, ddof=1)
    claimed = np.sqrt(np.diag(fits[0][1]))
    assert np.all((scatter / claimed > 0.65) & (scatter / claimed < 1.5))


# --- found by the independent review: friction counted twice, and bugs that no test noticed -------

def steady(front_track=0.0, front_rim=10.0, n=2001, load=0.4):
    """A PlanarRun at a constant 10 m/s for one second."""
    t, one = np.linspace(0, 1, n), np.ones(n)
    return vehicle.PlanarRun(1.0, 10.0, t, 10 * t, 10 * one, front_rim * one, 10 * one, 0 * one, 0.08 * one, 0 * one, load * one, load * one,
                             front_track * one, 0 * one, 0 * one, 0 * one)


def test_a_wheel_that_is_spinning_up_steers_only_with_the_friction_left():
    """At friction 0.3 and 0.4 N of load, 0.072 N of spin-up leaves sqrt(0.12^2 - 0.072^2) = 0.096 N."""
    crooked, loose = lateral.Alignment(front_toe_deg=5.0), Line(tension_n=1e-9)
    settings = dict(friction=0.3, com_to_front_m=0.065, com_to_rear_m=0.065, gyration_m=1e3)      # the car cannot turn

    def pushed(run):
        run.rear_load[:] = 0.0          # the straight rear axle would hold the car
        side = lateral.weave(run, crooked, loose, **settings)
        return 0.08 * np.gradient(np.gradient(side.y, side.t), side.t)[20]
    assert pushed(steady()) == pytest.approx(0.12, rel=0.01)
    assert pushed(steady(front_track=0.072)) == pytest.approx(0.096, rel=0.01)
    assert pushed(steady(front_track=0.2)) == pytest.approx(0.0, abs=1e-4)


def test_no_tyre_ever_uses_more_friction_than_it_has():
    from sim4stem.mechanics import study
    world, line = study.World(car=paper.CAR_A), Line()
    run = world.run(chassis=vehicle.Chassis(), grip=study.GRIP, line=line)
    side = lateral.weave(run, study.CREW[0], line, study.GRIP[1], *world.arms(vehicle.Chassis()))
    behind, ahead, guide = world.arms(vehicle.Chassis())
    speed, turn = np.gradient(side.y, side.t), np.gradient(side.heading, side.t)
    # Sideways forces from the motion itself: two equations, two unknown axle forces.
    reach = line.guide_spacing_m - guide
    across = run.mass * np.gradient(speed, side.t) + side.rear_guide + side.front_guide - run.thrust * (math.radians(0.1) + side.heading)
    moment = run.mass * 0.055 ** 2 * np.gradient(turn, side.t) + reach * side.front_guide - guide * side.rear_guide + run.thrust * 0.3e-3
    front = (ahead * across + moment) / (behind + ahead)
    rolling = (np.abs(run.v - run.front_rim) < 1e-9) & (run.t > 0.05) & (run.t < 1.15)
    used = np.hypot(front, run.front_track)[rolling] / run.front_load[rolling]
    assert np.percentile(used, 98) < 0.31


def test_side_drag_is_paid_once_by_the_race():
    push, wall = Push(1.0), 0.25
    plain, dragged = (vehicle.race(PLAIN, push, side_drag=d, track_m=5.0) for d in (None, lambda x: wall))
    assert (plain.finish_time / dragged.finish_time) ** 2 == pytest.approx(1.0 - wall, rel=1e-4)      # t^2 = 2 x M / F


def test_drag_and_rear_lift_turn_the_car_the_right_way():
    """Coasting at 10 m/s without a line: moments about the front contact, written out here."""
    car = PLAIN.with_(drag_ref_n=0.5)
    chassis = vehicle.Chassis(drag_height_mm=40.0, lift_area_rear_cm2=5.0)
    still = Push(0.0)
    eq = vehicle._Equations(car, still, chassis, None, None, None, None, None, 1.22)
    now = eq.solve(0.0, [0.0, 10.0, 10.0, 10.0, 0.0, 0.0, still.gas_kg], vehicle._Contact())
    m, base, r = car.loaded_kg, 0.130, 0.014
    behind, height, _ = chassis.balance(0.05, 0.03, r)
    drag, lift = 0.5 * 1.22 * 100 * car.drag_area_m2, 0.5 * 1.22 * 100 * 5e-4
    braking = -now.a
    rear = (m * GRAVITY * behind + drag * 0.040 - lift * base - m * braking * (height + r) - car.rotational_kg * braking * r) / base
    assert now.loads[1] == pytest.approx(rear, abs=1e-6)


@pytest.mark.parametrize("grip, inertia", ((None, 1.657), ((0.36, 0.30), 1.657), ((0.06, 0.05), 2.75)))
def test_a_front_axle_that_lifts_is_reported(grip, inertia):
    """With no grip limit, with one, and with front wheels that still slide when they unload: a front load below zero never passes.

    The moment is the first at which the run without lift would have lost q (L - drag's share) from its front load.
    """
    from sim4stem.models.car import CAR, CHASSIS
    car, light = CAR.with_(wheel_inertia_g_cm2=inertia), CHASSIS.with_(lift_area_front_cm2=7.0, lift_area_rear_cm2=2.94)
    quick = dict(step=5e-3, rtol=1e-7, atol=1e-9)
    down = vehicle.race(car, paper.cartridge(), chassis=CHASSIS, grip=grip, **quick)
    due = down.t[np.argmax(down.front_load < 0.61 * down.v ** 2 * 7e-4)]
    with pytest.raises(ValueError, match="front axle leaves the track") as told:
        vehicle.race(car, paper.cartridge(), chassis=light, grip=grip, **quick)
    assert float(str(told.value).split(" at ")[1].split(" s")[0]) == pytest.approx(due, abs=0.02)
    assert vehicle.race(car, paper.cartridge(), chassis=CHASSIS.with_(lift_area_front_cm2=2.0), grip=grip, **quick).front_load.min() > 0


def test_the_published_wheel_brakes_with_its_published_torque():
    """Both wheels of an axle: force at the rim = 2 x torque / radius."""
    wheel, speed, radius = resistance.TestedWheel(), 15.0, 0.0142
    c, force = wheel.terms(speed)
    assert c == 0 and force == pytest.approx(2 * wheel.torque(speed / radius * resistance.RPM) / radius, rel=1e-9)
    assert 1e-3 < force < 0.05


def test_equivalent_force_does_not_stop_at_the_end_of_its_table():
    from sim4stem.mechanics import study
    world = study.World(paper.CAR_A.resistance_n, paper.CAR_A)
    assert world.equivalent_force(world.pushed_back(0.52)) == pytest.approx(0.52, abs=0.01)
    assert math.isnan(world.equivalent_force(5000.0))


def test_guides_rub_with_their_friction_times_their_load():
    line = Line(friction=0.4)
    side = lateral.weave(still(v=10.0, x=0.0, thrust=2.0, seconds=1.0), lateral.Alignment(thrust_side_deg=1.0), line, friction=0.0)
    assert side.guide_load.max() > 0.02
    np.testing.assert_allclose(side.drag, 0.4 * side.guide_load, atol=1e-12)


def test_a_sliding_wheel_steers_with_the_share_its_slip_leaves():
    """Slip 2 m/s forward and v sin(5 deg) sideways: the friction points along their sum."""
    run = steady(front_rim=8.0)
    run.rear_load[:] = 0.0
    side = lateral.weave(run, lateral.Alignment(front_toe_deg=5.0), Line(tension_n=1e-9), friction=0.3,
                         com_to_front_m=0.065, com_to_rear_m=0.065, gyration_m=1e3)
    push = 0.08 * np.gradient(np.gradient(side.y, side.t), side.t)[20]
    across = 10.0 * math.radians(5.0) - np.gradient(side.y, side.t)[20]
    assert push == pytest.approx(0.12 * across / math.hypot(across, 2.0), rel=0.01)


def test_an_axle_has_two_wheels_and_meets_a_joint_once_per_spacing():
    bearing, speed = resistance.BallBearing(per_wheel=2), 10.0
    radius = 0.5e-3 * bearing.wheel_diameter_mm
    lost_per_turn = 4 * bearing.idle_torque(speed / radius * resistance.RPM) * 2 * math.pi       # two wheels, two bearings each
    assert bearing.terms(speed)[1] * 2 * math.pi * radius == pytest.approx(lost_per_turn, rel=1e-12)
    joints = resistance.TrackJoints(spacing_m=0.5)
    assert joints.terms(speed)[1] * 20.0 == pytest.approx(40 * joints.energy(speed), rel=1e-12)      # 40 joints in 20 m


def test_the_numbers_quoted_in_the_report():
    """docs/ideas/mechanics.md, recomputed. A change here means that the text must change as well."""
    from sim4stem.mechanics import study
    ours = study.World(car=paper.CAR_A, chassis=vehicle.Chassis(), line=Line())
    assert ours.everything(*study.NOMINAL) == pytest.approx(20.0, abs=1.5)
    assert ours.everything(*study.WORST) == pytest.approx(134.5, abs=3.0)
    for car, needed in ((paper.CAR_A, 0.401), (paper.CAR_B, 0.377)):
        assert study.force_needed(car, study.SITE_CDA_CM2)[0] == pytest.approx(needed, abs=0.001)
