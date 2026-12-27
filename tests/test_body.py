"""The whole body in space against the planar model, exact mechanics and its own energy account."""

import math
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.integrate import solve_ivp

from sim4stem.dynamics.trajectory import GRAVITY, Car
from sim4stem.mechanics import body, study, vehicle
from sim4stem.mechanics.lateral import Alignment
from sim4stem.mechanics.tether import Line
from sim4stem.models import paper

PLAIN = Car(mass_g=50.0, drag_ref_n=0.0, incline_percent=0.0, wheel_diameter_mm=28.0, wheel_inertia_g_cm2=3.0, cartridge_filled_g=30.0)


def push(thrust):
    return SimpleNamespace(gas_kg=1e-12, at=lambda t, gas: (0.0, thrust))


def made(car=PLAIN, cartridge=push(0.0), chassis=vehicle.Chassis(), shape=body.Shape(), alignment=Alignment(), line=None):
    return body._Body(car, cartridge, chassis, shape, study.GRIP, None, None, line, alignment, body.Contact(), 1.22, True, False)


@pytest.fixture(scope="module")
def worlds():
    return {"paper": study.World(car=paper.CAR_A), "website": study.World(paper.CAR_A.resistance_n, paper.CAR_A)}


@pytest.mark.parametrize("name, within", [("paper", 3e-4), ("website", 1.2e-3)])
def test_a_straight_car_is_the_planar_car(worlds, name, within):
    """Springs instead of hard contact, another integrator, other equations: the same race."""
    w = worlds[name]
    flat = vehicle.race(w.car, w.supply, chassis=vehicle.Chassis(), grip=study.GRIP, air_density=w.rho, **study.QUICK)
    full = body.race(w.car, w.supply, air_density=w.rho, straight=True)
    assert full.finish_time == pytest.approx(flat.finish_time, abs=within)
    assert full.lifted_time == pytest.approx(flat.lifted_time, abs=0.035)
    assert full.pitch.max() == pytest.approx(flat.pitch.max(), rel=0.12)


def test_the_answer_does_not_rest_on_the_contact_springs(worlds):
    w, line = worlds["paper"], Line()
    def weave(**contact):
        return body.race(w.car, w.supply, line=line, alignment=study.CREW[0], contact=body.Contact(**contact)).finish_time
    usual = weave()
    for changed in ({"stiffness_n_m": 2e4}, {"stiffness_n_m": 4e5}, {"damping_ratio": 0.1}):
        assert weave(**changed) == pytest.approx(usual, abs=2e-4)


def test_energy_account_closes_while_the_car_weaves(worlds):
    w = worlds["paper"]
    crooked = Alignment(front_toe_deg=0.5, rear_toe_deg=-0.3, thrust_offset_mm=0.5)
    windy = body.Shape(yaw_about_mm=75.0, side_area_cm2=60.0, side_height_mm=10.0, yaw_volume_cm3=350.0, yaw_damping_cm4=5400.0, turn_side_cm3=290.0, yaw_drag=2.0)
    ledger = dict(body.race(w.car, w.supply, shape=windy, line=Line(), alignment=crooked, front=study.TestedWheel(), rear=study.TestedWheel(), samples=8000).ledger)
    work = ledger.pop("thrust")
    assert work > 20 and ledger["slip"] > 0.1 and ledger["rolling"] > 0.05
    assert sum(ledger.values()) == pytest.approx(work, rel=2e-3)


def test_the_track_carries_the_weight(worlds):
    w = worlds["website"]
    run = body.race(w.car, w.supply, air_density=w.rho, line=Line(), alignment=study.CREW[1])
    empty = w.car.loaded_kg - w.supply.gas_kg
    carried = np.trapezoid(run.loads.sum(axis=0), run.t) / run.finish_time
    assert empty * GRAVITY < carried < w.car.loaded_kg * GRAVITY
    grip = np.hypot(run.along, run.across)
    assert (grip <= study.GRIP[0] * run.loads * (1 + 1e-9) + 1e-12).all()


def test_a_sideways_push_loads_the_wheels_on_that_side():
    """Held by friction, a push T to the left at height h moves T h / (half the track) from right to left."""
    shape, thrust = body.Shape(front_track_mm=50.0, rear_track_mm=50.0), 0.15
    run = body.race(PLAIN, push(thrust), shape=shape, alignment=Alignment(thrust_side_deg=45.0), track_m=0.02, gyro=False)
    left, right = run.loads[[0, 2]].sum(axis=0), run.loads[[1, 3]].sum(axis=0)
    late = run.t > 0.5 * run.finish_time
    moved = thrust * math.sin(math.radians(45)) * 0.035 / 0.025
    assert (left - right)[late].mean() == pytest.approx(moved, rel=0.03)
    assert abs(run.y).max() < 1e-3


def test_spinning_wheels_make_a_free_car_nutate_at_the_exact_rate():
    """In the air: roll and yaw swap at H / sqrt(J_roll J_yaw), H the wheels' angular momentum."""
    car = made()
    start = np.zeros(17)
    start[2], start[9], start[12:16], start[16] = 5.0, 0.01, 20.0, 1e-12
    _, _, _, (jx, _, jz) = car.balance(1e-12)
    spin = 4 * car.wheel_kg * car.radius * 20.0
    rate = spin / math.sqrt(jx * jz)
    t = np.linspace(0, 1.5 * 2 * math.pi / rate, 60)
    run = solve_ivp(car.solve, (0, t[-1]), start, method="DOP853", t_eval=t, rtol=1e-10, atol=1e-13)
    np.testing.assert_allclose(run.y[9], 0.01 * np.cos(rate * t), atol=3e-5)
    np.testing.assert_allclose(run.y[11], -0.01 * math.sqrt(jx / jz) * np.sin(rate * t), atol=3e-5)


def test_without_a_line_a_car_with_floating_rear_wheels_turns_round(worlds):
    """The reason for the guides: the loaded front and the empty rear make it unstable."""
    w = worlds["website"]
    free = body.race(w.car, w.supply, air_density=w.rho, alignment=Alignment(start_heading_deg=0.01))
    held = body.race(w.car, w.supply, air_density=w.rho, alignment=Alignment(start_heading_deg=0.01), line=Line())
    assert np.abs(free.yaw).max() > math.radians(45) and np.abs(held.yaw).max() < math.radians(5)


def test_air_that_turns_the_car_turns_it_further():
    car = made(shape=body.Shape(yaw_volume_cm3=100.0, side_area_cm2=50.0))
    state = np.zeros(17)
    state[2], state[3], state[8], state[12:16], state[16] = 5.0, 10.0, 0.05, 10.0, 1e-12
    d = car.solve(0.0, state)
    _, _, _, (_, _, jz) = car.balance(1e-12)
    q = 0.5 * 1.22 * 100
    assert d[4] == pytest.approx(q * 50e-4 * 0.05 / PLAIN.loaded_kg, rel=1e-6)
    assert d[11] > 0.9 * q * 100e-6 * 0.05 / jz


def test_the_air_turns_a_yawed_car_as_two_forces_by_hand_do():
    """Lift the car off the track, and the air alone is left: a push at a known place, worked out on paper.

    A side force S and a drag D that act 30 mm ahead of the point the moment belongs to make N = 30 mm x the part of
    both across the car. Told in that way, the car must turn as if they acted there.
    """
    nose, path, speed, ahead = 0.10, 0.03, 12.0, 0.030                  # rad to the left of the track, of the path; m/s; m
    slant, q, drag_area = nose - path, 0.5 * 1.22 * 144, 25e-4
    car = PLAIN.with_(drag_ref_n=0.5 * 1.22 * 400 * drag_area)
    side, drag = q * 40e-4 * slant, q * drag_area * (1 + 5 * slant ** 2)
    across = side * math.cos(slant) + drag * math.sin(slant)
    shape = body.Shape(side_area_cm2=40.0, yaw_drag=5.0, yaw_about_mm=70.0, yaw_volume_cm3=1e6 * ahead * across / q / slant)
    made_car = made(car, shape=shape, chassis=vehicle.Chassis(drag_height_mm=22.0))
    state = np.zeros(17)
    state[2], state[3], state[4], state[8] = 5.0, speed * math.cos(path), speed * math.sin(path), nose
    state[16] = 1e-12
    mass, behind, _, (_, _, jz) = made_car.balance(1e-12)
    d = made_car.solve(0.0, state)
    ahead_of_centre = behind - (0.070 - ahead)                          # stations count backwards from the front axle
    assert d[11] == pytest.approx(ahead_of_centre * across / jz, rel=2e-3)
    left_of_path = side * np.array([-math.sin(path), math.cos(path)]) - drag * np.array([math.cos(path), math.sin(path)])
    assert mass * np.array(d[3:5]) == pytest.approx(left_of_path, rel=1e-9)


def test_the_air_resists_turning():
    """A car that turns in place on its path at the rate r feels N = -q W r / v and no force across."""
    car, rate, speed = made(shape=body.Shape(yaw_damping_cm4=3000.0)), 1.5, 20.0
    state = np.zeros(17)
    state[2], state[3], state[11], state[16] = 5.0, speed, rate, 1e-12
    d = car.solve(0.0, state)
    _, _, _, (_, _, jz) = car.balance(1e-12)
    assert d[11] == pytest.approx(-0.5 * 1.22 * speed ** 2 * 3000e-8 * rate / speed / jz, rel=1e-9)
    assert d[4] == pytest.approx(0, abs=1e-12)


@pytest.mark.parametrize("station", (-20.0, 30.0, 75.0, 180.0))
@pytest.mark.parametrize("about", (75.0, 120.0))
def test_a_fin_feels_the_air_of_its_own_place_while_the_car_turns(station, about):
    """All coefficients of a lone fin follow from its slope and place. Told about any point, the push must be the one at the fin.

    Turning at the rate r, a fin l ahead of a point meets the air at psi - r l / v there, with the path of that point.
    """
    slope, speed, nose, rate = 40.0, 20.0, 0.02, 1.5                    # cm2 per radian; m/s; rad; rad/s, both to the left
    ahead = 0.1 * (about - station)                                     # cm
    shape = body.Shape(side_area_cm2=slope, yaw_volume_cm3=slope * ahead, yaw_damping_cm4=slope * ahead ** 2, turn_side_cm3=-slope * ahead, yaw_about_mm=about)
    car = made(shape=shape)
    car.gyro = False
    state = np.zeros(17)
    state[2], state[3], state[8], state[11], state[16] = 5.0, speed, nose, rate, 1e-12
    mass, behind, _, (_, _, jz) = car.balance(1e-12)
    d, lever = car.solve(0.0, state), behind - 1e-3 * station
    push = 0.5 * 1.22 * speed ** 2 * 1e-4 * slope * (nose - lever * rate / speed)
    assert mass * d[4] == pytest.approx(push, rel=2e-3)
    assert jz * d[11] == pytest.approx(push * lever, abs=1e-4 * push)       # as if a tenth of a millimetre from its place


def test_the_push_from_the_side_rolls_the_car_from_its_own_height():
    """Lifted off the track: the drag keeps its height, the side force S gets its own, and the car rolls by S times the lever."""
    level, low = (made(shape=body.Shape(side_area_cm2=60.0, side_height_mm=height)) for height in (None, 10.0))
    state = np.zeros(17)
    state[2], state[3], state[8], state[16] = 5.0, 20.0, 0.03, 1e-12
    mass, _, height, (jx, _, _) = low.balance(1e-12)
    push = 0.5 * 1.22 * 400 * 60e-4 * 0.03
    for car, above in ((level, 25.0), (low, 10.0)):
        d = car.solve(0.0, state)
        assert mass * d[4] == pytest.approx(push, rel=1e-3)
        assert jx * d[9] == pytest.approx(-push * math.cos(0.03) * (1e-3 * above - 0.014 - height), rel=1e-3)


def test_the_cartridge_adds_its_inertia_as_a_body_of_its_own():
    """Two bodies about their common centre, summed by hand, in roll, pitch and yaw."""
    chassis = vehicle.Chassis(body_com_behind_mm=80.0, body_com_height_mm=21.0, cartridge_behind_mm=171.0, thrust_height_mm=34.0, body_gyration_mm=69.0)
    car = body._Body(PLAIN, SimpleNamespace(gas_kg=8e-3, at=None), chassis, body.Shape(roll_gyration_mm=22.0, yaw_gyration_mm=71.0),
                     study.GRIP, None, None, None, Alignment(), body.Contact(), 1.22, True, False)
    own, tank = 50e-3, 30e-3
    mass, behind, height, inertia = car.balance(8e-3)
    x, z = (own * 80e-3 + tank * 171e-3) / mass, (own * 21e-3 + tank * 34e-3) / mass
    assert (mass, behind, height) == pytest.approx((own + tank, x, z - 0.014))
    dx, dz = own * (80e-3 - x) ** 2 + tank * (171e-3 - x) ** 2, own * (21e-3 - z) ** 2 + tank * (34e-3 - z) ** 2
    assert inertia == pytest.approx((own * 22e-3 ** 2 + dz, own * 69e-3 ** 2 + dx + dz, own * 71e-3 ** 2 + dx))
