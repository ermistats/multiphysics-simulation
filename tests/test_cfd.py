"""The 3D lattice Boltzmann solver against exact flows, a momentum balance and published sphere drag."""

import numpy as np
import pytest

from sim4stem.cfd import shapes
from sim4stem.cfd.tunnel import coarse_distance

try:
    import Metal
    GPU = Metal.MTLCreateSystemDefaultDevice() is not None
except ImportError:
    GPU = False
gpu = [pytest.mark.gpu, pytest.mark.skipif(not GPU, reason="needs a Metal GPU")]


def on_gpu(function):
    for mark in gpu:
        function = mark(function)
    return function


def test_half_full_cells_do_not_tell_left_from_right():
    """At 4 mm the test car had 18 cells on one side only, because rounding decided on cells that are exactly half full."""
    import known_solids
    from sim4stem.geometry.car import analyse
    solid = analyse(known_solids.build().mesh, unit="m").flow_grid(1e-3)[0].solid
    solid = coarse_distance(solid | solid[:, ::-1], 4, road=True) <= 0
    assert solid.any() and (solid == solid[:, ::-1]).all()


def test_distance_from_a_finer_mask():
    """A sphere's signed distance, recovered from a mask 3 times finer than the lattice."""
    diameter, factor = 12, 3
    found = coarse_distance(shapes.sphere(diameter, 1 / factor), factor, road=False)
    centres = np.indices(found.shape) + 0.5 - 2 - diameter / 2
    exact = np.sqrt((centres ** 2).sum(axis=0)) - diameter / 2
    near = np.abs(exact) < 1.5
    assert np.abs(found - exact)[near].max() < 0.25
    assert abs((found - exact)[near].mean()) < 0.06


def test_block_car_stands_on_its_wheels():
    mask, wheels = shapes.block_car(0.001)
    assert mask.shape == (200, 83, 45) and len(wheels) == 4
    assert mask[:, :, 0].any() and not mask[:, 40, 0].any()
    assert mask.any(axis=0).sum() == pytest.approx((50 * 25 + 22 * 15 + 2 * 15 * 28), rel=0.03)
    assert (mask == mask[:, ::-1]).all()


@on_gpu
def test_vortex_decay_is_second_order():
    from sim4stem.cfd.validation import taylor_green, thickness
    coarse, fine = taylor_green(16), taylor_green(32)
    assert fine < 0.0065                                    # 0.59 %, nearly all from the start. It read 0.40 % while it was read one step too early
    assert np.log2(coarse / fine) == pytest.approx(2.0, abs=0.15)
    coarse, fine = abs(thickness(16)), abs(thickness(32))                                    # of the decay itself: 0.13 and 0.03 %
    assert fine < 5e-4 and np.log2(coarse / fine) == pytest.approx(2.0, abs=0.15)


@on_gpu
@pytest.mark.parametrize("axis", [0, 1, 2])
def test_plane_channel(axis):
    """A parabolic profile, and walls that carry exactly the driving force."""
    from sim4stem.cfd.validation import poiseuille
    (coarse, _), (fine, balance) = poiseuille(8, axis), poiseuille(16, axis)
    assert np.log2(coarse / fine) > 1.6
    assert fine < 0.0005 and balance == pytest.approx(1.0, abs=5e-4)


@on_gpu
def test_spinning_cylinder_torque():
    """Rotating walls: the torque between concentric cylinders is known exactly."""
    from sim4stem.cfd.validation import annulus
    inner, outer = annulus(12.0)
    assert inner == pytest.approx(1.0, abs=0.02) and outer == pytest.approx(inner, abs=2e-3)


@on_gpu
def test_drag_balances_the_driving_force():
    """Steady flow through a periodic array of spheres: drag = body force x fluid volume."""
    from sim4stem.cfd.lattice import Lattice
    n, factor = 20, 3
    near = np.pad(coarse_distance(shapes.sphere(10, 1 / factor), factor, road=False), 3, constant_values=2.0)
    assert near.shape == (n, n, n)
    lattice = Lattice(near <= 0, 0.05, force=(1e-5, 0, 0), distance=near)
    lattice.run(6000)
    force, moment, _ = lattice.run(20, sample=20, on=(1,), about=(9.5, 9.5, 9.5))
    assert force[0, 0, 0] == pytest.approx(1e-5 * lattice.fluid_cells, rel=2e-3)
    assert np.abs(force[0, 0, 1:]).max() < 1e-3 * force[0, 0, 0] and np.abs(moment).max() < 1e-2 * force[0, 0, 0]


def open_channel(height=12):
    """Air at speed 0.1 over a road that moves with it, between an inlet and an outlet."""
    from sim4stem.cfd.lattice import Lattice, Wall
    labels = np.zeros((240, 8, height), np.uint8)
    labels[:, :, 0] = 1
    lattice = Lattice(labels, 1e-4, (Wall(velocity=(0.1, 0, 0)),),
                      ("inlet", "outlet", "slip", "slip", "wall", "slip"), inlet=(0.1, 0, 0))
    lattice.set_state(np.array([0.1, 0, 0]))
    return lattice


@on_gpu
def test_road_at_air_speed_leaves_the_air_uniform():
    lattice = open_channel()
    lattice.run(2000)
    velocity, excess = lattice.observe((1, 1, 1, 239, 7, 11))
    assert np.abs(velocity - [0.1, 0, 0]).max() < 2e-5 and np.abs(excess).max() < 2e-5


@on_gpu
def test_sound_leaves_through_the_outlet():
    lattice = open_channel()
    pulse = 1e-3 * np.exp(-((np.arange(240) - 120) / 12.0) ** 2)[:, None, None] * np.ones((1, 8, 12))
    velocity = np.zeros((240, 8, 12, 3))
    velocity[..., 0] = 0.1 + pulse * 3 ** -0.5          # a wave running downstream only
    lattice.set_state(velocity, pulse)
    lattice.run(350)                                    # long enough to pass the outlet
    assert np.abs(lattice.observe((1, 1, 1, 239, 7, 11))[1]).max() < 0.05 * 1e-3


@on_gpu
def test_sphere_drag_at_re_100():
    """Published Cd 1.084 to 1.10. Ten cells across read about 9 % high, 1.7 % blockage included."""
    from sim4stem.cfd.validation import sphere
    _, single = sphere(100, 10, lengths=18, warm_up=14)
    assert 1.09 < single.drag_area / (np.pi / 4) < 1.09 * 1.11
    assert np.abs(single.force[1:]).max() < 1e-3 * single.force[0]
    assert single.load.sum(axis=0) == pytest.approx(single.force, abs=1e-6)
    _, half = sphere(100, 10, lengths=18, warm_up=14, half_storage=True)
    assert half.force[0] == pytest.approx(single.force[0], rel=0.005)


@on_gpu
@pytest.mark.slow
def test_sphere_drag_converges():
    from sim4stem.cfd.validation import sphere
    drag = [sphere(100, n, lengths=18, warm_up=14)[1].drag_area / (np.pi / 4) for n in (10, 16)]
    assert drag[0] > drag[1] and drag[1] == pytest.approx(1.09, rel=0.06)


@on_gpu
@pytest.mark.slow
def test_cube_drag_at_high_reynolds_number():
    """Sharp edges fix the separation, so 16 cells are enough for the published 1.05 within 10 %."""
    from sim4stem.cfd.validation import cube
    _, reading = cube(16, lengths=24, warm_up=10)
    assert reading.drag_coefficient == pytest.approx(1.05, rel=0.10)


@on_gpu
def test_rolling_wheel_does_not_pump_air_under_itself():
    """Unless the contact patch is closed, a rolling wheel reads 50 % more drag than a still one."""
    from sim4stem.cfd.validation import wheel
    still, rolling = (wheel(15, turning, lengths=12, warm_up=6, half_storage=True)[1].drag_area for turning in (False, True))
    assert rolling == pytest.approx(still, rel=0.15)


@on_gpu
def test_wind_tunnel_reports_the_car_by_parts():
    from sim4stem.cfd.validation import car
    tunnel, reading = car("block", cells=40, lengths=3, warm_up=1.5, half_storage=True)
    assert tunnel.reynolds == pytest.approx(20 * 0.2 / 1.5e-5)
    assert reading.part_force.shape == (5, 3)
    assert reading.part_force.sum(axis=0) == pytest.approx(reading.force, abs=1e-9)
    assert (reading.part_force[:, 0] > 0).all() and reading.drag_area > 0
