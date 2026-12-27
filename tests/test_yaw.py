"""The air on a car that points off its path: signs, symmetry, moments and the way into the race."""

from dataclasses import replace
import math

import numpy as np
import pytest

from sim4stem.cfd import shapes, yaw
from sim4stem.mechanics import body

try:
    import Metal
    GPU = Metal.MTLCreateSystemDefaultDevice() is not None
except ImportError:
    GPU = False
gpu = pytest.mark.skipif(not GPU, reason="needs a Metal GPU")
CELL = 0.200 / 160


def centred_car():
    """The block car in a mask of 4 n cells across, so that the lattice of 4 times larger cells has it in the middle."""
    mask, wheels = shapes.block_car(CELL)
    assert mask.shape[1] % 4 == 2
    return np.pad(mask, ((0, 0), (1, 1), (0, 0))), [replace(wheel, y=wheel.y + CELL) for wheel in wheels]


@pytest.fixture(scope="module")
def block_car():
    """Readings of the block car at 5 mm cells, nose 6 deg to the left and to the right, about the front axle."""
    from sim4stem.cfd.tunnel import WindTunnel
    mask, wheels = centred_car()
    middle, found = 0.5 * mask.shape[1] * CELL, {}
    for angle in (6.0, -6.0):
        tunnel = WindTunnel(mask, CELL, 4, wheels=wheels, yaw_deg=angle)
        tunnel.lattice.set_state(np.array(tunnel.lattice.params[5:8]))      # without noise only rounding tells the mirror images apart
        found[angle] = tunnel, tunnel.run(2.0, 1.0, (wheels[0].x, middle, 0.0))
    return found, wheels


@gpu
def test_mirrored_angles_give_mirrored_forces(block_car):
    (_, left), (_, right) = (block_car[0][angle] for angle in (6.0, -6.0))
    assert left.side_area > 0.05 * left.drag_area                           # to the side the nose is on
    assert right.side_area == pytest.approx(-left.side_area, rel=0.02)
    assert right.yaw_volume == pytest.approx(-left.yaw_volume, rel=0.02)
    assert right.drag_area == pytest.approx(left.drag_area, rel=2e-3)


@gpu
def test_wheels_roll_in_their_own_plane_and_the_road_goes_with_the_air(block_car):
    tunnel, reading = block_car[0][6.0]
    *_, road = tunnel.lattice.walls
    turn = math.radians(6.0)
    assert road.velocity == pytest.approx((0.1 * math.cos(turn), -0.1 * math.sin(turn), 0.0))
    for wheel, held in zip(block_car[1], tunnel.lattice.walls[1:5]):
        assert held.rotation == pytest.approx((0.0, -0.1 * math.cos(turn) * tunnel.cell / wheel.radius, 0.0))
    velocity, _ = tunnel.lattice.observe((3, 3, 1, 4, 5, 3))                # far ahead, next to the road
    assert velocity[..., 1] == pytest.approx(road.velocity[1], rel=0.1)


@gpu
def test_the_moment_is_that_of_the_loads_on_the_surface(block_car):
    """Summed by hand over the surface: r x F, and the rule that moves it to another point."""
    _, reading = block_car[0][6.0]
    q, wheel = 0.5 * 1.2 * 400, block_car[1][0]
    arm = reading.points - (wheel.x, 0.5 * CELL * 68, 0.0)
    by_hand = (arm[:, 0] * reading.load[:, 1] - arm[:, 1] * reading.load[:, 0]).sum() / q
    assert reading.yaw_volume == pytest.approx(by_hand, rel=1e-6)
    back, turn = 0.05, math.radians(6.0)
    moved = by_hand + back * (reading.side_area * math.cos(turn) + reading.drag_area * math.sin(turn))
    assert moved == pytest.approx(((arm[:, 0] - back) * reading.load[:, 1] - arm[:, 1] * reading.load[:, 0]).sum() / q, rel=1e-6)


@gpu
def test_the_air_does_not_know_the_direction_of_the_cells():
    """A sphere in slanted air: the same drag along the air, and nothing across it."""
    from sim4stem.cfd.validation import sphere
    (_, straight), (_, slanted) = (sphere(100, 10, lengths=18, warm_up=14, yaw_deg=angle) for angle in (0.0, 20.0))
    assert slanted.drag_area == pytest.approx(straight.drag_area, rel=0.01)
    assert abs(slanted.side_area) < 0.01 * straight.drag_area


@gpu
def test_slanted_air_stays_uniform_across_seams():
    from sim4stem.cfd.nested import NestedTunnel
    dot = np.zeros((8, 8, 8), bool)
    dot[3:5, 3:5, 3:5] = True
    tunnel = NestedTunnel(dot, 0.01, yaw_deg=10.0, road=False, margins=(30, 40, 20, 20), wraps=((6, 6, 6, 6), (14, 14, 9, 9)))
    lattice = tunnel.lattice
    lattice.run(60 * lattice.stride, sample=lattice.stride)
    for grid in lattice.grids[:2]:
        velocity, _ = grid.observe((2, 2, 2, 5, 12, 5))
        assert velocity == pytest.approx(np.broadcast_to(tunnel.lattice_speed * tunnel.axes[0], velocity.shape), abs=2e-3)


def test_fit_returns_what_went_in():
    angles = np.radians([0, 3, -3, 6, -6])
    rows = [(math.degrees(a), 24 * (1 + 4 * a * a), 0.1, 0.3 + 45 * a, 0.2, 1.0 + 260 * a, 0.7) for a in angles]
    values, errors = yaw.fit(rows)
    assert values == pytest.approx({"side_area_cm2": 45, "yaw_volume_cm3": 260, "yaw_drag": 4, "side_zero_cm2": 0.3, "yaw_zero_cm3": 1.0})
    assert errors["side_area_cm2"] == pytest.approx(0.2 / math.sqrt((angles ** 2).sum()))


def test_a_bent_car_has_the_angles_of_a_turning_one():
    cell, rate, about = 1e-3, 1.5, 0.08
    wheel = shapes.Wheel(0.02, 0.010, 0.01, 0.01, 0.006)
    solid = np.ones((200, 20, 20), bool)
    wide, (moved,) = yaw.bent(solid, cell, [wheel], rate, about)
    middle = (wide[:, :, 5] * (np.arange(wide.shape[1]) + 0.5)).sum(axis=1) / 20 * cell
    room = 0.5 * (wide.shape[1] - 20) * cell
    ahead = about - (np.arange(200) + 0.5) * cell
    assert wide.sum() == solid.sum()
    assert middle - room - 0.010 == pytest.approx(0.5 * rate * ahead ** 2, abs=0.51 * cell)
    # Turning to the left, a station ahead moves to the left, so the air comes from the left of it: it points right.
    assert moved.toe == pytest.approx(-rate * 0.06) and moved.y == pytest.approx(0.010 + room + 0.5 * rate * 0.06 ** 2)


@gpu
def test_the_air_resists_the_turning_to_both_sides_alike():
    from sim4stem.cfd.tunnel import WindTunnel
    mask, wheels = centred_car()
    found = []
    for rate in (2.0, -2.0):
        solid, turned = yaw.bent(mask, CELL, wheels, rate, 0.1)
        tunnel = WindTunnel(solid, CELL, 4, wheels=turned, yaw_deg=0.0)
        tunnel.lattice.set_state(np.array(tunnel.lattice.params[5:8]))
        for wheel, held in zip(turned, tunnel.lattice.walls[1:5]):          # the rim leaves the road along the wheel's own plane
            along = np.array([math.cos(wheel.toe), math.sin(wheel.toe), 0.0])
            assert np.cross(held.rotation, (0, 0, -wheel.radius / tunnel.cell)) == pytest.approx(0.1 * along[0] * along)
        found.append(tunnel.run(2.0, 1.0, (0.1, 0.5 * solid.shape[1] * CELL, 0.0)).yaw_volume)
    assert found[0] < -2e-5 and found[1] == pytest.approx(-found[0], rel=0.05)


def test_the_coefficients_reach_the_race():
    shape = yaw.in_yaw(body.Shape(front_track_mm=50.0))
    assert shape.front_track_mm == 50.0 and shape.yaw_about_mm == yaw.ABOUT_MM
    assert min(shape.side_area_cm2, shape.yaw_volume_cm3, shape.yaw_damping_cm4, shape.yaw_drag) > 0


@gpu
@pytest.mark.slow
def test_side_force_of_a_published_body():
    """Fan, Parezanovic & Cadot (2022): 0.43 at 5 degrees, across the body, and drag that grows."""
    from sim4stem.cfd.validation import square_back
    area = 0.5 * 1.2 * 16 ** 2 * 0.180 * 0.200
    straight, turned = (square_back(4e-3, angle)[1].force / area for angle in (0.0, -5.0))
    assert abs(straight[1]) < 0.015 and turned[1] == pytest.approx(0.43, abs=0.03)
    assert 0.01 < turned[0] - straight[0] < 0.05
