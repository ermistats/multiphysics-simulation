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
    """Those of our flights at 0 and 3 degrees, the angles that the race reaches, and of the bent car, worked out by hand."""
    shape, three = yaw.in_yaw(body.Shape(front_track_mm=50.0)), math.radians(3.0)
    assert shape.front_track_mm == 50.0 and shape.yaw_about_mm == yaw.ABOUT_MM and shape.side_height_mm == yaw.SIDE_HEIGHT_MM
    assert shape.side_area_cm2 == pytest.approx((3.15 + 0.06) / three) and shape.yaw_volume_cm3 == pytest.approx((19.3 - 1.0) / three)
    assert shape.yaw_drag == pytest.approx((19.60 / 19.49 - 1) / three ** 2)
    assert shape.turn_side_cm3 == pytest.approx(100 * (1.67 + 0.06) / 0.6)              # to the inside of the turn
    assert shape.yaw_damping_cm4 == pytest.approx(100 * (31.4 + 1.0) / 0.6)             # against it


def test_readings_that_miss_the_line_make_the_error_grow():
    x, error = np.array([0.0, 1.0, 2.0]), np.full(3, 0.1)
    on, off = (yaw._line(x, np.array([0.0, middle, 2.0]), error) for middle in (1.0, 2.0))
    assert on[1] == pytest.approx(off[1]) and on[3] == pytest.approx(0.1 / math.sqrt(2))
    assert off[3] == pytest.approx(on[3] * math.sqrt((4 / 36 + 16 / 36 + 4 / 36) / 0.01))      # misses of 1/3, 2/3 and 1/3 for one freedom


@gpu
@pytest.mark.slow
def test_side_force_of_a_published_body():
    """Fan, Parezanovic & Cadot (2022): 0.43 at 5 degrees, across the body, and drag that grows."""
    from sim4stem.cfd.validation import square_back
    area = 0.5 * 1.2 * 16 ** 2 * 0.180 * 0.200
    straight, turned = (square_back(4e-3, angle)[1].force / area for angle in (0.0, -5.0))
    assert abs(straight[1]) < 0.015 and turned[1] == pytest.approx(0.43, abs=0.03)
    assert 0.01 < turned[0] - straight[0] < 0.05


# --- the car in the fine wind tunnel ----------------------------------------------------------------

def plate(x0, x1, thick=4e-3, high=0.04):
    """An upright plate along the wind, with a wheel at its front end that is only there to be turned."""
    from sim4stem.geometry.mesh import merged
    from sim4stem.cfd import surface
    import known_solids
    box, _ = known_solids.loft([(x, thick / 2, 0.02, 0.02 + high) for x in (x0, x1)])
    drum, _, _ = known_solids.ring([(2e-3, 0.028), (0.010, 0.028), (0.010, 0.032), (2e-3, 0.032)], 48, (0.0, 0.010))
    mesh = merged([box, drum])
    parts = surface.Part("plate"), surface.Part("wheel", (0.0, -2000.0, 0.0), (0.0, 0.030, 0.010)), surface.Part("contact")
    return surface.Body(mesh, parts, [surface.Contact(0.0, 0.010, 0.028, 0.032, 2)], gap=0.5e-3)


def test_the_nose_goes_to_the_left_and_the_wheels_with_it():
    """Seen in the tunnel, where the air goes to +x and up is +z, the car's left is -y."""
    straight, turn, about = plate(-0.05, 0.15), math.radians(5.0), 1e-3 * yaw.ABOUT_MM
    body = yaw.turned(straight, 5.0)
    old, new = straight.mesh.vertices, body.mesh.vertices
    nose = old[:, 0] < -0.049
    assert (new[nose, 1] < -0.007).all()
    assert np.linalg.norm(new[:, :2] - (about, 0), axis=1) == pytest.approx(np.linalg.norm(old[:, :2] - (about, 0), axis=1))
    assert body.mesh.signed_volume == pytest.approx(straight.mesh.signed_volume)
    wheel, along = body.parts[1], np.array([math.cos(turn), math.sin(turn), 0.0])
    ring = new[np.unique(body.mesh.faces[body.mesh.labels == 1])]
    assert wheel.centre == pytest.approx(0.5 * (ring.min(axis=0) + ring.max(axis=0)), abs=1e-6)
    # Where it stands on the road, the rim goes with the road (20 m/s along x) in its own plane and slides across it.
    assert np.cross(wheel.rotation, (0.0, 0.0, -0.010)) == pytest.approx(20.0 * math.cos(turn) * along)


def test_the_patch_stays_under_the_turned_wheel():
    straight = plate(-0.05, 0.15)
    places = np.meshgrid(np.linspace(-0.02, 0.02, 161), np.linspace(-0.01, 0.05, 241), np.array([1e-4]), indexing="ij", sparse=True)
    size = straight.fills[0].mask(*places, 0.5e-3).sum()
    for degrees, rate in ((6.0, 0.0), (0.0, 1.5), (-4.0, 1.0)):
        body = yaw.turned(straight, degrees, rate)
        filled = body.fills[0].mask(*places, 0.5e-3)
        middle = [(axis * filled).sum() / filled.sum() for axis in places[:2]]
        assert middle == pytest.approx(body.parts[1].centre[:2], abs=2e-4)
        assert filled.sum() == pytest.approx(size, rel=0.05)


def test_the_bent_car_in_the_fine_tunnel_has_the_angles_of_a_turning_one():
    straight, rate, about = plate(-0.05, 0.15), 1.5, 1e-3 * yaw.ABOUT_MM
    body = yaw.turned(straight, 0.0, rate)
    own = straight.mesh.faces[straight.mesh.labels == 0].ravel()
    x = straight.mesh.vertices[own, 0]
    assert body.mesh.vertices[own, 1] - straight.mesh.vertices[own, 1] == pytest.approx(0.5 * rate * (x - about) ** 2)
    # Turning to the left, the front axle moves to the left, so the air comes from the left of it: it points right of the air.
    axle = np.array(body.parts[1].rotation) / np.linalg.norm(body.parts[1].rotation)
    assert math.atan2(axle[0], -axle[1]) == pytest.approx(-rate * about)


def test_averages_are_along_the_path_to_the_noses_side_and_about_up():
    from types import SimpleNamespace
    samples = np.zeros((800, 2, 9))
    samples[:, 0, 0], samples[:, 1, 1], samples[:, 0, 8] = 3.0, -2.0, 5.0       # drag; a push to -y, the left; a turn from x to y
    flown = SimpleNamespace(samples=samples, sample_lengths=0.01, coarse=1e-2, lattice_speed=0.1)
    unit = 1e-4 / 0.005
    assert yaw.averages(flown, 8) == pytest.approx((3e4 * unit, 0, 2e4 * unit, 0, 5e6 * unit * 1e-2, 0))


@gpu
@pytest.mark.parametrize("place, sign", (((0.00, 0.05), 1), ((0.10, 0.15), -1)))
def test_a_fin_ahead_turns_the_nose_further_and_a_fin_behind_turns_it_back(place, sign):
    """The whole chain from the angle to the signs of body.py.

    A fin feels a push to the side its nose is on, wherever it stands. Theory for one 50 mm long and 40 mm high (Helmbold's
    slope 1.21 and Polhamus's vortex lift): 20 cm2 (1.21 sin a cos a + pi sin^2 a) = 4.6 cm2 across it at a = 8 degrees.
    """
    from sim4stem.cfd import surface
    from sim4stem.cfd.sparse import SparseTunnel
    fin, a = plate(*place), math.radians(8.0)
    fin = yaw.turned(surface.Body(fin.mesh.part(fin.mesh.labels == 0)), 8.0)
    flown = SparseTunnel(fin, 1e-3, 3, road=False, about=(1e-3 * yaw.ABOUT_MM, 0.0, 0.0), margins=(1.5, 2.5, 1.5, 1.5))
    flown.run(2.0)
    flown.run(2.0, tally=True)
    drag, _, side, _, volume, _ = yaw.averages(flown, 2.0)
    across = side * math.cos(a) + drag * math.sin(a)
    assert across == pytest.approx(20 * (1.21 * math.sin(a) * math.cos(a) + math.pi * math.sin(a) ** 2), rel=0.2)
    middle = yaw.ABOUT_MM - 500 * sum(place)                                    # mm that the fin's middle stands ahead
    arm = 10 * volume / across
    assert arm * sign > 0 and middle < arm < middle + 25                        # a thin wing is pushed ahead of its middle
    where, push = yaw.along(flown, 8.0)
    assert 1e4 * push.sum() == pytest.approx(across, rel=0.02)
    assert 1e3 * (where * push).sum() / push.sum() == pytest.approx(arm, abs=3)
