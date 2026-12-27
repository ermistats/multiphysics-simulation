"""The pictures are measurements too: the vortex finder and the ray tracer against exact cases."""

from dataclasses import replace

import known_solids
import numpy as np
import pytest

from sim4stem.figures.flow import Field
from sim4stem.geometry import car as cars

try:
    import Metal
    GPU = Metal.MTLCreateSystemDefaultDevice() is not None
except ImportError:
    GPU = False


def field(velocity, n=16):
    grid = np.stack(np.meshgrid(*[np.arange(n) - (n - 1) / 2] * 3, indexing="ij"), axis=-1) / n      # cube of side 1
    return Field(velocity(grid), np.zeros((n,) * 3), np.zeros((n,) * 3, bool), np.zeros(3), 1 / n, 1.0)


def test_q_is_the_square_of_the_spin_and_negative_in_strain():
    inside = (slice(4, -4),) * 3
    spin = 3.0
    q, vorticity = field(lambda r: spin * np.stack([-r[..., 1], r[..., 0], 0 * r[..., 0]], axis=-1)).vortices()
    assert q[inside] == pytest.approx(spin ** 2) and vorticity[inside] == pytest.approx(2 * spin)
    q, vorticity = field(lambda r: 2.0 * np.stack([r[..., 0], -r[..., 1], 0 * r[..., 0]], axis=-1)).vortices()
    assert q[inside] == pytest.approx(-4.0) and vorticity[inside] == pytest.approx(0, abs=1e-12)


@pytest.mark.gpu
@pytest.mark.skipif(not GPU, reason="needs a Metal GPU")
def test_a_sphere_is_drawn_where_and_as_large_as_it_is():
    from sim4stem.figures import render
    n, cell, radius = 80, 1e-3, 0.02
    x, y, z = np.meshgrid(*[(np.arange(n) + 0.5) * cell] * 3, indexing="ij")
    distance = np.sqrt((x - 0.04) ** 2 + (y - 0.04) ** 2 + (z - 0.04) ** 2) - radius
    shell = render.Shell(distance, np.zeros((n,) * 3), np.zeros(3), cell)
    air = render.texture(*[np.zeros((8, 8, 8))] * 4)
    away, angle, size = 0.5, 12.0, (400, 400)
    view = render.camera((0.04 - away, 0.04, 0.04), (0.04, 0.04, 0.04), angle)
    red = np.array([[1.0, 0.0, 0.0, 0.0]] * 4)
    kept, render.PAINT = render.PAINT, red
    try:
        image = render.draw((render.texture(shell.distance, shell.part), shell), air, np.zeros(3), 0.01, view, size=size)
    finally:
        render.PAINT = kept
    seen = image[..., 0] > 2 * image[..., 2] + 0.02
    expected = 200 * np.tan(np.arcsin(radius / away)) / np.tan(np.radians(angle / 2))       # pixels
    rows, columns = np.nonzero(seen)
    assert np.sqrt(seen.sum() / np.pi) == pytest.approx(expected, rel=0.02)
    assert rows.mean() == pytest.approx(199.5, abs=1.5) and columns.mean() == pytest.approx(199.5, abs=1.5)


def test_pressure_drag_of_a_sloping_pressure_is_the_volume_times_the_slope():
    """Gauss: the force of p = a x on any closed body is -a V. A constant pressure pushes nowhere."""
    from sim4stem.figures.flow import pressure_drag
    n = 30
    x, y, z = np.meshgrid(*[np.arange(n) + 0.5] * 3, indexing="ij")
    solid = (x - 15) ** 2 + (y - 14) ** 2 + 2 * (z - 15) ** 2 < 80
    solid[4:9, 13:15, 13:15] = True
    one = Field(np.zeros((n, n, n, 3)), 0.03 * x, solid, np.zeros(3), 1.0, 1.0)
    cells, areas = pressure_drag(one)
    # The pressure is read one cell before and behind the body, so each column counts one cell more.
    columns = np.abs(np.diff(np.pad(solid, ((1, 1), (0, 0), (0, 0))).astype(int), axis=0)).sum() / 2
    assert areas.sum() == pytest.approx(-0.03 * (solid.sum() + columns), rel=1e-9) and solid[tuple(cells.T)].all()
    one.pressure[:] = 5.0
    assert pressure_drag(one)[1].sum() == pytest.approx(0, abs=1e-9)


def pixel(image, view, point):
    """The colour where the camera sees this point (m, from the corner of the flow grid)."""
    eye, forward, right, up, half = view
    arm = np.asarray(point) - eye
    high, wide = image.shape[:2]
    across, over = arm @ right / (arm @ forward) / half * high / wide, arm @ up / (arm @ forward) / half
    return image[int((1 - over) / 2 * high), int((1 + across) / 2 * wide)]


def block(**changes):
    return cars.analyse(known_solids.build(replace(known_solids.Shape(), **changes)).mesh, unit="m", density={"body": 0.19, "wheel": 1.15, "axle": 1.6, "*": 1.0})


@pytest.mark.gpu
@pytest.mark.skipif(not GPU, reason="needs a Metal GPU")
def test_a_redesign_is_blue_where_it_shrank_and_red_where_it_grew():
    from sim4stem.figures import render, shape
    from sim4stem.geometry import versions
    high, low_deck, view, cell = block(), block(deck=45.0), render.camera(*shape.VIEWS[0]), 0.6e-3
    spots = []
    for old, new, deck in ((high, low_deck, 45.0), (low_deck, high, 47.0)):
        found, corner = versions.compare(old, new, size=3e-3), shape._corner(new, cell)
        shell, (air, low, step) = render.shell(new, cell, smooth=0.9), shape._moves(found, corner)
        image = render.draw((render.texture(shell.distance, shell.part), shell), air, low, step, view, size=(640, 448), by_pressure=True, pressure_range=(-2, 2))
        on_deck, on_nose = (0.078, 0.0, (34 + (deck - 34) * 38 / 58) * 1e-3), (0.010, 0.0, 0.0245)
        spots.append([pixel(image, view, point - corner) for point in (on_deck, on_nose)])
    (sunk, still), (raised, _) = spots
    assert sunk[2] > 1.4 * sunk[0] and raised[0] > 1.2 * raised[2] and abs(still[0] - still[2]) < 0.05


@pytest.mark.gpu
@pytest.mark.skipif(not GPU, reason="needs a Metal GPU")
def test_what_must_stay_is_drawn_in_its_place():
    from sim4stem.figures import render, shape
    from sim4stem.geometry import lightest
    geometry = block()
    found = lightest.lightest(geometry, cell=0.6e-3)
    shell, air, low, cell = shape._core(geometry, found)
    corner = shape._corner(geometry, found.cell)
    view = render.camera((-0.05 + corner[0], -0.02, 0.60), (0.11 + corner[0], 0.0, 0.02), 25)
    pure = [(1, 0, 0, 0), (0, 0, 1, 0), (0, 1, 0, 0), (1, 1, 1, 0)]        # cargo, other parts, chamber wall, axle seats
    bare = render.draw((render.texture(shell.distance, shell.part), shell), air, low, cell, view, size=(640, 448), iso=0.5, opacity=0.0, paint=pure)
    front, under, _ = found.cargo
    cargo, wall, nose = (pixel(bare, view, point) for point in ((front + 0.040, 0.0, under + 0.010), (0.130, 0.0, 0.0471), (-0.035, 0.0, 0.0165)))
    assert np.argmax(cargo) == 0 and np.argmax(wall) == 1 and np.argmax(nose) == 2
    beside = render.camera((front + 0.040, -0.60, 0.012), (front + 0.040, 0.0, 0.012), 10)
    flank = render.draw((render.texture(shell.distance, shell.part), shell), air, low, cell, beside, size=(640, 448), iso=0.5, opacity=0.0, paint=pure)
    inside, above = (pixel(flank, beside, (front + 0.040, -0.020, under + 0.010 + step)) for step in (-0.0015, 0.0015))
    assert inside[0] > 3 * inside[2] and above[0] < 1.5 * above[2]
    ghost = render.draw((render.texture(shell.distance, shell.part), shell), air, low, cell, view, size=(640, 448), iso=0.5, opacity=1.0, paint=pure,
                        speed_range=(0.0, 1.0), air_map=render.ramp("#ffffff", "#ffffff"))
    for point, hidden in (((front + 0.040, 0.0, 0.040), True), ((-0.035, 0.0, 0.0165), False)):
        colour = pixel(ghost, view, point)
        assert (np.ptp(colour) < 0.1 and colour.min() > 0.2) == hidden
