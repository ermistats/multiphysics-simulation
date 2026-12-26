"""The pictures are measurements too: the vortex finder and the ray tracer against exact cases."""

import numpy as np
import pytest

from sim4stem.figures.flow import Field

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
