"""Grids inside grids: exact flows, sound, mass and sphere drag must not notice the seams."""

import numpy as np
import pytest

try:
    import Metal
    GPU = Metal.MTLCreateSystemDefaultDevice() is not None
except ImportError:
    GPU = False
pytestmark = [pytest.mark.gpu, pytest.mark.skipif(not GPU, reason="needs a Metal GPU")]


@pytest.fixture(scope="module")
def checks():
    from sim4stem.cfd import validation
    return validation


def test_vortex_decay_across_three_grids_is_second_order(checks):
    coarse, fine = checks.nested_vortex(32, grids=3), checks.nested_vortex(64, grids=3)
    uniform = checks.taylor_green(64)
    assert np.all(np.log2(np.divide(coarse, fine)) > 1.9)
    assert max(fine) < 1.05 * uniform


@pytest.mark.parametrize("seam", ["along", "across"])
def test_channel_with_a_seam(checks, seam):
    """A parabola with the fine grid at one wall, and with fine cells across the whole channel."""
    coarse, fine = checks.nested_channel(8, seam), checks.nested_channel(16, seam)
    assert max(fine) < 1.5e-3
    assert np.all(np.log2(np.divide(coarse, fine)) > 1.8)


def test_seams_give_no_energy_to_a_thin_flow(checks):
    """With the third-order cumulants dropped at the seam, as published, this flow runs 2 to 3 % too fast."""
    assert checks.nested_flow_rate(viscosity=0.002) == pytest.approx(1.0, abs=0.004)


def test_sound_and_mass_pass_a_seam(checks):
    reflected, mass = checks.nested_pulse()
    assert reflected < 2e-3
    assert abs(mass) < 2e-4


def test_sphere_drag_is_that_of_the_uniform_grid(checks):
    _, uniform = checks.sphere(100, 12, lengths=18, warm_up=14)
    for grids in (2, 3):
        tunnel, nested = checks.nested_sphere(100, 12, grids=grids, lengths=18, warm_up=14)
        assert nested.force[0] == pytest.approx(uniform.force[0], rel=0.006)
        assert np.abs(nested.force[1:]).max() < 2e-3 * nested.force[0]
        assert len(tunnel.lattice.grids) == grids


def test_a_seam_must_stay_clear_of_solids():
    from sim4stem.cfd.lattice import Lattice, Wall
    from sim4stem.cfd.nested import NestedLattice
    outer = Lattice(np.zeros((20, 20, 20)), 0.01, ())
    labels = np.zeros((20, 20, 20))
    labels[2:6, 8:12, 8:12] = 1
    with pytest.raises(ValueError, match="too close to a seam"):
        NestedLattice(labels, outer, (5, 5, 5), (Wall(),), ("seam",) * 6)


def test_nested_tunnel_carries_a_car_on_its_road(checks):
    from sim4stem.cfd import shapes
    from sim4stem.cfd.nested import NestedTunnel
    body, wheels = shapes.block_car(0.200 / 160)
    tunnel = NestedTunnel(body, 0.200 / 160, 4, wheels=wheels, half_storage=True)
    reading = tunnel.run(lengths=3, warm_up=1.5)
    assert reading.part_force.shape == (5, 3) and (reading.part_force[:, 0] > 0).all()
    corner = tunnel.corner
    assert (tunnel.lattice.labels[:, :, 0] == 6).all() and tunnel.lattice.labels[corner[0], corner[1] + 8, 4] == 1
    # Far ahead of the car the road and the air move together in every grid.
    for grid in tunnel.lattice.grids:
        velocity, _ = grid.observe((3, 3, 1, 4, 5, 3))
        assert velocity[..., 0] == pytest.approx(0.1, rel=0.15)


def test_wheels_lost_between_cells_are_reported():
    """At 2 mm three quarters of a 0.8 mm rim fall between the cells, and drag reads a third too low."""
    from sim4stem.cfd import shapes
    from sim4stem.cfd.tunnel import WindTunnel
    cell, wheel = 0.5e-3, shapes.Wheel(0.014, 0.007, 0.014, 0.014, 0.014)
    x, y, z = np.meshgrid(*[(np.arange(n) + 0.5) * cell for n in (56, 28, 56)], indexing="ij", sparse=True)
    disc = wheel.mask(x, y, z)
    cup = disc & ~((np.hypot(x - 0.014, z - 0.014) < 0.0132) & (y > 0.001))
    WindTunnel(disc, cell, 4, wheels=(wheel,), half_storage=True)
    with pytest.warns(UserWarning, match="thinner than a cell"):
        WindTunnel(cup, cell, 4, wheels=(wheel,), half_storage=True)
