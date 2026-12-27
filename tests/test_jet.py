"""The jet behind the car: what is thrust and what is drag must be counted once each."""

import math

import numpy as np
import pytest

from sim4stem.cfd import jet, shapes
from sim4stem.models import paper

try:
    import Metal
    GPU = Metal.MTLCreateSystemDefaultDevice() is not None
except ImportError:
    GPU = False
gpu = pytest.mark.skipif(not GPU, reason="needs a Metal GPU")


@pytest.fixture(scope="module")
def blowing():
    """A 12 mm nozzle in the back of a 30 mm box in still air, 1 mm cells, and the reading once the jet stands."""
    from sim4stem.cfd.tunnel import WindTunnel
    cell, side = 0.5e-3, 0.030
    nozzle = shapes.Jet(side, side / 2, side / 2, 6e-3, 20e-4, face=8.5e-3)
    tunnel = WindTunnel(shapes.box((side,) * 3, cell), cell, 2, road=False, still=True, jet=nozzle, lattice_speed=0.05, margins=(1.5, 5, 1.5, 1.5))
    return tunnel, tunnel.run(5.0, 3.0)


@gpu
def test_the_push_on_the_nozzle_is_the_momentum_it_gives_away(blowing):
    tunnel, reading = blowing
    given = tunnel.density * tunnel.jet_speed ** 2 * tunnel.jet_area
    assert given == pytest.approx(20e-4 * 0.5 * tunnel.density * tunnel.speed ** 2, rel=1e-9)
    assert -reading.part_force[-1, 0] == pytest.approx(given, rel=0.08)        # the suction of the box is on it too


@gpu
def test_the_nozzle_sends_out_the_air_it_should(blowing):
    tunnel, _ = blowing
    lattice, behind = tunnel.lattice, tunnel.corner[0] + tunnel.body_shape[0]
    velocity, _ = lattice.observe((behind, 1, 1, behind + 1, lattice.shape[1] - 1, lattice.shape[2] - 1))
    out = np.clip(velocity[0, ..., 0], 0, None).sum() * tunnel.cell ** 2 * tunnel.speed / tunnel.lattice_speed
    assert out == pytest.approx(tunnel.jet_speed * tunnel.jet_area, rel=0.12)   # with what it has drawn in within a cell


@gpu
def test_the_drag_of_the_jet_is_only_what_it_does_to_the_walls(blowing):
    """The thrust is a hundred times larger: if it leaked into the force, nothing else would be seen."""
    tunnel, reading = blowing
    assert len(reading.part_force) == 3 and reading.force == pytest.approx(reading.part_force[0])
    assert reading.thrust_area == pytest.approx(-reading.part_force[1:, 0].sum() / (0.5 * tunnel.density * tunnel.speed ** 2))
    share = (reading.drag_area + reading.end_area) / 20e-4
    assert 0.001 < share < 0.03                                 # plates of this size: 0.2 to 1.5 % (docs/ideas/cfd.md)
    assert tunnel.end == pytest.approx(math.pi * 8.5e-3 ** 2, rel=0.06)


def test_a_jet_too_fast_for_the_lattice_is_refused():
    from sim4stem.cfd.tunnel import WindTunnel
    if not GPU:
        pytest.skip("needs a Metal GPU")
    with pytest.raises(ValueError, match="lower lattice_speed"):
        WindTunnel(shapes.box((0.02,) * 3, 1e-3), 1e-3, road=False, jet=shapes.Jet(0.02, 0.01, 0.01, 4e-3, 100e-4))


def test_a_jet_of_the_matched_width_carries_mass_and_momentum():
    flow, thrust, density = 0.018, 5.1, 1.22
    area = math.pi * jet.matched_width(flow, thrust, density) ** 2 / 4
    speed = flow / density / area
    assert density * area * speed ** 2 == pytest.approx(thrust)


def test_the_race_pays_the_jets_drag_once():
    """k sqrt(q T) comes off the thrust at the speed the car has with this much gas left, and nothing else changes."""
    cartridge = paper.cartridge()
    run = paper.simulate()
    at = 1200
    taken = jet.Pulled(cartridge, run, k_cm=0.2)
    flow, thrust = taken(run.gas[at])[:2]
    drag_area = 0.2 * math.sqrt(1e4 * run.thrust[at] / (0.61 * run.v[at] ** 2))                 # cm2
    assert (flow, thrust) == pytest.approx((cartridge(run.gas[at])[0], run.thrust[at] - 0.61 * run.v[at] ** 2 * 1e-4 * drag_area), rel=1e-4)
    quick = {"step": 5e-3, "rtol": 1e-7, "atol": 1e-9, "samples": 1200}
    none, some, twice = (jet.cost(paper.CAR_A, cartridge, k, **quick) for k in (0.0, 0.1, 0.2))
    assert abs(none) < 1e-7 and 4e-3 < some < 7e-3
    assert twice == pytest.approx(2 * some, rel=0.02)


def test_the_tail_of_a_solid_with_known_faces():
    """Its back is a square of 26 mm, and over the last 19 mm the body narrows from 28 x 34 mm to that."""
    import known_solids
    from sim4stem.geometry import car
    solid = known_solids.Shape()
    found = jet.tail(car.analyse(known_solids.build(solid).mesh, unit="m"))
    assert found.flat_cm2 == pytest.approx(2.6 ** 2, rel=2e-3)              # the hole has 96 facets
    assert found.taper_cm2 == pytest.approx(2.8 * 3.4 - 2.6 ** 2, rel=1e-6)
    assert found.standoff_mm == pytest.approx(65 - solid.chamber_depth)


def test_the_jet_costs_the_car_time():
    """A range from the published measurements on the car's flat back: about 1 to 10 ms, never a gain, with K_CM inside it."""
    from sim4stem.models import car
    quick = {"step": 5e-3, "rtol": 1e-7, "atol": 1e-9, "samples": 1200}
    least, inside, most = (1e3 * jet.cost(car.CAR, paper.cartridge(), k, **quick) for k in (jet.RANGE_CM[0], jet.K_CM, jet.RANGE_CM[1]))
    assert (least, inside, most) == pytest.approx((0.93, 5.85, 9.5), abs=0.2)


@gpu
@pytest.mark.slow
def test_base_drag_of_a_cylinder_with_a_jet_in_its_base():
    """Craven: 0.17 without a jet; with one of 7 q S, 0.63 if it is subsonic. A choked one: 0.31 at most by his report of 1960, 0.64 by that of 1957."""
    from sim4stem.cfd.validation import base_jet
    momentum, drag, _ = base_jet(32, 10.0, 0.0185)
    assert 5 < momentum < 8 and 0.30 < drag < 0.63
    assert base_jet(32, 0.0, 0.0185)[1] == pytest.approx(0.17, abs=0.03)
