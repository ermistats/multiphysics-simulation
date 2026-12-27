"""Two versions of a car: distances, regions and the split of the time.

References: closed forms for the generated car with one dimension changed, winding numbers, dense
sampling, and races of cars typed in from closed-form masses and inertias.
"""

from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from sim4stem.cli import main
from sim4stem.dynamics.trajectory import Car
from sim4stem.geometry import car as cars, lightest, measure, versions
import known_solids
from sim4stem.geometry.distance import Surface, patches
from sim4stem.geometry.mesh import Mesh, inside, merged, write_stl
from sim4stem.geometry.voxel import coverage
from sim4stem.models import paper

DENSITY = {"body": 0.19, "wheel": 1.15, "axle": 1.6, "*": 1.0}      # g/cm3, assumed
REDESIGN = {"deck": 46.0, "pod_half_width": 29.0, "rim": 0.7}


def built(**changes):
    return known_solids.build(replace(known_solids.Shape(), **changes))


def analysed(model, density=DENSITY, unit="m"):
    return cars.analyse(getattr(model, "mesh", model), unit=unit, density=density)


def parts_of(mesh):
    return {name: mesh.part(mesh.labels == k) for k, name in enumerate(mesh.names)}


@pytest.fixture(scope="module")
def model():
    return built()


@pytest.fixture(scope="module")
def old(model):
    return analysed(model)


@pytest.fixture(scope="module")
def redesign():
    return built(**REDESIGN)


@pytest.fixture(scope="module")
def found(old, redesign):
    return versions.compare(old, analysed(redesign))


@pytest.fixture(scope="module")
def told(found):
    return versions.account(found, 0.985, 2.25)


@pytest.fixture(scope="module")
def worth(old):
    return lightest.worth(old, 0.985, 2.25)


def typed(model, drag=0.985, **changes):
    """The engine's car from closed-form volumes and wheel moments, without the mesh analysis."""
    grams = sum(DENSITY["wheel" if n.startswith("wheel") else "axle" if n.startswith("axle") else n if n == "body" else "*"] * v * 1e6
                for n, v in model.volume.items())
    return Car(grams, drag, 2.25, 28.4, 1150 * sum(model.wheel_second.values()) / 4 * 1e7).with_(**changes)


def seconds(car):
    return paper.simulate(car).finish_time


# --- distance -----------------------------------------------------------------------------

def test_distance_to_a_box_is_the_closed_form():
    box, _ = known_solids.loft([(0, 1, 0, 3), (4, 1, 0, 3)])
    points = np.random.default_rng(0).uniform((-3, -4, -3), (7, 4, 6), (4000, 3))
    over = np.abs(points - (2, 0, 1.5)) - (2, 1, 1.5)
    exact = np.linalg.norm(np.maximum(over, 0), axis=1) + np.minimum(over.max(axis=1), 0)
    for size in (0.4, 9.0):
        distance, spot = Surface(box, size).nearest(points)
        assert distance == pytest.approx(exact, abs=1e-12)
        assert np.linalg.norm(points - spot, axis=1) == pytest.approx(np.abs(exact), abs=1e-12)


@pytest.mark.parametrize("name", ["rear wing", "wheel front left", "body"])
def test_distance_to_thin_and_hollow_parts(model, name):
    """Never further than the nearest of many points on the surface, hardly nearer, and on the side the winding number says."""
    part = parts_of(model.mesh)[name]
    rng = np.random.default_rng(1)
    low, high = part.bounds
    points = rng.uniform(low - 4e-3, high + 4e-3, (700, 3))
    distance, _ = Surface(part, 1.5e-3).nearest(points)
    share = rng.dirichlet((1, 1, 1), 400_000)
    face = rng.choice(len(part.faces), len(share), p=np.linalg.norm(part.area_vectors, axis=1) / np.linalg.norm(part.area_vectors, axis=1).sum())
    sampled, _ = cKDTree((share[:, :, None] * part.triangles[face]).sum(axis=1)).query(points)
    assert (np.abs(distance) <= sampled + 1e-12).all() and (sampled - np.abs(distance)).max() < 6e-4
    assert ((distance < 0) == (inside(part, points) > 0.5)).all()


def test_the_side_is_right_behind_a_knife_edge():
    """A blade of 6 degrees: from points round its edge the nearer face alone would often give the wrong side."""
    blade, _ = known_solids.loft([(0, 10, -1e-9, 1e-9), (10, 10, -0.5, 0.5)])
    angle = np.linspace(0.5 * np.pi, 1.5 * np.pi, 41)[1:-1]
    around = np.column_stack([0.3 * np.cos(angle), np.linspace(-5, 5, 39), 0.3 * np.sin(angle)])
    distance, spot = Surface(blade, 1.0).nearest(around)
    assert distance == pytest.approx(0.3, abs=1e-6) and np.abs(spot[:, 0]).max() < 1e-6
    assert (Surface(blade, 1.0).nearest([(1, 0, 0), (5, 1, 0.1)])[0] < 0).all()


def test_patches_are_small_and_cover_the_surface(model):
    body = parts_of(model.mesh)["body"]
    cut = patches(body, 2e-3)
    assert np.linalg.norm(np.roll(cut.corners, -1, axis=1) - cut.corners, axis=2).max() <= 2e-3
    whole = np.zeros((len(body.faces), 3))
    np.add.at(whole, cut.face, cut.vectors)
    assert whole == pytest.approx(body.area_vectors, abs=1e-15)
    centre, _, area = cut.samples(1e-3)
    assert len(area) < len(cut.face) / 3 and cKDTree(centre).query(cut.centre)[0].max() < np.sqrt(3) * 1e-3       # a cube's diagonal
    # Both faces of a 1.2 mm plate lie in the same 3 mm cubes and still have their own samples, with all of their area.
    plate = patches(parts_of(model.mesh)["rear end plate left"], 1e-3)
    _, normal, area = plate.samples(3e-3)
    for axis in range(3):
        for sign in (1, -1):
            assert area[sign * normal[:, axis] > 0.9].sum() == pytest.approx(plate.area[sign * plate.normal[:, axis] > 0.9].sum(), rel=1e-9)


@pytest.mark.parametrize("axis", [0, 1, 2])
def test_coverage_measures_a_plate_thinner_than_a_cell(axis):
    low, high = np.full(3, -3.0), np.full(3, 3.0)
    low[axis], high[axis] = 0.93, 1.13                      # 0.2 thick, over the border between two cells of 0.5
    plate, _ = known_solids.loft([(low[0], (high[1] - low[1]) / 2, low[2], high[2]), (high[0], (high[1] - low[1]) / 2, low[2], high[2])])
    plate = plate.placed(offset=(0, (low[1] + high[1]) / 2, 0))
    share = np.moveaxis(coverage(plate, 0.5, (-2.0, -2.0, -2.0), (8, 9, 10), axis), axis, 0)
    assert share[5] == pytest.approx(0.14, abs=1e-6) and share[6] == pytest.approx(0.26, abs=1e-6)
    assert np.delete(share, (5, 6), axis=0) == pytest.approx(0, abs=1e-6)
    # A grid that starts inside the plate still knows that it is inside.
    start = np.full(3, -1.0)
    start[axis] = 1.0
    assert np.moveaxis(coverage(plate, 0.05, start, (2, 2, 2), axis), axis, 0) == pytest.approx(1, abs=1e-5)


# --- one known change at a time -----------------------------------------------------------

def test_a_lower_deck_is_one_region_of_known_volume(model, old):
    """The top sinks by 0..1..0 mm over x = 40..98..111 while the half width goes 14..28.5..14: 2 (71) (7 + 14.5/3) mm3."""
    lower = versions.compare(old, analysed(built(deck=46.0)))
    exact = -2 * 71 * (7 + 14.5 / 3) * 1e-9
    assert [r.name.split(", x")[0] for r in lower.regions] == ["body, top"]
    top = lower.regions[0]
    assert top.volume == pytest.approx(exact, rel=3e-3) and top.mass == pytest.approx(190 * exact, rel=3e-3) and top.rotating == 0
    assert lower.volume == pytest.approx(exact, rel=1e-9) and lower.mass == pytest.approx(190 * exact, rel=1e-9)
    assert top.volume + lower.unplaced("volume") == pytest.approx(exact, rel=1e-9)
    first, last = map(float, top.place.split("x ")[1].removesuffix(" mm").split(" to "))
    assert 40 <= first < 43 and 109 < last <= 111
    assert -1.0e-3 <= top.furthest < -0.95e-3 and -0.65e-3 < top.moved < -0.45e-3
    # The deck slopes, so a point of it moved by (47 - z of the new deck) times the slope's cosine; nothing else moved at all.
    x, y, z = lower.points.T
    deck = (z > 34e-3) & (x > 40.01e-3) & (x < 97.9e-3) & (np.abs(y) < 13e-3) & (np.abs(z - np.interp(x, [0.040, 0.098], [0.034, 0.046])) < 1e-6)
    sunk = (x[deck] - 0.040) / 0.058 * 1e-3 * np.cos(np.arctan(13 / 58))
    assert deck.sum() > 200 and lower.distance[deck] == pytest.approx(-sunk, abs=1e-8)
    elsewhere = (x < 39e-3) | (x > 112e-3) | (z < 30e-3)
    assert np.abs(lower.distance[elsewhere]).max() < 1e-9


def test_wider_pods_give_equal_sides(old):
    """Half a millimetre on each side at x = 98, falling to 0 at 40 and 111; height 30.5..43.5..34 mm."""
    wider = versions.compare(old, analysed(built(pod_half_width=29.0)))
    ahead, behind = 0.5 * 58 * (30.5 / 2 + 13 / 3) * 1e-9, 0.5 * 13 * (43.5 / 2 - 9.5 / 6) * 1e-9
    grown = {r.name.split(", x")[0]: r.volume for r in wider.regions}
    assert grown == {"body, left side": pytest.approx(ahead, rel=0.01), "body, right side": pytest.approx(ahead, rel=0.01),
                     "body, rear-facing left": pytest.approx(behind, rel=0.02), "body, rear-facing right": pytest.approx(behind, rel=0.02)}
    assert wider.volume == pytest.approx(2 * (ahead + behind), rel=1e-9)
    assert abs(wider.unplaced("volume")) < 0.005 * wider.volume
    assert all(r.moved > 0 and r.furthest > 0 for r in wider.regions)


def moved_corners(model, moves):
    """The test car with corners of its body moved: {(x, y, z) in mm: (dx, dy, dz) in mm}."""
    pieces = parts_of(model.mesh)
    body = pieces["body"]
    points = body.vertices.copy()
    for corner, move in moves.items():
        hit = np.linalg.norm(1e3 * points - corner, axis=1) < 1e-6
        assert hit.sum() == 1
        points[hit] += np.array(move) * 1e-3
    pieces["body"] = Mesh(points, body.faces, body.labels, body.names)
    return analysed(merged(pieces.values()))


def test_a_rise_next_to_a_dip_is_two_regions(model, old):
    """The top goes up 1 mm at x = 40 and down 1 mm at x = 98: it crosses the old one at x = 69."""
    bent = versions.compare(old, moved_corners(model, {(x, side * half, z): (0, 0, dz) for x, half, z, dz in ((40, 14, 34, 1), (98, 28.5, 47, -1)) for side in (1, -1)}))
    x = np.linspace(28, 111, 83001)
    lost = 2 * np.interp(x, [28, 40, 98, 111], [12, 14, 28.5, 14]) * np.interp(x, [28, 40, 98, 111], [0, 1, -1, 0]) * 1e-9
    rise, dip = sorted(bent.regions, key=lambda r: -r.volume)
    assert len(bent.regions) == 2 and rise.name.startswith("body, top, x") and dip.name.startswith("body, top, x")
    assert rise.volume == pytest.approx(np.trapezoid(np.maximum(lost, 0), x), rel=0.02) and dip.volume == pytest.approx(np.trapezoid(np.minimum(lost, 0), x), rel=0.02)
    assert rise.furthest > 0.9e-3 and dip.furthest < -0.9e-3


def test_one_side_is_called_by_its_name(model, old):
    """Seen from behind the left is at negative y."""
    for side, name in ((-1, "left"), (1, "right")):
        one = versions.compare(old, moved_corners(model, {(98, side * 28.5, z): (0, side, 0) for z in (3.5, 47)}))
        assert sorted(r.name.split(", x")[0] for r in one.regions) == sorted([f"body, {name} side", f"body, rear-facing {name}"])


def test_moves_too_small_to_name_stay_out_of_the_named_regions(model, old):
    """The top sinks 1 mm at both ends of the body and 0.015 mm in the middle, below the limit: that part is left over, not booked on the ends."""
    ends = {(-16, 9, 22): -1.0, (157, 13, 48): -1.0, (98, 28.5, 47): -0.015}
    both = versions.compare(old, moved_corners(model, {(x, side * half, z): (0, 0, dz) for (x, half, z), dz in ends.items() for side in (1, -1)}))
    front, rear = -44 * (18 / 2 + 6 / 6) * 1e-9, -46 * (28 / 2 - 2 / 3) * 1e-9
    assert [r.name.split(", x")[0] for r in both.regions] == ["body, top"] * 2
    assert sorted(r.volume for r in both.regions) == [pytest.approx(rear, rel=0.01), pytest.approx(front, rel=0.01)]
    middle = -0.015 * 2 * 71 * (7 + 14.5 / 3) * 1e-9
    assert both.volume == pytest.approx(front + rear + middle, rel=1e-6) and both.unplaced("volume") == pytest.approx(middle, rel=0.25)


def test_thinner_rims_change_mass_and_spin_of_the_wheels_only(model, old):
    thin = built(rim=0.7)
    change = versions.compare(old, analysed(thin))
    assert sorted(r.body for r in change.regions) == ["front left wheel", "front right wheel", "rear left wheel", "rear right wheel"]
    for r in change.regions:
        axle, side, _ = r.body.split()
        name = f"wheel {axle} {side}"
        assert r.mass == pytest.approx(1150 * (thin.volume[name] - model.volume[name]), rel=1e-9)
        assert r.rotating == pytest.approx(1150 * (thin.wheel_second[name] - model.wheel_second[name]) / 0.0142 ** 2, rel=1e-9)
        assert r.furthest == pytest.approx(-1e-4, rel=0.01)
    assert change.unplaced("rotating") == pytest.approx(0, abs=1e-12)


def test_a_deeper_chamber_is_found_in_the_chamber(old):
    deeper = versions.compare(old, analysed(built(chamber_from=105.0, chamber_depth=52.0)))
    assert [r.place for r in deeper.regions] == ["chamber, x 105 to 107 mm"]
    assert deeper.regions[0].volume == pytest.approx(-48 * np.sin(2 * np.pi / 96) * 9.1 ** 2 * 2e-9, rel=0.01)


# --- what must not be flagged -------------------------------------------------------------

def test_the_same_car_from_another_file_has_no_regions(tmp_path, model, old):
    turn = Rotation.from_euler("xyz", (20, -35, 110), degrees=True).as_matrix()
    write_stl(model.mesh.placed(turn, (0.3, -0.2, 0.1)), tmp_path / "turned.stl", 1 / 0.0254)
    same = versions.compare(old, cars.analyse(tmp_path / "turned.stl", density=DENSITY))
    assert same.new.unit == "in" and same.regions == []
    assert np.abs(same.distance).max() < versions.STILL and np.median(np.abs(same.distance)) < 1e-8
    told = versions.account(same, 0.985, 2.25)
    assert told.total == pytest.approx(0, abs=1e-7) and told.drag == 0 and told.balance == pytest.approx(0, abs=1e-6)
    assert "No region of the shape or the materials changed." in versions.describe(same, told)


def test_finer_facets_are_not_a_redesign_but_their_mass_is_reported(old):
    finer = versions.compare(old, analysed(built(facets=192)))
    assert finer.regions == [] and finer.unplaced("mass") == finer.mass > 1e-6


def test_a_change_just_above_the_limit_is_flagged(old):
    assert [r.body for r in versions.compare(old, analysed(built(deck=46.95))).regions] == ["body"]
    assert versions.compare(old, analysed(built(deck=46.99))).regions == []


# --- bodies that come, go, move or change their material ----------------------------------

def test_a_removed_and_an_added_part(model, old):
    pieces = parts_of(model.mesh)
    plate = pieces.pop("rear end plate left")
    without = analysed(merged(pieces.values()))
    gone, come = versions.compare(old, without), versions.compare(without, old)
    for change, sign, word in ((gone, -1, "removed"), (come, 1, "added")):
        assert [(r.name, r.volume) for r in change.regions] == [(f"rear end plate left, {word}", pytest.approx(sign * model.volume["rear end plate left"]))]
        assert any("in one file only" in note for note in change.notes)
    x, y, z = 1e3 * come.points.T
    outer = (np.abs(y + 29.2) < 1e-6) & (149.5 < x) & (x < 165) & (np.abs(z - 58) < 0.5)        # stands 1.2 mm beside the end of the old wing
    assert outer.any() and come.distance[outer].min() == pytest.approx(1.2e-3, abs=1e-5) and np.abs(gone.distance).max() < 1e-9
    assert plate.signed_volume == pytest.approx(-gone.volume)


def test_a_raised_wing_has_moved_and_only_the_balance_notices(model, old, worth):
    pieces = parts_of(model.mesh)
    grams = 0.0
    for name in ("rear wing", "rear end plate left", "rear end plate right"):
        pieces[name] = pieces[name].placed(offset=(0, 0, 0.006))
        grams += model.volume[name] * 1e6
    raised = versions.compare(old, analysed(merged(pieces.values())))
    assert {r.place for r in raised.regions} == {"moved +0.00, +0.00, +6.00 mm"} and len(raised.regions) == 3
    assert all(r.moved is None and abs(r.mass) < 1e-12 for r in raised.regions)
    up = 6 * grams / (1e3 * old.mass_properties[0])
    assert 1e3 * raised.centre == pytest.approx([0, 0, up], abs=1e-6)
    told = versions.account(raised, 0.985, 2.25)
    assert told.total == pytest.approx(0, abs=1e-8)
    assert 1e3 * told.balance == pytest.approx(up * worth.up, rel=0.05) and told.planar == pytest.approx(told.balance, abs=1e-7)
    assert "same shape" not in versions.describe(raised, told) and "ms on top: planar car" in versions.describe(raised, told)


def test_a_shifted_box_with_a_new_hollow_did_not_only_move():
    """A 1 mm hollow in the middle of 10 mm takes 0.1 % of the volume and only 0.001 % of the second moments."""
    box, _ = known_solids.loft([(-5, 5, -5, 5), (5, 5, -5, 5)])
    hollow, _ = known_solids.loft([(-0.5, 0.5, -0.5, 0.5), (0.5, 0.5, -0.5, 0.5)])

    def body(mesh):
        mesh = mesh.placed(scale=1e-3)
        return SimpleNamespace(mesh=mesh, moments=measure.moments(mesh))
    away = (3.0, 0.0, 0.0)
    assert 1e3 * versions._shift(body(box), body(box.placed(offset=away))) == pytest.approx(away)
    assert versions._shift(body(box), body(merged([box, hollow.flipped()]).placed(offset=away))) is None
    assert versions._shift(body(box), body(box)) is None


def test_lighter_foam_and_the_ballast_it_needs(model, old):
    lighter = versions.compare(old, analysed(model, {**DENSITY, "body": 0.17}))
    assert [r.name for r in lighter.regions] == ["body, material of 0.17 instead of 0.19 g/cm3"]
    grams = -0.02 * model.volume["body"] * 1e6
    assert 1e3 * lighter.regions[0].mass == pytest.approx(grams, rel=1e-9) and lighter.volume == pytest.approx(0, abs=1e-18)
    told, car = versions.account(lighter, 0.985, 2.25, balance=False), typed(model)
    assert told.total == pytest.approx(seconds(car.with_(mass_g=car.mass_g + grams)) - seconds(car), abs=2e-6)
    assert abs(told.left_over) < 3e-7           # 3.3 g are too many for a slope: the share per gram must be that of the whole step
    assert told.ballasted == pytest.approx(seconds(car.with_(mass_g=48.0)) - seconds(car), abs=2e-6)
    assert f"the new car. With it the change is {1e3 * told.ballasted:+.2f} ms instead of {1e3 * told.total:+.2f} ms" in versions.describe(lighter, told)


def test_two_cars_under_the_minimum_differ_by_their_wheels_only(model):
    """Both need ballast up to 48.0 g, so what the thinner rims weigh counts for nothing and only their spin is left."""
    foam = {**DENSITY, "body": 0.15}
    thin = built(rim=0.7)
    both = versions.compare(analysed(model, foam), analysed(thin, foam))
    told = versions.account(both, 0.985, 2.25, balance=False)
    assert told.ballasted == pytest.approx(seconds(typed(thin, mass_g=48.0)) - seconds(typed(model, mass_g=48.0)), abs=2e-7)
    assert told.total < 1.8 * told.ballasted < 0 and "the old and the new car. With it" in versions.describe(both, told)


def test_another_material_and_another_shape_together(model, old):
    """New shape in new foam: the shape is priced in the new foam, the material on the old shape, and nothing is counted twice."""
    both = versions.compare(old, analysed(built(deck=46.0), {**DENSITY, "body": 0.17}))
    shape, material = sorted(both.regions, key=lambda r: -abs(r.volume))
    assert material.mass == pytest.approx(-20 * model.volume["body"]) and shape.mass == pytest.approx(170 * shape.volume)
    assert abs(both.unplaced("mass")) < 1e-6


def test_a_longer_wheelbase_moves_the_rear_and_the_note_says_so(old):
    longer = versions.compare(old, analysed(built(wheelbase=131.0)))
    assert sorted(r.name for r in longer.regions if "moved" in r.place) == [
        "axle rear, moved +1.00, +0.00, +0.00 mm", "rear left wheel, moved +1.00, +0.00, +0.00 mm", "rear right wheel, moved +1.00, +0.00, +0.00 mm"]
    assert any(note.startswith("The wheelbase changed by +1.00 mm.") for note in longer.notes)
    # Small regions are lumped into one row and not lost: nearly all of the 2.5 cm3 that changed hands is placed.
    small = [r for r in longer.regions if r.place.endswith("small places")]
    assert len(small) == 1 and small[0].volume > 1e-8 and small[0].moved is None
    traffic = sum(abs(r.volume) for r in longer.regions)
    assert abs(longer.unplaced("volume")) < 0.01 * traffic


# --- the split of the time ----------------------------------------------------------------

def test_parts_add_up_to_the_rerun_of_a_typed_car(model, redesign, found, told):
    assert told.total == pytest.approx(seconds(typed(redesign)) - seconds(typed(model)), abs=2e-7)
    assert sum(told.regions) + told.drag + told.left_over == pytest.approx(told.total, abs=1e-12)
    assert abs(told.left_over) < 1e-5 and told.drag == 0            # 0.01 of 9.5 ms
    assert [len(found.regions), len(told.regions)] == [9, 9]


def test_each_part_is_what_that_change_alone_gives(model, found, told):
    """The same three changes made one at a time and raced again: the interactions are small, so the split must agree."""
    worth = {"top": 0.0, "wheel": 0.0, "pods": 0.0}
    for region, part in zip(found.regions, told.regions):
        worth["wheel" if "wheel" in region.body else "top" if region.place.startswith("top") else "pods"] += part
    alone = {name: seconds(typed(built(**change))) - seconds(typed(model))
             for name, change in (("top", {"deck": 46.0}), ("wheel", {"rim": 0.7}), ("pods", {"pod_half_width": 29.0}))}
    assert worth["top"] < -2.5e-3 and worth["wheel"] < -8e-3 and worth["pods"] > 2e-3
    assert worth == {name: pytest.approx(value, rel=0.03) for name, value in alone.items()}         # deck and pods share a corner: 1 mm of 43


def test_the_balance_is_kept_apart_from_the_mass(found, told, worth):
    """The new centre of mass alone, against the slopes found by moving it 1 mm on the old car; the planar total is another model's."""
    back, _, up = 1e3 * found.centre
    assert 1e3 * told.balance == pytest.approx(worth.back * back + worth.up * up, abs=0.003) and 1e3 * told.balance < -0.02
    assert abs(told.planar - told.total) < 1e-3 and told.planar < -8e-3


def test_swapping_the_cars_turns_every_sign(old, found, told):
    back = versions.compare(found.new, old)
    again = versions.account(back, 0.985, 2.25, balance=False)
    forward, backward = ({r.name.split(", x")[0]: (r.volume, r.furthest, part) for r, part in zip(v.regions, t.regions)} for v, t in ((found, told), (back, again)))
    assert forward.keys() == backward.keys()
    for name, (volume, furthest, part) in forward.items():
        assert backward[name] == (pytest.approx(-volume, rel=0.01), pytest.approx(-furthest, rel=0.05), pytest.approx(-part, rel=0.01))


def test_drag_is_equal_given_or_follows_the_area(model, redesign, old, found):
    ratio = found.new.frontal_area / old.frontal_area
    assert ratio > 1.0005
    equal, area, given = (versions.account(found, 0.985, 2.25, balance=False, **how) for how in ({}, {"follows_area": True}, {"new_drag": 0.9}))
    light, base = typed(redesign), seconds(typed(model))
    assert (equal.drag, equal.drag_basis, equal.drags) == (0, "equal", (0.985, 0.985))
    assert equal.area_only == pytest.approx(seconds(light.with_(drag_ref_n=0.985 * ratio)) - seconds(light), abs=2e-7)
    assert area.total == pytest.approx(seconds(light.with_(drag_ref_n=0.985 * ratio)) - base, abs=2e-7) and area.drag == pytest.approx(equal.area_only, rel=0.01)
    assert given.total == pytest.approx(seconds(light.with_(drag_ref_n=0.9)) - base, abs=2e-7) and given.drag < -0.02
    texts = [versions.describe(found, t) for t in (equal, area, given)]
    assert "ASSUMED equal" in texts[0] and "not a result" in texts[0] and "ASSUMED to follow" in texts[1]
    assert "0.985 and 0.9 N, as given" in texts[2] and "ASSUMED" not in texts[2]
    with pytest.raises(ValueError, match="not both"):
        versions.account(found, 0.985, 2.25, new_drag=0.9, follows_area=True)


def test_wheels_of_another_size_are_one_part(model, old):
    """A larger wheel changes I and r. Only sum I / r^2 races, so the account has one number for it."""
    larger = built(wheel_diameter=29.0)
    change = versions.compare(old, analysed(larger))
    told = versions.account(change, 0.985, 2.25, balance=False)
    spin = 1150 * (sum(larger.wheel_second.values()) / 0.0145 ** 2 - sum(model.wheel_second.values()) / 0.0142 ** 2)
    assert change.rotating == pytest.approx(spin, rel=1e-9) and any("mean radius changed by +0.30 mm" in note for note in change.notes)
    car = typed(larger, wheel_diameter_mm=29.0)
    assert told.total == pytest.approx(seconds(car) - seconds(typed(model)), abs=2e-7) and abs(told.left_over) < 1e-4


# --- nonsense -----------------------------------------------------------------------------

def test_two_different_cars_are_refused(model, old):
    pieces = parts_of(model.mesh)
    block, _ = known_solids.loft([(-0.050, 0.030, 0.050, 0.120), (0.156, 0.030, 0.050, 0.120)])
    pieces["body"] = Mesh(block.vertices, block.faces, names=("body",))
    with pytest.raises(ValueError, match="not two versions of one car"):
        versions.compare(old, analysed(merged(pieces.values())))


def test_an_open_surface_is_refused(model, old):
    torn = analysed(model.mesh.part(np.arange(len(model.mesh.faces)) != 3))
    for pair in ((old, torn), (torn, old)):
        with pytest.raises(ValueError, match=f"{'old' if pair[0] is torn else 'new'} car's surface has 3 open edges"):
            versions.compare(*pair)


def test_times_need_masses_and_possible_inputs(model, old, found):
    bare = versions.compare(old, analysed(redesigned := built(deck=46.0), density=None))
    assert bare.mass is None and bare.regions[0].mass is None and bare.volume == pytest.approx(redesigned.volume["body"] - model.volume["body"])
    assert "Mass          unknown" in versions.describe(bare)
    with pytest.raises(ValueError, match="no density"):
        versions.account(bare, 0.985, 2.25)
    for drag, new_drag in ((985.0, None), (0.985, 98.5), (0.985, -0.9), (float("nan"), None)):
        with pytest.raises(ValueError, match="Air drag"):
            versions.account(found, drag, 2.25, new_drag=new_drag)
    odd = versions.account(found, 0.985, 2.25, new_drag=2.0, balance=False)
    assert any("unusual" in note for note in odd.notes) and "Check this: Air drag of 2 N" in versions.describe(found, odd)


def test_command_line(tmp_path, model, redesign, capsys):
    files = [str(tmp_path / name) for name in ("old.stl", "new.stl")]
    for path, mesh in zip(files, (model.mesh, redesign.mesh)):
        write_stl(mesh, path, 1e3)
    density = [word for name, value in DENSITY.items() for word in ("--density", f"{name}={value}")]
    assert main(["versions", *files, *density, "--drag", "0.985", "--incline", "2.25"]) == 0
    text = capsys.readouterr().out
    assert "1.1924 to 1.1828 s (-9.51 ms)" in text and "ASSUMED equal, 0.985 N" in text and "body, top" in text
    # A wheel on the scales sets the density of both cars' wheels, so the thinner rims still count.
    assert main(["versions", *files, *density, "--weighed", "wheel=2.0"]) == 0
    text = capsys.readouterr().out
    row = next(line for line in text.splitlines() if line.startswith("rear left wheel"))
    name = "wheel rear left"
    assert float(row.split()[-2]) == pytest.approx(2.0 * (redesign.volume[name] / model.volume[name] - 1), abs=6e-4) and "No times" in text
    for words in (["--drag", "1", "2", "3"], ["--drag", "-1", "--incline", "2.25"], ["--density", "bdy=0.2"]):
        with pytest.raises(SystemExit) as stop:
            main(["versions", *files, *density, *words])
        assert stop.value.code == 2


def test_bodies_are_paired_by_place_not_by_name(model, old):
    shuffled = Mesh(model.mesh.vertices, model.mesh.faces, model.mesh.labels, tuple(f"solid {k}" for k in range(len(model.mesh.names))))
    couples = versions.pairs(old, cars.analyse(shuffled, unit="m"))
    assert len(couples) == len(old.bodies) and all(np.array(a.mesh.bounds) == pytest.approx(np.array(b.mesh.bounds)) for a, b in couples)
    far = SimpleNamespace(bodies=[replace(b, mesh=b.mesh.placed(offset=(0, 0, 0.3))) if b.name == "rear wing" else b for b in old.bodies])
    lost = [(a and a.name, b and b.name) for a, b in versions.pairs(old, far) if None in (a, b)]
    assert sorted(lost, key=str) == [("rear wing", None), (None, "rear wing")] or sorted(lost, key=str) == [(None, "rear wing"), ("rear wing", None)]
